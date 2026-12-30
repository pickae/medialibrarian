// Film grain taken out of a video on an NVIDIA GPU: a Wiener filter over half
// overlapped 32x32 blocks, the design libaom and SVT-AV1 use for their own.
//
//     grainscrub LEVEL [p010le] < raw.mkv > raw.mkv
//
// LEVEL is libsvtav1's film-grain level. The stream is ffmpeg's Matroska of raw
// yuv420p10le frames (or p010le on input when asked, unpacked on the GPU so the
// decoder needs no CPU format conversion). Everything but the pictures passes
// through unchanged, so the frames keep their times and the HDR metadata; only
// the pixel format is filled in, which ffmpeg leaves out.
#include <cufft.h>
#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

constexpr int BLOCK = 32, STEP = 16, BINS = BLOCK * (BLOCK / 2 + 1), SLOTS = 4;

[[noreturn]] static void fail(const std::string &why) {
    fprintf(stderr, "grainscrub: %s\n", why.c_str());
    _exit(1);
}
static void ok(cudaError_t code, const char *what) {
    if (code != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(code));
}
static void ok(cufftResult code, const char *what) {
    if (code != CUFFT_SUCCESS) fail(std::string(what) + ": cuFFT error " + std::to_string(code));
}

// --- the filter ---------------------------------------------------------------

__constant__ float window[BLOCK];

struct Plane {
    int width, height, across, down, stride, shift;
    size_t inOffset, outOffset;
    float *blocks, *means;
    cufftComplex *bins;
    cufftHandle forward, back;
};

__device__ int inside(int at, int size) { return at < 0 ? 0 : at >= size ? size - 1 : at; }

// Block (0, 0) starts one step outside the picture, so every pixel is in four.
__global__ void gather(const uint16_t *in, int width, int height, int across,
                       int stride, int shift, float *blocks, float *means) {
    __shared__ float value[BLOCK * BLOCK], row[BLOCK], mean;
    int block = blockIdx.x, x = threadIdx.x, y = threadIdx.y;
    int left = (block % across - 1) * STEP, top = (block / across - 1) * STEP;
    float mine = in[((size_t)inside(top + y, height) * width + inside(left + x, width)) * stride] >> shift;
    value[y * BLOCK + x] = mine;
    __syncthreads();
    if (x == 0) {
        float sum = 0;
        for (int i = 0; i < BLOCK; i++) sum += value[y * BLOCK + i];
        row[y] = sum;
    }
    __syncthreads();
    if (x == 0 && y == 0) {
        float sum = 0;
        for (int i = 0; i < BLOCK; i++) sum += row[i];
        means[block] = mean = sum / (BLOCK * BLOCK);
    }
    __syncthreads();
    blocks[(size_t)block * BLOCK * BLOCK + y * BLOCK + x] = (mine - mean) * window[x] * window[y];
}

__global__ void shrink(cufftComplex *bins, size_t count, float noise) {
    size_t at = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count) return;
    const float beta = 1.1f;
    float power = bins[at].x * bins[at].x + bins[at].y * bins[at].y;
    float gain = power > beta * noise ? (power - noise) / power : (beta - 1) / beta;
    gain /= BLOCK * BLOCK;  // cuFFT leaves the scaling to its caller
    bins[at].x *= gain;
    bins[at].y *= gain;
}

__global__ void put(const float *blocks, const float *means, int across, int width,
                    int height, uint16_t *out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    float sum = 0;
    for (int down = y / STEP; down <= y / STEP + 1; down++)
        for (int over = x / STEP; over <= x / STEP + 1; over++) {
            int inX = x - (over - 1) * STEP, inY = y - (down - 1) * STEP;
            size_t block = (size_t)down * across + over;
            float weight = window[inX] * window[inY];
            sum += blocks[block * BLOCK * BLOCK + inY * BLOCK + inX] * weight
                   + means[block] * weight * weight;
        }
    int value = (int)(sum + 0.5f);
    out[(size_t)y * width + x] = value < 0 ? 0 : value > 1023 ? 1023 : value;
}

// --- the stream ---------------------------------------------------------------

static bool fill(char *into, size_t count) {
    while (count) {
        ssize_t got = read(0, into, count);
        if (got <= 0) return false;
        into += got;
        count -= got;
    }
    return true;
}
static void send(const char *from, size_t count) {
    while (count) {
        ssize_t put = write(1, from, count);
        if (put <= 0) fail("the encoder stopped reading");
        from += put;
        count -= put;
    }
}

struct Slot {
    std::string before;  // what stands between the last picture and this one
    char *in, *out;
    bool picture;
};

class Queue {
    std::deque<Slot *> waiting;
    std::mutex lock;
    std::condition_variable changed;

  public:
    void push(Slot *slot) {
        { std::lock_guard<std::mutex> held(lock); waiting.push_back(slot); }
        changed.notify_one();
    }
    Slot *pop() {
        std::unique_lock<std::mutex> held(lock);
        changed.wait(held, [&] { return !waiting.empty(); });
        Slot *slot = waiting.front();
        waiting.pop_front();
        return slot;
    }
};

enum : uint32_t {
    SEGMENT = 0x18538067, TRACKS = 0x1654AE6B, TRACK = 0xAE, VIDEO = 0xE0, WIDTH = 0xB0,
    HEIGHT = 0xBA, PRIVATE = 0x63A2, CLUSTER = 0x1F43B675, GROUP = 0xA0, BLOCK_IN_GROUP = 0xA1,
    SIMPLE_BLOCK = 0xA3
};

struct Reader {
    std::string kept;
    size_t width = 0, height = 0;

    // An EBML number, its bytes kept. False at the end of the stream.
    bool number(uint64_t &value, bool marked, bool &unknown) {
        char first;
        if (!fill(&first, 1)) return false;
        kept.push_back(first);
        int length = 1;
        for (int bit = 0x80; length <= 8 && !((uint8_t)first & bit); bit >>= 1) length++;
        if (length > 8) fail("the stream is not Matroska");
        value = marked ? (uint8_t)first : (uint8_t)first & (0xFF >> length);
        unknown = ((uint8_t)first | (0xFF00 >> length & 0xFF)) == 0xFF;
        for (int i = 1; i < length; i++) {
            char next;
            if (!fill(&next, 1)) fail("the stream ends inside a number");
            kept.push_back(next);
            value = value << 8 | (uint8_t)next;
            unknown = unknown && (uint8_t)next == 0xFF;
        }
        return true;
    }

    // Up to the next picture: its size, or 0 at the end of the stream.
    size_t next() {
        uint64_t id, size;
        bool unknown;
        while (number(id, true, unknown)) {
            if (!number(size, false, unknown)) fail("the stream ends inside an element");
            switch (id) {
            case SEGMENT: case TRACKS: case TRACK: case VIDEO: case CLUSTER: case GROUP:
                continue;
            }
            if (unknown) fail("an element of unknown size");
            bool block = id == SIMPLE_BLOCK || id == BLOCK_IN_GROUP;
            size_t at = kept.size(), here = block ? 4 : size;
            kept.resize(at + here);
            if (!fill(&kept[at], here)) fail("the stream ends inside an element");
            if (block) return size - 4;
            if (id == WIDTH || id == HEIGHT) {
                size_t value = 0;
                for (size_t i = 0; i < here; i++) value = value << 8 | (uint8_t)kept[at + i];
                (id == WIDTH ? width : height) = value;
            }
            // The codec tag in the BITMAPINFOHEADER: ffmpeg's for yuv420p10le.
            if (id == PRIVATE && here >= 20) memcpy(&kept[at + 16], "Y3\x0b\x0a", 4);
        }
        return 0;
    }
};

int main(int count, char **args) {
    if (count < 2 || count > 3) fail("usage: grainscrub LEVEL [p010le] < raw.mkv > raw.mkv");
    bool p010 = false;
    if (count == 3) {
        if (strcmp(args[2], "p010le") == 0) p010 = true;
        else if (strcmp(args[2], "yuv420p10le") != 0)
            fail("usage: grainscrub LEVEL [p010le] < raw.mkv > raw.mkv");
    }
    fcntl(0, F_SETPIPE_SZ, 1 << 20);
    fcntl(1, F_SETPIPE_SZ, 1 << 20);

    // libaom's noise for a level, in the power of a windowed block's spectrum.
    float strength = atof(args[1]) / 10 * 1023;
    float noise = strength * strength / 10000 * BLOCK * BLOCK / 8;

    Reader reader;
    size_t size = reader.next();
    if (!size) fail("the stream holds no picture");
    int width = reader.width, height = reader.height;
    int halfWidth = (width + 1) / 2, halfHeight = (height + 1) / 2;
    size_t luma = (size_t)width * height, chroma = (size_t)halfWidth * halfHeight;
    if (size != 2 * (luma + 2 * chroma))
        fail(p010 ? "the pictures are not p010le" : "the pictures are not yuv420p10le");

    float half[BLOCK];
    for (int i = 0; i < BLOCK; i++) half[i] = cosf((i + 0.5f) * M_PI / BLOCK - M_PI / 2);
    ok(cudaMemcpyToSymbol(window, half, sizeof half), "the GPU");
    uint16_t *in, *out;
    ok(cudaMalloc(&in, size), "GPU memory");
    ok(cudaMalloc(&out, size), "GPU memory");
    Plane planes[3] = {{width, height}, {halfWidth, halfHeight}, {halfWidth, halfHeight}};
    planes[0].stride = 1;
    planes[0].shift = p010 ? 6 : 0;
    planes[1].inOffset = planes[1].outOffset = luma;
    planes[1].stride = p010 ? 2 : 1;
    planes[1].shift = p010 ? 6 : 0;
    planes[2].inOffset = p010 ? luma + 1 : luma + chroma;
    planes[2].outOffset = luma + chroma;
    planes[2].stride = p010 ? 2 : 1;
    planes[2].shift = p010 ? 6 : 0;
    for (Plane &plane : planes) {
        plane.across = (plane.width + STEP - 1) / STEP + 1;
        plane.down = (plane.height + STEP - 1) / STEP + 1;
        size_t blocks = (size_t)plane.across * plane.down;
        ok(cudaMalloc(&plane.blocks, blocks * BLOCK * BLOCK * sizeof(float)), "GPU memory");
        ok(cudaMalloc(&plane.bins, blocks * BINS * sizeof(cufftComplex)), "GPU memory");
        ok(cudaMalloc(&plane.means, blocks * sizeof(float)), "GPU memory");
        int sides[2] = {BLOCK, BLOCK};
        ok(cufftPlanMany(&plane.forward, 2, sides, 0, 1, 0, 0, 1, 0, CUFFT_R2C, blocks), "cuFFT");
        ok(cufftPlanMany(&plane.back, 2, sides, 0, 1, 0, 0, 1, 0, CUFFT_C2R, blocks), "cuFFT");
    }

    Slot slots[SLOTS], last;
    Queue empty, read, done;
    for (Slot &slot : slots) {
        ok(cudaHostAlloc(&slot.in, size, 0), "memory");
        ok(cudaHostAlloc(&slot.out, size, 0), "memory");
        empty.push(&slot);
    }
    std::thread reading([&] {
        for (size_t next = size; next; next = reader.next()) {
            if (next != size) fail("the pictures change size");
            Slot *slot = empty.pop();
            slot->before.swap(reader.kept);
            reader.kept.clear();
            slot->picture = true;
            if (!fill(slot->in, size)) fail("the stream ends inside a picture");
            read.push(slot);
        }
        last.before.swap(reader.kept);
        last.picture = false;
        read.push(&last);
    });
    std::thread writing([&] {
        for (;;) {
            Slot *slot = done.pop();
            send(slot->before.data(), slot->before.size());
            if (!slot->picture) return;
            send(slot->out, size);
            empty.push(slot);
        }
    });
    for (;;) {
        Slot *slot = read.pop();
        if (slot->picture) {
            ok(cudaMemcpyAsync(in, slot->in, size, cudaMemcpyHostToDevice, 0), "the GPU");
            for (Plane &plane : planes) {
                int blocks = plane.across * plane.down;
                size_t bins = (size_t)blocks * BINS;
                gather<<<blocks, dim3(BLOCK, BLOCK)>>>(in + plane.inOffset, plane.width,
                    plane.height, plane.across, plane.stride, plane.shift,
                    plane.blocks, plane.means);
                ok(cufftExecR2C(plane.forward, plane.blocks, plane.bins), "cuFFT");
                shrink<<<(bins + 255) / 256, 256>>>(plane.bins, bins, noise);
                ok(cufftExecC2R(plane.back, plane.bins, plane.blocks), "cuFFT");
                put<<<dim3((plane.width + 15) / 16, (plane.height + 15) / 16), dim3(16, 16)>>>(
                    plane.blocks, plane.means, plane.across, plane.width, plane.height,
                    out + plane.outOffset);
            }
            ok(cudaMemcpyAsync(slot->out, out, size, cudaMemcpyDeviceToHost, 0), "the GPU");
            ok(cudaDeviceSynchronize(), "the GPU");
        }
        bool more = slot->picture;
        done.push(slot);
        if (!more) break;
    }
    writing.join();
    reading.join();
    _exit(0);
}
