# `convert-video`

Re-encodes a folder of videos into a clean, uniform library: video to AV1 or
x265 (**always 10-bit**), audio to Opus, everything else copied across.

    convert-video [options] <inputDir> <outputDir>

| At a glance | |
| --- | --- |
| **Takes** | a folder of videos |
| **Writes** | the mirrored tree under `<outputDir>`: each source's name and sub-folder, re-encoded |
| **Input** | never modified |
| **Reruns** | a no-op: an output that already spans its input is skipped (`-R output` encodes it again) |
| **Network** | none |

## Default behavior

With no options, a run:

- picks up `.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`, `.m4v`, `.flv`, `.mpg`,
  `.mpeg`, `.wmv` and `.ts` files only, and writes every output as `.mkv`
- encodes video with the `av1BluRay` preset: SVT-AV1, 10-bit, quality shifted by resolution (`-p`, `-Q`; [details](#quality-and-grain))
- **denoises each film's grain out and synthesises as much of it as the encode lost** (`-g`; [details](#quality-and-grain))
- **keeps the picture as it is**: no cropping, scaling or deinterlacing (`-c`, `-m`, `-u`, `-D`)
- keeps the first video stream only, and drops data streams
- **re-encodes every audio track to Opus, surround downmixed to stereo**, 120 kbps for stereo (`-a`, `-b`; `-d 7.1` keeps the source's channels, as in [`convert-audio`](convert-audio.md#channels-and-bitrate))
- copies subtitles, attachments, chapters and metadata across
- keeps HDR10, Dolby Vision and HDR10+ where the tools allow ([details](#hdr-and-dolby-vision))
- converts every file, whether or not it saves much (`-t`)

**What the run says of its decisions** follows the discipline of
[`ingest-movies`](../output.md#phases): at the default verbosity it is told
only what is IN EFFECT — each option chosen, and why, briefly — and a knob
never asked for stays silent. `-v` adds the ones left off, on one row, along
with the bias ladder behind the quality level, the SVT-AV1 builds passed over
and the full reason behind a policy. What a *file* rules out — a crop a Dolby
Vision RPU forbids, an upscale an HDR source refuses — is said when that file
is prepared, not in the summary.

**Contents:** [Default behavior](#default-behavior) · [Options that change the encode](#options-that-change-the-encode) ·
[Hardware and parallelism](#hardware-and-parallelism) ·
[Picture size](#picture-size--m-and--u) · [Setting up the upscaler](#setting-up-the-upscaler) ·
[Deinterlacing](#deinterlacing--d) · [Cropping](#cropping--c) · [Quality and grain](#quality-and-grain) ·
[Only what has room to save](#only-what-has-room-to-save--t) ·
[HDR and Dolby Vision](#hdr-and-dolby-vision) · [Which ffmpeg](#which-ffmpeg) ·
[Failures and pausing](#failures-and-pausing)

## Options that change the encode

Apart from the preset, everything here is off unless asked for: without it every
file is encoded at its own size, at the preset's quality, with the grain it
measured.

| Option | Effect | Details |
| --- | --- | --- |
| `-p <profile>` | the video preset; `av1BluRay` is the default, `auto` picks per file with a vision model, a `*Nvenc` one encodes on the GPU | [Quality and grain](#quality-and-grain) |
| `-m <tier>` | caps the resolution; never scales up | [Picture size](#picture-size--m-and--u) |
| `-u <tier>` | upscales what is smaller, with a neural network on the GPU | [Picture size](#picture-size--m-and--u) |
| `-D <auto\|tff\|bff>` | deinterlaces the files that are interlaced | [Deinterlacing](#deinterlacing--d) |
| `-c` | crops the black bands off | [Cropping](#cropping--c) |
| `-Q <level>` | names the quality level yourself, and turns the per-file bias off | [Quality and grain](#quality-and-grain) |
| `-g <level\|0\|scrub\|film\|off>` | names the film grain yourself, asks for the per-source measuring, has what is measured described once for the whole film (`film`), or turns it off; on the software AV1 presets the taking out happens on the GPU wherever a card answers for it | [Quality and grain](#quality-and-grain) |
| `-F <hdr\|essential\|mainline>` | names the SVT-AV1 build to encode with; by default HDR sources get the HDR one and SDR sources Essential | [Which ffmpeg build](#which-ffmpeg) |
| `-f <1\|2>` | makes AV1 cheaper to decode, for weak players, at some cost in size; 2 is the cheaper one | — |
| `-t [percent]` | converts only what has room to save | [Only what has room to save](#only-what-has-room-to-save--t) |
| `-k` | keeps every track except the video as the source has it (below) | — |
| `-j <cores>`, `-e <count>` | the CPU cores and the NVENC engines to encode with, where the numbers found are not wanted | [Hardware and parallelism](#hardware-and-parallelism) |
| `-A` | lets language models help: picks the profile per file (`-p auto`) unless `-p` names one, adds chapters to a video that has none, and lets the track-role check ask a model | [Chapters](#chapters--a) |
| `-P "<text>"` | with `-A`: your own instructions for the chapters | [Chapters](#chapters--a) |

**`-k` keeps everything but the picture.** The audio is not re-encoded, and the
finished video is combined with the source's audio, subtitles, attachments,
chapters and tags by `mkvmerge`, which keeps each track's name, language and flags
(commentary, forced, …) unchanged. It needs `mkvmerge` and is refused together
with `-a`, `-b` or `-d`.

**A file that holds several cuts keeps them.** Such a Matroska file has an
*ordered edition* for each cut, with chapters of its own. Its converted copy is
combined by `mkvmerge` with or without `-k`, since ffmpeg would write the
chapters of every cut as one list. The encode gets a keyframe wherever one of the cuts
jumps to, so a player can go on there at once. Without `mkvmerge` the file is refused before it is
encoded.

## Chapters (`-A`)

A video that has no chapters is given some, worked out by the language model the
`llm` [settings](../settings.md) name, the way `generate-chapters` does it.
A video that has chapters keeps them, with
[better titles](generate-chapters.md#better-titles) in the output.
[`generate-chapters -w -O`](generate-chapters.md#only-adding-or-only-improving--o)
does either for a video that is not to be converted.

`-R chapters`, with `-A`, gives them new ones all the same. A video that is
converted already has its chapters replaced in place, without a new encode
(needs `mkvpropedit`); there a transcript whisper made is used for the chapters
only. `-R output` encodes a converted video again and replaces it once the new
one is complete. The old chapters go only once there are new ones, and are kept as text
under `logs/convert-video/replaced/`
([more on `-R`](generate-chapters.md#making-them-again--r)). A video that holds
several cuts keeps the chapters of each.

What is said in the film is read from its first text subtitle that is its
dialogue: not a commentary's, not one for the deaf and hard of hearing, not the
forced lines - by the track's flags, or by its name where it has none (with the
light `track-role` [language model](../models.md) consulted only on unrecognized
descriptive titles or borderline cue samples, unless `trackRoleLlm=off`). Only a
video with no such subtitle is transcribed with whisper, from its first
soundtrack that is not a commentary, an audio description, an isolated score or
music and effects; that transcript goes into the output too, as a subtitle named
"Transcript". A subtitle that holds too few lines to be the dialogue, or a
soundtrack whisper hears too little speech in, is passed over for the next one.

The chapters and the transcript are written by the same mux as everything else,
so the output is written once. The work runs beside the video encode, one file
at a time.

`-P "<text>"` gives your own instructions for these chapters, as
[`generate-chapters -P`](generate-chapters.md#your-own-instructions) does; it
needs `-A`. Picking the profile and telling a track's role are not given them
([what `-P` does and does not do](../models.md#your-own-instructions--p)).

## Hardware and parallelism

**Hardware acceleration** is detected at runtime, so the same command behaves
correctly on a server and at the desktop. Every video read a converted film
gets — the probes that judge it, the chunk planning, the grain measure that
follows the encode — goes through one ladder, best rung first:

| Found | Films' pictures are read on |
| --- | --- |
| an NVIDIA GPU | its decode units (NVDEC), per file where they answer for it; an NVENC profile encodes on the same card, as it always has |
| an Intel iGPU | VAAPI, for everything the card did not answer for |
| macOS with a GPU | VideoToolbox |
| neither | the CPU, gracefully |

A read on the rung above that comes up short — a file beyond the card's
reach, a card busy with the language model — is read again on the rung below,
so the ladder decides preference and never what a film measures as. An
encode's own input is the one read kept beneath the promotions: it stays on
the machine's rung, since a read that fails measures again while an encode
that dies on its decoder costs the film.

**Parallelism adapts to the batch.** Usually files are processed one at a time
and cut into chunks that are re-concatenated transparently: on NVENC, shorter
files (under 20 minutes) use one chunk per engine to avoid extra boundary
probing, while longer files subdivide up to three chunks per engine so
per-chunk grain measurement overlaps the remaining encode and trims tail
latency. As soon as each chunk finishes encoding, its grain measurement starts
in the background without holding back the next chunk, and all chunks'
statistics are combined into one whole-film grain model before rewriting the
bitstream. When the input is a regular batch of many short clips (under 20
minutes on NVENC, or very short clips under 5 minutes on SVT-AV1), chunking is
skipped altogether and whole files encode in parallel, with each finished
file's grain measurement and mux running in the background while the next file
starts encoding. `[3/12]` on a file's line and on the status row is its place
among all the input's files, the skipped ones included.

## Picture size (`-m` and `-u`)

**Resolution is a ceiling, not a target.** `-m` caps the output at a resolution
tier — named either by its line count (`720p` … `4320p`) or by a marketing name
(`fullHD`, `2K`, `4K`, `UltraHD`, `8K`, …), in any case — and everything above it
is scaled down to fit with its aspect ratio kept, so a 2.39:1 scope film capped at
1080p comes out 1920x800 rather than letterboxed. Anything already at or below the
tier is encoded at its own size: **`-m` never scales anything up.**

**`-u` upscales what is smaller, and only when asked.** `-u 1080p` enlarges every
picture smaller than 1080p to fill it, with a neural upscaler on the GPU rather
than a resize, and leaves the rest alone, so `-m 2160p -u 1080p` caps the 4K files
and brings the DVDs up in one run. The target is worked out from the shape a
picture is *displayed* at, after any `-c` crop, so an anamorphic DVD comes out
with square pixels at its real shape: a 16:9 disc becomes 1920x1080, a 4:3 one
1440x1080, and a letterboxed film inside a 4:3 frame is cropped first and fills
the width. A picture already filling the tier on one side, or short of it by less
than a tenth, is not touched.

- **The upscaled frame is judged at its new size**: the quality bias, the chunk
  count and `-t`'s adequacy test all go by the size it is enlarged to, and its
  colour signalling is the 709 matrix the upscaler hands it over in.
- **Nothing degrades quietly.** Without a working upscaler `-u` is refused
  before anything is written, naming what is missing. Encoding the small files at
  their own size instead would leave outputs that every later run skips as
  finished.

**Sources that are not corrected.** Interlaced and anamorphic sources are
reported, not corrected — such a file gets a warning and is encoded exactly as it
arrived. `-D` [deinterlaces](#deinterlacing--d); un-squeeze upstream if you want that done.

| Source | Without `-u` | With `-u` |
| --- | --- | --- |
| interlaced | warned about, encoded as it arrived | **skipped, not upscaled** (below), unless `-D` deinterlaces it |
| anamorphic | warned about, encoded as it arrived | comes out with square pixels |
| HDR | — | **keeps its own size**: no upscaling network is trained on HDR |

A source whose fields are woven would have the combing enlarged into the
picture, and a telecined film is combed in two frames of every five, which the
ordinary interlace warning's majority verdict calls progressive. So `-u` asks
for nearly every measured frame to be progressive. What fails it is left out of
the run (not converted at all) so a later run with `-D` still gets to it. Telecined
film is left out with `-D` as well.

### Setting up the upscaler

The upscaler is [VapourSynth](https://www.vapoursynth.com/) with
[vs-mlrt](https://github.com/AmusementClub/vs-mlrt)'s TensorRT plugin, driven
from an environment of its own. It needs an NVIDIA GPU.

| Setting | Default | What it is |
| --- | --- | --- |
| `upscaleHome` | `~/vapoursynth` | the environment: `venv/`, `plugins/`, `models/`, `engines/` |
| `upscaleModel` | 2xLiveActionV1_SPAN | another `.onnx` in `models/` |

The default network is
[2xLiveActionV1_SPAN](https://openmodeldb.info/models/2x-LiveActionV1-SPAN), a
2x model trained on the damage real SD and HD video carries (compression,
chroma subsampling, scaling blur, halos) and deliberately not on noise, so it
keeps grain. On an RTX 5090 it runs at about 350 fps on DVD frames, so an
SD-to-1080p run is as fast as the encode alone. TensorRT compiles an engine per
frame size the first time it meets one, in seconds, and keeps it in `engines/`.

```bash
python3 -m venv ~/vapoursynth/venv
~/vapoursynth/venv/bin/pip install vapoursynth==79 vapoursynth-bestsource==21.0 onnx onnxconverter-common
~/vapoursynth/venv/bin/pip install --extra-index-url https://pypi.nvidia.com tensorrt-cu13
~/vapoursynth/venv/bin/vapoursynth config
```

For `-u` together with `-D`, add `vapoursynth-bwdif` to the first `pip install`.

then build vs-mlrt's `vstrt` plugin against that TensorRT (vs-mlrt publishes no
Linux binary) into `~/vapoursynth/plugins/libvstrt.so`, and put the network's
`.onnx` in `~/vapoursynth/models/`. VapourSynth stays at R79 because R80 dropped
the plugin interface `vstrt` is written against, and bestsource 21 is the last
release that accepts R79. The network is non-commercial (CC BY-NC-SA 4.0), which
is why it is fetched rather than shipped.

## Deinterlacing (`-D`)

An interlaced video holds two moments in every frame, one in the even lines and one
in the odd ones, and shows combs where something moves. `-D` makes one whole frame of
each (ffmpeg's `bwdif`), so the frame rate and the number of frames stay.

- **Only what is interlaced.** The first 500 frames of each file are measured, whatever
  its container says, and a file is deinterlaced when most of them are interlaced.
- **The field order**, which half comes first, is the one those frames show with
  `-D auto`. With the wrong one a moving picture jerks back and forth: name the other
  with `-D tff` (top field first) or `-D bff` (bottom field first). Naming one also
  deinterlaces a file that could not be measured.
- **Telecined film is left as it is**, with a warning. It is film at 24 frames a second
  spread over 30, combed in two frames of five. Its original frames can be put back
  together, which this does not do; deinterlacing would blur them instead.
- **`-u` accepts an interlaced file with it**, deinterlaced before it is enlarged. That
  needs `vapoursynth-bwdif` in the [upscaler's environment](#setting-up-the-upscaler).

## Cropping (`-c`)

**`-c` crops the black bands off.** They are picture as far as an encoder is
concerned — scaled, filtered and coded like everything else — and a player that has
to letterbox anyway puts them back for free. But **a film does not have one shape**:
a feature with IMAX sequences opens up to a taller frame for them and closes again
afterwards, so a crop measured at any one place cuts the picture somewhere else.

- **Measured across the whole film.** Two dozen moments spread across the whole
  running time are measured, and only the band *every* one of them agreed on
  comes off — the smallest common band, which cannot cut a frame any sampled
  moment filled.
- **Symmetric by construction**: the same lines off the top and the bottom and
  the same columns off each side, because taking more off one side re-centres
  the picture.
- **Every uncertainty keeps pixels**: a moment that could not be read is
  skipped, a file too few of whose moments could be read is not cropped, and a
  band too thin to be letterboxing is left on.
- **Never with a Dolby Vision RPU**: a file keeping its RPU is never cropped —
  that RPU describes where the picture sits in the frame it was graded in.

`-m` then caps what is left, so a scope film stored in a 2160-line frame is judged
on its picture rather than on its bands.

## Quality and grain

**How hard each file is encoded is decided per file, not per preset.** A preset
states one quality level, and that level is then moved along a log₂ curve over
the frame's 16:9-equivalent display width (anchored at 1080p = `0`, 3.5 levels
per doubling, clamped to `-6..+2`) — so 2160p encodes two levels softer, 720p
two levels harder, and SD three to six levels harder depending on how small it
is, with cropped scope frames and non-square pixels (SAR) judged at their real
displayed size. A source capped by `-m` or enlarged by `-u` is judged by the
size it comes out at, not the one it arrived at. `-Q` names a level yourself
and turns the bias off.

**Film grain follows the source.** An encode at a sensible size loses most of a film's
grain, and AV1 has every player draw some back. Every preset that synthesises grain
measures how much the encode really lost, by comparing it with the source once it is
done: at up to 400 places in the film, by brightness, and with the grain's own texture.
Each scene then gets as much as it lost, and a little more. `-g film` has what
is measured described once for the whole film instead of scene by scene: the
reading that finds where the scenes begin is skipped altogether, and every
scene carries the film's grain rather than its own — about twice as quick, at
some loss where a film's grain changes markedly from scene to scene. Finding
where the scenes begin (when they are found) reads the whole encode once, in
spans sized to fill the machine instead of one per minute of film, and the
comparisons ride the [decode ladder](#hardware-and-parallelism). This takes
about a hundredth of the encode's work: some ten minutes for a film in 2160p
on 32 threads, less at 1080p, and markedly less on short files, which used to
look for their cuts as one span on three threads. The size stays the same to a
thousandth. The taking out that comes before it happens on the GPU wherever
this machine has a card that answers for it
([below](#grain-out-on-the-gpu-for-the-software-encoders)), and in the encoder
otherwise.

**Clean films keep their fine texture.** Noise removal cannot tell weave, wool or skin
from grain. For a film encoded at 2160p, a second of picture at 15 places is therefore
encoded very small with nothing removed, which takes under a minute. Grain stays
expensive there and fine texture does not:

| What the noise costs | Noise removal | Quality level |
| --- | --- | --- |
| up to 7 Mbit/s | weak | four levels softer |
| 7 to 13 Mbit/s | weaker the less it costs | up to four levels softer |
| from 13 Mbit/s | as strong as the grain measured | unchanged |

The film's median decides for the whole of it, and one with little noise to begin with
is encoded less softly than the table says. A clean film comes out larger than with
its texture removed. `-Q` keeps the level it names, and `-g <level>` turns the measuring
off. Smaller and enlarged (`-u`) encodes are not measured.

It is AV1's standard film grain, which every AV1 decoder has to draw. Where the source
cannot be compared, the encode keeps the encoder's own estimate, made ahead of it, and
the run says so. That is also what a file enlarged with `-u` gets, whose picture is not
the source's.

| Preset | Grain |
| --- | --- |
| `av1BluRay` (default), `av1ConstrainedGood`, `av1ConstrainedBad`, `av1ConstrainedBluRay` | what the encode lost, synthesised scene by scene |
| `av1Animation` | none, since drawings have no grain |
| `av1Fast`, `av1Constrained` | none, to stay fast and small |
| `auto` | that of the profile picked for the file (`av1BluRay` or `av1Animation`) |
| `av1Nvenc` | taken out on the GPU and synthesised scene by scene (default `-g scrub`; [below](#grain-on-nvenc)) |
| any AV1 one, with `-g 0` | what the encode lost, also for a preset that synthesises none |
| a software AV1 one, with `-g <level>` | that level, from 1 to 50 |
| any, with `-g off` | none |

**Automatic per-file profile selection (`-p auto`, the default under
`-A`).** In a mixed folder of live action and 2D animation, `-p auto` samples representative
frames across each video (skipping opening logos and closing credits) and asks a
vision model (`video-profile` in [Language models](../models.md)) to classify
the material:

| Content kind | Profile picked |
| --- | --- |
| `live_action`, however grainy | `av1BluRay` |
| `animation_2d` | `av1Animation` (skips the grain probe unless `-g` is given) |
| `cgi_3d` | `av1BluRay` |

This runs only under `-A`, where it is the default unless `-p` names a
profile; `-p auto` without `-A` is refused, and fixed profiles never call a
model. If no vision model is configured in the roster, `-p auto` refuses cleanly
before any encoding starts. For any file whose frames cannot be extracted or
whose answer is uncertain or invalid, it falls back cleanly to `av1BluRay`. Each
file's pick and reason are logged, and cumulative model usage is reported in the
closing stats.

Synthesis is **lossy and irreversible**: the grain is denoised out of the stored
picture and a player re-generates a similar-looking one, so what comes back is an
imitation of it.

### Grain on NVENC

NVENC neither takes grain out nor synthesises any, so `av1Nvenc` does it around the
encode — defaulting to `-g scrub`:

| `av1Nvenc` with | Before the encode | After it |
| --- | --- | --- |
| no `-g`, or `-g scrub` | the grain is taken out on the GPU, as strongly as the source measures | what the encode lost is measured and given back, scene by scene |
| `-g 0` | nothing | the same |
| `-g film` | nothing | what the encode lost is measured and given back once for the whole film |
| `-g off` | nothing | nothing |

Giving the grain back is the same step as for the software encoders, and takes as long.
`-g 0` encodes without scrubbing first. `-g scrub` (the default) makes smaller files at
nearly the same encoding speed, as NVENC no longer spends bits on what it keeps of the grain: on three grainy
2160p clips they were a third to a half smaller. The filter blurs some fine texture
along with the grain. A film that measures as clean is not filtered, and in 2160p one
whose noise costs little only weakly, as in the table above; its quality level stays as
it is. Files enlarged with `-u` are neither filtered nor given grain.

The filter is built the first time with the CUDA toolkit's `nvcc`, from `PATH` or
`/usr/local/cuda/bin`; an explicit `-g scrub` is refused without it, while the default
falls back to encoding without scrubbing and still gives back what was lost.

### Grain out on the GPU for the software encoders

The software AV1 encoders take the source's grain out inside the encode, on the
CPU. Wherever an NVIDIA card answers for it, that step is moved to the GPU
instead: the filter above runs ahead of the encode, and the encoder then
synthesises the grain it measures without denoising again — its cores go to
the coding itself. What comes back is the same film the encoder-only path
makes, including the weaker removal and the softer level a clean 2160p film
gets: the same command makes the same file on any machine.

The card is asked for the way every piece of hardware here is, by exercising
it: `nvidia-smi` for the card, and the built filter put through a moment of
synthetic pictures before a single source is touched. Where any of that fails,
the run says so once and carries on: the encoder denoises as it encodes,
exactly as it always did. A run that synthesises no grain at all (`-g off`, or `av1Animation`'s default)
never builds or touches the filter. Files enlarged with `-u`, and files
carrying a Dolby Vision RPU through the encode (whose per-frame RPU metadata
cannot cross a raw-video pipe), stay on the encoder's own denoise.

The chunks of a file run in parallel as usual, and each filter takes its share
of the card in turn, so a full card waits for room rather than overfilling it.

`-g scrub` on a software profile asks for what `-g 0` asks — the per-source
measuring; whether the taking out then happens on the GPU or in the encoder is
the hardware's answer, not the flag's. On `av1Nvenc` the flag still means what
it always meant.

## User profiles

The presets above are what ships, and the `video-profiles` and `audio-profiles`
files beside the settings file — `~/.config/medialib/`, or
`$XDG_CONFIG_HOME/medialib` where that is set — let a host keep its own beside
them: one profile per line in the same `name|ffmpeg arguments` form, `#`
comments and blank lines ignored. A line with a built-in's name replaces it,
and a line with a new name adds to the list, so `-p` and `-a` accept either, and
`-h` and the refusal a typo gets list the file's rows with the shipped ones:

    # ~/.config/medialib/video-profiles
    x264|-c:v libx264 -crf 18 -preset slow

Whatever a row names is what a run then does with it, the way it does with a
built-in: the encoder the row names is the one the hardware settles on, the
level it states is the one the resolution bias moves, a row without a level
is one `-Q` does not apply to, and a VAAPI or QSV row takes the pixel format
the hardware encoders take. The startup summary says when the profile in use
is the file's rather than a shipped row.

The audio table ships an `aac` row beside its opus ones, for a host that would
rather keep its soundtracks AAC: `aac|-c:a aac`.

## Only what has room to save (`-t`)

**`-t` converts only what has room to save.** A re-encode is worth its hours when the
source has bits to spare, and worth nothing at all when it does not — a starved file
only comes back starved a generation further on. So `-t` measures each source's *video*
bitrate first (the audio is left out of it) and asks two questions before encoding
anything:

1. Is the source at least **adequate** for what it is — its codec, frame size,
   aspect ratio, frame rate and measured grain? If not, it is skipped: nothing
   here can improve it.
2. Would this run's own output still be adequate on half the bitrate? If not, it
   is skipped too, with the figures it was judged on.

`-t 30` is a looser run (convert anything that can save 30%) and `-t 0` keeps only
the starved check.

## HDR and Dolby Vision

Which files really keep their HDR is decided per file, and whatever cannot be
kept falls back to HDR10, so a file never loses its high dynamic range:

| Source | Kept | Needs | Where it cannot be kept |
| --- | --- | --- | --- |
| HDR10 | whenever present | — | — |
| Dolby Vision | wherever the encoder can code an RPU: the software encoders can, NVENC cannot. The finished file is checked to still signal DV | ffmpeg 7.1 or newer | the reason is reported and the file comes out as plain HDR10 |
| Dolby Vision with no HDR10 layer: profile 5, and any other whose base layer is compatible with nothing | as Dolby Vision where the encoder takes its RPU, which x265 does and SVT-AV1 and NVENC do not | ffmpeg 7.1 or newer | the picture is converted to HDR10, or the film is not converted (below) |
| Dolby Vision, dual-layer profile 7 | normalised to single-layer profile 8.1 first, without re-encoding, so it keeps its Dolby Vision | `dovi_tool`, `mkvmerge` | plain HDR10 |
| HDR10+ | on the HEVC profiles; a source carrying both Dolby Vision and HDR10+ keeps both, profile 7 included | `hdr10plus_tool`, `mkvmerge` | plain HDR10 (below) |

**A film whose only picture is Dolby Vision** (profile 5, common from streaming
services) is stored in Dolby's own colour format, and any player that does not
apply its Dolby Vision metadata shows it green and purple. Where the encoder
cannot keep that metadata, it is applied to the picture before the encode and
the file comes out as ordinary HDR10, without mastering-display metadata. That
needs an ffmpeg with `libplacebo` and a GPU with Vulkan, and takes its turn on an
NVIDIA card like the other GPU work. Without them the film is skipped with a
warning and nothing is written for it. A copy that keeps profile 5 still needs a
Dolby Vision player, as its source does.

**HDR10+** is carried through no encoder, so the source's dynamic metadata is
read out before the encode and written back into the finished video after it —
the video is not re-encoded for it, and it works with whichever ffmpeg the run
settles on. Where it cannot be kept the reason is reported: on the AV1 profiles,
which it cannot be written back into; when a tool is missing, with a
warning; and when the encode does not have exactly the source's frames, or is
cropped or scaled while the metadata places windows in the original frame.

## Which ffmpeg

**A newer ffmpeg is preferred if the preset needs one.** The AV1 presets ask for
psychovisual SVT-AV1 parameters and the NVENC ones for `uhq` tuning, which a
distribution's ffmpeg is often a year or two too old to do — and a too-old SVT-AV1
**drops a parameter it does not know instead of failing**, so a build that applies
half the tuning looks exactly like one that applies all of it. So each candidate
build (see [Which ffmpeg a run uses](../requirements.md#which-ffmpeg-a-run-uses)) is asked to encode a single frame with
the preset's own arguments, and the first that takes all of them is used. The run
says which build it settled on and warns when that build cannot do everything the
preset asks.

**HDR sources are encoded with SVT-AV1-HDR and SDR ones with SVT-AV1-Essential**,
where those builds are installed, and with mainline SVT-AV1 where they are not.
[SVT-AV1-HDR](https://github.com/juliobbv-p/svt-av1-hdr) and
[SVT-AV1-Essential](https://github.com/nekotrix/SVT-AV1-Essential) are
perceptually tuned SVT-AV1 forks that come inside community ffmpeg builds rather
than as encoders of their own.

| `-F` | What it is good at | Used by default for |
| --- | --- | --- |
| `hdr` | tuned for HDR pictures, with a curve of its own for PQ | HDR sources (PQ and HLG) |
| `essential` | some 5 % smaller at the same quality, and a keyframe at every scene change, so that seeking lands on it | SDR sources |
| `mainline` | SVT-AV1 as it is released | either, where the build for it is missing |

**`-F` names one build for every file.** `-F essential` on an HDR source trades the
HDR tuning for the scene keyframes. The run stops before touching a file when no build
of that kind can run the preset.

The film grain does not depend on the build: every one gets the grain that is
[measured after the encode](#quality-and-grain), and the forks' own grain settings stay
off.

The choice is made for each file, so a folder may mix HDR and SDR films. The run's own
build, the one on `PATH` that `ffprobe` and every other step use, is the one for HDR if
any source is HDR; a file whose video is encoded on another says so in a line of its
own. Of two builds of the same kind the newer release is taken.

The startup summary says which build was chosen and why. Every other preset
takes the first build that can run it. On SVT-AV1-HDR and SVT-AV1-Essential, the
AV1 presets drop `qm-min=0` so each fork keeps its own quantisation-matrix floor.
SVT-AV1-Essential's extra bits for dark areas, meant for SDR, is switched off on HDR
sources. On SVT-AV1-Essential, `low-memory=1` is enabled per file only when
probed available host RAM (including reclaimable OS page cache) is tight for
the file's encoded resolution and chunk concurrency. The quality levels are
still the ones tuned for mainline SVT-AV1, and the forks spend bits
differently, so sizes differ from a mainline encode of the same preset.

## Failures and pausing

**The video encode is never lost to a failure of the cheap steps.** It costs
orders of magnitude more than everything else, so if the audio or the mux fails
the finished video is still written out as `<name> (video only).mkv` with a
warning, and a later rerun that completes properly supersedes and deletes it.
Only an incomplete video encode itself is discarded. Nor is it lost to the place
it was going: an output sub-folder deleted while the file was encoding is put
back to write into, and a name taken in the meantime by something else gets the
encode written beside it as `<name> (2).mkv` rather than over the top.

**A finished file is read through once.** Where it lacks a second or more of sound or
two seconds of picture, holds a track with nothing in it, or has its sound more than
two seconds ahead of the picture, and its source does not, a warning says so and names
the track and the time. It is also in the [error log](../output.md). The file stays.
Nothing is decoded, so it takes as long as reading the file; the source is read only
when there is something to compare.

**A run can be paused and resumed from the keyboard.**

| Key | Effect |
| --- | --- |
| `p` | every video encoder of the moment stops where it is — however the work is being spread, over the CPU's chunks or the GPU's engines — so the cores or the NVENC engines are free for something else |
| `r` | they all carry on from exactly where they stopped |
| `i` | the run ends, and what is encoded of the film is kept for a later run to go on from (below) |
| `Ctrl+C` | still ends the run and its encoders, paused or not; what is encoded is lost |

This frees **computation, not memory**: the encoders are stopped, not unloaded, so
their RAM and VRAM stay allocated, and the pause lives and dies with the run itself
(there is no pausing across a reboot, or from another terminal: `i` is for that). Audio, one short
single-threaded process per track, deliberately keeps going. The time spent paused
is reported separately and kept out of the run's throughput figures.

**An encode can be saved and carried on with later.** After `i` the encoders finish the
frames they hold, which takes some seconds up to a minute, and the run ends with status
130. A film that is only being muxed at that moment is finished first. The encoded part
lies in a hidden folder where the film will be, `.<name>.resume`; starting the same command
again goes on from there (`Resuming <name>: 61 % already encoded`), and the folder goes once
the finished film passed its length check. It can be done as often as wanted: the film has
the same frames at the same times as one encoded in one go. The soundtracks are made again,
which is quick.

- The film goes on only with the same source and the same video options. With others it is
  skipped, and the run says what differs. `-R output` starts it over.
- The same is asked of the encoder. An ffmpeg that was updated since, and writes a stream
  the kept part cannot be joined to, passes the film over too.
- If the output folder's disk is too full to keep it, the run is paused instead and says how
  much is missing. `i` tries again, `r` carries on encoding.
- `Ctrl+C` while it is being saved gives up on that.

---

**Options:** `convert-video -h` lists every option and its default. **Shared
rules:** [file safety](../file-safety.md) ·
[output never inside the input](../file-safety.md#the-output-folder-must-not-sit-inside-the-input) ·
[stopping a run](../file-safety.md#stopping-a-run) ·
[pausing a run](../file-safety.md#pausing-a-run) ·
[missing tools](../requirements.md#missing-tools-are-refused-up-front) ·
[which ffmpeg](../requirements.md#which-ffmpeg-a-run-uses) ·
[what a run prints](../output.md) ·
[settings](../settings.md)
