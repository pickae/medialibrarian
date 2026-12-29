"""`convert-images` as a process, with a GPU encoder on PATH.

What is under test is the split: which images the card is given, that every one
it does not write is encoded on the CPU after it, that nothing is encoded twice,
and that the runs which cannot use the card never call it. ImageMagick and
av1gpu are both stand-ins that stamp each output with who wrote it.
"""

from __future__ import annotations

import json
import os
import re

import pytest

pytestmark = pytest.mark.stubbed

# The GPU's header probe: transparency for any file named alpha*, 16 bits for
# deep*, and one size for all of them. Any other question - the size the speed
# is counted in - gets that size alone. The starved check, which asks it too,
# is stood down by -a. Every page arrives after the coder that reads it,
# "jpeg:photo.jpeg", which is taken off.
_IDENTIFY = '''
for a in "$@"; do last="${a#*:}"; done
case "$*" in
    *"%@"*) case "${last##*/}" in *margin*) echo "900x1400+50+50" ;;
            *) echo "1000x1500+0+0" ;; esac; exit 0 ;;
    *"%A %z %w %h %[orientation]"*) ;;
    *) echo "1000 1500"; exit 0 ;;
esac
case "${last##*/}" in
    alpha*) echo "True 8 1000 1500 Undefined" ;;
    deep*) echo "False 16 1000 1500 Undefined sRGB" ;;
    gray*) echo "False 8 1000 1500 Undefined Gray" ;;
    *) echo "False 8 1000 1500 Undefined" ;;
esac
'''

_CONVERT = '''
src=""
for a in "$@"; do [[ -f "${a#*:}" ]] && { src="${a#*:}"; break; }; done
out="${!#}"
# The lane's trim: the box as identify gives it, then the four corners. Each
# page measured so is named in bin/boxes.
case "$*" in *"%@"*)
    echo "${src##*/}" >> "$(dirname "$0")/boxes"
    case "${src##*/}" in *margin*) echo "900x1400+50+50" ;;
        *) echo "1000x1500+0+0" ;; esac
    printf "srgb(255,255,255) 100\\n%.0s" 1 2 3 4; exit 0 ;; esac
[ "$out" = "info:" ] && {
    printf "srgb(255,255,255) 100\\n%.0s" 1 2 3 4; exit 0; }
echo "CPU ${src##*/}" > "$out"
'''

# Batch mode: each listed link (a line up to its first TAB) becomes
# <outdir>/<link name>.avif naming the file it points at, except a target called
# decline*, which it skips; the list is kept as bin/list. $STUB_STATUS makes it
# an encoder that cannot start: nothing written, a failing status. --help names
# the option an av1gpu that crops and resizes has.
_AV1GPU = '''
[ "$1" = --help ] && { echo "  --max-input-mp MP"; exit 0; }
echo "$*" >> "$(dirname "$0")/args"
while [ $# -gt 0 ]; do
    case "$1" in --batch) list=$2 ;; --outdir) out=$2 ;; esac; shift
done
echo called >> "$(dirname "$0")/calls"
cp "$list" "$(dirname "$0")/list"
[ -n "$STUB_STATUS" ] && exit "$STUB_STATUS"
while IFS= read -r line; do
    input=${line%%$'\\t'*}
    target=$(readlink "$input")
    case "${target##*/}" in decline*) continue ;; esac
    echo "GPU ${target##*/}" > "$out/${input##*/}.avif"
done < "$list"
'''

_PAGES = ("a/cover.jpg", "b/cover.jpg", "photo.jpeg", "flat.png",
          "alpha.png", "deep.png", "scan.bmp", "decline.jpg")



@pytest.fixture
def run(sandbox, tmp_path):
    sandbox.with_tool("identify", _IDENTIFY)
    sandbox.with_tool("convert", _CONVERT)
    sandbox.with_tool("av1gpu", _AV1GPU)
    sandbox.with_tool("fdupes", "exit 0")
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    for name in _PAGES:
        (inputs / name).parent.mkdir(parents=True, exist_ok=True)
        (inputs / name).write_text(name)

    def convert(*options, **environment):
        env = dict(os.environ, **{"imageGpuEncoder": "av1gpu", **environment})
        calls = sandbox.bin / "calls"
        calls.unlink(missing_ok=True)
        done = sandbox.run("convert-images", "-a", *options, inputs, outputs,
                           env=env)
        assert done.returncode == 0, done.stdout + done.stderr
        written = {str(p.relative_to(outputs)): p.read_text().split()[0]
                   for p in outputs.rglob("*.avif")}
        called = len(calls.read_text().split()) if calls.exists() else 0
        return written, called, done.stdout + done.stderr

    return convert


def test_what_the_card_can_do_it_does_and_the_cpu_does_the_rest(run):
    written, called, _ = run()
    assert written == {
        "a/cover.avif": "GPU", "b/cover.avif": "GPU", "photo.avif": "GPU",
        "flat.avif": "GPU", "deep.avif": "GPU",
        "alpha.avif": "CPU",        # transparency
        "scan.avif": "CPU",         # a format av1gpu does not read
        "decline.avif": "CPU",      # given to it, and not written
    }
    assert called == 1


def test_the_report_gives_each_road_its_speed(run):
    _, _, output = run()
    assert "Converted 8 images" in output
    assert re.search(r"^GPU: 5 image\(s\), 8 MP in [0-9.]+ seconds = "
                     r"[0-9.]+ MP/s$", output, re.M)
    assert re.search(r"^CPU: 3 image\(s\), 4 MP in [0-9.]+ seconds = "
                     r"[0-9.]+ MP/s$", output, re.M)


def test_a_run_without_the_card_reports_the_cpu_alone(run):
    _, _, output = run(imageGpuEncoder="")
    assert "CPU: 8 image(s), 12 MP" in output
    assert "GPU:" not in output


def test_an_encoder_that_cannot_start_leaves_it_all_to_the_cpu(run):
    written, called, output = run(STUB_STATUS="1")
    assert set(written.values()) == {"CPU"} and len(written) == len(_PAGES)
    assert called == 1
    assert "encoded on the CPU" in output


def test_full_chroma_is_asked_of_the_card_as_full_chroma(run, sandbox):
    written, called, _ = run("-u", "444")
    assert written["photo.avif"] == "GPU" and called == 1
    assert "--yuv 444 --depth 10" in (sandbox.bin / "args").read_text()


@pytest.mark.parametrize("options,environment", [
    (("-e", "webp"), {}),
    (("-c",), {}),
    ((), {"imageGpuEncoder": ""}),
], ids=["webp", "crop", "turned-off"])
def test_a_run_the_card_cannot_serve_never_asks_it(run, options, environment):
    written, called, _ = run(*options, **environment)
    assert called == 0
    assert set(written.values()) <= {"CPU"}


def test_a_picture_m_would_shrink_is_shrunk_by_the_card(run, sandbox):
    written, called, _ = run("-m", "1000")
    assert written["photo.avif"] == "GPU" and called == 1
    lines = (sandbox.bin / "list").read_text().splitlines()
    assert lines and all(line.endswith("\tmax-size=x1000") for line in lines)


def test_a_picture_within_m_is_not_asked_to_shrink(run, sandbox):
    run()
    assert "\t" not in (sandbox.bin / "list").read_text()


def test_a_rerun_finds_the_card_s_work_already_done(run):
    run()
    written, called, output = run()
    assert called == 0
    assert "already done: 8" in output


def test_under_verbose_each_image_s_road_is_said_on_its_figure(run):
    """Which side each image was sorted onto, and why: the card's own
    shortfall for the ones it left, its size for the ones it took, and the
    batch the card's work was cut into."""
    _, called, output = run("-v")
    assert called == 1
    for name in ("a/cover.jpg", "b/cover.jpg", "photo.jpeg", "flat.png",
                 "deep.png"):
        assert "%s: to the card - 1000 x 1500, 1.5 MP" % name in output
    assert "decline.jpg: to the card - 1000 x 1500, 1.5 MP" in output
    assert "6 image(s) for the card in 1 call(s) of about 24000 MP each" \
        in output
    assert "alpha.png: to the CPU - it carries an alpha channel" in output
    assert "scan.bmp: to the CPU - it is a bmp, which the card does not " \
        "read" in output
    assert "decline.jpg: to the CPU - the card took it, but its call left " \
        "it unwritten" in output


def test_under_a_lane_the_trim_says_what_it_was_reached_on(run, tmp_path):
    """The per-page trim verdict of a page the card cannot take, which this
    run measures: the margin trimmed back, and the corners' reading."""
    lane = tmp_path / "lane"
    lane.mkdir()
    (tmp_path / "in" / "alpha-margin.png").write_text("alpha-margin.png")
    _, _, output = run("-c", "-v", imageGpuLane=str(lane))
    assert ("alpha-margin.png: trimmed 1000x1500 to 900x1400 - the corners "
            "read srgb(255,255,255) at 100, 10 px of margin given back") \
        in output


def test_a_relative_input_and_output_are_where_the_caller_meant(sandbox,
                                                                tmp_path):
    """Both are resolved before the run moves into the input folder; resolved
    after it, they pointed inside it and every image "converted" to nowhere."""
    sandbox.with_tool("identify", _IDENTIFY)
    sandbox.with_tool("convert", _CONVERT)
    sandbox.with_tool("fdupes", "exit 0")
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "photo.jpg").write_text("photo")
    done = sandbox.run("convert-images", "-a", "in", "out", cwd=tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "out" / "photo.avif").read_text() == "CPU photo.jpg\n"


def test_under_a_lane_the_pages_are_sorted_and_none_encoded(run, tmp_path):
    """The run that set the lane encodes: this one never calls the card nor
    ImageMagick's encoder. Each page the card can encode as it is - a PNG
    or WebP as well as a JPEG - is listed with its input for the card;
    everything else with the CPU call alone."""
    lane = tmp_path / "lane"
    lane.mkdir()
    written, called, _ = run("-c", imageGpuLane=str(lane))
    assert called == 0 and written == {}
    lines = [json.loads(line)
             for line in (lane / "manifest").read_text().splitlines()]
    entries = {os.path.relpath(entry["output"], tmp_path / "out"): entry
               for entry in lines}
    assert sorted(name for name, entry in entries.items()
                  if "input" in entry) == [
        "a/cover.avif", "b/cover.avif", "decline.avif", "deep.avif",
        "flat.avif", "photo.avif"]
    assert sorted(name for name, entry in entries.items()
                  if "input" not in entry) == ["alpha.avif", "scan.avif"]
    assert entries["flat.avif"]["input"] == str(tmp_path / "in/flat.png")
    assert entries["photo.avif"]["input"] == str(tmp_path / "in/photo.jpeg")
    assert entries["photo.avif"]["pixels"] == 1_500_000
    assert entries["photo.avif"]["cpu"][-1] == entries["photo.avif"]["output"]


def _manifest(lane):
    return {os.path.basename(entry["output"]): entry for entry in (
        json.loads(line) for line in (lane / "manifest").read_text().splitlines())}


def test_under_a_lane_a_page_taller_than_m_is_shrunk_by_the_card(run,
                                                                 tmp_path):
    lane = tmp_path / "lane"
    lane.mkdir()
    written, _, _ = run("-c", "-m", "1000", imageGpuLane=str(lane))
    entries = _manifest(lane)
    assert written == {}
    assert len((lane / "manifest").read_text().splitlines()) == 8
    photo = entries["photo.avif"]
    assert photo["maxSize"] == "x1000" and photo["crop"] == ""
    assert photo["pixels"] == 667 * 1000
    # The CPU's call for it shrinks it the same way.
    assert "10000x1000>" in photo["cpu"]


def test_under_a_lane_no_card_page_is_measured(run, tmp_path, sandbox):
    """The card decides the trim of a page it takes: such a page is listed
    whole, marked for the card's trim with what the CPU needs should it
    take the page after all - its size and the -fuzz - and is never decoded
    here. One the card cannot take is still measured and trimmed on the
    CPU."""
    lane = tmp_path / "lane"
    lane.mkdir()
    for name in ("margin.jpg", "alpha-margin.png"):
        (tmp_path / "in" / name).write_text(name)
    run("-c", imageGpuLane=str(lane))
    entries = _manifest(lane)
    margin = entries["margin.avif"]
    assert margin["trim"] is True and margin["crop"] == ""
    assert margin["size"] == [1000, 1500] and margin["fuzz"] == "10%"
    assert margin["pixels"] == 1000 * 1500
    assert "-crop" not in margin["cpu"]
    alpha = entries["alpha-margin.avif"]
    assert "trim" not in alpha and "-border" in alpha["cpu"]
    boxes = (sandbox.bin / "boxes").read_text().split()
    assert boxes and set(boxes) <= {"alpha.png", "alpha-margin.png",
                                    "scan.bmp"}


def test_under_a_lane_a_decided_crop_is_the_cards_crop(run, tmp_path,
                                                        sandbox):
    """A page whose crop the calling run decided (imageCropBoxes) goes to
    the card with that box as its crop, and its CPU call cuts the same box:
    it is never trimmed or measured here, the card's own trim included."""
    lane = tmp_path / "lane"
    lane.mkdir()
    (tmp_path / "in" / "margin.jpg").write_text("margin.jpg")
    boxes = tmp_path / "crops.json"
    boxes.write_text(json.dumps({"margin.jpg": [900, 1400, 30, 40]}))
    run("-c", imageGpuLane=str(lane), imageCropBoxes=str(boxes))
    margin = _manifest(lane)["margin.avif"]
    assert margin["crop"] == "900x1400+30+40" and "trim" not in margin
    cpu = margin["cpu"]
    assert cpu[cpu.index("-crop") + 1] == "900x1400+30+40"
    boxes_measured = (sandbox.bin / "boxes")
    assert not boxes_measured.exists() or "margin.jpg" not in \
        boxes_measured.read_text().split()


def test_a_lane_that_measures_colour_is_left_the_question(run, tmp_path):
    """The card's pages are listed with both ImageMagick calls, the greyscale
    one apart - unless the run that set the lane already knows the page. A page
    for the CPU is settled here."""
    lane = tmp_path / "lane"
    lane.mkdir()
    known = tmp_path / "gray.json"
    known.write_text(json.dumps({"a/cover.jpg": [False, "chroma 90"],
                                 "photo.jpeg": [True, "chroma 2"]}))
    run("-c", imageGpuLane=str(lane), imageGpuLaneGray="1",
        imageGrayPages=str(known))
    entries = {os.path.relpath(entry["output"], tmp_path / "out"): entry
               for entry in map(json.loads,
                                (lane / "manifest").read_text().splitlines())}
    assert sorted(name for name, entry in entries.items()
                  if "cpuGray" in entry) == [
        "b/cover.avif", "decline.avif", "deep.avif", "flat.avif"]
    assert "Gray" in entries["b/cover.avif"]["cpuGray"]
    assert "Gray" not in entries["b/cover.avif"]["cpu"]
    assert entries["photo.avif"]["grayscale"] is True
    assert "Gray" in entries["photo.avif"]["cpu"]
    assert "grayscale" not in entries["a/cover.avif"]
    # What each was judged on goes along, for the lane to say.
    assert entries["photo.avif"]["judged"] == [True, "chroma 2"]
    assert entries["a/cover.avif"]["judged"] == [False, "chroma 90"]
    assert "judged" not in entries["b/cover.avif"]


def test_a_page_stored_as_greyscale_is_not_left_to_be_measured(run, tmp_path):
    """The header read that sorts the page already says so."""
    lane = tmp_path / "lane"
    lane.mkdir()
    (tmp_path / "in" / "gray.jpg").write_text("gray.jpg")
    run("-c", imageGpuLane=str(lane), imageGpuLaneGray="1")
    entry = _manifest(lane)["gray.avif"]
    assert entry["grayscale"] is True and "cpuGray" not in entry
    assert entry["judged"] == [True, "stored so"]
    assert "Gray" in entry["cpu"]
    assert "cpuGray" in _manifest(lane)["photo.avif"]


def test_without_it_every_page_is_settled_here(run, tmp_path):
    lane = tmp_path / "lane"
    lane.mkdir()
    run("-c", imageGpuLane=str(lane))
    assert "cpuGray" not in (lane / "manifest").read_text()


def test_r_output_makes_every_image_again(run, tmp_path):
    before, *_ = run()
    written, called, output = run("-R", "output")
    assert written == before and called == 1
    assert "already done" not in output
    assert "Output made again (-R): 8." in output


def test_r_output_has_nothing_to_do_under_k(sandbox, tmp_path):
    (tmp_path / "in").mkdir()
    done = sandbox.run("convert-images", "-k", "-R", "output", tmp_path / "in",
                       tmp_path / "out")
    assert done.returncode == 1
    assert "has nothing to do under -k" in done.stderr
