"""convert-images -k: the calibration that maps the GPU encoder's quality
onto the CPU encoder's.

Crops are cut from the input, encoded on both roads over a grid of speeds and
qualities, every encode is decoded and scored against its crop, and the
curves the scores make are saved as the mapping a run reads
(medialib/lib/encodercalibration.py). The CPU encodes go through the very
call a run makes, so the rules they are made by - the formats, the encode
arguments, the threads one conversion takes - are
`medialib/cli/convert_images.py`, which hands -k over to this module.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

from medialib.cli import convert_images as rules
from medialib.lib import (
    av1gpu,
    clioptions,
    encodercalibration,
    imagecodecs,
    imagemagick,
    runlog,
    safety,
    tooldeps,
)
from medialib.lib.runlog import log

# What the measurement is made on: crops rather than whole pictures, because the
# grid is a few thousand encodes and a crop scores in a second where a 15 MP
# photo takes twenty. Two from each image - the middle and an off-centre one -
# of up to CALIBRATION_IMAGES images spread through the input.
CALIBRATION_IMAGES = 12
CALIBRATION_CROP = 1280

# The grid. -s 0 and 1 are left out: libaom's slowest speeds take minutes a
# crop, and they take -s 2's answer (the nearest measured). The GPU's quality
# steps are finer than the CPU's because they are what is interpolated INTO.
CALIBRATION_SPEEDS = tuple(range(2, rules.MAX_SPEED + 1))
CALIBRATION_CPU_QUALITIES = (30, 40, 50, 60, 70, 80, 90)
CALIBRATION_GPU_QUALITIES = tuple(range(20, 100, 5))

SCORER = "ssimulacra2_rs"

# The options a calibration has no use for: it measures AVIF 4:2:0 at every
# speed and quality there is, on pictures it cuts itself.
_NOT_WITH_CALIBRATE = "acremQus"


def _calibrate(declaration, program, result, input_dir, output_dir) -> int:
    """convert-images -k: crop, encode the crops on both roads over the grid,
    score every encode, and save the mapping the scores say.

    The input is only read. Everything the measurement makes - crops, encodes,
    decoded pictures, and the scores as a CSV - stays under <outputDir>, which
    is left for inspection.
    """
    clashing = [letter for letter in _NOT_WITH_CALIBRATE
                if letter in result.given]
    if clashing:
        clioptions.refuse_usage(
            declaration, "-k measures every speed and quality itself; it "
            "takes no -%s." % ", -".join(clashing))
        return 1
    if safety.require_separate_output(input_dir, output_dir):
        return 1
    skip_preflight = tooldeps.preflight_skipped()
    if tooldeps.require_tools("calibration (-k)",
                              [imagemagick.CONVERT_SPEC,
                               imagemagick.IDENTIFY_SPEC, SCORER],
                              skip_preflight=skip_preflight):
        return 1
    if imagemagick.require_format(program, rules.CHROMA_FORMAT,
                                  skip_preflight=skip_preflight):
        return 1
    encoder = av1gpu.binary(log)
    if not encoder:
        sys.stderr.write("\nCannot calibrate: there is no GPU encoder to "
                         "calibrate (%s is not on PATH, or %s is empty).\n"
                         "Nothing was changed.\n"
                         % (av1gpu.DEFAULT_BINARY, av1gpu.ENCODER_VARIABLE))
        return 1
    jobs = int(result.values["jobs"] or runlog.cpu_count())

    work = os.path.realpath(output_dir)
    crops_dir = os.path.join(work, "crops")
    os.makedirs(crops_dir, exist_ok=True)
    crops = _calibration_crops(os.path.realpath(input_dir), crops_dir, jobs)
    if not crops:
        return safety.fail_no_relevant_input(
            input_dir, "8-bit JPEG, PNG or WebP images without transparency")
    runlog.say("Calibrating on %d crops\n" % len(crops))

    started = time.time()
    encodes = _calibration_gpu(encoder, crops, os.path.join(work, "gpu"))
    runlog.say("GPU: %d encodes in %.0f seconds\n"
               % (len(encodes), time.time() - started))
    started = time.time()
    cpu = _calibration_cpu(crops, os.path.join(work, "cpu"), jobs)
    runlog.say("CPU: %d encodes in %.0f seconds\n"
               % (len(cpu), time.time() - started))
    encodes += cpu
    safety.exit_if_aborted()

    started = time.time()
    decoded = os.path.join(work, "decoded")
    os.makedirs(decoded, exist_ok=True)
    with ThreadPoolExecutor(max_workers=runlog.cpu_count()) as pool:
        scores = list(pool.map(
            lambda encode: _score(encode, decoded), encodes))
    rows = [encode[:3] + score for encode, score in zip(encodes, scores, strict=True)
            if score is not None]
    runlog.say("Scored %d of %d encodes in %.0f seconds\n\n"
               % (len(rows), len(encodes), time.time() - started))
    with open(os.path.join(work, "scores.csv"), "w") as handle:
        handle.write("road,setting,quality,bits,pixels,ssimulacra2\n")
        for row in rows:
            handle.write("%s,%s,%s,%d,%d,%.4f\n" % row)

    found = encodercalibration.curves(rows)
    try:
        calibration = encodercalibration.derive(found)
    except (KeyError, StopIteration):
        sys.stderr.write("\nCalibration failed: too few encodes could be "
                         "scored to compare the two encoders (see %s).\n"
                         % os.path.join(work, "scores.csv"))
        return 1
    runlog.say(encodercalibration.report(found, calibration))
    runlog.say("\nSaved to %s\n" % encodercalibration.save(calibration))
    return 0


def _calibration_crops(input_dir: str, crops_dir: str, jobs: int) -> list:
    """The crops, as ``(path, pixels)``: up to CALIBRATION_IMAGES images the
    GPU can read, spread evenly through the input, two crops each, written as
    8-bit PNG so both roads read the same picture."""
    candidates = [os.path.join(input_dir, relative) for relative in
                  rules._images_under(input_dir, sorted(av1gpu.EXTENSIONS))]

    def probe(path):
        answer = subprocess.run(
            imagemagick.identify_argv(["-ping", "-format", av1gpu.PROBE_FORMAT,
                                       imagecodecs.coder_prefixed(path)]),
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        probed = av1gpu.takes_probe(
            answer.stdout.decode("utf-8", "replace"),
            jpeg=path.lower().endswith((".jpg", ".jpeg")))
        if probed is None:
            return None
        width, height, orientation = probed
        # The crop is cut from the picture turned upright, so its corners are
        # placed on the upright size.
        if orientation in av1gpu.QUARTER_TURNS:
            return height, width
        return width, height

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        usable = [(path, size) for path, size in
                  zip(candidates, pool.map(probe, candidates), strict=True) if size]
    step = max(1, len(usable) // CALIBRATION_IMAGES)
    chosen = usable[::step][:CALIBRATION_IMAGES]

    crops = []
    for number, (path, (width, height)) in enumerate(chosen, 1):
        side_w, side_h = min(CALIBRATION_CROP, width), min(CALIBRATION_CROP,
                                                           height)
        corners = {((width - side_w) // 2, (height - side_h) // 2),
                   (width // 5 if width // 5 + side_w <= width else 0,
                    height // 5 if height // 5 + side_h <= height else 0)}
        for letter, (left, top) in zip("ab", sorted(corners), strict=False):
            out = os.path.join(crops_dir, "%02d%s.png" % (number, letter))
            # Turned upright first: a phone photo's EXIF orientation would
            # otherwise ride along on the PNG, the CPU encoder would honour it
            # and av1gpu would not, and the two roads' pictures would be
            # compared a quarter turn apart.
            done = subprocess.run(imagemagick.convert_argv(
                [imagecodecs.coder_prefixed(path), "-auto-orient",
                 "-crop", "%dx%d+%d+%d" % (side_w, side_h, left, top),
                 "+repage", "-depth", "8", "-strip", "PNG24:" + out]),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if done.returncode == 0:
                crops.append((out, side_w * side_h))
    return crops


def _calibration_gpu(encoder: str, crops, out_dir: str) -> list:
    """Every crop at every preset and quality, one av1gpu call per pair:
    ``(road, setting, quality, source, encode, pixels)`` for each written."""
    encodes: list = []
    for preset in encodercalibration.GPU_PRESETS:
        for quality in CALIBRATION_GPU_QUALITIES:
            if safety.abort_requested():
                return encodes
            target = os.path.join(out_dir, "%s_q%d" % (preset, quality))
            os.makedirs(target, exist_ok=True)
            items = [(source, os.path.join(target, os.path.basename(source)
                                           + ".avif")) for source, _ in crops]
            workdir = tempfile.mkdtemp(prefix="av1gpu_", dir=out_dir)
            try:
                written, _status = av1gpu.encode_chunk(
                    encoder, items, workdir, quality, preset)
            finally:
                shutil.rmtree(workdir, ignore_errors=True)
            encodes += [("gpu", preset, quality, crops[i][0], items[i][1],
                         crops[i][1]) for i in written]
    return encodes


def _calibration_cpu(crops, out_dir: str, jobs: int) -> list:
    """Every crop at every speed and quality, through the very call a run
    makes (:func:`encode_arguments`)."""
    os.makedirs(out_dir, exist_ok=True)
    grid = [(speed, quality, source, pixels)
            for speed in CALIBRATION_SPEEDS
            for quality in CALIBRATION_CPU_QUALITIES
            for source, pixels in crops]

    def encode(cell):
        speed, quality, source, pixels = cell
        if safety.abort_requested():
            return None
        out = os.path.join(out_dir, "s%d_q%d_%s.avif" % (
            speed, quality, os.path.basename(source)))
        options = {"format": rules.CHROMA_FORMAT,
                   "chroma": rules.DEFAULT_CHROMA,
                   "quality": quality,
                   "effortLevel":
                       rules.FORMATS[rules.CHROMA_FORMAT].level(speed),
                   "maxResCommand": "%dx%d>" % (rules.UNBOUNDED_EDGE,
                                                rules.UNBOUNDED_EDGE)}
        done = subprocess.run(
            imagemagick.convert_argv(
                rules.encode_arguments(options, source, out)),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if done.returncode != 0 or not rules._holds_bytes(out):
            return None
        return ("cpu", str(speed), quality, source, out, pixels)

    workers = max(1, int(jobs / rules.THREADS_PER_CONVERSION))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [found for found in pool.map(encode, grid) if found]


def _score(encode, decoded_dir: str):
    """``(bits, pixels, score)`` for one encode: decoded to 16-bit PNG by
    ImageMagick - the scorer reads no AVIF - and scored against its source.
    None when either step fails."""
    road, setting, quality, source, out, pixels = encode
    picture = os.path.join(decoded_dir, "%s_%s_q%d_%s" % (
        road, setting, quality, os.path.basename(source)))
    done = subprocess.run(
        imagemagick.convert_argv([out, "-depth", "16", "PNG48:" + picture]),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if done.returncode != 0:
        return None
    answer = subprocess.run([SCORER, "image", source, picture],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    os.remove(picture)
    text = answer.stdout.decode("utf-8", "replace")
    if answer.returncode != 0 or "Score:" not in text:
        return None
    try:
        score = float(text.split("Score:")[1].split()[0])
    except (ValueError, IndexError):
        return None
    return os.path.getsize(out) * 8, pixels, score
