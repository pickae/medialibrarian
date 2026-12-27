"""Opus really widened and really decoded: every sample stays what it was."""

import array
import subprocess

import pytest

from medialib.lib import oggopus, opuswiden

pytestmark = pytest.mark.media

LAYOUTS = {1: "mono", 2: "stereo", 3: "3.0", 4: "quad", 5: "5.0", 6: "5.1",
           7: "6.1", 8: "7.1"}
# The order ffmpeg decodes each layout in.
SPEAKERS = {1: ["FC"], 2: ["FL", "FR"], 3: ["FL", "FR", "FC"],
            4: ["FL", "FR", "BL", "BR"], 5: ["FL", "FR", "FC", "BL", "BR"],
            6: ["FL", "FR", "FC", "LFE", "BL", "BR"],
            8: ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"]}


def _encode(path, channels, *options, seconds=0.7):
    """A swept tone of its own on every channel."""
    tones = "|".join("0.4*sin(2*PI*t*(%d+200*t))" % (200 + 170 * number)
                     for number in range(channels))
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
         "aevalsrc=%s:c=%s:s=48000" % (tones, LAYOUTS[channels]),
         "-t", str(seconds), "-c:a", "libopus", *options, str(path)],
        check=True)
    return path


def _decoded(path, channels):
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le",
         "-c:a", "pcm_f32le", "-"], check=True, capture_output=True)
    assert not raw.stderr, raw.stderr
    samples = array.array("f", raw.stdout)
    return {speaker: samples[at::channels]
            for at, speaker in enumerate(SPEAKERS[channels])}


def _widened(source, dest, channels):
    with open(source, "rb") as handle:
        head, tags, *audio = oggopus.packets(handle)
    given = opuswiden.parse_head(head)
    target = opuswiden.head_for(channels, given.skip)
    widen = opuswiden.widener(given, target)
    with open(dest, "wb") as handle:
        oggopus.write(handle, target.packed(), tags, (
            (widen(packet), opuswiden.packet_samples(packet))
            for packet in audio))
    return dest


def _assert_same(narrow, wide, renamed=None):
    renamed = renamed or {}
    for speaker, samples in wide.items():
        was = narrow.get(renamed.get(speaker, speaker))
        if was is None:
            assert max(map(abs, samples)) == 0.0, speaker
        else:
            # The narrow file's end is trimmed to the sample.
            assert max(map(abs, was)) > 0.05
            assert samples[:len(was)] == was, speaker


@pytest.mark.parametrize("length", ["2.5", "5", "10", "20", "40", "60", "80",
                                    "100", "120"])
@pytest.mark.parametrize("options", [
    ("-b:a", "64k"), ("-b:a", "14k", "-application", "voip"),
    ("-b:a", "96k", "-vbr", "off")], ids=["music", "speech", "constant"])
def test_stereo_in_5_1_at_every_packet_length(tmp_path, length, options):
    if options[1] == "14k" and float(length) < 10:
        pytest.skip("speech packets are at least 10 ms long")
    source = _encode(tmp_path / "in.opus", 2, *options,
                     "-frame_duration", length)
    if options[1] == "14k" and length == "10":
        with pytest.raises(opuswiden.BadPacket, match="10 ms"):
            _widened(source, tmp_path / "out.opus", 6)
        return
    wide = _widened(source, tmp_path / "out.opus", 6)
    _assert_same(_decoded(source, 2), _decoded(wide, 6))


@pytest.mark.parametrize("narrow, wide", [
    (1, 3), (1, 5), (1, 6), (1, 8), (2, 3), (2, 4), (2, 6), (2, 8), (3, 5),
    (3, 6), (4, 5), (4, 6), (5, 6), (5, 8), (6, 8)])
def test_every_speaker_keeps_its_sound(tmp_path, narrow, wide):
    source = _encode(tmp_path / "in.opus", narrow)
    made = _widened(source, tmp_path / "out.opus", wide)
    _assert_same(_decoded(source, narrow), _decoded(made, wide))


def test_mono_in_stereo_plays_on_both_sides(tmp_path):
    source = _encode(tmp_path / "in.opus", 1)
    made = _widened(source, tmp_path / "out.opus", 2)
    _assert_same(_decoded(source, 1), _decoded(made, 2),
                 {"FL": "FC", "FR": "FC"})


def test_the_silent_streams_stay_silent_after_a_loud_piece(tmp_path):
    """A lost packet would be made up from the sound before it."""
    loud = _encode(tmp_path / "loud.opus", 6)
    quiet = _widened(_encode(tmp_path / "in.opus", 2), tmp_path / "q.opus", 6)
    audio = []
    for path in (loud, quiet):
        with open(path, "rb") as handle:
            head, tags, *packets = oggopus.packets(handle)
        audio.append(packets)
    joined = tmp_path / "joined.opus"
    with open(joined, "wb") as handle:
        oggopus.write(handle, head, tags, (
            (packet, opuswiden.packet_samples(packet))
            for packet in audio[0] + audio[1]))
    sound = _decoded(joined, 6)
    settled = len(audio[0]) * 960 + 960
    for speaker in ("FC", "LFE", "BL", "BR"):
        assert max(map(abs, sound[speaker][:settled - 1920])) > 0.05
        assert max(map(abs, sound[speaker][settled:])) < 0.001, speaker


@pytest.mark.parametrize("channels", [1, 2, 6])
def test_a_file_written_again_is_read_the_same(tmp_path, channels):
    source = _encode(tmp_path / "in.opus", channels, "-b:a", "256k",
                     seconds=3)
    with open(source, "rb") as handle:
        head, tags, *audio = oggopus.packets(handle)
    again = tmp_path / "again.opus"
    tags += b"\0" * 200000
    with open(again, "wb") as handle:
        oggopus.write(handle, head, tags,
                      ((one, opuswiden.packet_samples(one)) for one in audio),
                      end=3 * 48000 + opuswiden.parse_head(head).skip)
    with open(again, "rb") as handle:
        assert list(oggopus.packets(handle)) == [head, tags, *audio]
    assert _decoded(again, channels) == _decoded(source, channels)
    checked = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "warning", "-err_detect", "crccheck",
         "-i", str(again), "-f", "null", "-"], capture_output=True, text=True)
    assert checked.stderr == ""


@pytest.mark.parametrize("seconds", [0.7, 1.003, 0.05])
def test_a_widened_file_keeps_its_tags_and_length(tmp_path, seconds):
    source = _encode(tmp_path / "in.opus", 1, "-metadata", "title=Alpha",
                     seconds=seconds)
    dest = tmp_path / "out.opus"
    assert opuswiden.widen_file(str(source), str(dest), 2)

    def told(path):
        return subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration:stream_tags=title", "-of", "csv=p=0",
             str(path)], check=True, capture_output=True, text=True).stdout

    assert "Alpha" in told(source)
    assert told(dest) == told(source)
    narrow, wide = _decoded(source, 1), _decoded(dest, 2)
    assert wide["FL"] == wide["FR"] == narrow["FC"]


def test_a_file_that_cannot_be_widened_is_left_alone(tmp_path):
    dest = tmp_path / "out.opus"
    assert not opuswiden.widen_file(
        str(_encode(tmp_path / "in.opus", 2)), str(dest), 1)
    other = tmp_path / "other.opus"
    other.write_bytes(b"no sound at all")
    assert not opuswiden.widen_file(str(other), str(dest), 2)
    assert not dest.exists()
