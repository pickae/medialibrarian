"""The filter that takes film grain out on the GPU: how it is found, built and run."""

import os
import stat

import pytest

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_encode as encode
from medialib.lib import grainscrub


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(grainscrub.commands, "script_dir", lambda: str(tmp_path))
    return tmp_path


def _compiler(folder, body):
    path = folder / "nvcc"
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.mark.stubbed
def test_it_is_built_once(home, monkeypatch):
    calls = home / "calls"
    nvcc = _compiler(home, 'echo x >> %s\nwhile [ "$1" != -o ]; do shift; done\n'
                           'echo built > "$2"; chmod +x "$2"\n' % calls)
    monkeypatch.setattr(grainscrub, "_nvcc", lambda: nvcc)
    binary = grainscrub.settle()
    assert os.path.dirname(binary) == str(home / "data" / "grainscrub")
    assert grainscrub.settle() == binary
    assert calls.read_text() == "x\n"
    assert os.listdir(os.path.dirname(binary)) == [os.path.basename(binary)]


@pytest.mark.stubbed
def test_a_failed_build_says_why_and_leaves_nothing(home, monkeypatch):
    nvcc = _compiler(home, "echo unsupported compiler\nexit 1\n")
    monkeypatch.setattr(grainscrub, "_nvcc", lambda: nvcc)
    with pytest.raises(grainscrub.Unavailable, match="unsupported compiler"):
        grainscrub.settle()
    assert not os.listdir(home / "data" / "grainscrub")


@pytest.mark.fs
def test_without_the_toolkit_it_is_unavailable(home, monkeypatch):
    monkeypatch.setattr(grainscrub, "_nvcc", lambda: "")
    with pytest.raises(grainscrub.Unavailable, match="nvcc"):
        grainscrub.settle()


@pytest.mark.stubbed
def test_it_is_proven_to_run_on_the_card_before_it_is_trusted(monkeypatch):
    seen = {}

    class Done:
        returncode = 0
        stderr = b""

    def fake_run(argv, **kwargs):
        seen["line"] = argv[-1]
        return Done()

    monkeypatch.setattr(grainscrub.subprocess, "run", fake_run)
    grainscrub.works("/bin/scrub")
    assert "pipefail" in seen["line"]
    assert "format=yuv420p10le" in seen["line"]
    assert "/bin/scrub" in seen["line"]

    class Failed:
        returncode = 1
        stderr = b"grainscrub: the GPU: invalid device function\nmore\n"

    monkeypatch.setattr(grainscrub.subprocess, "run",
                        lambda argv, **kwargs: Failed())
    with pytest.raises(grainscrub.Unavailable,
                       match="invalid device function"):
        grainscrub.works("/bin/scrub")


@pytest.mark.pure
def test_the_filters_run_before_it_and_the_encoder_after():
    settings = rules.Settings(encoder="av1_nvenc", scrub_binary="/bin/scrub",
                              grain_level="33", decode_accel="-hwaccel vaapi", nvdec=True)
    argv = encode._encode_argv(settings, "/a film.mkv", "-c:v av1_nvenc -vf crop=2:2 -cq 30",
                               "/out.mkv", seek=("-ss", "5"), progress="/prog")
    assert argv[:2] == ["bash", "-c"]
    read, scrub, write = argv[2].split("; ")[-1].split(" | ")
    assert "-filter_threads 4 -hwaccel cuda -ss 5 -i '/a film.mkv'" in read
    assert "-vf crop=2:2,format=p010le" in read and "av1_nvenc" not in read
    assert scrub == "/bin/scrub 33 p010le"
    assert "-filter_threads 4" in write
    assert "-c:v av1_nvenc -cq 30" in write and "-vf" not in write
    assert "-progress /prog" in write and "-progress" not in read
    # Dolby Vision -> HDR10 uses libplacebo with format=yuv420p10le, so stay planar.
    settings.dolby_vision_to_hdr10 = True
    dv_read, dv_scrub, _ = encode._encode_argv(
        settings, "/film.mkv", "-c:v av1_nvenc", "/out.mkv")[2].split("; ")[-1].split(" | ")
    assert "-vf format=yuv420p10le" in dv_read
    assert dv_scrub == "/bin/scrub 33"
    settings.dolby_vision_to_hdr10 = False
    settings.nvdec = False
    argv = encode._encode_argv(settings, "/film.mkv", "-c:v av1_nvenc", "/out.mkv")
    vaapi_read, vaapi_scrub, _ = argv[2].split("; ")[-1].split(" | ")
    assert "-hwaccel vaapi" in vaapi_read and "cuda" not in vaapi_read
    assert "-vf format=yuv420p10le" in vaapi_read
    assert vaapi_scrub == "/bin/scrub 33"
    settings.grain_level = "0"
    plain = encode._encode_argv(settings, "/a film.mkv", "-c:v av1_nvenc", "/out.mkv")
    assert plain[0] == "ffmpeg" and "vaapi" in plain
    # Carrying a Dolby Vision RPU bypasses the rawvideo pipe so per-frame RPU
    # metadata reaches libsvtav1 intact.
    dv = rules.Settings(encoder="libsvtav1", scrub_binary="/bin/scrub",
                        grain_level="33", dolby_vision_mode="1")
    direct = encode._encode_argv(dv, "/dv.mkv", "-c:v libsvtav1 -dolbyvision 1",
                                 "/out.mkv")
    assert direct[0] == "ffmpeg" and "-dolbyvision" in direct
