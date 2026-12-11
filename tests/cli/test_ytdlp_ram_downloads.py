"""Where a feed's intermediate files are written: in RAM when there is a RAM
filesystem with room for the download, beside the episodes otherwise."""

import os

import pytest

from medialib.cli import ytdlp

pytestmark = pytest.mark.pure


def _run(tmp_path):
    return ytdlp.Run(options={}, ytdlp_command=["yt-dlp"], platform="linux",
                     native_output=str(tmp_path), native_archive="",
                     manifest_dir="", native_manifest_dir="", status_dir="",
                     counter_file="", counters=ytdlp.Counters(""),
                     staging_for_profile={}, script_dir="", ffmpeg_location="")


@pytest.fixture
def ram(monkeypatch, tmp_path):
    base = tmp_path / "shm"
    base.mkdir()
    state = {"type": "tmpfs", "free": 64 << 30}
    monkeypatch.delenv("ramScratchBase", raising=False)
    monkeypatch.delenv(ytdlp.RAM_DOWNLOADS_VARIABLE, raising=False)
    monkeypatch.setattr(ytdlp.ramscratch, "ram_base", lambda: str(base))
    monkeypatch.setattr(ytdlp.ramscratch, "filesystem_type",
                        lambda _directory: state["type"])
    monkeypatch.setattr(ytdlp.ramscratch, "ram_dir_free_bytes",
                        lambda _directory: state["free"])
    return base, state


def test_a_feed_gets_a_fresh_directory_in_ram(ram, tmp_path):
    base, _ = ram
    made = _run(tmp_path).download_scratch("youtubeAudio")
    assert os.path.dirname(made) == str(base) and os.path.isdir(made)


def test_a_video_feed_needs_more_room_than_an_audio_one(ram, tmp_path):
    _, state = ram
    state["free"] = 2 << 30
    run = _run(tmp_path)
    assert run.download_scratch("youtubeAudio")
    assert run.download_scratch("youtubeVideo") == ""


def test_a_scratch_base_on_disk_is_not_used(ram, tmp_path):
    _, state = ram
    state["type"] = "ext4"
    assert _run(tmp_path).download_scratch("youtubeAudio") == ""


def test_a_named_scratch_base_is_trusted_to_be_a_ram_disk(ram, tmp_path,
                                                          monkeypatch):
    _, state = ram
    state["type"] = ""
    monkeypatch.setenv("ramScratchBase", str(ram[0]))
    assert _run(tmp_path).download_scratch("youtubeAudio")


def test_the_setting_turns_it_off(ram, tmp_path, monkeypatch):
    monkeypatch.setenv(ytdlp.RAM_DOWNLOADS_VARIABLE, "off")
    assert _run(tmp_path).download_scratch("youtubeAudio") == ""
