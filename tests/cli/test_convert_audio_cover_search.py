"""convert-audio's cover ladder for a video source: its picture is never pulled
out as a cover, but its soundtrack is looked for online like any other track's.

The encode, the chapter and cover libraries and the search itself are stood in
for; what is under test is which rungs a source of each kind reaches.
"""

import contextlib
import os
import types

import pytest

from medialib.cli import convert_audio as ca

pytestmark = pytest.mark.fs


@pytest.fixture
def ladder(tmp_path, monkeypatch):
    """A run over in/ -> out/ whose encode always succeeds, recording which
    cover rungs a track reached and the origin apply_cover was told."""
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    inputs.mkdir()
    outputs.mkdir()
    reached: dict = {"extracted": [], "searched": [], "origin": []}

    monkeypatch.setattr(ca.chapters, "attach_chapters",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(ca.thumbnails, "extract_source_cover",
                        lambda source, _tmp: reached["extracted"].append(
                            os.path.basename(source)))
    monkeypatch.setattr(
        ca.thumbnails, "apply_cover",
        lambda *args, origin="", **kwargs: reached["origin"].append(origin))
    monkeypatch.setattr(ca, "_touch_from", lambda *args: None)

    state = ca.Run(input_dir=str(inputs), output_dir=str(outputs),
                   chunk_root=str(tmp_path / "chunks"), extension="opus",
                   script_dir="", cover_resolution="")
    state.counters = types.SimpleNamespace(
        encoding=contextlib.nullcontext, tally_duration=lambda _add: None)
    monkeypatch.setattr(state, "transcodes", lambda *args: True)
    monkeypatch.setattr(state, "_encode_verified",
                        lambda *args, **kwargs: True)
    monkeypatch.setattr(state, "_say_chapters", lambda *args: None)
    monkeypatch.setattr(
        state, "_online_cover",
        lambda relative, *args, **kwargs: reached["searched"].append(relative))

    def produce(name):
        source = inputs / name
        source.write_bytes(b"source")
        scratch = tmp_path / ("tmp-" + name)
        scratch.mkdir()
        state._produce(name, str(source), str(outputs / "out.opus"),
                       ca.is_video_file(name), False, 46, 90, 128,
                       str(scratch), "2400.0")
        return reached

    return produce


class TestAWholeFileEncode:

    def test_a_video_is_searched_for_without_its_picture_being_taken(
            self, ladder):
        reached = ladder("Show - s01e01.mkv")
        assert reached["extracted"] == []
        assert reached["searched"] == ["Show - s01e01.mkv"]

    def test_its_cover_is_said_to_come_from_the_search(self, ladder):
        assert ladder("Show - s01e01.mkv")["origin"] == ["an online search"]

    def test_an_audio_source_is_pulled_from_then_searched_for(self, ladder):
        reached = ladder("episode.m4a")
        assert reached["extracted"] == ["episode.m4a"]
        assert reached["searched"] == ["episode.m4a"]
