"""Writing the finished encode out, when the place it was going to has changed.

The video encode is hours of work held in RAM until the mux writes it to disk, and
the two things it depends on out there - the output sub-folder and the output name
- both belong to the user, who can delete or fill either while the encode is
running. Neither may cost the encode: a folder that has gone is put back, and a
name that has been taken is stepped around.
"""

import os
from pathlib import Path

import pytest

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_encode as encode
from medialib.cli import convert_video_run as run_module
from medialib.lib import dolbyvision, toolcapture

pytestmark = pytest.mark.fs


@pytest.fixture
def tree(monkeypatch, tmp_path):
    """An input file, and an output tree with the mirrored sub-folder in place."""
    monkeypatch.setattr(run_module, "log", lambda *a, **k: None)
    source = tmp_path / "in" / "Films"
    source.mkdir(parents=True)
    (source / "film.mkv").write_text("source")
    (tmp_path / "out" / "Films").mkdir(parents=True)
    return rules.Settings(input_dir=str(tmp_path / "in"),
                          output_dir=str(tmp_path / "out"), script_dir="")


def test_a_deleted_output_folder_is_put_back_to_write_into(tree):
    os.rmdir(os.path.join(tree.output_dir, "Films"))

    chosen = encode.output_path_for("Films/film.mkv", tree, False)

    assert chosen == os.path.join(tree.output_dir, "Films", "film.mkv")
    assert os.path.isdir(os.path.dirname(chosen))


def test_a_name_taken_during_the_encode_gets_a_sibling(tree):
    taken = os.path.join(tree.output_dir, "Films", "film.mkv")
    Path(taken).write_text("not ours")

    chosen = encode.output_path_for("Films/film.mkv", tree, False)

    assert chosen == os.path.join(tree.output_dir, "Films", "film (2).mkv")
    assert Path(taken).read_text() == "not ours"


def test_the_out_of_date_output_this_run_replaces_is_written_over(tree):
    stale = os.path.join(tree.output_dir, "Films", "film.mkv")
    Path(stale).write_text("half a film from last time")

    assert encode.output_path_for("Films/film.mkv", tree, True) == stale


def test_a_mux_that_failed_on_a_missing_folder_is_retried_once(tree, tmp_path,
                                                               monkeypatch):
    output = os.path.join(tree.output_dir, "Films", "film.mkv")
    os.rmdir(os.path.dirname(output))
    attempts = []

    def fake_run(argv, *_a, **_k):
        attempts.append(os.path.isdir(os.path.dirname(output)))
        # The first attempt fails the way ffmpeg does with no folder to open;
        # the second finds the folder back and writes.
        if len(attempts) == 1:
            return toolcapture.ToolRun(argv, 1, toolcapture.ToolOutput(),
                                       failure="exited with status 1")
        Path(output).write_text("muxed")
        return toolcapture.ToolRun(argv, 0, toolcapture.ToolOutput())

    monkeypatch.setattr(toolcapture, "run", fake_run)
    monkeypatch.setattr(rules, "profile_args", lambda *a, **k: "-c:a copy")
    directory = tmp_path / "chunks"
    directory.mkdir()
    (directory / "video.mkv").write_text("video")

    status = encode.mux_final("Films/film.mkv", str(directory), tree,
                                  output)

    assert status == 0
    assert attempts == [False, True]
    assert Path(output).read_text() == "muxed"


def test_the_video_only_failsafe_puts_the_folder_back_to_keep_the_encode(tree,
                                                                        tmp_path):
    os.rmdir(os.path.join(tree.output_dir, "Films"))
    directory = tmp_path / "chunks"
    directory.mkdir()
    (directory / "video.mkv").write_text("the expensive part")

    kept = encode.write_video_only("Films/film.mkv", str(directory),
                                       "audio encoding failed", tree)

    assert kept
    written = os.path.join(tree.output_dir, "Films", "film (video only).mkv")
    assert Path(written).read_text() == "the expensive part"


def test_finish_muxes_to_the_sibling_when_the_name_was_taken(tree, tmp_path,
                                                             monkeypatch):
    taken = os.path.join(tree.output_dir, "Films", "film.mkv")
    Path(taken).write_text("not ours")
    directory = tmp_path / "chunks"
    directory.mkdir()
    (directory / "video.mkv").write_text("video")
    monkeypatch.setattr(rules, "video_intermediate_complete",
                        lambda *a, **k: True)
    muxed = []

    def fake_mux(relative, chunk_dir, settings, output, chaptered=None):
        muxed.append(output)
        Path(output).write_text("muxed")
        return 0

    monkeypatch.setattr(encode, "mux_final", fake_mux)
    monkeypatch.setattr(dolbyvision, "normalise_config_level",
                        lambda *a, **k: None)

    state = run_module.Run(tree)
    status = state.finish("Films/film.mkv", str(directory), 600.0, 0)

    assert status == 0
    assert muxed == [os.path.join(tree.output_dir, "Films", "film (2).mkv")]
    assert Path(taken).read_text() == "not ours"


def test_a_mux_that_fails_with_the_generated_chapters_is_done_without(
        tree, tmp_path, monkeypatch):
    directory = tmp_path / "chunks"
    directory.mkdir()
    (directory / "video.mkv").write_text("video")
    monkeypatch.setattr(rules, "video_intermediate_complete",
                        lambda *a, **k: True)
    monkeypatch.setattr(run_module.durationcheck, "verify",
                        lambda *a, **k: True)
    monkeypatch.setattr(dolbyvision, "normalise_config_level",
                        lambda *a, **k: None)
    asked = []

    def fake_mux(relative, chunk_dir, settings, output, chaptered=None):
        asked.append(chaptered)
        if chaptered is not None:
            return 1
        Path(output).write_text("muxed")
        return 0

    monkeypatch.setattr(encode, "mux_final", fake_mux)
    outcome = object()

    state = run_module.Run(tree)
    status = state.finish("Films/film.mkv", str(directory), 600.0, 0,
                          chaptered=outcome)

    assert status == 0
    assert asked == [outcome, None]
    written = os.path.join(tree.output_dir, "Films", "film.mkv")
    assert Path(written).read_text() == "muxed"


def test_a_gap_in_the_finished_file_is_told_and_the_file_stays(
        tree, tmp_path, monkeypatch):
    directory = tmp_path / "chunks"
    directory.mkdir()
    (directory / "video.mkv").write_text("video")
    monkeypatch.delenv(run_module.durationcheck.SKIP_VARIABLE, raising=False)
    monkeypatch.setattr(rules, "video_intermediate_complete", lambda *a, **k: True)
    monkeypatch.setattr(run_module.durationcheck, "verify", lambda *a, **k: True)
    monkeypatch.setattr(dolbyvision, "normalise_config_level", lambda *a, **k: None)
    monkeypatch.setattr(encode, "mux_final", lambda _relative, _directory, _settings,
                        output, _chaptered=None: Path(output).write_text("muxed") and 0)
    asked, told, kept = [], [], []
    monkeypatch.setattr(run_module.packetgaps, "added", lambda *pair: asked.append(pair)
                        or [run_module.packetgaps.Gap("missing", "audio", 1, 61.0, 4.0)])
    monkeypatch.setattr(run_module.runlog, "warn", lambda *said: told.append(said[0]))
    monkeypatch.setattr(run_module.errorlog, "record",
                        lambda kind, said, files: kept.append((kind, said, files)))

    assert run_module.Run(tree).finish(
        "Films/film.mkv", str(directory), 600.0, 0) == 0
    written = os.path.join(tree.output_dir, "Films", "film.mkv")
    assert Path(written).read_text() == "muxed"
    assert asked == [(written, os.path.join(tree.input_dir, "Films/film.mkv"))]
    assert told == ["the output has a gap that its source does not: audio track 2 "
                    "has nothing for 4.0 s at 0:01:01: Films/film.mkv"]
    assert kept == [("output-check", told[0], [written])]


class TestAFinishThatFailsAfterTheVideoKeepsTheEncode:
    """Once the video is complete, a cheaper step that fails afterwards still
    writes the encode out on its own. The file at the output path is the one
    thing that must NOT be left: the next run's resume would take a short or
    half-written .mkv there for a finished conversion."""

    @pytest.fixture
    def finished(self, tree, tmp_path, monkeypatch):
        directory = tmp_path / "chunks"
        directory.mkdir()
        (directory / "video.mkv").write_text("the expensive part")
        monkeypatch.setattr(rules, "video_intermediate_complete",
                            lambda *a, **k: True)
        return str(directory)

    def _assert_kept_alone(self, tree, directory, status):
        assert status == 1
        kept = rules.video_only_path_for("Films/film.mkv", tree.output_dir)
        assert Path(kept).read_text() == "the expensive part"
        assert not os.path.exists(
            os.path.join(tree.output_dir, "Films", "film.mkv"))
        assert not os.path.exists(directory)

    def test_a_failed_audio_encode(self, tree, finished, monkeypatch):
        muxed = []
        monkeypatch.setattr(encode, "mux_final",
                            lambda *a: muxed.append(a) or 0)

        status = run_module.Run(tree).finish("Films/film.mkv", finished,
                                             600.0, 1)

        self._assert_kept_alone(tree, finished, status)
        assert muxed == []

    def test_a_mux_that_wrote_half_a_file_and_failed(self, tree, finished,
                                                     monkeypatch):
        def half_a_mux(relative, chunk_dir, settings, output, chaptered=None):
            Path(output).write_text("half")
            return 1

        monkeypatch.setattr(encode, "mux_final", half_a_mux)

        status = run_module.Run(tree).finish("Films/film.mkv", finished,
                                             600.0, 0)

        self._assert_kept_alone(tree, finished, status)

    def test_a_mux_that_came_out_shorter_than_the_source(self, tree, finished,
                                                         monkeypatch):
        from medialib.lib import durationcheck
        monkeypatch.delenv(durationcheck.SKIP_VARIABLE, raising=False)
        monkeypatch.setattr(durationcheck, "media_duration",
                            lambda path: 300.0)

        def short_mux(relative, chunk_dir, settings, output, chaptered=None):
            Path(output).write_text("half the film")
            return 0

        monkeypatch.setattr(encode, "mux_final", short_mux)

        status = run_module.Run(tree).finish("Films/film.mkv", finished,
                                             600.0, 0)

        self._assert_kept_alone(tree, finished, status)


class TestTheGrainOfTheEncode:
    """What the encode lost of its grain is written into it before the mux, for the files
    whose grain is measured, and a failure of that costs nothing else."""

    @pytest.fixture
    def finish(self, tree, tmp_path, monkeypatch):
        monkeypatch.setattr(rules, "video_intermediate_complete",
                            lambda *a, **k: True)
        monkeypatch.setattr(run_module.durationcheck, "verify",
                            lambda *a, **k: True)
        monkeypatch.setattr(dolbyvision, "normalise_config_level",
                            lambda *a, **k: None)
        monkeypatch.setattr(encode.videosource, "video_dimensions",
                            lambda path: ("1920", "1080", "", ""))
        monkeypatch.setattr(encode.videosource, "_media_duration",
                            lambda path: 600.0)
        said, asked, accels, wholes = [], [], [], []
        monkeypatch.setattr(encode, "log", said.append)

        def fake_mux(relative, chunk_dir, settings, output, chaptered=None):
            Path(output).write_text(Path(chunk_dir, "video.mkv").read_text())
            return 0
        monkeypatch.setattr(encode, "mux_final", fake_mux)

        def finish(found=None, **settings):
            def match(source, video, dest, **options):
                asked.append((source, options["filters"]))
                accels.append(options.get("decode_accel"))
                wholes.append(options.get("whole_film"))
                Path(dest).write_text("half")
                if isinstance(found, Exception):
                    raise found
                Path(dest).write_text("with its grain")
                return encode.grainmatch.Matched(5.0, 0.8, 12, 300)
            monkeypatch.setattr(encode.grainmatch, "match", match)
            for name, value in settings.items():
                setattr(tree, name, value)
            directory = tmp_path / "chunks"
            directory.mkdir()
            (directory / "video.mkv").write_text("as encoded")
            assert run_module.Run(tree).finish(
                "Films/film.mkv", str(directory), 600.0, 0) == 0
            return Path(tree.output_dir, "Films", "film.mkv").read_text()
        finish.said, finish.asked = said, asked
        finish.accels, finish.wholes = accels, wholes
        return finish

    def test_it_is_measured_against_the_source_as_it_was_encoded(self, finish, tree):
        assert finish(grain_probe_wanted=True, crop="1920:800:0:140",
                      max_resolution="720p") == "with its grain"
        (source, filters), = finish.asked
        assert source == os.path.join(tree.input_dir, "Films/film.mkv")
        assert filters.startswith("crop=1920:800:0:140,scale=1280:")
        assert any("80 % of the source's was lost" in line for line in finish.said)

    def test_an_interlaced_source_is_measured_deinterlaced(self, finish):
        finish(grain_probe_wanted=True, deinterlace="tff")
        (_source, filters), = finish.asked
        assert filters == rules.deinterlace_filter("tff")

    def test_the_reads_go_on_the_decoder_the_file_settled_on(self, finish):
        """The grain phase measures on whichever decoder rungs the ladder
        settled for this file - the card's where it answers for it, and the
        machine's rung beneath."""
        assert finish(grain_probe_wanted=True,
                      decode_accel="-hwaccel cuda") == "with its grain"
        assert finish.accels == [("-hwaccel cuda",)]

    def test_film_wide_is_asked_for_when_g_film_says_so(self, finish):
        """-g film: the measurement runs as it always does, and the encoding
        of what it found is described once for the whole film."""
        assert finish(grain_probe_wanted=True,
                      grain_whole_film=True) == "with its grain"
        assert finish.wholes == [True]

    @pytest.mark.parametrize("settings", [
        {"grain_probe_wanted": False}, {"grain_level": "12"},
        {"grain_probe_wanted": True, "upscale_size": "3840x2160"}])
    def test_not_where_the_grain_is_settled_or_the_picture_is_another(
            self, finish, settings):
        assert finish(**settings) == "as encoded"
        assert not finish.asked

    def test_a_failure_keeps_the_encode(self, finish):
        assert finish(encode.grainmatch.Failed("there is no flat area"),
                      grain_probe_wanted=True) == "as encoded"
        assert any("WARNING: Film grain: there is no flat area" in line
                   for line in finish.said)
