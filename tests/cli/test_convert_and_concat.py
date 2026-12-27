"""`convert-and-concat`'s own decisions, as function calls.

The phases themselves are child processes and belong in
`test_convert_and_concat_cli.py`; what is asked here is the argv this command
BUILDS for them, which is the whole of its contract with `convert-audio` and is
not worth starting an encoder to read back.
"""

from __future__ import annotations

import os

import pytest

from medialib.cli import convert_and_concat as cac
from medialib.lib import enums, safety

pytestmark = pytest.mark.pure


def _folds_case(directory) -> bool:
    """Whether the filesystem folds case: probe.TMP and probe.tmp then name one
    file, and two names differing only in case cannot both exist."""
    probe = directory / "case-probe.TMP"
    probe.touch()
    try:
        return (directory / "case-probe.tmp").exists()
    finally:
        probe.unlink()


class _Phases:
    """The child commands a run would have started, as (command, argv)."""

    def __init__(self) -> None:
        self.started: list = []

    def __call__(self, command, argv, script_dir="") -> None:
        self.started.append((command, list(argv)))

    @property
    def transcode(self) -> list:
        for command, argv in self.started:
            if command == "convert-audio":
                return argv
        raise AssertionError("no transcoding phase ran: %s" % self.started)


@pytest.fixture
def phases(monkeypatch, tmp_path):
    recorder = _Phases()
    monkeypatch.setattr(cac, "_run_phase", recorder)
    # The phase hands a tree over only when it holds something to transcode,
    # and copies cue sheets afterwards - neither is what this file is about.
    monkeypatch.setattr(cac, "holds_ingestible_audio", lambda *a, **k: True)
    monkeypatch.setattr(cac, "_copy_cue_files", lambda *a, **k: None)
    return recorder


def _transcode(phases, tmp_path, **overrides):
    settings = dict(in_path=str(tmp_path / "in"),
                    temp_path=str(tmp_path / "temp"), stage=None,
                    only_concat=False, downmix="stereo", bitrate="",
                    codec="opus", sub_folders=False, script_dir="")
    settings.update(overrides)
    cac._transcode_phase(settings["in_path"], settings["temp_path"],
                         settings["stage"], settings["only_concat"],
                         settings["downmix"], settings["bitrate"],
                         settings["codec"], settings["sub_folders"],
                         settings["script_dir"])
    return phases.transcode


class TestTheCodecReachesTheTranscoder:
    """-o is this command's only say in what the intermediate tree holds, and
    it says it by handing the token to `convert-audio` rather than by acting on
    it here: that command owns the encoders, the containers and the refusals."""

    def test_the_chosen_codec_is_handed_over(self, phases, tmp_path):
        argv = _transcode(phases, tmp_path, codec="xheaac")
        assert argv[argv.index("-e") + 1] == "xheaac"

    def test_the_default_is_handed_over_just_as_explicitly(self, phases,
                                                           tmp_path):
        """Named on the command line rather than left to the child's own
        default: a run that SAYS which codec it is using in its summary must
        not have the actual choice settled somewhere else."""
        argv = _transcode(phases, tmp_path, codec="opus")
        assert argv[argv.index("-e") + 1] == "opus"

    def test_it_rides_alongside_the_other_pass_through_options(self, phases,
                                                              tmp_path):
        argv = _transcode(phases, tmp_path, codec="xheaac", downmix="mono",
                          bitrate="64")
        assert argv[:7] == ["-c", "-d", "mono", "-b", "64", "-e",
                            "xheaac"]

    def test_only_concat_starts_no_transcoder_at_all(self, phases, tmp_path):
        cac._transcode_phase(str(tmp_path / "in"), str(tmp_path / "temp"),
                             None, True, "stereo", "", "xheaac", False, "")
        assert phases.started == []


class TestEachBookIsJudgedWhole:
    """A book converted file by file comes out part converted and part copied
    as it was whenever its bitrates straddle the threshold, and the two halves
    can then never be joined - so the transcoder judges each book whole, at the
    depth this run's books lie at."""

    def test_a_book_is_a_subfolder_of_the_input(self, phases, tmp_path):
        argv = _transcode(phases, tmp_path)
        assert argv[argv.index("-g") + 1] == "1"

    def test_the_files_of_a_book_are_made_alike(self, phases, tmp_path):
        assert "-u" in _transcode(phases, tmp_path)

    def test_with_s_a_book_is_one_level_further_in(self, phases, tmp_path):
        argv = _transcode(phases, tmp_path, sub_folders=True)
        assert argv[argv.index("-g") + 1] == "2"


class TestOnlyTheFinishedBooksAreRenamedForAPhone:
    """The staging tree mirrors the input name for name - the cue sheets and
    the cover search find their way back by relative path - so the transcoder
    always keeps names, and -k reaches only the concatenation."""

    def test_the_transcoder_always_keeps_the_names(self, phases, tmp_path):
        assert "-k" in _transcode(phases, tmp_path)

    @pytest.mark.parametrize("keep,expected", [(False, []), (True, ["-k"])])
    def test_k_is_handed_to_the_concatenation(self, monkeypatch, keep,
                                              expected):
        started = []

        class Done:
            returncode = 0

        monkeypatch.setattr(cac.commands, "run_command",
                            lambda command, argv, **_k: (
                                started.append((command, argv)) or Done()))
        monkeypatch.setattr(cac, "_stop_if_interrupted", lambda: None)
        cac._concat_one("src", "dst", "", keep)
        assert started == [("concat-audio", expected + ["src", "dst"])]


class TestTheOptionPage:
    def test_the_codecs_offered_are_the_ones_convert_audio_writes(self):
        """One list, so the two pages cannot come to disagree about what -e
        takes."""
        page = cac.OPT_SPEC
        for codec in enums.AUDIO_CODECS:
            assert codec in page, page

    def test_the_token_is_spelled_without_a_hyphen(self):
        """The page names what -e actually takes: `xhe-aac` is the codec's
        name, and a reader who types it gets a refusal."""
        assert "xhe-aac" not in cac.OPT_SPEC


class TestTheCueSheetsATranscodeHandsOver:
    """The cue sheets a tree holds, copied into the destination at the path they
    sit at in the source - and nothing but the cue sheets and the folders on the
    way to them: the audio they describe is what the transcode itself writes."""

    pytestmark = pytest.mark.fs

    def test_cue_sheets_land_at_the_path_they_have_in_the_source(self, tmp_path):
        source = tmp_path / "in"
        (source / "Disc 1").mkdir(parents=True)
        (source / "top.cue").write_text("cue two")
        (source / "Disc 1" / "track.cue").write_text("cue one")
        destination = tmp_path / "out"

        cac._copy_cue_files(str(source), str(destination))

        assert (destination / "top.cue").read_text() == "cue two"
        assert (destination / "Disc 1" / "track.cue").read_text() == "cue one"

    def test_and_nothing_but_the_cue_sheets_is_copied(self, tmp_path):
        source = tmp_path / "in"
        (source / "Disc 1").mkdir(parents=True)
        (source / "Disc 1" / "track.cue").write_text("cue")
        (source / "Disc 1" / "track.mp3").write_text("audio")
        (source / "notes.txt").write_text("not a cue")
        destination = tmp_path / "out"

        cac._copy_cue_files(str(source), str(destination))

        copied = sorted(os.path.relpath(path, str(destination))
                        for path in destination.rglob("*") if path.is_file())
        assert copied == [os.path.join("Disc 1", "track.cue")]

    def test_a_cue_is_found_in_either_case(self, tmp_path):
        if _folds_case(tmp_path):
            pytest.skip("needs a case-sensitive filesystem: sheet.CUE and "
                        "sheet.cue would be one file")
        source = tmp_path / "in"
        source.mkdir()
        (source / "sheet.CUE").write_text("one")
        (source / "sheet.cue").write_text("two")
        destination = tmp_path / "out"

        cac._copy_cue_files(str(source), str(destination))

        assert sorted(p.name for p in destination.iterdir()) == [
            "sheet.CUE", "sheet.cue"]


class TestAnInterruptWhileUnpacking:
    """A Ctrl+C is only recorded while the archives are unpacked, so the
    unpacking itself has to look for it: an input of many archives would
    otherwise be unpacked to the end before the run noticed it had been
    asked to stop."""

    pytestmark = pytest.mark.fs

    @pytest.fixture
    def unpacked(self, monkeypatch, tmp_path):
        monkeypatch.delenv("ABORT_FLAG", raising=False)
        safety.init_abort_flag(str(tmp_path / "abortRequested"))
        source = tmp_path / "in"
        source.mkdir()
        for name in ("Alpha.zip", "Bravo.zip", "Charlie.zip"):
            (source / name).touch()
        started = []

        def extract(path, dest):
            started.append(os.path.basename(path))
            # The Ctrl+C lands while the first archive is unpacking.
            safety.request_abort()
            return 0

        monkeypatch.setattr(cac.archives, "archive_root_folder",
                            lambda path: "")
        monkeypatch.setattr(cac.archives, "archive_shadowed_by_folder",
                            lambda path, base: False)
        monkeypatch.setattr(cac.archives, "extract_archive_as_folder",
                            extract)
        monkeypatch.setattr(cac, "holds_ingestible_audio", lambda *a: True)
        return source, started

    def test_no_further_archive_is_started(self, unpacked, tmp_path):
        source, started = unpacked
        cac.Staging(str(tmp_path / "stage")).unpack_in(str(source))
        assert started == ["Alpha.zip"]

    def test_nor_under_s_is_a_further_group(self, unpacked, tmp_path,
                                            monkeypatch):
        source, started = unpacked
        for group in ("One", "Two"):
            (source / group).mkdir()
            (source / group / "Book.zip").touch()
        stage = tmp_path / "stage"
        stage.mkdir()
        monkeypatch.setattr(cac.ramscratch, "ram_scratch_dir",
                            lambda prefix: (str(stage), 0))
        monkeypatch.setattr(cac.ramscratch, "add_exit_cleanup",
                            lambda paths: None)
        cac._unpack_phase(str(source), ["zip"], 2)
        assert started == ["Book.zip"]


class TestAnArchiveThatCannotBeUnpacked:
    pytestmark = pytest.mark.fs

    def test_the_others_are_and_the_run_ends_with_1(self, tmp_path,
                                                    monkeypatch):
        source = tmp_path / "in"
        source.mkdir()
        for name in ("Alpha.zip", "Bravo.zip"):
            (source / name).touch()
        monkeypatch.setattr(cac.archives, "archive_root_folder",
                            lambda path: "")
        monkeypatch.setattr(cac.archives, "extract_archive_as_folder",
                            lambda path, dest: int("Alpha" in path))
        monkeypatch.setattr(cac, "holds_ingestible_audio", lambda *a: True)
        cac.workerpool.forget_failures()
        try:
            stage = cac.Staging(str(tmp_path / "stage"))
            stage.unpack_in(str(source))
            assert stage.unpacked == 1
            assert cac.workerpool.exit_status() == 1
        finally:
            cac.workerpool.forget_failures()
