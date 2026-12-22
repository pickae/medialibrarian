"""Tests for medialib.lib.subtitlefiles - the subtitle sidecar helpers.

What is pinned here: the sidecar lift and rename on real folders, the exact argv
each alignment hands ffsubsync, the skip records a rename makes, and the host-tool
edge cases - an absent pipx, an absent ffprobe, a conversion ffmpeg refuses.
"""

import os
import re
import shlex
import shutil
import string
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from medialib import helpers
from medialib.lib import languages, subtitlefiles
from tests import blackbox

pytestmark = pytest.mark.stubbed

_TOOLSTUB = blackbox.TOOLSTUB

_PLUMBING = ("bash", "awk", "cat", "find", "grep", "mktemp", "mv", "rm")

_HELPER = helpers.path_of("subliminal_download.py")

# OpenSubtitles.org alone, as every download asked before there were others;
# and every provider but it, as a run without its login asks.
_ORG = subtitlefiles.PROVIDERS[:1]
_NO_ORG = subtitlefiles.PROVIDERS[1:]

# The log a sync that applied the alignment leaves, and one that refused it.
_GOOD_LOG = "score: 44100.000\noffset seconds: 5.000\nwriting output"
_BAD_LOG = ("score: -109800.000\nlow-quality alignment (score -109800.0 < 0.0"
            "; |offset| 282.0s > 60.0s); leaving subtitles unmodified")


@pytest.fixture()
def w(tmp_path, monkeypatch):
    """A PATH holding only the named stubs and their plumbing, plus the knobs
    that decide what each tool prints, with which code it exits, and which
    file it writes.
    """
    # Each call waits its turn at its site's pace, which here is a stub's.
    monkeypatch.setattr(subtitlefiles._PACER, "sleep", lambda _seconds: None)
    bin_dir = tmp_path / "bin"
    out_dir = tmp_path / "out"
    state_dir = tmp_path / "state"
    for d in (bin_dir, out_dir, state_dir):
        d.mkdir()
    for tool in _PLUMBING:
        (bin_dir / tool).symlink_to(shutil.which(tool))
    record = tmp_path / "calls"

    def install(name):
        shutil.copyfile(_TOOLSTUB, str(bin_dir / name))
        os.chmod(str(bin_dir / name), 0o755)

    def say(name, text):
        (out_dir / name).write_text(text)

    def rc(name, codes):
        (out_dir / (name + ".rc")).write_text(codes + "\n")

    def write(name, entries):
        (out_dir / (name + ".write")).write_text(entries + "\n")

    def calls():
        if not record.exists():
            return []
        return [line.rstrip("\n").split("\t")[1:]
                for line in record.read_text().splitlines() if line]

    def clear():
        if record.exists():
            record.unlink()

    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("TOOLSTUB_LOG", str(record))
    monkeypatch.setenv("TOOLSTUB_OUT", str(out_dir))
    monkeypatch.setenv("TOOLSTUB_STATE", str(state_dir))
    return SimpleNamespace(install=install, say=say, rc=rc, write=write,
                           calls=calls, clear=clear, bin_dir=bin_dir,
                           tmp_path=tmp_path)


# A subtitle of three cues, and a subcleaner that leaves the one in the middle:
# the first and the last were adverts.
_THREE_CUES = ("1\n00:00:01,000 --> 00:00:03,000\nSubtitles by someone\n\n"
               "2\n00:01:00,000 --> 00:01:02,000\nHello.\n\n"
               "3\n01:30:00,000 --> 01:30:02,000\nwww.example.org\n")


# The same three cues as a downloaded ASS.
_ASS = ("[Script Info]\nScriptType: v4.00+\n\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize\nStyle: Default,Arial,64\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, "
        "MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,Subtitles by someone\n"
        "Dialogue: 0,0:01:00.00,0:01:02.00,Default,,0,0,0,,{\\i0}Hello.\n"
        "Dialogue: 0,1:30:00.00,1:30:02.00,Default,,0,0,0,,www.example.org\n")


def _fake_subcleaner(w, says=""):
    """A subcleaner on the stub PATH that records its call the way the stubs
    do, prints ``says`` and leaves only the middle cue of the subtitle."""
    tool = w.bin_dir / "subcleaner"
    tool.write_text(
        "#!/bin/bash\n"
        "{ printf 'call\\tsubcleaner'; printf '\\t%s' \"$@\"; echo; } "
        ">> \"$TOOLSTUB_LOG\"\n"
        "printf '%s' " + shlex.quote(says) + "\n"
        "printf '1\\n00:01:00,000 --> 00:01:02,000\\nHello.\\n' > \"$1\"\n")
    os.chmod(str(tool), 0o755)


def _tree(w, *entries):
    """A folder holding the named files and (name, 'd') directories."""
    tree = w.tmp_path / "tree"
    tree.mkdir()
    for entry in entries:
        if isinstance(entry, tuple):
            (tree / entry[0]).mkdir(parents=True)
        else:
            path = tree / entry
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    return tree


class TestMoveSubs:
    def test_lifts_a_files_and_nested_folders_one_level(self, w):
        tree = _tree(w, ("The Movie/Subs/nested", "d"),
                     "The Movie/Subs/a.srt",
                     "The Movie/Subs/nested/c.srt",
                     "The Movie/left.srt")
        subtitlefiles.move_subs(str(tree))
        assert (tree / "The Movie/a.srt").is_file()
        assert (tree / "The Movie/nested/c.srt").is_file()
        assert not (tree / "The Movie/Subs/a.srt").exists()
        assert (tree / "The Movie/left.srt").is_file()

    @pytest.mark.parametrize("path", [
        "m/subs",           # lower-case
        "m/SUBS",           # upper-case
        "Subs",             # one level too shallow
        "m/deep/DeepSubs",  # one level too deep
    ])
    def test_the_match_is_exact(self, w, path):
        tree = _tree(w, (path, "d"), path + "/a.srt")
        subtitlefiles.move_subs(str(tree))
        assert (tree / path / "a.srt").is_file()

    def test_a_folder_onto_a_file_of_its_name_stays_put(self, w):
        # mv cannot overwrite a non-directory with a directory: the folder
        # stays, and the rest of the lift still happens
        tree = _tree(w, ("m/KeepSubs/block", "d"),
                     "m/KeepSubs/block/f.srt", "m/KeepSubs/lift.srt",
                     "m/block")
        subtitlefiles.move_subs(str(tree))
        assert (tree / "m/KeepSubs/block/f.srt").is_file()
        assert (tree / "m/block").is_file()
        assert (tree / "m/lift.srt").is_file()

    def test_a_folder_onto_a_nonempty_folder_of_its_name_stays_put(self, w):
        # mv refuses the rename (the target is a directory that is not
        # empty) and the entry stays where it is, the way `|| true` keeps
        # the lift going
        tree = _tree(w, ("m/KeepSubs/block", "d"), ("m/block", "d"),
                     "m/KeepSubs/block/f.srt", "m/KeepSubs/lift.srt",
                     "m/block/keep.srt")
        subtitlefiles.move_subs(str(tree))
        assert (tree / "m/KeepSubs/block/f.srt").is_file()
        assert (tree / "m/block/keep.srt").is_file()
        assert (tree / "m/lift.srt").is_file()

    def test_a_folder_replaces_an_empty_folder_of_its_name(self, w):
        # the rename succeeds onto an empty directory: the entry's content
        # lands directly in the level above
        tree = _tree(w, ("m/KeepSubs/block", "d"), ("m/block", "d"),
                     "m/KeepSubs/block/f.srt")
        subtitlefiles.move_subs(str(tree))
        assert (tree / "m/block/f.srt").is_file()
        assert not (tree / "m/KeepSubs/block").exists()

    def test_a_file_onto_a_folder_of_its_name_stays_put(self, w):
        # mv cannot overwrite a directory with a non-directory: the file
        # stays in the lifted folder
        tree = _tree(w, ("m/KeepSubs", "d"), ("m/notes.txt", "d"),
                     "m/KeepSubs/notes.txt")
        subtitlefiles.move_subs(str(tree))
        assert (tree / "m/KeepSubs/notes.txt").is_file()
        assert not (tree / "m/notes.txt/notes.txt").exists()

    def test_a_link_named_subsis_not_lifted(self, w):
        # find -P -type d: a link to a folder is a link, and its content is
        # not lifted through it
        tree = _tree(w, ("Deep/subs", "d"), "Deep/subs/x.srt", ("m", "d"))
        (tree / "m/Subs").symlink_to("../../Deep/subs")
        subtitlefiles.move_subs(str(tree))
        assert (tree / "Deep/subs/x.srt").is_file()
        assert (tree / "m/Subs").is_symlink()
        assert not (tree / "m/x.srt").exists()

    def test_a_linked_entry_moves_as_a_link(self, w):
        tree = _tree(w, ("m/Subs", "d"), "real.mp3")
        (tree / "m/Subs/linked.srt").symlink_to("../../real.mp3")
        subtitlefiles.move_subs(str(tree))
        assert (tree / "m/linked.srt").is_symlink()
        assert not (tree / "m/Subs/linked.srt").exists()
        assert (tree / "real.mp3").is_file()

    def test_a_file_named_subsis_not_lifted(self, w):
        tree = _tree(w, ("m", "d"), "m/Subs", "m/other.srt")
        subtitlefiles.move_subs(str(tree))
        assert (tree / "m/Subs").is_file()


class TestRenameSubs:
    def test_renames_to_the_convention(self, w):
        tree = _tree(w, ("The Movie", "d"), "The Movie/The Movie english.srt")
        from medialib.lib.safety import SkipLog
        subtitlefiles.rename_subs(str(tree), SkipLog())
        assert (tree / "The Movie/The Movie.en.srt").is_file()
        assert not (tree / "The Movie/The Movie english.srt").exists()

    def test_the_match_is_case_insensitive(self, w):
        tree = _tree(w, ("The Movie", "d"), "The Movie/THE.MOVIE.ENGLISH.SRT")
        subtitlefiles.rename_subs(str(tree))
        assert (tree / "The Movie/The Movie.en.srt").is_file()

    def test_a_nested_sidecar_names_its_movie(self, w):
        tree = _tree(w, ("The Movie/track 1", "d"),
                     "The Movie/track 1/movie german.srt")
        subtitlefiles.rename_subs(str(tree))
        assert (tree / "The Movie/The Movie.de.srt").is_file()

    def test_a_preexisting_target_is_skipped_and_recorded(self, w):
        tree = _tree(w, ("The Movie", "d"))
        (tree / "The Movie/The Movie.en.srt").write_text("old")
        (tree / "The Movie/The Movie english.srt").touch()
        from medialib.lib.safety import SkipLog
        skip_log = SkipLog()
        subtitlefiles.rename_subs(str(tree), skip_log)
        assert (tree / "The Movie/The Movie.en.srt").read_text() == "old"
        assert (tree / "The Movie/The Movie english.srt").is_file()
        assert skip_log.skips == [("./The Movie/The Movie english.srt",
                                   "The Movie/The Movie.en.srt")]

    def test_every_language_of_the_table(self, w):
        entries = ["The Movie/%s %s.srt" % (letter, row.sub_word.lower())
                   for letter, row in zip(string.ascii_lowercase,
                                          languages.recognised(), strict=False)]
        tree = _tree(w, ("The Movie", "d"), *entries, "The Movie/x.txt")
        subtitlefiles.rename_subs(str(tree))
        for row in languages.recognised():
            assert (tree / "The Movie/The Movie.{}.srt".format(row.code2)).is_file()
        assert (tree / "The Movie/x.txt").is_file()

    def test_a_linked_movie_is_not_walked(self, w):
        # find -P -type d: a link to the movie folder is not a movie of its
        # own, so the sidecar renames under the movie's own name, never the
        # link's
        tree = _tree(w, ("The Movie", "d"), "The Movie/The Movie english.srt")
        (tree / "Link").symlink_to("The Movie")
        subtitlefiles.rename_subs(str(tree))
        assert (tree / "The Movie/The Movie.en.srt").is_file()
        assert not (tree / "The Movie/The Movie english.srt").exists()

    def test_a_linked_sidecar_is_left_alone(self, w):
        # find -P -type f: a link wearing a sidecar name is not a file
        tree = _tree(w, ("The Movie", "d"), "The Movie/real.mp3")
        (tree / "The Movie/english.srt").symlink_to("real.mp3")
        subtitlefiles.rename_subs(str(tree))
        assert (tree / "The Movie/english.srt").is_symlink()
        assert not (tree / "The Movie/The Movie.en.srt").exists()

    def test_a_linked_subfolder_is_not_walked(self, w):
        # a link to a folder inside the movie does not open a second view of
        # its content: the sidecar it holds belongs to the movie it is really
        # in
        tree = _tree(w, ("The Movie", "d"), ("Deep", "d"), "Deep/english.srt")
        (tree / "The Movie/box").symlink_to("../Deep")
        subtitlefiles.rename_subs(str(tree))
        assert (tree / "Deep/Deep.en.srt").is_file()
        assert not (tree / "The Movie/The Movie.en.srt").exists()


class TestSyncSubtitle:
    def _run(self, w, quality="yes", rc_code="0", log=None):
        w.install("ffsubsync")
        w.rc("ffsubsync", rc_code)
        if log is not None:
            w.say("ffsubsync", log)
            w.write("ffsubsync", "${--log-dir-path}/ffsubsync.log")
        return subtitlefiles.sync_subtitle("ref.mkv", "sub.srt", "600", "60",
                                           quality)

    def test_an_applied_alignment_is_zero(self, w):
        assert self._run(w, log=_GOOD_LOG) == 0

    def test_a_run_that_died_is_one(self, w):
        assert self._run(w, rc_code="1", log=_BAD_LOG) == 1

    def test_a_refused_alignment_is_two(self, w):
        assert self._run(w, log=_BAD_LOG) == 2

    def test_nothing_to_refuse_reads_as_a_clean_zero(self, w):
        assert self._run(w) == 0

    def test_the_verdict_is_the_log_file_and_never_the_console_copy(self, w):
        """ffsubsync's own console output WRAPS the rejection across three
        lines, so an implementation that scanned it would both miss a real
        refusal and read one into a run that aligned. The log file is the
        record; here it is empty and the console says the opposite."""
        w.install("ffsubsync")
        w.rc("ffsubsync", "0")
        w.say("ffsubsync",
              "[19:14:19] WARNING  low-quality alignment (score -109800.0 < "
              "0.0;   ffsubsync.py:269\n"
              "                    |offset| 282.0s > 60.0s); leaving subtitles"
              "\n                    unmodified")
        assert subtitlefiles.sync_subtitle("ref.mkv", "sub.srt", "600", "60",
                                           "yes") == 0

    def test_an_absent_ffsubsync_is_one(self, w):
        assert subtitlefiles.sync_subtitle("ref.mkv", "sub.srt", "600", "60",
                                           "yes") == 1

    def test_the_arguments_handed_ffsubsync(self, w):
        self._run(w, log=_GOOD_LOG)
        (argv,) = w.calls()
        assert argv[:7] == ["ffsubsync", "ref.mkv", "-i", "sub.srt", "-o",
                            "sub.srt", "--max-offset-seconds"]
        assert argv[7:11] == ["600", "--skip-sync-on-low-quality",
                              "--quality-max-offset-seconds", "60"]
        assert argv[11] == "--log-dir-path"
        assert os.path.dirname(argv[12]) == str(w.tmp_path) or argv[12]

    def test_a_reference_stream_is_handed_on(self, w):
        w.install("ffsubsync")
        w.rc("ffsubsync", "0")
        subtitlefiles.sync_subtitle("ref.mkv", "sub.srt", "600", "60", "yes",
                                    stream="0:s:2")
        (argv,) = w.calls()
        at = argv.index("--reference-stream")
        assert argv[at + 1] == "0:s:2"

    def test_an_old_ffsubsync_gets_no_quality_flags(self, w):
        self._run(w, quality="no", log=_GOOD_LOG)
        (argv,) = w.calls()
        assert "--skip-sync-on-low-quality" not in argv
        assert "--log-dir-path" in argv

    def test_the_log_directory_is_removed(self, w):
        self._run(w, log=_GOOD_LOG)
        (argv,) = w.calls()
        assert not os.path.exists(argv[-1])


class TestFfsubsyncPython:
    def _script(self, w, first_line):
        script = w.bin_dir / "ffsubsync"
        script.write_text(first_line + "\nexit 0\n")
        os.chmod(str(script), 0o755)
        return script

    def test_the_interpreter_its_own_line_names(self, w):
        self._script(w, "#!/opt/venvs/ffsubsync/bin/python")
        assert subtitlefiles.ffsubsync_python() == [
            "/opt/venvs/ffsubsync/bin/python"]

    def test_an_env_line_is_the_whole_argv(self, w):
        self._script(w, "#!/usr/bin/env python3")
        assert subtitlefiles.ffsubsync_python() == ["/usr/bin/env", "python3"]

    def test_a_shell_wrapper_falls_back_to_the_python_beside_it(self, w):
        self._script(w, "#!/bin/sh")
        python = w.bin_dir / "python"
        python.write_text("#!/bin/sh\n")
        os.chmod(str(python), 0o755)
        assert subtitlefiles.ffsubsync_python() == [str(python)]

    def test_nothing_to_go_on_is_none(self, w):
        self._script(w, "#!/bin/sh")
        assert subtitlefiles.ffsubsync_python() is None

    def test_no_ffsubsync_is_none(self, w):
        assert subtitlefiles.ffsubsync_python() is None


class TestSyncByConfidence:
    """The confidence helper, run under the interpreter ffsubsync's own script
    names - here a stub that records the call and writes the log the case
    chooses."""

    _HELPER = helpers.path_of("ffsubsync_confidence.py")

    def _run(self, w, log, rc_code="0"):
        script = w.bin_dir / "ffsubsync"
        script.write_text("#!" + str(w.bin_dir / "fakepython") + "\n")
        os.chmod(str(script), 0o755)
        w.install("fakepython")
        w.rc("fakepython", rc_code)
        if log is not None:
            w.say("fakepython", log)
            w.write("fakepython", "${--log-dir-path}/ffsubsync.log")
        return subtitlefiles.sync_subtitle("ref.mkv", "sub.srt", "600", "60",
                                           "confidence")

    def _log(self, confidence):
        return _GOOD_LOG + "\nalignment confidence: %s" % confidence

    def test_the_helper_is_handed_the_whole_window_as_the_offset_limit(self, w):
        self._run(w, self._log("9.50"))
        (argv,) = w.calls()
        assert argv[:13] == ["fakepython", self._HELPER, "ref.mkv", "-i", "sub.srt", "-o",
                             "sub.srt", "--max-offset-seconds", "600",
                             "--skip-sync-on-low-quality",
                             "--quality-max-offset-seconds", "600",
                             "--log-dir-path"]

    def test_a_confident_alignment_is_zero(self, w):
        assert self._run(w, self._log(subtitlefiles.MIN_SYNC_CONFIDENCE)) == 0

    def test_one_that_does_not_stand_out_is_refused(self, w):
        assert self._run(w, self._log(
            subtitlefiles.MIN_SYNC_CONFIDENCE - 0.01)) == 2

    def test_ffsubsyncs_own_refusal_still_refuses(self, w):
        assert self._run(w, _BAD_LOG + "\nalignment confidence: 9.00") == 2

    def test_no_measurement_is_a_failure_not_a_pass(self, w):
        assert self._run(w, _GOOD_LOG) == 1
        assert self._run(w, None) == 1

    def test_a_helper_that_failed_is_one(self, w):
        assert self._run(w, self._log("9.50"), rc_code="1") == 1

    def test_without_an_interpreter_to_run_it_under_it_is_one(self, w):
        assert subtitlefiles.sync_subtitle("ref.mkv", "sub.srt", "600", "60",
                                           "confidence") == 1


class TestTimingReference:
    """A film's own picture subtitle, turned into the timings a downloaded
    subtitle is synced to: which track is taken, and where each line starts
    and ends."""

    def _film(self, monkeypatch, streams, packets):
        asked = []

        def probe(args, _file):
            asked.append(args)
            if "-show_entries" in args and args[
                    args.index("-show_entries") + 1].startswith("packet="):
                return {"packets": packets}
            return {"streams": streams}
        monkeypatch.setattr(subtitlefiles, "_probe", probe)
        return asked

    @staticmethod
    def _pgs(index=3, frames=None, forced=0, title=None):
        tags = {}
        if frames is not None:
            tags["NUMBER_OF_FRAMES"] = str(frames)
        if title is not None:
            tags["title"] = title
        return {"index": index, "codec_name": "hdmv_pgs_subtitle",
                "disposition": {"forced": forced}, "tags": tags}

    @staticmethod
    def _blu_ray_packets(count):
        """A line every 4 s, each shown by a picture packet and cleared 2.5 s
        later by a 30-byte one; neither says how long it lasts."""
        packets = []
        for n in range(count):
            packets.append({"pts_time": "%.6f" % (10 + 4 * n),
                            "duration_time": "N/A", "size": "9000"})
            packets.append({"pts_time": "%.6f" % (12.5 + 4 * n),
                            "duration_time": "N/A", "size": "30"})
        return packets

    def _cues(self, path):
        text = Path(path).read_text(encoding="utf-8")
        return [line for line in text.splitlines() if "-->" in line]

    def test_a_blu_ray_subtitle_becomes_its_on_screen_times(
            self, monkeypatch, tmp_path):
        monkeypatch.setenv("TMPDIR", str(tmp_path))
        self._film(monkeypatch, [self._pgs()], self._blu_ray_packets(150))
        with subtitlefiles.TimingReference("Movie.mkv") as timing:
            path = timing.path()
            cues = self._cues(path)
            assert len(cues) == 150
            assert cues[0] == "00:00:10,000 --> 00:00:12,500"
            assert cues[1] == "00:00:14,000 --> 00:00:16,500"
        assert not os.path.exists(path)

    def test_a_packet_that_says_how_long_it_lasts_is_believed(
            self, monkeypatch, tmp_path):
        monkeypatch.setenv("TMPDIR", str(tmp_path))
        dvd = {"index": 2, "codec_name": "dvd_subtitle",
               "disposition": {"forced": 0}, "tags": {}}
        self._film(monkeypatch, [dvd], [
            {"pts_time": "%d" % (60 * n), "duration_time": "1.5", "size": "20"}
            for n in range(120)])
        with subtitlefiles.TimingReference("Movie.mkv") as timing:
            assert self._cues(timing.path())[1] == \
                "00:01:00,000 --> 00:01:01,500"

    def test_the_fullest_track_that_is_neither_forced_nor_a_commentary(
            self, monkeypatch):
        asked = self._film(monkeypatch, [
            self._pgs(index=3, frames=90),
            self._pgs(index=4, frames=5000, forced=1),
            self._pgs(index=5, frames=4000, title="Director's Commentary"),
            self._pgs(index=6, frames=2000),
            self._pgs(index=7, frames=1900),
        ], self._blu_ray_packets(150))
        with subtitlefiles.TimingReference("Movie.mkv") as timing:
            assert timing.path()
        assert asked[1][:2] == ["-select_streams", "6"]

    def test_a_track_named_forced_or_flagged_a_commentary_is_passed_over(
            self, monkeypatch):
        """The flag is not the only way a disc says it: a name says forced,
        and a commentary can be flagged without being named one."""
        named = self._pgs(index=4, frames=5000, title="English Forced")
        flagged = self._pgs(index=5, frames=4000)
        flagged["disposition"]["comment"] = 1
        asked = self._film(monkeypatch, [
            named, flagged, self._pgs(index=6, frames=2000)],
            self._blu_ray_packets(150))
        with subtitlefiles.TimingReference("Movie.mkv") as timing:
            assert timing.path()
        assert asked[1][:2] == ["-select_streams", "6"]

    def test_a_forced_track_when_it_is_all_there_is(self, monkeypatch):
        """A film in a foreign language flags its whole subtitle forced."""
        asked = self._film(monkeypatch, [
            self._pgs(index=4, frames=1777, forced=1),
            self._pgs(index=5, frames=900, title="Commentary")],
            self._blu_ray_packets(150))
        with subtitlefiles.TimingReference("Movie.mkv") as timing:
            assert timing.path()
        assert asked[1][:2] == ["-select_streams", "4"]

    def test_the_film_is_read_once_and_only_when_asked(self, monkeypatch):
        asked = self._film(monkeypatch, [self._pgs()],
                           self._blu_ray_packets(150))
        with subtitlefiles.TimingReference("Movie.mkv") as timing:
            assert asked == []
            first = timing.path()
            assert timing.path() == first
        assert len(asked) == 2

    @pytest.mark.parametrize("streams,lines", [
        ([], 150),
        # a text subtitle, which ffsubsync reads by itself
        ([{"index": 2, "codec_name": "subrip", "tags": {}}], 150),
        ([{"index": 2, "codec_name": "subrip", "tags": {}},
          {"index": 3, "codec_name": "hdmv_pgs_subtitle", "tags": {}}], 150),
        # a handful of signs and foreign lines lines up with almost anything
        ([{"index": 3, "codec_name": "hdmv_pgs_subtitle", "tags": {}}], 99),
    ])
    def test_nothing_to_sync_to(self, monkeypatch, streams, lines):
        self._film(monkeypatch, streams, self._blu_ray_packets(lines))
        with subtitlefiles.TimingReference("Movie.mkv") as timing:
            assert timing.path() is None

    def test_a_film_ffprobe_cannot_read_has_none(self, w):
        w.install("ffprobe")
        w.say("ffprobe", "not json")
        with subtitlefiles.TimingReference("Movie.mkv") as timing:
            assert timing.path() is None


class TestSyncToFilm:
    """A subtitle is synced to the film's picture subtitle where it has one,
    and to the audio where it has none or that sync was refused - and the
    audio is handed the subtitle as it came, not what the refused try left."""

    def _syncs(self, monkeypatch, verdicts):
        seen = []

        def sync(reference, srt, *_args):
            seen.append((reference, Path(srt).read_text()))
            with open(srt, "w") as handle:
                handle.write("synced to %s\n" % reference)
            return verdicts[reference]
        monkeypatch.setattr(subtitlefiles, "sync_subtitle", sync)
        return seen

    @pytest.fixture()
    def srt(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TMPDIR", str(tmp_path))
        path = tmp_path / "Movie.de.srt"
        path.write_text("as downloaded\n")
        return path

    def test_the_picture_subtitle_first_and_nothing_else(self, monkeypatch, srt):
        seen = self._syncs(monkeypatch, {"ref.srt": 0, "Movie.mkv": 0})
        assert subtitlefiles._sync_to_film(
            "Movie.mkv", str(srt), "ref.srt", "600", "60", "yes") == 0
        assert seen == [("ref.srt", "as downloaded\n")]
        assert srt.read_text() == "synced to ref.srt\n"

    @pytest.mark.parametrize("first", [1, 2])
    def test_the_audio_after_a_refusal_with_the_subtitle_as_it_came(
            self, monkeypatch, srt, first):
        seen = self._syncs(monkeypatch, {"ref.srt": first, "Movie.mkv": 2})
        assert subtitlefiles._sync_to_film(
            "Movie.mkv", str(srt), "ref.srt", "600", "60", "yes") == 2
        assert seen == [("ref.srt", "as downloaded\n"),
                        ("Movie.mkv", "as downloaded\n")]

    def test_the_audio_alone_without_one(self, monkeypatch, srt):
        seen = self._syncs(monkeypatch, {"Movie.mkv": 0})
        assert subtitlefiles._sync_to_film(
            "Movie.mkv", str(srt), None, "600", "60", "yes") == 0
        assert seen == [("Movie.mkv", "as downloaded\n")]

    @pytest.mark.parametrize("verdicts,against", [
        ({"ref.srt": 0}, "the film's subtitle track"),
        ({"ref.srt": 2, "Movie.mkv": 0}, "the audio")])
    def test_it_says_which_it_was_synced_to(self, monkeypatch, srt, verdicts,
                                            against):
        """The alignment that decided, and not one refused before it."""
        self._syncs(monkeypatch, verdicts)
        measured = {}
        assert subtitlefiles._sync_to_film(
            "Movie.mkv", str(srt), "ref.srt", "600", "60", "yes",
            measured) == 0
        assert measured == {"against": against}


class TestDownloadSrt:
    def _setup(self, w, tree, have=("pipx", "ffprobe", "ffmpeg", "ffsubsync"),
               pipx_write="-", ffprobe="-", ffmpeg_rc="-",
               ffmpeg_write="-", ffsubsync_rc="0", ffsubsync_log=None):
        for tool in have:
            w.install(tool)
        if pipx_write != "-":
            w.write("pipx", pipx_write)
        if ffprobe != "-":
            w.say("ffprobe", ffprobe)
        if ffmpeg_rc != "-":
            w.rc("ffmpeg", ffmpeg_rc)
        if ffmpeg_write != "-":
            w.write("ffmpeg", ffmpeg_write)
        if ffsubsync_rc != "-":
            w.rc("ffsubsync", ffsubsync_rc)
        if ffsubsync_log is not None:
            w.say("ffsubsync", ffsubsync_log)
            w.write("ffsubsync", "${--log-dir-path}/ffsubsync.log")
        (tree / "Movie.mkv").touch()
        return w.calls, tree

    def test_a_sidecar_that_exists_resumes(self, w, monkeypatch):
        tree = _tree(w, "Movie.en.srt")
        monkeypatch.chdir(tree)
        have_calls, _ = self._setup(w, tree)
        logs = []
        subtitlefiles.download_srt("Movie.mkv", "en", _ORG, "600", "60",
                                   "yes", logs.append)
        assert have_calls() == []
        assert logs == []

    def _providers_asked(self, calls):
        """Each call of the helper's provider, and the ids it was told not to
        offer again."""
        return [argv[6:] for argv in calls() if argv[0] == "pipx"]

    def test_a_provider_with_none_hands_over_to_the_next(self, w,
                                                         monkeypatch):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        have_calls, tree = self._setup(
            w, tree, pipx_write="- Movie.en.srt", ffprobe="subrip",
            ffsubsync_log=_GOOD_LOG)
        logs = []
        subtitlefiles.download_srt("Movie.mkv", "en", _NO_ORG, "600", "60",
                                   "yes", logs.append)
        assert self._providers_asked(have_calls) == [["opensubtitlescom"],
                                                     ["subdl"]]
        assert logs == ["  English: downloaded from SubDL, in step with "
                        "the audio (shifted +5.0 s) - synced and kept"]
        assert (tree / "Movie.en.srt").is_file()

    def test_one_thrown_out_is_not_offered_again(self, w, monkeypatch):
        """Two of a provider's, by the id the helper printed, then the next
        provider's."""
        tree = _tree(w)
        monkeypatch.chdir(tree)
        have_calls, tree = self._setup(
            w, tree, pipx_write="Movie.en.srt Movie.en.srt Movie.en.srt",
            ffprobe="subrip", ffsubsync_rc="1 1 0", ffsubsync_log=_GOOD_LOG)
        w.write("ffsubsync", " ".join(["${--log-dir-path}/ffsubsync.log"] * 3))
        w.say("pipx", "4711\n")
        logs = []
        subtitlefiles.download_srt(
            "Movie.mkv", "en", _ORG + subtitlefiles.PROVIDERS[2:3], "600",
            "60", "yes", logs.append)
        assert self._providers_asked(have_calls) == [
            ["opensubtitles"], ["opensubtitles", "4711"], ["subdl"]]
        assert logs == [
            "  English: WARNING: downloaded from OpenSubtitles.org, but could "
            "not be synced - thrown out"] * 2 + [
            "  English: downloaded from SubDL, in step with the audio "
            "(shifted +5.0 s) - synced and kept"]

    def test_no_more_than_five_are_tried(self, w, monkeypatch):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        # A failure for every sync this can run - two a try, to the film's
        # subtitle and then its audio. A list that ran out would leave the
        # rest to the stub's own rule, which passes a call whose last argument
        # - here a temporary folder with a random name - happens to hold "ok".
        have_calls, tree = self._setup(
            w, tree, pipx_write=" ".join(["Movie.en.srt"] * 8),
            ffprobe="subrip",
            ffsubsync_rc=" ".join(["1"] * 2 * subtitlefiles.tries_per_language()))
        w.say("pipx", "1\n")
        logs = []
        subtitlefiles.download_srt("Movie.mkv", "en", subtitlefiles.PROVIDERS,
                                   "600", "60", "yes", logs.append)
        assert [asked[0] for asked in self._providers_asked(have_calls)] == [
            "opensubtitles", "opensubtitles", "opensubtitlescom",
            "opensubtitlescom", "subdl"]
        assert len(logs) == subtitlefiles.tries_per_language()
        assert not (tree / "Movie.en.srt").exists()

    def test_a_language_the_film_already_has_asks_no_one_else(self, w,
                                                              monkeypatch):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        have_calls, tree = self._setup(w, tree)
        w.rc("pipx", "3")
        logs = []
        subtitlefiles.download_srt("Movie.mkv", "en", _NO_ORG, "600", "60",
                                   "yes", logs.append)
        assert self._providers_asked(have_calls) == [["opensubtitlescom"]]
        assert logs == ["  English: none found to download"]

    def test_the_adverts_are_taken_out_before_the_sync(self, w, monkeypatch):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        have_calls, tree = self._setup(
            w, tree, pipx_write="Movie.en.srt", ffprobe="subrip",
            ffsubsync_log=_GOOD_LOG)
        w.say("pipx", _THREE_CUES)
        _fake_subcleaner(w)
        logs = []
        subtitlefiles.download_srt("Movie.mkv", "en", _ORG, "600", "60",
                                   "yes", logs.append)
        assert logs == [
            "  English: 2 advert cues removed",
            "  English: downloaded from OpenSubtitles.org, in step with the "
            "audio (shifted +5.0 s) - synced and kept"]
        tools = [argv[0] for argv in have_calls()]
        assert tools.index("subcleaner") < tools.index("ffsubsync")
        (cleaned,) = [argv for argv in have_calls() if argv[0] == "subcleaner"]
        assert cleaned == ["subcleaner", str(tree / "Movie.en.srt"),
                           "--language", "en", "--silent", "--no-log"]

    def test_the_full_walk_keeps_a_subtitle_that_aligned(self, w, monkeypatch):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        have_calls, tree = self._setup(
            w, tree, pipx_write="Movie.en.srt", ffprobe="subrip",
            ffsubsync_log=_GOOD_LOG)
        logs = []
        subtitlefiles.download_srt("Movie.mkv", "en", _ORG, "600", "60",
                                   "yes", logs.append)
        assert logs == ["  English: downloaded from OpenSubtitles.org, in step with the audio "
                        "(shifted +5.0 s) - synced and kept"]
        assert (tree / "Movie.en.srt").is_file()
        by_tool = {}
        for argv in have_calls():
            by_tool.setdefault(argv[0], []).append(argv)
        assert by_tool["pipx"] == [["pipx", "run", _HELPER, "en", "",
                                    "Movie.mkv", "opensubtitles"]]
        # the sidecar's format, then the film's subtitle tracks for a picture
        # subtitle to sync to - the stub has none to give -
        assert by_tool["ffprobe"] == [
            ["ffprobe", "-v", "quiet", "-select_streams", "s:0",
             "-show_entries", "stream=codec_name", "-of", "default=nk=1:nw=1",
             str(tree / "Movie.en.srt")],
            ["ffprobe", "-v", "quiet", "-select_streams", "s",
             "-show_entries",
             "stream=index,codec_name"
             ":stream_disposition=forced,comment,hearing_impaired:stream_tags",
             "-of", "json", str(tree / "Movie.mkv")],
            # and, with none, the film's streams for the one to align to
            ["ffprobe", "-v", "quiet", "-show_entries",
             "stream=index,codec_type,codec_name"
             ":stream_disposition=forced,comment,hearing_impaired:stream_tags",
             "-of", "json", str(tree / "Movie.mkv")]]
        assert "ffmpeg" not in by_tool
        (sync,) = by_tool["ffsubsync"]
        assert sync[:8] == ["ffsubsync", "Movie.mkv", "-i", "Movie.en.srt",
                            "-o", "Movie.en.srt", "--max-offset-seconds", "600"]
        assert sync[11] == "--log-dir-path"

    def test_a_mislabelled_sidecar_is_converted(self, w, monkeypatch):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        have_calls, tree = self._setup(
            w, tree, pipx_write="Movie.en.srt", ffprobe="webvtt",
            ffmpeg_rc="0", ffmpeg_write="Movie.en.converted.srt",
            ffsubsync_log=_GOOD_LOG)
        logs = []
        subtitlefiles.download_srt("Movie.mkv", "en", _ORG, "600", "60",
                                   "yes", logs.append)
        assert logs[0] == "  English: converting from webvtt to SubRip"
        assert (tree / "Movie.en.srt").is_file()
        assert not (tree / "Movie.en.converted.srt").exists()
        (ffmpeg,) = [a for a in have_calls() if a[0] == "ffmpeg"]
        assert ffmpeg == ["ffmpeg", "-y", "-loglevel", "error", "-nostats",
                          "-i", "Movie.en.srt", "Movie.en.converted.srt"]

    def test_a_failed_conversion_is_thrown_away(self, w, monkeypatch):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        have_calls, tree = self._setup(
            w, tree, pipx_write="Movie.en.srt", ffprobe="webvtt", ffmpeg_rc="1",
            ffsubsync_log=_GOOD_LOG)
        logs = []
        subtitlefiles.download_srt("Movie.mkv", "en", _ORG, "600", "60",
                                   "yes", logs.append)
        assert not (tree / "Movie.en.converted.srt").exists()
        assert (tree / "Movie.en.srt").is_file()
        assert any(a[0] == "ffsubsync" for a in have_calls())

    @pytest.mark.parametrize("rc,log,want,wording", [
        ("1", None, "failed", "  English: WARNING: downloaded from "
                             "OpenSubtitles.org, but could not be synced - "
                             "thrown out"),
        ("0", _BAD_LOG, "rejected", "  English: downloaded from "
                                   "OpenSubtitles.org, out of step with "
                                   "the audio (best fit 282.0 s off) - thrown "
                                   "out"),
    ])
    def test_a_subtitle_that_cannot_be_synced_is_discarded(self, w, monkeypatch,
                                                           rc, log, want, wording):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        have_calls, tree = self._setup(
            w, tree, pipx_write="Movie.en.srt", ffprobe="subrip",
            ffsubsync_rc=rc, ffsubsync_log=log)
        logs = []
        subtitlefiles.download_srt("Movie.mkv", "en", _ORG, "600", "60",
                                   "yes", logs.append)
        assert logs[-1] == wording
        assert not (tree / "Movie.en.srt").exists()

    def test_without_ffprobe_nothing_is_converted(self, w, monkeypatch):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        have_calls, tree = self._setup(
            w, tree, have=("pipx", "ffmpeg", "ffsubsync"),
            pipx_write="Movie.en.srt", ffsubsync_log=_GOOD_LOG)
        logs = []
        subtitlefiles.download_srt("Movie.mkv", "en", _ORG, "600", "60",
                                   "yes", logs.append)
        assert not any(a[0] == "ffmpeg" for a in have_calls())
        assert (tree / "Movie.en.srt").is_file()

    def test_an_ass_download_is_kept_beside_its_srt(self, w, monkeypatch):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        have_calls, tree = self._setup(
            w, tree, pipx_write="Movie.en.ass", ffprobe="subrip",
            ffsubsync_rc="0 0", ffsubsync_log=_GOOD_LOG)
        w.say("pipx", _ASS)
        logs = []
        subtitlefiles.download_srt("Movie.mkv", "en", _ORG, "600", "60",
                                   "yes", logs.append)
        assert logs == [
            "  English: an ASS subtitle - its plain SubRip copy written "
            "beside it",
            "  English: downloaded from OpenSubtitles.org, in step with the "
            "audio (shifted +5.0 s) - synced and kept"]
        assert (tree / "Movie.en.srt").read_text() == (
            "1\n00:00:01,000 --> 00:00:03,000\nSubtitles by someone\n\n"
            "2\n00:01:00,000 --> 00:01:02,000\nHello.\n\n"
            "3\n01:30:00,000 --> 01:30:02,000\nwww.example.org\n\n")
        assert (tree / "Movie.en.ass").is_file()
        # the srt to the film, then the ASS to the srt
        film, ass = [argv for argv in have_calls() if argv[0] == "ffsubsync"]
        assert film[1:6] == ["Movie.mkv", "-i", "Movie.en.srt", "-o",
                             "Movie.en.srt"]
        assert ass[1:6] == ["Movie.en.srt", "-i", "Movie.en.ass", "-o",
                            "Movie.en.ass"]

    def test_the_adverts_go_from_the_ass_too(self, w, monkeypatch):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        self._setup(w, tree, pipx_write="Movie.en.ass", ffprobe="subrip",
                    ffsubsync_rc="0 0", ffsubsync_log=_GOOD_LOG)
        w.say("pipx", _ASS)
        _fake_subcleaner(w)
        subtitlefiles.download_srt("Movie.mkv", "en", _ORG, "600", "60",
                                   "yes", lambda _line: None)
        ass = (tree / "Movie.en.ass").read_text()
        assert "Hello." in ass and "Subtitles by" not in ass
        assert "[V4+ Styles]" in ass

    def test_an_ass_thrown_out_goes_with_its_srt(self, w, monkeypatch):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        self._setup(w, tree, pipx_write="Movie.en.ass", ffprobe="subrip",
                    ffsubsync_rc="1")
        w.say("pipx", _ASS)
        subtitlefiles.download_srt("Movie.mkv", "en", _ORG, "600", "60",
                                   "yes", lambda _line: None)
        assert not (tree / "Movie.en.srt").exists()
        assert not (tree / "Movie.en.ass").exists()

    def test_an_ass_that_cannot_follow_its_srt_goes_alone(self, w,
                                                          monkeypatch):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        self._setup(w, tree, pipx_write="Movie.en.ass", ffprobe="subrip",
                    ffsubsync_rc="0 1", ffsubsync_log=_GOOD_LOG)
        w.say("pipx", _ASS)
        logs = []
        subtitlefiles.download_srt("Movie.mkv", "en", _ORG, "600", "60",
                                   "yes", logs.append)
        assert logs[-1] == ("  English: WARNING: its ASS copy could not be "
                            "synced to it - thrown out, the SubRip kept")
        assert (tree / "Movie.en.srt").is_file()
        assert not (tree / "Movie.en.ass").exists()

    def test_an_ass_labelled_srt_is_kept_as_the_ass_it_is(self, w,
                                                          monkeypatch):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        self._setup(w, tree, pipx_write="Movie.en.srt", ffprobe="ass",
                    ffsubsync_rc="0 0", ffsubsync_log=_GOOD_LOG)
        w.say("pipx", _ASS)
        subtitlefiles.download_srt("Movie.mkv", "en", _ORG, "600", "60",
                                   "yes", lambda _line: None)
        assert (tree / "Movie.en.ass").read_text() == _ASS
        assert (tree / "Movie.en.srt").read_text().startswith(
            "1\n00:00:01,000 --> ")

    def test_without_ffmpeg_the_converted_file_is_not_left(self, w, monkeypatch):
        tree = _tree(w)
        monkeypatch.chdir(tree)
        have_calls, tree = self._setup(
            w, tree, have=("pipx", "ffprobe", "ffsubsync"),
            pipx_write="Movie.en.srt", ffprobe="webvtt",
            ffsubsync_log=_GOOD_LOG)
        logs = []
        subtitlefiles.download_srt("Movie.mkv", "en", _ORG, "600", "60",
                                   "yes", logs.append)
        assert logs[0] == "  English: converting from webvtt to SubRip"
        assert not (tree / "Movie.en.converted.srt").exists()
        assert (tree / "Movie.en.srt").is_file()


class TestFilmImdbId:
    @pytest.mark.parametrize("path,want", [
        ("Movie (1999) {imdb-tt0000003}.mkv", "tt0000003"),
        ("Movie (1999) {IMDB-TT0000003} {edition-Extended}.mkv", "tt0000003"),
        ("Movie (1999) [imdbid-tt0000003].mkv", "tt0000003"),
        ("Movie (1999) [imdb-tt0000003] - Extended.mkv", "tt0000003"),
        ("Movie (1999) {imdb-tt0000003}/Movie (1999).mkv", "tt0000003"),
        ("Movie (1999)/Movie (1999).mkv", ""),
        ("Movie (1999) {imdb-}.mkv", ""),
    ])
    def test_the_id_is_read_off_the_file_then_its_folder(self, path, want):
        assert subtitlefiles.film_imdb_id(path) == want

    def test_the_files_own_tag_wins_over_its_folders(self):
        assert subtitlefiles.film_imdb_id(
            "F {imdb-tt0000002}/F {imdb-tt0000001}.mkv") == "tt0000001"

    def test_a_tmdb_tag_is_looked_up_for_its_imdb_id(self, monkeypatch):
        asked = []

        def fake(tmdb_id):
            asked.append(tmdb_id)
            return "tt0000003"

        monkeypatch.setattr(subtitlefiles.tmdbidentify, "imdb_of_tmdb", fake)
        assert subtitlefiles.film_imdb_id("Movie (1999) {tmdb-12345}.mkv") \
            == "tt0000003"
        assert asked == ["12345"]


class TestTheDownloadCall:
    """What the helper is handed: the film's id, and credentials it reads from
    its environment rather than from an argv every account can read."""

    def _pipx_that_reports_its_environment(self, w):
        report = w.tmp_path / "env"
        pipx = w.bin_dir / "pipx"
        pipx.write_text('#!/bin/bash\nprintf "%s\\n" "$*" '
                        '"$openSubtitlesUser" "$openSubtitlesPassword" '
                        '"$openSubtitlesComUser" "$openSubtitlesComPassword" > '
                        + str(report) + "\n")
        os.chmod(str(pipx), 0o755)
        return report

    def test_the_id_and_the_credentials(self, w, monkeypatch):
        """The logins are the run's own environment, handed down whole."""
        tree = _tree(w, "Movie (1999) {imdb-tt0000003}.mkv")
        monkeypatch.chdir(tree)
        for name, value in (("openSubtitlesUser", "someone"),
                            ("openSubtitlesPassword", "secret"),
                            ("openSubtitlesComUser", "else"),
                            ("openSubtitlesComPassword", "hidden")):
            monkeypatch.setenv(name, value)
        report = self._pipx_that_reports_its_environment(w)
        subtitlefiles.download_srt("Movie (1999) {imdb-tt0000003}.mkv", "en",
                                   _ORG, "600", "60", "yes",
                                   lambda _line: None)
        argv, *logins = report.read_text().splitlines()
        assert argv == ("run " + _HELPER + " en tt0000003 "
                        "Movie (1999) {imdb-tt0000003}.mkv opensubtitles")
        assert "secret" not in argv
        assert logins == ["someone", "secret", "else", "hidden"]

    def test_an_untagged_film_hands_an_empty_id(self, w, monkeypatch):
        tree = _tree(w, "Movie.mkv")
        monkeypatch.chdir(tree)
        report = self._pipx_that_reports_its_environment(w)
        subtitlefiles.download_srt("Movie.mkv", "nl", _ORG, "600", "60",
                                   "yes", lambda _line: None)
        argv = report.read_text().splitlines()[0]
        assert argv == "run " + _HELPER + " nl  Movie.mkv opensubtitles"

    def test_the_helper_reads_the_logins_the_run_asks_by(self):
        """The helper runs on its own and cannot import the table, so the two
        are kept in step here."""
        text = Path(_HELPER).read_text()
        for provider in subtitlefiles.PROVIDERS:
            for name in provider.login:
                assert '"%s"' % name in text

    def test_the_helper_is_shipped(self):
        assert os.path.isfile(_HELPER)


class TestDownloadSubs:
    def test_every_movie_every_language_and_the_extras_alone(self, w, monkeypatch):
        tree = _tree(w, ("Featurettes", "d"), "Movie.mkv",
                     "Featurettes/Clip.mkv", "Show.nfo")
        monkeypatch.chdir(tree)
        w.install("pipx")
        w.install("ffsubsync")
        # The first call asks for every language at once and answers for
        # none of them, so each is then asked on its own.
        w.write("pipx",
                " ".join(["-"] + ["Movie.en.srt"] + ["-"] * 20))
        w.rc("ffsubsync", "0")
        w.say("ffsubsync", _GOOD_LOG)
        w.write("ffsubsync", "${--log-dir-path}/ffsubsync.log")
        logs = []
        subtitlefiles.download_subs(str(tree), _ORG, "600", "60", "yes",
                                    logs.append,
                                    wanted=tuple(languages.recognised()))
        assert (tree / "Movie.en.srt").is_file()
        assert not (tree / "Featurettes/Clip.en.srt").exists()
        pipx_calls = [a for a in w.calls() if a[0] == "pipx"]
        codes = [row.code2 for row in languages.recognised()]
        assert [a[3] for a in pipx_calls] == [",".join(codes)] + codes
        assert all(a[5].endswith("/Movie.mkv") for a in pipx_calls)

    @pytest.mark.parametrize("folder", [
        "Other", "Scenes", "Interviews", "Shorts", "Trailers", "Extras",
        "Featurettes", "Behind The Scenes", "Deleted Scenes", "Disc extras",
    ])
    def test_a_bonus_folder_is_left_alone(self, w, monkeypatch, folder):
        tree = _tree(w, (folder, "d"), folder + "/Clip.mkv")
        monkeypatch.chdir(tree)
        w.install("pipx")
        w.write("pipx", "Clip.en.srt")
        w.rc("ffsubsync", "0")
        logs = []
        subtitlefiles.download_subs(str(tree), _ORG, "600", "60", "yes",
                                    logs.append)
        assert w.calls() == []
        assert logs == []

    @pytest.mark.parametrize("film", [
        "The Otherwise Quiet Town (2001)", "Scenes from a Lighthouse (1974)",
        "Extras and Others (2010)"])
    def test_a_film_whose_name_holds_a_bonus_word_is_a_film(self, tmp_path,
                                                            film):
        """A bonus folder is a whole folder name, not a word anywhere in the
        path: these films get subtitles like any other."""
        folder = tmp_path / film
        folder.mkdir()
        (folder / (film + ".mkv")).write_bytes(b"")
        assert subtitlefiles.subtitle_movies(str(tmp_path)) \
            == [str(tmp_path) + "/" + film + "/" + film + ".mkv"]

    def test_a_film_not_matroska_yet_is_one_and_its_kept_original_not(
            self, tmp_path):
        """The improve remux writes an MP4 into Matroska; until then it is
        the film, and once it has, the MP4 it kept is not."""
        folder = tmp_path / "Movie (2001)"
        folder.mkdir()
        (folder / "Movie (2001).mp4").write_bytes(b"")
        (folder / "Movie (2001) - old.mp4").write_bytes(b"")
        assert subtitlefiles.subtitle_movies(str(tmp_path)) \
            == [str(tmp_path) + "/Movie (2001)/Movie (2001).mp4"]

    @pytest.mark.parametrize("kept", [
        "Movie (old).mkv",
        "Movie {imdb-tt0120737} {edition-Colorized} (old).mkv"])
    def test_the_copy_an_improvement_kept_is_not_downloaded_for(
            self, w, monkeypatch, kept):
        """Its living sibling is getting these same subtitles; a second set
        beside the copy only asks OpenSubtitles for what the folder has. The
        suffix comes last, after every tag, so a copy of an already-tagged film
        is passed over as readily as one made before the tagging."""
        tree = _tree(w, kept)
        monkeypatch.chdir(tree)
        w.install("pipx")
        w.write("pipx", "Movie.en.srt")
        logs = []
        subtitlefiles.download_subs(str(tree), _ORG, "600", "60", "yes",
                                    logs.append)
        assert w.calls() == []
        assert logs == []

    def test_without_credentials_it_says_so_once_and_asks_the_rest(
            self, w, monkeypatch):
        """Once for the folder rather than once per film and language, and
        the providers that need no login are asked all the same."""
        tree = _tree(w, "One.mkv", "Two.mkv", "Two.en.srt")
        monkeypatch.chdir(tree)
        w.install("pipx")
        logs = []
        subtitlefiles.download_subs(str(tree), _NO_ORG, "600", "60", "yes",
                                    logs.append,
                                    wanted=tuple(languages.recognised()))
        assert logs[0] == ("WARNING: openSubtitlesUser/openSubtitlesPassword "
                           "not set, OpenSubtitles skipped")
        assert sum("OpenSubtitles skipped" in line for line in logs) == 1
        missing = 2 * len(languages.recognised()) - 1
        # and one call per film for the first try of all its languages,
        # which the stub answers for none of
        assert len([a for a in w.calls() if a[0] == "pipx"]) \
            == missing * len(_NO_ORG) + 2

    def _answers(self, **verdicts):
        """What the helper prints for a first try of several languages."""
        lines = []
        for code, verdict in verdicts.items():
            lines.append(code + "\t" + verdict)
        return "\n".join(lines) + "\n"

    def test_the_first_try_of_every_language_is_one_call(self, w,
                                                         monkeypatch):
        tree = _tree(w, "Movie.mkv")
        monkeypatch.chdir(tree)
        for tool in ("pipx", "ffprobe", "ffsubsync"):
            w.install(tool)
        w.rc("pipx", "0")
        w.write("pipx", "Movie.en.srt")
        w.say("pipx", self._answers(en="saved\t7", de="none", fr="none",
                                    nl="none", es="none", it="already",
                                    **{row.code2: "none"
                                       for row in languages.recognised()
                                       if row.code2 not in
                                       ("en", "de", "fr", "nl", "es", "it")}))
        w.say("ffprobe", "subrip")
        w.rc("ffsubsync", "0")
        w.say("ffsubsync", _GOOD_LOG)
        w.write("ffsubsync", "${--log-dir-path}/ffsubsync.log")
        logs = []
        subtitlefiles.download_subs(str(tree), _ORG, "600", "60", "yes",
                                    logs.append,
                                    wanted=tuple(languages.recognised()))
        pipx_calls = [a for a in w.calls() if a[0] == "pipx"]
        assert [a[3] for a in pipx_calls] == [
            ",".join(row.code2 for row in languages.recognised())]
        assert (tree / "Movie.en.srt").is_file()
        assert ("  English: downloaded from OpenSubtitles.org, in step with "
                "the audio (shifted +5.0 s) - synced and kept") in logs

    def test_a_subtitle_the_first_call_did_not_answer_for_is_not_kept(
            self, w, monkeypatch):
        """Saved but never said - the helper died after the save - is a
        subtitle nobody tested: it goes, and the language is asked again on
        its own."""
        tree = _tree(w, "Movie.mkv")
        monkeypatch.chdir(tree)
        w.install("pipx")
        w.rc("pipx", "0")
        w.write("pipx", "Movie.de.srt -")
        w.say("pipx", self._answers(en="none", fr="none", nl="none",
                                    es="none", it="none"))
        logs = []
        subtitlefiles.download_subs(str(tree), _ORG, "600", "60", "yes",
                                    logs.append)
        pipx_calls = [a for a in w.calls() if a[0] == "pipx"]
        assert [a[3] for a in pipx_calls][1:] == ["de"]
        assert not (tree / "Movie.de.srt").exists()

    def test_a_film_missing_one_language_asks_for_it_alone(self, w,
                                                           monkeypatch):
        have = ["Movie.%s.srt" % row.code2 for row in languages.recognised()
                if row.code2 != "it"]
        tree = _tree(w, "Movie.mkv", *have)
        monkeypatch.chdir(tree)
        w.install("pipx")
        subtitlefiles.download_subs(str(tree), _ORG, "600", "60", "yes",
                                    [].append)
        assert [a[3] for a in w.calls() if a[0] == "pipx"] == ["it"]

    def test_ahead_of_its_name_a_film_is_searched_for_by_the_id_given(
            self, w, monkeypatch):
        """The run found the id before the tagging put it in the name; a film
        it found none for is left to the walk after the tagging."""
        tree = _tree(w, "Movie.mkv", "Other.mkv")
        monkeypatch.chdir(tree)
        w.install("pipx")
        logs = []
        done = subtitlefiles.download_subs_for(
            [(str(tree / "Movie.mkv"), "tt0000007"),
             (str(tree / "Other.mkv"), "")],
            _ORG, "600", "60", "yes", logs.append)
        pipx_calls = [a for a in w.calls() if a[0] == "pipx"]
        assert pipx_calls
        assert {a[4] for a in pipx_calls} == {"tt0000007"}
        assert {a[5] for a in pipx_calls} == {str(tree / "Movie.mkv")}
        assert done == [str(tree / "Movie.mkv")]
        assert logs[0] == "Subtitles ahead for: " + str(tree / "Movie.mkv")

    def test_without_any_login_it_says_so_once_and_asks_no_one(
            self, w, monkeypatch):
        tree = _tree(w, "One.mkv", "Two.mkv")
        monkeypatch.chdir(tree)
        w.install("pipx")
        logs = []
        subtitlefiles.download_subs(str(tree), (), "600", "60", "yes",
                                    logs.append)
        assert w.calls() == []
        assert logs == [
            "WARNING: no subtitle source has its login set "
            "(openSubtitlesUser/openSubtitlesPassword, "
            "openSubtitlesComUser/openSubtitlesComPassword, subDlApiKey) - "
            "skipping subtitle download"]

    def test_without_credentials_and_nothing_missing_it_is_silent(
            self, w, monkeypatch):
        tree = _tree(w, "Movie.mkv", *["Movie.%s.srt" % row.code2
                                       for row in languages.recognised()])
        monkeypatch.chdir(tree)
        logs = []
        subtitlefiles.download_subs(str(tree), (), "600", "60", "yes",
                                    logs.append)
        assert logs == []

    def test_the_movie_match_is_case_sensitive(self, w, monkeypatch):
        tree = _tree(w, "Movie.MKV")
        monkeypatch.chdir(tree)
        w.install("pipx")
        w.write("pipx", "Movie.en.srt")
        logs = []
        subtitlefiles.download_subs(str(tree), _ORG, "600", "60", "yes",
                                    logs.append)
        assert w.calls() == []
        assert not (tree / "Movie.en.srt").exists()


class TestCheckSubs:
    """The subtitles already beside a film, put to the test a download is kept
    by. A dry run tests a copy and leaves the sidecar exactly as it was; a real
    one syncs the sidecar in place and throws out the one that was refused. One
    ffsubsync could not align at all is left alone either way."""

    _SRT = "Films/Movie/Movie.en.srt"

    def _library(self, w, monkeypatch, *entries, rc="0", log=_GOOD_LOG,
                 calls=1):
        tree = _tree(w, "Films/Movie/Movie.mkv", *entries)
        monkeypatch.setenv("TMPDIR", str(w.tmp_path))
        w.install("ffsubsync")
        # the stub's lists are consumed one entry per call
        w.rc("ffsubsync", " ".join([rc] * calls))
        w.say("ffsubsync", log)
        w.write("ffsubsync",
                " ".join(["${--log-dir-path}/ffsubsync.log"] * calls))
        return tree

    def _check(self, tree, write, wanted=None):
        """The verdicts and what was said about the subtitles, each film's
        header left out: the headers are tested on their own below."""
        logs = []
        verdicts = subtitlefiles.check_subs(str(tree), "600", "60", "yes",
                                            write, logs.append,
                                            wanted=wanted)
        return verdicts, [line for line in logs
                          if not re.match(r"\[\d+/\d+\] ", line)]

    def test_every_film_is_announced_with_its_place_in_the_folder(
            self, w, monkeypatch):
        """Counted by film, not by subtitle, and a film with no subtitle to
        test is announced all the same."""
        tree = self._library(w, monkeypatch, "Films/Second/Second.mkv",
                             self._SRT)
        logs = []
        subtitlefiles.check_subs(str(tree), "600", "60", "yes", False,
                                 logs.append)
        assert logs == ["[1/2] " + os.path.join("Films", "Movie", "Movie.mkv"),
                        "  English: in step with the audio (shifted +5.0 s) "
                        "- would be kept",
                        "[2/2] " + os.path.join("Films", "Second", "Second.mkv")]

    def test_with_credentials_each_film_downloads_before_the_next(
            self, w, monkeypatch):
        """So the subtitle thrown out is fetched again straight away, under
        its own film's header."""
        tree = self._library(w, monkeypatch, "Films/Second/Second.mkv",
                             self._SRT, log=_BAD_LOG)
        w.install("pipx")
        logs = []
        subtitlefiles.check_subs(str(tree), "600", "60", "yes", True,
                                 logs.append, _ORG,
                                 wanted=tuple(languages.recognised()))
        second = logs.index("[2/2] " + os.path.join("Films", "Second", "Second.mkv"))
        first = logs[:second]
        assert first[0] == "[1/2] " + os.path.join("Films", "Movie", "Movie.mkv")
        # thrown out, then searched for again - the helper here writes
        # nothing, and a search that finds nothing says so rather than
        # leaving its film silent
        assert first[1:3] == [
            "  English: out of step with the audio (best fit 282.0 s off) - "
            "thrown out",
            "  English: none found to download"]
        pipx = [argv[5] for argv in w.calls() if argv[0] == "pipx"]
        # each film's first try of every language in one call, which the
        # helper here answers for none of, then each language on its own
        per_film = 1 + len(languages.recognised())
        assert pipx == (
            [str(tree / "Films/Movie/Movie.mkv")] * per_film
            + [str(tree / "Films/Second/Second.mkv")] * per_film)

    def _synced(self, w):
        return [argv[3] for argv in w.calls() if argv[0] == "ffsubsync"]

    def test_the_dry_run_tests_a_copy_and_touches_nothing(self, w, monkeypatch):
        tree = self._library(w, monkeypatch, self._SRT, log=_BAD_LOG)
        srt = str(tree / self._SRT)
        (tree / self._SRT).write_text("1\n")
        verdicts, logs = self._check(tree, write=False)
        assert verdicts["discarded"] == [srt]
        assert (tree / self._SRT).read_text() == "1\n"
        (tested,) = self._synced(w)
        assert tested != srt
        assert os.path.basename(tested) == "Movie.en.srt"
        assert not os.path.exists(os.path.dirname(tested))
        assert logs == ["  English: out of step with the audio (best fit "
                        "282.0 s off) - would be thrown out"]

    def test_the_dry_run_says_which_would_be_kept(self, w, monkeypatch):
        tree = self._library(w, monkeypatch, self._SRT)
        srt = str(tree / self._SRT)
        verdicts, logs = self._check(tree, write=False)
        assert verdicts == {"kept": [srt], "discarded": [], "untested": []}
        assert logs == ["  English: in step with the audio (shifted +5.0 s) "
                        "- would be kept"]

    def test_w_syncs_the_one_in_step_in_place(self, w, monkeypatch):
        tree = self._library(w, monkeypatch, self._SRT)
        srt = str(tree / self._SRT)
        verdicts, logs = self._check(tree, write=True)
        assert verdicts["kept"] == [srt]
        assert self._synced(w) == [srt]
        assert (tree / self._SRT).is_file()
        assert logs == ["  English: in step with the audio (shifted +5.0 s) "
                        "- synced and kept"]

    def test_w_takes_the_adverts_out_and_says_how_many(self, w, monkeypatch):
        tree = self._library(w, monkeypatch, self._SRT)
        (tree / self._SRT).write_text(_THREE_CUES)
        _fake_subcleaner(w)
        verdicts, logs = self._check(tree, write=True)
        assert logs == ["  English: 2 advert cues removed",
                        "  English: in step with the audio (shifted +5.0 s) "
                        "- synced and kept"]
        assert "Hello." in (tree / self._SRT).read_text()
        assert "example.org" not in (tree / self._SRT).read_text()

    def test_the_dry_run_says_what_would_go_and_keeps_it(self, w,
                                                         monkeypatch):
        tree = self._library(w, monkeypatch, self._SRT)
        (tree / self._SRT).write_text(_THREE_CUES)
        _fake_subcleaner(w)
        verdicts, logs = self._check(tree, write=False)
        assert logs == ["  English: 2 advert cues would be removed",
                        "  English: in step with the audio (shifted +5.0 s) "
                        "- would be kept"]
        assert (tree / self._SRT).read_text() == _THREE_CUES

    def test_w_throws_out_the_one_out_of_step(self, w, monkeypatch):
        tree = self._library(w, monkeypatch, self._SRT, log=_BAD_LOG)
        srt = str(tree / self._SRT)
        verdicts, logs = self._check(tree, write=True)
        assert verdicts["discarded"] == [srt]
        assert not (tree / self._SRT).exists()
        assert logs == ["  English: out of step with the audio (best fit "
                        "282.0 s off) - thrown out"]

    @pytest.mark.parametrize("write", [False, True])
    def test_one_ffsubsync_could_not_align_is_left_alone(self, w, monkeypatch,
                                                         write):
        """Unlike a download, it may be a subtitle nobody can fetch again, and
        a tool that failed says nothing about whether it is in step."""
        tree = self._library(w, monkeypatch, self._SRT, rc="1")
        verdicts, logs = self._check(tree, write=write)
        assert verdicts["untested"] == [str(tree / self._SRT)]
        assert (tree / self._SRT).is_file()
        assert logs == ["  English: WARNING: could not be tested - left "
                        "alone"]

    def test_every_language_and_nothing_but_the_movie_s_own_sidecars(
            self, w, monkeypatch):
        """A commentary transcript carries the track after the movie's name,
        and a forced subtitle or one in a language the run does not want is
        not one a download would write, so none of them is tested. Nor is a
        subtitle in an extras folder, nor one beside the copy an improvement
        kept."""
        own = ["Films/Movie/Movie.%s.srt" % row.code2
               for row in languages.recognised()]
        tree = self._library(
            w, monkeypatch, *own,
            "Films/Movie/Movie 2 Audio Commentary.en.srt",
            "Films/Movie/Movie.en.forced.srt",
            "Films/Movie/Movie.kk.srt",
            "Films/Movie/Featurettes/Clip.mkv",
            "Films/Movie/Featurettes/Clip.en.srt",
            "Films/Movie/Movie (old).mkv",
            "Films/Movie/Movie (old).en.srt",
            calls=len(own))
        verdicts, _logs = self._check(tree, write=False,
                                      wanted=tuple(languages.recognised()))
        assert verdicts["kept"] == [str(tree / path) for path in own]
        assert len(self._synced(w)) == len(own)

    def test_the_sidecar_of_a_language_the_run_does_not_want_is_not_tested(
            self, w, monkeypatch):
        """It was fetched and tested by the run that named it, and re-testing
        it would re-sync a subtitle a later run no longer fetches at all."""
        tree = self._library(
            w, monkeypatch,
            "Films/Movie/Movie.en.srt", "Films/Movie/Movie.pt.srt",
            calls=1)
        english = tuple(row for row in languages.recognised()
                        if row.code2 == "en")
        verdicts, logs = self._check(tree, write=False, wanted=english)
        assert verdicts == {"kept": [str(tree / "Films/Movie/Movie.en.srt")],
                            "discarded": [], "untested": []}
        assert logs == ["  English: in step with the audio (shifted +5.0 s) "
                        "- would be kept"]

    def test_the_download_asks_only_for_the_wanted_languages(
            self, w, monkeypatch):
        """The missing is asked per film, every wanted language in one call
        before each goes on through its own tries - a language the run does
        not want is not among them."""
        tree = _tree(w, "Films/Movie/Movie.mkv")
        monkeypatch.setenv("TMPDIR", str(w.tmp_path))
        w.install("pipx")
        english = tuple(row for row in languages.recognised()
                        if row.code2 in ("en", "de"))
        subtitlefiles.check_subs(str(tree), "600", "60", "yes", True,
                                 [].append, _ORG, wanted=english)
        pipx = [argv[5] for argv in w.calls() if argv[0] == "pipx"]
        assert pipx == [str(tree / "Films/Movie/Movie.mkv")] * (1 + len(english))

    def test_the_walk_reaches_a_nested_library(self, w, monkeypatch):
        nested = "Films/Westerns/Classics/Old/Old"
        tree = self._library(w, monkeypatch, nested + ".mkv",
                             nested + ".de.srt")
        verdicts, _logs = self._check(tree, write=False)
        assert verdicts["kept"] == [str(tree / (nested + ".de.srt"))]

    @pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0,
                        reason="a folder its owner cannot list is POSIX's, "
                               "and root lists it anyway")
    def test_a_folder_it_cannot_list_is_passed_over(self, w, monkeypatch):
        """lost+found on an ext4 drive is root's alone."""
        tree = self._library(w, monkeypatch, self._SRT, ("lost+found", "d"))
        closed = tree / "lost+found"
        closed.chmod(0o000)
        try:
            verdicts, _logs = self._check(tree, write=False)
        finally:
            closed.chmod(0o700)
        assert verdicts["kept"] == [str(tree / self._SRT)]

    def test_a_linked_sidecar_is_not_tested(self, w, monkeypatch):
        tree = self._library(w, monkeypatch, "elsewhere.srt")
        (tree / self._SRT).symlink_to(tree / "elsewhere.srt")
        verdicts, _logs = self._check(tree, write=True)
        assert verdicts == {"kept": [], "discarded": [], "untested": []}
        assert w.calls() == []

    def _mislabelled(self, w):
        w.install("ffprobe")
        w.say("ffprobe", "webvtt")
        w.install("ffmpeg")
        w.rc("ffmpeg", "0")
        w.write("ffmpeg", "$LAST")

    def test_the_dry_run_converts_only_its_copy_and_says_nothing(
            self, w, monkeypatch):
        tree = self._library(w, monkeypatch, self._SRT)
        (tree / self._SRT).write_text("WEBVTT\n")
        self._mislabelled(w)
        _verdicts, logs = self._check(tree, write=False)
        (ffmpeg,) = [a for a in w.calls() if a[0] == "ffmpeg"]
        assert ffmpeg[6] != str(tree / self._SRT)
        assert (tree / self._SRT).read_text() == "WEBVTT\n"
        assert not any("Converting" in line for line in logs)

    def test_w_converts_the_sidecar_itself(self, w, monkeypatch):
        tree = self._library(w, monkeypatch, self._SRT)
        self._mislabelled(w)
        _verdicts, logs = self._check(tree, write=True)
        (ffmpeg,) = [a for a in w.calls() if a[0] == "ffmpeg"]
        assert ffmpeg[6] == str(tree / self._SRT)
        assert logs[0] == "  English: converting from webvtt to SubRip"

class TestCheckSubsDoneLog:
    """With a done-log the walk skips the films an earlier -sw run finished,
    and a -sw run with credentials records each film it gets through."""

    _MOVIE = "Films/Movie {imdb-tt0000001}/Movie {imdb-tt0000001}.mkv"

    def _tree(self, w, monkeypatch, *entries):
        tree = _tree(w, self._MOVIE, *entries)
        monkeypatch.setenv("TMPDIR", str(w.tmp_path))
        w.install("pipx")
        return tree

    def _done(self, w):
        from medialib.lib import donelog
        return donelog.DoneLog(str(w.tmp_path / "done.txt"))

    def test_a_film_finished_is_recorded_and_skipped_next_time(
            self, w, monkeypatch):
        tree = self._tree(w, monkeypatch)
        subtitlefiles.check_subs(str(tree), "600", "60", "yes", True,
                                 [].append, _ORG, self._done(w),
                                 wanted=tuple(languages.recognised()))
        searched = len(w.calls())
        assert searched == 1 + len(languages.recognised())
        logs = []
        subtitlefiles.check_subs(str(tree), "600", "60", "yes", True,
                                 logs.append, _ORG, self._done(w),
                                 wanted=tuple(languages.recognised()))
        assert len(w.calls()) == searched
        assert logs == ['1 film(s) skipped, done in an earlier run - recorded '
                        'in "%s"' % (w.tmp_path / "done.txt")]

    @pytest.mark.parametrize("write,providers", [(False, _ORG),
                                                   (True, None)])
    def test_nothing_is_recorded_without_a_real_run_that_downloads(
            self, w, monkeypatch, write, providers):
        tree = self._tree(w, monkeypatch)
        subtitlefiles.check_subs(str(tree), "600", "60", "yes", write,
                                 [].append, providers, self._done(w))
        assert not (w.tmp_path / "done.txt").exists()

    def test_a_film_with_a_subtitle_left_untested_is_not_recorded(
            self, w, monkeypatch):
        tree = self._tree(w, monkeypatch,
                          self._MOVIE.replace(".mkv", ".en.srt"))
        w.install("ffsubsync")
        w.rc("ffsubsync", "1")
        subtitlefiles.check_subs(str(tree), "600", "60", "yes", True,
                                 [].append, _ORG, self._done(w))
        assert not (w.tmp_path / "done.txt").exists()

    def test_an_interrupted_film_is_not_recorded(self, w, monkeypatch):
        tree = self._tree(w, monkeypatch)
        monkeypatch.setattr(subtitlefiles.safety, "abort_requested",
                            lambda: True)
        subtitlefiles.check_subs(str(tree), "600", "60", "yes", True,
                                 [].append, _ORG, self._done(w))
        assert not (w.tmp_path / "done.txt").exists()


class TestAdvertsTogether:
    """A film's subtitles are cleaned of adverts together - one call, so a
    language model asks about them in one request - before each is synced."""

    class _Timing:
        def __init__(self, _film):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def path(self):
            return None

    @pytest.fixture()
    def film(self, tmp_path, monkeypatch):
        tree = tmp_path / "tree"
        (tree / "Lantern Bay").mkdir(parents=True)
        (tree / "Lantern Bay" / "Lantern Bay.mkv").touch()
        for code in ("en", "de"):
            (tree / "Lantern Bay" / ("Lantern Bay.%s.srt" % code)).write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nSynced by someone\n")
        monkeypatch.setenv("TMPDIR", str(tmp_path))
        monkeypatch.setattr(subtitlefiles, "TimingReference", self._Timing)
        monkeypatch.setattr(subtitlefiles, "_to_subrip", lambda *_a: None)
        synced: list = []
        monkeypatch.setattr(
            subtitlefiles, "_sync_to_film",
            lambda _file, srt, *_a: synced.append(srt) or 0)
        cleaned: list = []

        def clean_many(jobs, **_kwargs):
            cleaned.append([(job.srt, job.language_code) for job in jobs])
            for job in jobs:
                job.log("model said something")
            return [1] * len(jobs)

        monkeypatch.setattr(subtitlefiles.subtitleads, "clean_many", clean_many)
        return SimpleNamespace(tree=tree, synced=synced, cleaned=cleaned)

    _WANTED = (languages.language("en"), languages.language("de"))

    @pytest.mark.parametrize("write", [True, False])
    def test_a_film_s_sidecars_are_cleaned_in_one_call(self, film, write):
        logs: list = []
        verdicts = subtitlefiles.check_subs(str(film.tree), "600", "60", "yes",
                                            write, logs.append,
                                            wanted=self._WANTED)
        assert len(verdicts["kept"]) == 2
        ((first, first_code), (second, second_code)), = film.cleaned
        assert (first_code, second_code) == ("en", "de")
        sidecars = [str(film.tree / "Lantern Bay" / ("Lantern Bay.%s.srt" % code))
                    for code in ("en", "de")]
        if write:
            assert [os.path.normpath(first), os.path.normpath(second)] == sidecars
            assert [os.path.normpath(path) for path in film.synced] == sidecars
        else:
            assert [first, second] == film.synced
            assert not any(os.path.normpath(path) in sidecars
                           for path in film.synced)
        done = "removed" if write else "would be removed"
        assert "  English: model said something" in logs
        assert "  English: 1 advert cue " + done in logs
        assert "  German: 1 advert cue " + done in logs

    def test_the_first_tries_saved_are_cleaned_in_one_call(self, film,
                                                           monkeypatch):
        folder = film.tree / "Lantern Bay"
        for srt in folder.glob("*.srt"):
            srt.unlink()

        def first_tries(movie, codes, _imdb, _provider):
            for code in codes:
                Path(subtitlefiles._sidecar(movie, code)).write_text("1\n")
            return {code: (0, "id-" + code) for code in codes}

        monkeypatch.setattr(subtitlefiles, "_first_tries", first_tries)
        logs: list = []
        movie = str(folder / "Lantern Bay.mkv")
        subtitlefiles._download_missing(movie, _ORG, "600", "60", "yes",
                                        logs.append, self._Timing(movie),
                                        "tt0000001", wanted=self._WANTED)
        assert [[code for _srt, code in batch] for batch in film.cleaned] == [
            ["en", "de"]]
        assert sorted(film.synced) == sorted(
            str(folder / ("Lantern Bay.%s.srt" % code)) for code in ("en", "de"))
        assert logs.count("  English: 1 advert cue removed") == 1
        assert logs.count("  German: 1 advert cue removed") == 1


class TestFilmStream:
    """The stream of the film a subtitle is aligned to when no picture
    subtitle gave the timings: a commentary's transcript runs past the end
    of the dialogue, and is never the one."""

    def _film(self, monkeypatch, streams):
        monkeypatch.setattr(subtitlefiles, "_probe",
                            lambda _args, _file: {"streams": streams})

    @staticmethod
    def _sub(codec="subrip", duration=None, title=None, comment=0, forced=0):
        tags = {}
        if duration is not None:
            tags["DURATION"] = duration
        if title is not None:
            tags["title"] = title
        return {"codec_type": "subtitle", "codec_name": codec, "tags": tags,
                "disposition": {"comment": comment, "forced": forced}}

    @staticmethod
    def _audio(title=None, comment=0):
        return {"codec_type": "audio", "codec_name": "opus",
                "tags": {"title": title} if title else {},
                "disposition": {"comment": comment}}

    def test_the_dialogue_track_that_runs_furthest_not_the_commentary(
            self, monkeypatch):
        self._film(monkeypatch, [
            {"codec_type": "video", "codec_name": "hevc"},
            self._audio(), self._audio(comment=1),
            self._sub(duration="01:40:13.131000000"),
            self._sub(duration="00:38:32.220000000", forced=1),
            self._sub(duration="01:40:24.433000000"),
            self._sub(duration="01:46:21.559000000", comment=1,
                      title="Commentary by the director")])
        assert subtitlefiles._film_stream("Movie.mkv") == (
            "0:s:2", "the film's subtitle track")

    def test_a_picture_track_counts_in_the_numbering(self, monkeypatch):
        self._film(monkeypatch, [
            self._sub(codec="hdmv_pgs_subtitle"),
            self._sub(duration="01:30:00.000000000")])
        assert subtitlefiles._film_stream("Movie.mkv")[0] == "0:s:1"

    def test_the_first_audio_that_is_no_commentary_without_one(
            self, monkeypatch):
        self._film(monkeypatch, [
            self._audio(title="Director's Commentary"), self._audio(),
            self._sub(duration="01:46:21.559000000", comment=1),
            self._sub(duration="00:10:00.000000000", forced=1)])
        assert subtitlefiles._film_stream("Movie.mkv") == ("0:a:1",
                                                           "the audio")

    def test_nothing_told_leaves_it_to_ffsubsync(self, monkeypatch):
        self._film(monkeypatch, [])
        assert subtitlefiles._film_stream("Movie.mkv") == (None, "the audio")


class TestReferenceStreamBesideText:
    def test_a_commentary_transcript_does_not_hide_the_picture_track(
            self, monkeypatch):
        streams = [
            {"index": 3, "codec_name": "hdmv_pgs_subtitle",
             "disposition": {}, "tags": {"NUMBER_OF_FRAMES": "2000"}},
            {"index": 4, "codec_name": "subrip",
             "disposition": {"comment": 1}, "tags": {}}]
        monkeypatch.setattr(subtitlefiles, "_probe",
                            lambda _args, _file: {"streams": streams})
        assert subtitlefiles._reference_stream("Movie.mkv")["index"] == 3

    def test_a_dialogue_text_track_makes_it_unnecessary(self, monkeypatch):
        streams = [
            {"index": 3, "codec_name": "hdmv_pgs_subtitle",
             "disposition": {}, "tags": {}},
            {"index": 4, "codec_name": "subrip", "disposition": {},
             "tags": {}}]
        monkeypatch.setattr(subtitlefiles, "_probe",
                            lambda _args, _file: {"streams": streams})
        assert subtitlefiles._reference_stream("Movie.mkv") is None


class TestSyncToFilmStream:
    def test_the_chosen_stream_is_handed_ffsubsync_and_named(
            self, monkeypatch, tmp_path):
        srt = tmp_path / "Movie.de.srt"
        srt.write_text("x\n")
        seen = []
        monkeypatch.setattr(subtitlefiles, "_film_stream",
                            lambda _film: ("0:s:2", "the film's subtitle track"))
        monkeypatch.setattr(
            subtitlefiles, "sync_subtitle",
            lambda reference, _srt, *args: seen.append((reference, args)) or 2)
        measured = {}
        assert subtitlefiles._sync_to_film(
            "Movie.mkv", str(srt), None, "600", "60", "confidence",
            measured) == 2
        assert seen[0][1][-1] == "0:s:2"
        assert measured["against"] == "the film's subtitle track"
