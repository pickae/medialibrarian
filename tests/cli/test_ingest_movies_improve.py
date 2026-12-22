"""The improved-copy remux: which tracks survive, and the mkvmerge command built
from that.

Pure decision logic - only the final byte-level remux needs real media, and that
is the opt-in tier - so mkvmerge is stubbed to record the argv it was handed.

The fixture exercises every rule group at once, because the rules interact: the
ladder only sees what the language rule left, and the commentary exemption has to
survive both.
"""

import errno
import functools
import os
import sys

import pytest

from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_mux as muxphase
from medialib.cli import ingest_movies_run as run_module
from medialib.cli import ingest_movies_startup as startup
from medialib.cli import ingest_movies_tracks as trackmodel
from medialib.lib import runlog

pytestmark = pytest.mark.fs

# id, type, codec, channels, language, name, commentary, default
FIXTURE = [
    (0, "audio", "A_TRUEHD", "8", "eng", "TrueHD 7.1", "false", "true"),
    (1, "audio", "A_FLAC", "1", "eng", "FLAC Mono", "false", "false"),
    (2, "audio", "A_AC3", "6", "ger", "AC3 German", "false", "false"),
    (3, "audio", "A_EAC3", "6", "eng", "EAC3 5.1", "false", "false"),
    (4, "audio", "A_AC3", "6", "eng", "AC3 5.1", "false", "false"),
    (5, "subtitles", "S_HDMV/PGS", "null", "ger", "PGS German", "false",
     "false"),
    (6, "subtitles", "S_TEXT/UTF8", "null", "eng", "English", "false",
     "false"),
    (7, "audio", "A_TRUEHD", "6", "eng", "Commentary by Director", "true",
     "false"),
    (8, "audio", "A_AC3", "2", "nld", "Commentary Dutch", "true", "false"),
    (9, "audio", "A_DTS", "5", "zxx", "Isolated Score", "false", "false"),
    (10, "audio", "A_EAC3", "6", "eng", "EAC3 Atmos 5.1", "false", "false"),
    (11, "subtitles", "S_TEXT/UTF8", "null", "eng", "Commentary by Director",
     "false", "false"),
]


ORIGINAL = rules.MATROSKA_MAGIC + b"the film as it came"
REMUXED = b"the film as mkvmerge wrote it"


@pytest.fixture
def remux(tmp_path, monkeypatch, request):
    """One film through the improvement, with mkvmerge recording rather than
    running: what comes back is the argv it was handed. mkvmerge exits with
    the status the test parametrizes it with, 0 when it does not - or, for a
    dict, its "status", with its "sidecars" written beside the film too."""
    param = getattr(request, "param", 0)
    if not isinstance(param, dict):
        param = {"status": param}
    mkvmerge_status = param.get("status", 0)
    folder = tmp_path / "Film (2020)"
    folder.mkdir()
    movie = str(folder / param.get("name", "Film (2020).mkv"))
    base = str(folder / "Film (2020)")
    with open(movie, "wb") as handle:
        handle.write(param.get("content", ORIGINAL))

    # The opus waiting in RAM that drives the swap - the mono FLAC of track 1
    # is never transcoded - and the sidecars that drive the appends.
    ram = str(tmp_path / "ram")
    opus = rules.lossless_path(ram, movie, 0)
    os.makedirs(os.path.dirname(opus))
    open(opus, "w").close()
    for name in (" 7 Commentary by Director.srt",  # a legacy transcript
                 " 8 Commentary Dutch.nl.srt",     # the native transcript
                 " 8 Commentary Dutch.en.srt"):    # and its translation
        open(base + name, "w").close()
    for name in param.get("sidecars", ()):
        with open(base + name, "w") as handle:
            handle.write("1\n00:00:01,000 --> 00:00:02,000\nHello\n")

    tracks = [trackmodel.Track(id=str(id), type=kind, codec=codec,
                               channels=channels, language=language, name=name,
                               commentary=commentary, default=default,
                               forced="false")
              for id, kind, codec, channels, language, name, commentary,
              default in FIXTURE]
    monkeypatch.setattr(rules, "_identify", lambda path: tracks)
    if param.get("original"):
        monkeypatch.setattr(
            run_module.Run, "film_languages",
            lambda self, path: run_module.tmdbidentify.FilmLanguages(
                param["original"], ()))
    # An empty fixture movie: mediainfo reports no JOC metadata, so an object
    # flag can only come from the track NAME - the last-resort path.
    monkeypatch.setattr(rules, "_object_flags",
                        lambda path, found: _name_only(found))
    # No Dolby Vision anywhere in this fixture.
    monkeypatch.setattr(run_module.dolbyvision, "read_video_info",
                        lambda path, **_: {"PROFILE": "", "SETTINGS": "", "HDR": "",
                                      "TRANSFER": "", "FPS_SPEC": "",
                                      "STREAM_SIZE": ""})
    monkeypatch.setattr(run_module.dolbyvision, "normalise_config_level",
                        lambda *a, **k: 0)

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(run_module.ramscratch, "ram_scratch_dir_for",
                        lambda *a, **k: (str(scratch), False, 0))
    monkeypatch.setattr(run_module.ramscratch, "add_exit_cleanup",
                        lambda paths: None)
    monkeypatch.setattr(run_module.ramscratch, "release_exit_cleanup",
                        lambda paths: None)

    recorded = []

    def stub(argv):
        recorded.append(argv)
        out = argv[argv.index("-o") + 1]
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as handle:
            handle.write(REMUXED)
        return mkvmerge_status, "a message" if mkvmerge_status else ""
    monkeypatch.setattr(run_module, "_mkvmerge", stub)

    state = run_module.Run(script_dir="", ram_root=ram,
                           skips=None, fragments_file="", whisper={})
    refreshed = []
    monkeypatch.setattr(muxphase, "refresh_tags",
                        lambda path, **k: refreshed.append(path))
    run_module.improve_main_movies(state, str(tmp_path))
    return {"root": str(tmp_path), "movie": movie, "base": base, "opus": opus,
            "refreshed": refreshed,
            "argv": recorded[0] if recorded else [], "calls": recorded,
            "state": state, "scratch": scratch}


def _name_only(tracks):
    """The object flag as it arrives when mediainfo read nothing: from the track
    name alone."""
    from medialib.lib import objectaudio
    for track in tracks:
        if track.is_audio:
            track.objects = objectaudio.audio_object_flag("", "", track.name)


def _after(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv else ""


def _block_before(argv, path):
    """The per-input option block an appended subtitle was given."""
    at = argv.index(path)
    return argv[at - 8:at]


class TestTheSwap:

    def test_the_original_is_preserved_and_the_copy_took_its_place(self,
                                                                   remux):
        assert os.path.isfile(remux["base"] + " - old.mkv")
        assert os.path.isfile(remux["movie"])

    def test_the_swapped_opus_is_a_remux_input(self, remux):
        assert remux["opus"] in remux["argv"]

    def test_the_opus_is_let_go_once_the_remux_is_done(self, remux):
        assert not os.path.exists(remux["opus"])

    def test_no_opus_is_ever_written_beside_the_film(self, remux):
        assert [name for name in os.listdir(os.path.dirname(remux["movie"]))
                if name.endswith(".opus")] == []

    @pytest.mark.parametrize("remux", [2], indirect=True)
    def test_nor_kept_in_ram_when_the_remux_fails(self, remux):
        assert not os.path.exists(remux["opus"])

    def test_the_swapped_opus_keeps_the_track_s_name(self, remux):
        argv = remux["argv"]
        at = argv.index(remux["opus"])
        assert argv[argv.index("--track-name", at - 12) + 1] == "0:TrueHD 7.1"

    def test_a_nameless_track_stays_nameless(self, monkeypatch, request):
        """Named empty rather than left unnamed: mkvmerge would otherwise take
        a TITLE tag the opus still carries - the movie's own title - as the
        track's name."""
        nameless = FIXTURE[0][:5] + ("null",) + FIXTURE[0][6:]
        monkeypatch.setattr(sys.modules[__name__], "FIXTURE",
                            [nameless] + FIXTURE[1:])
        remux = request.getfixturevalue("remux")
        argv = remux["argv"]
        at = argv.index(remux["opus"])
        assert argv[argv.index("--track-name", at - 12) + 1] == "0:"


MP4 = b"\x00\x00\x00\x20ftypisom the film as it came"


class TestAFilmThatIsNotMatroskaYet:
    """The layout leaves a main movie that is not Matroska for this remux,
    which writes it into Matroska in the one copy it makes rather than after
    a mux of its own has copied it once already."""

    MP4_FILM = {"name": "Film (2020).mp4", "content": MP4}

    @pytest.mark.parametrize("remux", [MP4_FILM], indirect=True)
    def test_the_copy_is_the_mkv_and_the_original_keeps_its_extension(
            self, remux):
        assert sorted(name for name in os.listdir(os.path.dirname(
            remux["movie"])) if not name.endswith(".srt")) == [
            "Film (2020) - old.mp4", "Film (2020).mkv"]
        with open(remux["base"] + ".mkv", "rb") as handle:
            assert handle.read() == REMUXED

    @pytest.mark.parametrize("remux", [MP4_FILM], indirect=True)
    def test_the_mp4_itself_is_what_mkvmerge_reads(self, remux):
        assert remux["movie"] in remux["argv"]
        assert _after(remux["argv"], "-o").endswith("Film (2020).mkv")

    @pytest.mark.parametrize("remux", [MP4_FILM], indirect=True)
    def test_the_copy_is_tagged_once_it_is_matroska(self, remux):
        assert remux["refreshed"] == [remux["base"] + ".mkv"]

    @pytest.mark.parametrize("remux", [MP4_FILM], indirect=True)
    def test_a_second_run_finds_it_done(self, remux):
        assert run_module.main_movies(remux["root"]) == []

    @pytest.mark.parametrize("remux", [dict(MP4_FILM, status=2)],
                             indirect=True)
    def test_a_failed_remux_leaves_the_mp4_as_it_was(self, remux):
        assert sorted(name for name in os.listdir(os.path.dirname(
            remux["movie"])) if not name.endswith(".srt")) == [
            "Film (2020).mp4"]
        assert remux["refreshed"] == []

    def test_it_is_remuxed_when_nothing_else_would_be(self, tmp_path,
                                                       monkeypatch, capsys):
        """Being written into Matroska is improvement enough: no other change
        is what would otherwise leave the film alone."""
        folder = tmp_path / "Film (2020)"
        folder.mkdir()
        movie = folder / "Film (2020).mp4"
        movie.write_bytes(MP4)
        video = trackmodel.Track(id="0", type="video", codec="V_MPEG4/ISO/AVC",
                                 language="eng")
        audio = trackmodel.Track(id="1", type="audio", codec="A_AAC",
                                 channels="2", language="eng", default="true")
        monkeypatch.setattr(rules, "_identify", lambda path: [video, audio])
        monkeypatch.setattr(rules, "_object_flags", lambda path, found: None)
        monkeypatch.setattr(run_module.dolbyvision, "read_video_info",
                            lambda path, **_: {
                                "PROFILE": "", "SETTINGS": "", "HDR": "",
                                "TRANSFER": "", "FPS_SPEC": "",
                                "STREAM_SIZE": ""})
        monkeypatch.setattr(run_module.dolbyvision, "normalise_config_level",
                            lambda *a, **k: 0)
        calls = []
        monkeypatch.setattr(run_module.Run, "remux",
                            lambda self, *a, **k: calls.append(a[0]))
        state = run_module.Run(script_dir="", ram_root=str(tmp_path / "ram"),
                               skips=None, fragments_file="", whisper={})
        state.improve_main_movie(str(movie))
        assert calls == [str(movie)]
        assert "Writing it into Matroska: it is MP4" in capsys.readouterr().err


class TestWhatMkvmergeSaysDecides:
    """mkvmerge exits 1 on warnings with a good file written, and 2 on errors
    with whatever it got as far as writing."""

    @pytest.mark.parametrize("remux", [2], indirect=True)
    def test_a_failed_remux_leaves_the_original_alone(self, remux):
        with open(remux["movie"], "rb") as handle:
            assert handle.read() == ORIGINAL
        assert not os.path.exists(remux["base"] + " - old.mkv")
        assert [path for path in remux["scratch"].rglob("*")
                if path.is_file()] == []

    @pytest.mark.parametrize("remux", [1], indirect=True)
    def test_one_with_warnings_is_swapped_in(self, remux):
        with open(remux["movie"], "rb") as handle:
            assert handle.read() == REMUXED
        with open(remux["base"] + " - old.mkv", "rb") as handle:
            assert handle.read() == ORIGINAL


class TestASwapThatFails:
    """A copy out of the scratch that fails leaves the film as it was, and
    says so rather than "Improved copy written"."""

    @pytest.fixture
    def full_disk(self, monkeypatch):
        import shutil

        def cross_device(*_a, **_k):
            raise OSError(errno.EXDEV, "Invalid cross-device link")

        def full(*_a, **_k):
            raise OSError(errno.ENOSPC, "No space left on device")

        real = os.rename

        def rename(source, target):
            if "scratch" in str(source):
                cross_device()
            return real(source, target)

        monkeypatch.setattr(os, "rename", rename)
        monkeypatch.setattr(shutil, "copy2", full)

    def test_the_original_is_untouched(self, full_disk, request, capsys):
        remux = request.getfixturevalue("remux")
        with open(remux["movie"], "rb") as handle:
            assert handle.read() == ORIGINAL
        assert not os.path.exists(remux["base"] + " - old.mkv")
        err = capsys.readouterr().err
        assert "could not be put in place" in err
        assert "Improved copy written" not in err

    @pytest.mark.parametrize("remux", [-9], indirect=True)
    def test_a_mkvmerge_killed_by_a_signal_is_not_swapped_in(self, remux):
        with open(remux["movie"], "rb") as handle:
            assert handle.read() == ORIGINAL
        assert not os.path.exists(remux["base"] + " - old.mkv")


class TestTheSwapFromATmpfsScratch:
    """The scratch is a tmpfs and the library is on disk, so putting the
    remux in place is a move across file systems, which a rename refuses."""

    def test_the_remux_is_copied_into_place_and_the_scratch_let_go(
            self, tmp_path, monkeypatch):
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        library = tmp_path / "library"
        library.mkdir()
        source = scratch / "Film (2020).mkv"
        source.write_bytes(REMUXED)

        def across(move):
            def moved(src, dst, **kwargs):
                if os.path.dirname(src) != os.path.dirname(dst):
                    raise OSError(errno.EXDEV, "Invalid cross-device link")
                return move(src, dst, **kwargs)
            return moved

        monkeypatch.setattr(os, "replace", across(os.replace))
        monkeypatch.setattr(os, "rename", across(os.rename))

        rules._rename_quiet(str(source), str(library / "Film (2020).mkv"))

        assert (library / "Film (2020).mkv").read_bytes() == REMUXED
        assert os.listdir(library) == ["Film (2020).mkv"]
        assert os.listdir(scratch) == []


class TestWhatSurvives:
    """The keep-lists, which is where every rule lands."""

    def test_the_audio_keep_list(self, remux):
        """1 is the mono FLAC kept by its exception; 7 and 8 are commentaries -
        8 in Dutch, which the excessive-language rule would drop were
        commentaries not exempt; 9 is an isolated score, which is not a second
        soundtrack; 10 is the ladder winner for English."""
        assert _after(remux["argv"], "-a") == "1,7,8,9,10"

    def test_the_subtitle_keep_list(self, remux):
        """The German image subtitle goes; the English text one stays, and so
        does the commentary transcript a previous improvement appended."""
        assert _after(remux["argv"], "-s") == "6,11"

    def test_the_track_order_puts_the_opus_in_its_losslesss_slot(self, remux):
        """Moves the commentary audio below the other audio, and appends the
        two new commentary subtitles at the very end."""
        assert _after(remux["argv"], "--track-order") == \
            "1:0,0:1,0:6,0:9,0:10,0:7,0:8,0:11,2:0,3:0"


class TestTheCommentaryTranscripts:

    def test_one_the_file_does_not_carry_is_appended(self, remux):
        assert remux["base"] + " 8 Commentary Dutch.nl.srt" in remux["argv"]

    def test_one_already_a_subtitle_track_is_not_appended_again(self, remux):
        """Track 11 is that transcript, as a previous improvement left it -
        same name, same language. Appending it again would pile an identical
        track on, with one more on every later run."""
        assert remux["base"] + " 7 Commentary by Director.srt" \
            not in remux["argv"]

    def test_each_carries_its_own_language_and_a_title_that_says_which(
            self, remux):
        """A commentary with more than one transcript has the language spelled
        out in the titles, so the two are told apart in the player."""
        assert _block_before(
            remux["argv"], remux["base"] + " 8 Commentary Dutch.nl.srt") == [
            "--language", "0:nl", "--track-name", "0:Commentary Dutch (NL)",
            "--commentary-flag", "0:1", "--default-track-flag", "0:0"]
        assert _block_before(
            remux["argv"], remux["base"] + " 8 Commentary Dutch.en.srt") == [
            "--language", "0:en", "--track-name", "0:Commentary Dutch (EN)",
            "--commentary-flag", "0:1", "--default-track-flag", "0:0"]

    def test_an_append_is_said_on_the_title_and_the_file(self, capsys, remux):
        err = capsys.readouterr().err
        assert ("  Appending the commentary transcript: Commentary Dutch (NL), "
                "Film (2020) 8 Commentary Dutch.nl.srt") in err
        assert ("  Appending the commentary transcript: Commentary Dutch (EN), "
                "Film (2020) 8 Commentary Dutch.en.srt") in err


def _original_flags(argv):
    """Every ``--original-flag`` the remux was given, in order, with the
    input file each one applies to."""
    flags, pending = [], []
    for at, one in enumerate(argv):
        if one == "--original-flag":
            pending.append(argv[at + 1])
        elif os.path.isabs(one):
            flags += [(os.path.basename(one), value) for value in pending]
            pending = []
    return flags


class TestTheOriginalFlag:
    """With the film's original language known - English here, which the
    fixture has a soundtrack in - each audio and subtitle track has its
    original flag set or cleared; without it the remux says nothing of it."""

    ENGLISH = {"original": "en", "sidecars": (".en.forced.srt",)}

    @pytest.mark.parametrize("remux", [ENGLISH], indirect=True)
    def test_the_film_s_own_tracks_are_set_or_cleared(self, remux):
        """Track 1 is an English soundtrack, 6 the English subtitle and 10
        the Atmos soundtrack; 7 and 8 are commentaries, 9 the score and 11
        a commentary subtitle."""
        film = [value for name, value in _original_flags(remux["argv"])
                if name == "Film (2020).mkv"]
        assert film == ["1:1", "6:1", "7:0", "8:0", "9:0", "10:1", "11:0"]

    @pytest.mark.parametrize("remux", [ENGLISH], indirect=True)
    def test_the_swapped_soundtrack_keeps_it(self, remux):
        assert (os.path.basename(remux["opus"]), "0:1") \
            in _original_flags(remux["argv"])

    @pytest.mark.parametrize("remux", [ENGLISH], indirect=True)
    def test_a_forced_sidecar_and_the_transcripts_are_not_the_original(
            self, remux):
        flags = dict(_original_flags(remux["argv"]))
        assert flags["Film (2020).en.forced.srt"] == "0:0"
        assert flags["Film (2020) 8 Commentary Dutch.en.srt"] == "0:0"
        assert flags["Film (2020) 8 Commentary Dutch.nl.srt"] == "0:0"

    def test_unknown_it_is_not_given_at_all(self, remux):
        assert "--original-flag" not in remux["argv"]


class TestTheDownloadedSubtitles:
    """The good ``<movie>.xx.srt`` sidecars, muxed in where the film has no
    plain text subtitle of that language."""

    SIDECARS = {"sidecars": (".nl.srt", ".en.srt", ".fr.srt")}

    @pytest.mark.parametrize("remux", [SIDECARS], indirect=True)
    def test_one_in_a_language_the_film_has_no_text_track_of_is_muxed(
            self, remux):
        srt = remux["base"] + ".nl.srt"
        assert srt in remux["argv"]
        at = remux["argv"].index(srt)
        assert remux["argv"][at - 5:at] == [
            "--language", "0:nl", "--default-track-flag", "0:0",
            "--no-chapters"]

    ROLES = {"sidecars": (".nl.forced.srt", ".nl.sdh.srt", ".en.forced.srt")}

    @pytest.mark.parametrize("remux", [ROLES], indirect=True)
    def test_a_forced_sidecar_is_muxed_flagged_forced(self, remux):
        srt = remux["base"] + ".nl.forced.srt"
        at = remux["argv"].index(srt)
        assert remux["argv"][at - 9:at] == [
            "--language", "0:nl", "--default-track-flag", "0:0",
            "--track-name", "0:Forced", "--forced-display-flag", "0:1",
            "--no-chapters"]

    @pytest.mark.parametrize("remux", [ROLES], indirect=True)
    def test_an_sdh_sidecar_is_muxed_flagged_for_the_hearing_impaired(
            self, remux):
        srt = remux["base"] + ".nl.sdh.srt"
        at = remux["argv"].index(srt)
        assert remux["argv"][at - 5:at] == [
            "--track-name", "0:SDH", "--hearing-impaired-flag", "0:1",
            "--no-chapters"]

    @pytest.mark.parametrize("remux", [ROLES], indirect=True)
    def test_a_forced_one_beside_a_plain_text_track_still_goes_in(
            self, remux):
        """Track 6 is a plain English text subtitle, not a forced one."""
        assert remux["base"] + ".en.forced.srt" in remux["argv"]

    @pytest.mark.parametrize("remux", [SIDECARS], indirect=True)
    def test_one_the_film_already_has_as_plain_text_is_not(self, remux):
        """Track 6 is an English text subtitle."""
        assert remux["base"] + ".en.srt" not in remux["argv"]

    @pytest.mark.parametrize("remux", [SIDECARS], indirect=True)
    def test_a_muxed_sidecar_is_said_on_its_language(self, capsys, remux):
        stem = os.path.basename(remux["base"])
        err = capsys.readouterr().err
        assert ("  Muxing the Dutch subtitle sidecar: " + stem + ".nl.srt") \
            in err
        assert ("  Muxing the French subtitle sidecar: " + stem + ".fr.srt") \
            in err
        assert "Muxing the English" not in err

    @pytest.mark.parametrize("remux", [SIDECARS], indirect=True)
    def test_they_go_before_the_commentary_subtitles(self, remux):
        """File 2 is the Dutch sidecar and 3 the French, both just before
        track 11 - the commentary subtitle - and the transcripts after it."""
        assert _after(remux["argv"], "--track-order") == \
            "1:0,0:1,0:6,0:9,0:10,0:7,0:8,2:0,3:0,0:11,4:0,5:0"

    @pytest.mark.parametrize("remux", [SIDECARS], indirect=True)
    def test_the_sidecars_stay_beside_the_film(self, remux):
        for name in self.SIDECARS["sidecars"]:
            assert os.path.isfile(remux["base"] + name)

    def test_with_no_commentary_subtitle_they_follow_the_last_subtitle(
            self):
        """And a commentary audio track ahead of the main one moves below
        it, past the subtitle that sat between them."""
        tracks = [trackmodel.Track(id=str(id), type=kind, codec=codec,
                                   name=name, commentary=commentary)
                  for id, kind, codec, name, commentary in [
                      (0, "video", "V_MPEGH/ISO/HEVC", "", "false"),
                      (1, "audio", "A_AC3", "Director", "true"),
                      (2, "subtitles", "S_TEXT/UTF8", "English", "false"),
                      (3, "audio", "A_EAC3", "Main", "false")]]
        placed = [(track, "0:" + track.id) for track in tracks]
        placed = run_module._commentary_audio_last(placed)
        placed = run_module._insert_before_commentary_subtitles(
            placed, [(None, "9:0")])
        assert [slot for _track, slot in placed] == \
            ["0:0", "0:2", "9:0", "0:3", "0:1"]

    def _track(self, **fields):
        base = {"id": "0", "type": "subtitles", "codec": "S_TEXT/UTF8",
                "language": "eng", "name": "", "commentary": "false",
                "forced": "false", "hearing_impaired": "false"}
        base.update(fields)
        return trackmodel.Track(**base)

    @pytest.mark.parametrize("fields", [
        {"codec": "S_HDMV/PGS"},
        {"forced": "true"},
        {"hearing_impaired": "true"},
        {"commentary": "true"},
        {"name": "English SDH"},
        {"name": "English (Forced)"},
        {"name": "Commentary"},
        {"language": "ger"},
    ])
    def test_these_do_not_stop_a_sidecar(self, fields):
        assert not rules._is_text_subtitle_of(self._track(**fields), "en", "full")

    @pytest.mark.parametrize("fields", [
        {},
        {"language": "en"},
        {"codec": "S_TEXT/ASS", "name": "English"},
    ])
    def test_a_plain_text_subtitle_does(self, fields):
        assert rules._is_text_subtitle_of(self._track(**fields), "en", "full")

    def test_one_the_improvement_drops_does_not(self):
        track = self._track()
        track.action = "drop"
        assert not rules._is_text_subtitle_of(track, "en", "full")

    def test_an_empty_sidecar_is_not_muxed(self, tmp_path):
        base = str(tmp_path / "Film (2020)")
        open(base + ".nl.srt", "w").close()
        assert rules.gather_downloaded_subtitles(base, [],
                                                 say=lambda _l: None) == []


class TestTheScratchSize:
    """A remux holds a whole copy of the film in its scratch, and Dolby Vision
    work holds the prepared video stream beside it."""

    @pytest.mark.parametrize("film,video_work,stream,expected", [
        (1000, False, "", "1000"),
        (1000, False, "400", "1000"),
        (1000, True, "400", "1400"),
        (1000, True, "", "2000"),
        (1000, True, "1.2 GiB", "2000"),
        (0, True, "400", ""),
        (0, False, "", ""),
    ])
    def test_it_is_asked_for(self, film, video_work, stream, expected):
        assert run_module._scratch_need(film, video_work, stream) == expected


class TestTheEXRung:
    """Dolby Surround EX, read off the mediainfo pass and taken to the ladder."""

    def _tracks(self, rows):
        found = []
        for id, codec, channels, name, ex in rows:
            track = trackmodel.Track(id=str(id), type="audio", codec=codec,
                                     channels=channels, language="eng", name=name,
                                     commentary="false", default="false")
            track.ex = ex
            found.append(track)
        return found

    def test_it_beats_the_5_1_it_is_encoded_as(self):
        tracks = self._tracks([(0, "A_AC3", "6", "AC-3 5.1", ""),
                               (1, "A_AC3", "6", "AC-3 5.1-EX", "1")])
        assert rules.apply_surround_ladder(tracks) == [(0, 1)]
        assert [track.action for track in tracks] == ["drop", "keep"]

    def test_and_loses_to_a_discrete_7_1(self):
        tracks = self._tracks([(0, "A_AC3", "6", "AC-3 5.1-EX", "1"),
                               (1, "A_EAC3", "8", "E-AC-3 7.1", "")])
        assert rules.apply_surround_ladder(tracks) == [(0, 1)]
        assert [track.action for track in tracks] == ["drop", "keep"]

    def test_the_flag_is_read_off_the_settings_mode(self, tmp_path,
                                                    monkeypatch):
        """Which is where mediainfo writes it, and what tells an EX track from
        the plain "Dolby Surround" every commentary track carries."""
        import json

        document = {"media": {"track": [
            {"@type": "Video"},
            {"@type": "Audio", "Format_Settings_Mode": "Dolby Surround EX"},
            {"@type": "Audio", "Format_Settings_Mode": "Dolby Surround"},
        ]}}

        class Done:
            returncode = 0
            stdout = json.dumps(document).encode("utf-8")

        monkeypatch.setattr(rules.subprocess, "run", lambda *a, **k: Done())
        tracks = self._tracks([(0, "A_AC3", "6", "AC-3 5.1", ""),
                               (1, "A_AC3", "2", "Commentary", "")])
        rules._object_flags("film.mkv", tracks)
        assert [track.ex for track in tracks] == ["1", ""]


class TestWhatCountsAsAlreadyThere:
    """Which of a film's commentaries the file already carries as a subtitle
    track. The ones it has are left alone and the ones it is missing are
    appended beside them, however the two were named."""

    def _film(self, tmp_path, audio, subtitles):
        """A film whose every commentary has a transcript on disk, and which
        already carries the named subtitle tracks. What comes back is the title
        each appended transcript would be given."""
        folder = tmp_path / "Film (2020)"
        folder.mkdir(exist_ok=True)
        base = str(folder / "Film (2020)")
        tracks = []
        for id, name in audio:
            tracks.append(trackmodel.Track(
                id=str(id), type="audio", codec="A_AC3", channels="2",
                language="eng", name=name, commentary="true",
                default="false", forced="false"))
            open("%s %s %s.en.srt" % (base, id, name), "w").close()
        for entry in subtitles:
            id, name = entry[0], entry[1]
            codec = entry[2] if len(entry) > 2 else "S_TEXT/UTF8"
            tracks.append(trackmodel.Track(
                id=str(id), type="subtitles", codec=codec, channels="null",
                language="eng", name=name, commentary="true",
                default="false", forced="false"))
        return [title for _srt, _language, title
                in rules.gather_commentary_transcripts(base, tracks)]

    def test_the_missing_ones_are_appended_beside_the_one_already_there(
            self, tmp_path):
        assert self._film(
            tmp_path,
            [(1, "Commentary by Director"), (2, "Commentary by Cast"),
             (3, "Commentary by Crew")],
            [(4, "Commentary by Cast")]) == \
            ["Commentary by Director", "Commentary by Crew"]

    def test_the_same_name_is_the_same_commentary(self, tmp_path):
        assert self._film(tmp_path, [(1, "Commentary by Director")],
                          [(2, "Commentary by Director")]) == []

    def test_a_cut_name_is_too_while_it_still_says_which(self, tmp_path):
        """The file name a muxed title was taken from is cut to fit the
        filesystem, so the title in the film can be the shorter of the two."""
        assert self._film(tmp_path, [(1, "Commentary by Director and Cast")],
                          [(2, "Commentary by Director an")]) == []

    def test_and_the_cut_may_be_on_either_side(self, tmp_path):
        """A track whose own name is the shorter one: the film was muxed from a
        file named after something longer than the track is called now."""
        assert self._film(tmp_path, [(1, "Commentary by Director")],
                          [(2, "Commentary by Director and Cast")]) == []

    def test_a_stub_that_fits_more_than_one_of_them_is_no_answer(self,
                                                                 tmp_path):
        """Cut back that far the title says only that the film has a
        commentary, not which of the two - so both are appended, under their
        whole names."""
        assert self._film(
            tmp_path, [(1, "Commentary track one"), (2, "Commentary track two")],
            [(3, "Commentary track")]) == \
            ["Commentary track one", "Commentary track two"]

    def test_a_number_the_cut_kept_says_which_as_surely_as_a_name(self,
                                                                   tmp_path):
        """A film whose commentaries are numbered rather than named: the number
        is the whole of what tells them apart, and it is there."""
        assert self._film(tmp_path, [(1, "Commentary 1"), (2, "Commentary 2")],
                          [(3, "Commentary 2")]) == ["Commentary 1"]

    def test_and_one_the_cut_took_off_says_nothing(self, tmp_path):
        """Cut back to the bare word the title fits both of them, so both are
        appended - under the names that tell them apart."""
        assert self._film(tmp_path, [(1, "Commentary 1"), (2, "Commentary 2")],
                          [(3, "Commentary")]) == \
            ["Commentary 1", "Commentary 2"]

    def test_the_bare_word_does_say_which_in_a_film_that_has_one(self,
                                                                 tmp_path):
        """There being no other commentary it could be of."""
        assert self._film(tmp_path, [(1, "Commentary by Director")],
                          [(2, "Commentary")]) == []

    def test_a_title_naming_no_commentary_of_the_film_matches_none(self,
                                                                   tmp_path):
        assert self._film(tmp_path, [(1, "Commentary by Director")],
                          [(2, "Commentary 2")]) == ["Commentary by Director"]

    def test_a_nameless_commentary_is_matched_one_for_one(self, tmp_path):
        """Nothing tells two of them apart by name, so what the file has stands
        for one of them and the rest are still missing."""
        assert self._film(tmp_path,
                          [(1, "Commentary"), (2, "Commentary"),
                           (3, "Commentary")],
                          [(4, "Commentary")]) == ["Commentary", "Commentary"]

    def test_and_is_not_spent_on_a_commentary_that_has_a_name(self, tmp_path):
        """The named one is appended on its own account, and the nameless one
        still has the file's nameless subtitle track to stand for it."""
        assert self._film(tmp_path,
                          [(1, "Commentary"), (2, "Commentary by Director")],
                          [(3, "Commentary")]) == ["Commentary by Director"]

    def test_a_nameless_commentary_is_matched_by_nothing(self):
        """A transcript with no name says of which commentary it is of nothing,
        so it is never taken for one of the film's named commentaries - the
        other side being empty is the same: a name to compare against is what a
        match is made of."""
        named = ["Commentary by Director"]
        assert rules._same_commentary("", "Commentary by Director", named) \
            is False
        assert rules._same_commentary("Commentary by Director", "", named) \
            is False

    def test_an_image_subtitle_named_like_one_is_not_a_transcript(self,
                                                                  tmp_path):
        """A disc's own "Commentary #1" subtitle is a picture of the film's
        subtitles, not a transcript, however it is named and flagged."""
        assert self._film(tmp_path, [(1, "Commentary by Director")],
                          [(2, "Commentary by Director", "S_HDMV/PGS")]) == \
            ["Commentary by Director"]

    def test_a_subtitle_of_another_language_is_not_one_either(self, tmp_path):
        folder = tmp_path / "Film (2020)"
        folder.mkdir()
        base = str(folder / "Film (2020)")
        open(base + " 1 Commentary by Director.en.srt", "w").close()
        tracks = [
            trackmodel.Track(id="1", type="audio", codec="A_AC3", channels="2",
                             language="eng", name="Commentary by Director",
                             commentary="true", default="false", forced="false"),
            trackmodel.Track(id="2", type="subtitles", codec="S_TEXT/UTF8",
                             channels="null", language="ger",
                             name="Commentary by Director", commentary="true",
                             default="false", forced="false")]
        assert [title for _srt, _language, title
                in rules.gather_commentary_transcripts(base, tracks)] == \
            ["Commentary by Director"]


class TestATranscriptCutForLength:
    """A track name too long for the filesystem is cut, and the place it is cut
    at moves with everything else in the path. The lookup is by the film and the
    track number, which no cut may reach, so the transcript is found either
    way - and a run that could not find it would leave the transcripts out of
    the improved copy and transcribe them all over again."""

    def _film(self, tmp_path, track_id, name, written):
        folder = tmp_path / "Film (2020)"
        folder.mkdir()
        base = str(folder / "Film (2020)")
        open(written, "w").close()
        track = trackmodel.Track(id=track_id, type="audio", codec="A_AC3",
                                 channels="2", language="eng", name=name,
                                 commentary="true")
        return rules.gather_commentary_transcripts(base, [track])

    def test_one_cut_at_another_place_is_still_this_track_s(self, tmp_path):
        from medialib.lib import commentarytranscription
        name = "Commentary by " + "Someone " * 40
        base = str(tmp_path / "Film (2020)" / "Film (2020)")
        stem = commentarytranscription.commentary_stem(base, 3, name)
        written = stem[:-12] + ".en.srt"
        assert self._film(tmp_path, "3", name, written) == \
            [(written, "en", name)]

    def test_two_copies_of_one_transcript_are_appended_once(self, tmp_path):
        """What an interrupted run leaves behind: the same track transcribed a
        second time under the cut its film's longer name gave it. Appending
        both would put the same subtitle track in the film twice, so the
        longest name - the one that lost the least to the cut - is the one
        taken."""
        from medialib.lib import commentarytranscription
        name = "Commentary by " + "Someone " * 40
        base = str(tmp_path / "Film (2020)" / "Film (2020)")
        stem = commentarytranscription.commentary_stem(base, 3, name)
        (tmp_path / "Film (2020)").mkdir()
        for path in (stem + ".en.srt", stem[:-12] + ".en.srt"):
            open(path, "w").close()
        track = trackmodel.Track(id="3", type="audio", codec="A_AC3", channels="2",
                                 language="eng", name=name, commentary="true")
        assert rules.gather_commentary_transcripts(base, [track]) == \
            [(stem + ".en.srt", "en", name)]

    def test_and_one_of_another_track_is_not(self, tmp_path):
        """The number is what says which of a film's commentaries a file is
        of, and it is never cut into."""
        name = "Commentary by Director"
        base = str(tmp_path / "Film (2020)" / "Film (2020)")
        written = base + " 4 Commentary by Director.en.srt"
        assert self._film(tmp_path, "3", name, written) == []


class TestIdempotency:

    def test_a_folder_that_already_has_an_old_copy_is_said(self, remux,
                                                           monkeypatch,
                                                           capsys):
        """The fixture's run is the first one: this walk is the second, a
        no-op - and a no-op that is said, on the backup that is one on. A
        rerun changes nothing, so the no-op is a -v line, not a result."""
        before = len(remux["calls"])
        said = []
        monkeypatch.setattr(runlog, "detail", said.append)
        run_module.improve_main_movies(remux["state"], remux["root"])
        assert len(remux["calls"]) == before
        assert ("Already improved, left as it is: " + remux["movie"] +
                " - the (old) copy beside it") in said
        assert remux["movie"] not in capsys.readouterr().err

    def test_one_done_by_the_tag_the_backup_sweep_wrote_is_said_the_same(
            self, tmp_path, monkeypatch):
        folder = tmp_path / "Film (2020)"
        folder.mkdir()
        movie = str(folder / "Film (2020).mkv")
        open(movie, "w").close()
        monkeypatch.setattr(run_module.convertphase, "kept_original",
                            lambda m: "")
        monkeypatch.setattr(run_module.convertphase, "has_ingested_tag",
                            lambda m: True)
        said = []
        assert run_module.main_movies(str(tmp_path), say=said.append) == []
        assert said == ["Already improved, left as it is: " + movie +
                        " - the ingested tag in the (old) copy's place"]
        # And a walk without a say stays the whole list: the lanes
        # and the carry-over read it for what it holds, not for its skips.
        assert run_module.main_movies(str(tmp_path)) == []


class TestTheLanguageRuleSaid:
    """The language rule's per-track consequence, said under the film's own
    heading on the rule's own figures - the remux fixture's film drops a
    German soundtrack and a German picture subtitle, and keeps a Dutch
    commentary the rule does not reach."""

    def test_a_track_dropped_for_its_language_is_said(self, capsys, remux):
        err = capsys.readouterr().err
        assert ("  Dropping audio track 2 (AC3 German, ger): its language is "
                "not the first audio track's (eng) or a kept one (en)") in err

    def test_so_is_an_image_subtitle_the_rule_drops(self, capsys, remux):
        err = capsys.readouterr().err
        assert ("  Dropping image subtitle track 5 (PGS German, ger): its "
                "language is not the first audio track's (eng) or a kept one "
                "(en)") in err

    def test_a_commentary_the_rule_does_not_reach_is_said_kept(
            self, capsys, remux):
        err = capsys.readouterr().err
        assert ("  Keeping audio track 8 (Commentary Dutch, nld): a "
                "commentary is exempt from the language rule - its language "
                "is not the first audio track's (eng) or a kept one (en)") \
            in err

    def test_and_a_score_the_rule_has_no_figure_for_is_said_on_nothing(
            self, capsys, remux):
        """The isolated score is kept without the rule being taken on a
        figure, so no line of the rule names it."""
        err = capsys.readouterr().err
        assert "track 9" not in err.split("Surround ladder")[0]


class TestWhatAFilmSays:
    """The heading is held back until there is something to put under it."""

    @pytest.fixture
    def improve(self, tmp_path, monkeypatch):
        def run(tracks, level_line="", cover_line=""):
            movie = str(tmp_path / "Film (2020).mkv")
            with open(movie, "wb") as handle:
                handle.write(rules.MATROSKA_MAGIC)
            monkeypatch.setattr(rules, "_identify", lambda path: tracks)
            monkeypatch.setattr(rules, "_object_flags", lambda *a: None)
            monkeypatch.setattr(run_module.dolbyvision, "read_video_info",
                                lambda path, **_: {"PROFILE": "", "SETTINGS": "",
                                              "HDR": "", "TRANSFER": "",
                                              "FPS_SPEC": "",
                                              "STREAM_SIZE": ""})

            def level(path, log, **_k):
                if level_line:
                    log(level_line)
                return 0
            monkeypatch.setattr(run_module.dolbyvision,
                                "normalise_config_level", level)

            def cover(path, log, **_k):
                if cover_line:
                    log(cover_line)
                return 0
            monkeypatch.setattr(run_module.imageattachments,
                                "drop_image_attachments", cover)
            logs: list = []
            details: list = []
            monkeypatch.setattr(run_module, "log", logs.append)
            monkeypatch.setattr(startup, "log", logs.append)
            monkeypatch.setattr(runlog, "detail", details.append)
            run_module.Run(script_dir="",
                           ram_root=str(tmp_path / "ram")).improve_main_movie(
                               movie)
            return movie, logs, details
        return run

    def _plain(self):
        return [trackmodel.Track(id="0", type="video", codec="V_MPEG4/ISO/AVC"),
                trackmodel.Track(id="1", type="audio", codec="A_AC3", channels="6",
                                 language="eng", name="AC3 5.1",
                                 default="true")]

    def test_keeping_a_language_besides_the_first_track_s_is_said(
            self, improve, monkeypatch):
        monkeypatch.setattr(
            run_module.Run, "film_languages",
            lambda self, movie: run_module.tmdbidentify.FilmLanguages(
                "ja", ("ja", "de")))
        monkeypatch.setattr(run_module.Run, "remux", lambda *a: None)
        tracks = [trackmodel.Track(id="0", type="video", codec="V_MPEG4/ISO/AVC"),
                  trackmodel.Track(id="1", type="audio", codec="A_AC3",
                                   channels="6", language="ger",
                                   language_ietf="de"),
                  trackmodel.Track(id="2", type="audio", codec="A_AC3",
                                   channels="6", language="jpn",
                                   language_ietf="ja"),
                  trackmodel.Track(id="3", type="audio", codec="A_AC3",
                                   channels="6", language="fre",
                                   language_ietf="fr")]
        _movie, logs, _details = improve(tracks)
        assert ("  Keeping the film's original language (ja, per TMDb), the "
                "first audio track's (de, which TMDb lists as spoken in it) "
                "and the kept languages (en)") in logs
        assert [t.action for t in tracks[1:]] == ["keep", "keep", "drop"]

    def test_the_kept_languages_are_the_run_s(self, improve, monkeypatch):
        """The run's kept languages keep what they name: with de in place of
        the default en, the German track is kept and the English one is not,
        and the run says the list it kept by."""
        monkeypatch.setattr(
            run_module.Run, "film_languages",
            lambda self, movie: run_module.tmdbidentify.FilmLanguages(
                "ja", ("ja", "de")))
        monkeypatch.setattr(run_module.Run, "remux", lambda *a: None)
        monkeypatch.setattr(run_module, "Run", functools.partial(
            run_module.Run, keep_languages=("de",)))
        tracks = [trackmodel.Track(id="0", type="video", codec="V_MPEG4/ISO/AVC"),
                  trackmodel.Track(id="1", type="audio", codec="A_AC3",
                                   channels="6", language="ger",
                                   language_ietf="de"),
                  trackmodel.Track(id="2", type="audio", codec="A_AC3",
                                   channels="6", language="jpn",
                                   language_ietf="ja"),
                  trackmodel.Track(id="3", type="audio", codec="A_AC3",
                                   channels="6", language="eng",
                                   language_ietf="en")]
        _movie, logs, _details = improve(tracks)
        assert ("  Keeping the film's original language (ja, per TMDb), the "
                "first audio track's (de, which TMDb lists as spoken in it) "
                "and the kept languages (de)") in logs
        # German is kept whether the setting names it or the film speaks it;
        # English is not.
        assert [t.action for t in tracks[1:]] == ["keep", "keep", "drop"]

    def test_a_track_dropped_for_its_language_is_said_on_the_rule(
            self, improve):
        """No catalogue: the rule keeps the first audio track's language and
        the kept ones, and a track it drops is said on those figures."""
        tracks = [trackmodel.Track(id="0", type="video", codec="V_MPEG4/ISO/AVC"),
                  trackmodel.Track(id="1", type="audio", codec="A_AC3",
                                   channels="6", language="eng", name="AC3 5.1"),
                  trackmodel.Track(id="2", type="audio", codec="A_AC3",
                                   channels="6", language="ger", name="AC3 German")]
        _movie, logs, _details = improve(tracks)
        assert ("  Dropping audio track 2 (AC3 German, ger): its language is "
                "not the first audio track's (eng) or a kept one (en)") in logs

    def test_an_image_subtitle_the_rule_drops_is_said_the_same(self,
                                                               improve):
        tracks = [trackmodel.Track(id="0", type="video", codec="V_MPEG4/ISO/AVC"),
                  trackmodel.Track(id="1", type="audio", codec="A_AC3",
                                   channels="6", language="eng", name="AC3 5.1"),
                  trackmodel.Track(id="2", type="subtitles", codec="S_HDMV/PGS",
                                   language="ger", name="PGS German")]
        _movie, logs, _details = improve(tracks)
        assert ("  Dropping image subtitle track 2 (PGS German, ger): its "
                "language is not the first audio track's (eng) or a kept one "
                "(en)") in logs

    def test_a_commentary_the_rule_does_not_reach_is_said_kept(
            self, improve):
        """A foreign-language commentary is never dropped for its language,
        and the run says so on the figures the rule would have dropped it
        on."""
        tracks = [trackmodel.Track(id="0", type="video", codec="V_MPEG4/ISO/AVC"),
                  trackmodel.Track(id="1", type="audio", codec="A_AC3",
                                   channels="6", language="eng", name="AC3 5.1"),
                  trackmodel.Track(id="2", type="audio", codec="A_AC3",
                                   channels="2", language="nld",
                                   name="Commentary Dutch", commentary="true")]
        _movie, logs, _details = improve(tracks)
        assert tracks[2].action == "keep"
        assert ("  Keeping audio track 2 (Commentary Dutch, nld): a commentary "
                "is exempt from the language rule - its language is not the "
                "first audio track's (eng) or a kept one (en)") in logs
        assert not any("Dropping" in line for line in logs)

    def test_a_language_there_is_nothing_to_judge_is_said_on_nothing(
            self, improve):
        """An isolated score: no linguistic content, kept without the rule
        being taken on a figure, so no figure is said at normal verbosity -
        and -v says the one figure there is."""
        tracks = [trackmodel.Track(id="0", type="video", codec="V_MPEG4/ISO/AVC"),
                  trackmodel.Track(id="1", type="audio", codec="A_AC3",
                                   channels="6", language="eng", name="AC3 5.1"),
                  trackmodel.Track(id="2", type="audio", codec="A_DTS",
                                   channels="5", language="zxx",
                                   name="Isolated Score")]
        _movie, logs, details = improve(tracks)
        assert tracks[2].action == "keep"
        assert not any("Dropping" in line or "exempt" in line
                       for line in logs)
        assert ("  Keeping audio track 2 (Isolated Score, zxx): no language "
                "to judge") in details

    def test_a_drop_is_said_on_the_catalogue_s_figures(self, improve,
                                                       monkeypatch):
        monkeypatch.setattr(
            run_module.Run, "film_languages",
            lambda self, movie: run_module.tmdbidentify.FilmLanguages(
                "ja", ("ja", "de")))
        monkeypatch.setattr(run_module.Run, "remux", lambda *a: None)
        tracks = [trackmodel.Track(id="0", type="video", codec="V_MPEG4/ISO/AVC"),
                  trackmodel.Track(id="1", type="audio", codec="A_AC3",
                                   channels="6", language="ger",
                                   language_ietf="de", name="AC3 German"),
                  trackmodel.Track(id="2", type="audio", codec="A_AC3",
                                   channels="6", language="jpn",
                                   language_ietf="ja", name="FLAC Japanese"),
                  trackmodel.Track(id="3", type="audio", codec="A_AC3",
                                   channels="6", language="fre",
                                   language_ietf="fr", name="AC3 French")]
        _movie, logs, _details = improve(tracks)
        assert ("  Dropping audio track 3 (AC3 French, fre): its language is "
                "not the film's own (ja, per TMDb), the first audio track's "
                "(de) or a kept one (en)") in logs

    def test_the_first_track_s_language_is_off_the_figures_when_not_kept(
            self, improve, monkeypatch):
        """TMDb lists what the film speaks and the first track is not among
        it: the rule keeps the original and the kept languages only, and the
        drop is said on those alone."""
        monkeypatch.setattr(
            run_module.Run, "film_languages",
            lambda self, movie: run_module.tmdbidentify.FilmLanguages(
                "ja", ("de",)))
        monkeypatch.setattr(run_module.Run, "remux", lambda *a: None)
        tracks = [trackmodel.Track(id="0", type="video", codec="V_MPEG4/ISO/AVC"),
                  trackmodel.Track(id="1", type="audio", codec="A_AC3",
                                   channels="6", language="eng",
                                   language_ietf="en", name="AC3 5.1"),
                  trackmodel.Track(id="2", type="audio", codec="A_AC3",
                                   channels="6", language="jpn",
                                   language_ietf="ja", name="FLAC Japanese"),
                  trackmodel.Track(id="3", type="audio", codec="A_AC3",
                                   channels="6", language="ger",
                                   language_ietf="de", name="AC3 German")]
        _movie, logs, _details = improve(tracks)
        assert ("  Keeping the film's original language (ja, per TMDb) and "
                "the kept languages (en), not the first audio track's (en)") \
            in logs
        assert ("  Dropping audio track 3 (AC3 German, ger): its language is "
                "not the film's own (ja, per TMDb) or a kept one (en)") in logs

    def test_the_keeps_are_said_on_the_rule_s_figures(self, improve,
                                                      monkeypatch):
        """The keeps are the ordinary case, so the rule says them under -v
        only, on the same figures it drops on - and says nothing it does not
        judge: the video track and the text subtitle are not in its way."""
        monkeypatch.setattr(run_module, "Run", functools.partial(
            run_module.Run, keep_languages=("en", "de")))
        tracks = [trackmodel.Track(id="0", type="video", codec="V_MPEG4/ISO/AVC"),
                  trackmodel.Track(id="1", type="audio", codec="A_AC3",
                                   channels="6", language="eng", name="AC3 5.1"),
                  trackmodel.Track(id="2", type="audio", codec="A_FLAC",
                                   channels="2", language="ger",
                                   name="FLAC German"),
                  trackmodel.Track(id="3", type="subtitles",
                                   codec="S_HDMV/PGS", language="ger",
                                   name="PGS German"),
                  trackmodel.Track(id="4", type="subtitles",
                                   codec="S_TEXT/UTF8", language="eng",
                                   name="English")]
        movie, logs, details = improve(tracks)
        assert logs == ["No improvements needed: " + movie]
        assert details == [
            "  Keeping audio track 1 (AC3 5.1, eng): the first audio track's "
            "language (eng)",
            "  Keeping audio track 2 (FLAC German, ger): a kept language "
            "(de)",
            "  Keeping image subtitle track 3 (PGS German, ger): a kept "
            "language (de)",
        ]

    def test_a_keep_is_said_on_the_catalogue_s_figures(self, improve,
                                                       monkeypatch):
        monkeypatch.setattr(
            run_module.Run, "film_languages",
            lambda self, movie: run_module.tmdbidentify.FilmLanguages(
                "ja", ("ja", "de")))
        tracks = [trackmodel.Track(id="0", type="video", codec="V_MPEG4/ISO/AVC"),
                  trackmodel.Track(id="1", type="audio", codec="A_AC3",
                                   channels="6", language="ger",
                                   language_ietf="de", name="AC3 German"),
                  trackmodel.Track(id="2", type="audio", codec="A_AC3",
                                   channels="6", language="jpn",
                                   language_ietf="ja", name="FLAC Japanese")]
        _movie, _logs, details = improve(tracks)
        assert details == [
            "  Keeping audio track 1 (AC3 German, ger): the first audio "
            "track's language (de)",
            "  Keeping audio track 2 (FLAC Japanese, jpn): the film's own "
            "language (ja, per TMDb)",
        ]

    def test_a_film_that_needs_nothing_is_one_line(self, improve):
        movie, logs, _details = improve(self._plain())
        assert logs == ["No improvements needed: " + movie]

    def test_one_with_something_to_say_is_headed_first(self, improve):
        movie, logs, _details = improve(
            self._plain(), "  Corrected the level")
        assert logs == ["Improving main movie: " + movie,
                        "  Corrected the level",
                        "  No improvements needed: " + movie]

    def test_a_cover_is_deleted_without_a_remux(self, improve, monkeypatch):
        """An attached image is a header edit of its own, so a film that needs
        nothing else loses it all the same and is not remuxed for it."""
        remuxed = []
        monkeypatch.setattr(run_module.Run, "remux",
                            lambda self, *a, **k: remuxed.append(a[0]))
        movie, logs, _details = improve(
            self._plain(), cover_line="  Deleted the attached image")
        assert logs == ["Improving main movie: " + movie,
                        "  Deleted the attached image",
                        "  No improvements needed: " + movie]
        assert remuxed == []


class TestFromARealIdentificationDocument:
    """The same decisions, driven from a genuine ``mkvmerge -J`` document rather
    than from a canned track list.

    The shell needed a whole second test file for this, because its parsing was a
    jq filter - a second copy of the truth that the decision tests stubbed away
    with a pass-through `cat`, so the filter's field order, separator and
    null-rendering were never actually run. The port parses with `json`, and what
    is worth keeping from that file is the end-to-end property: the document in,
    the mkvmerge command out.
    """

    @pytest.fixture
    def argv(self, tmp_path, monkeypatch):
        import json
        folder = tmp_path / "Film (2020)"
        folder.mkdir()
        movie = str(folder / "Film (2020).mkv")
        base = str(folder / "Film (2020)")
        open(movie, "w").close()
        ram = str(tmp_path / "ram")
        opus = rules.lossless_path(ram, movie, 0)
        os.makedirs(os.path.dirname(opus))
        open(opus, "w").close()
        for name in (" 7 Commentary by Director.srt",
                     " 8 Commentary Dutch.nl.srt",
                     " 8 Commentary Dutch.en.srt"):
            open(base + name, "w").close()

        document = {"tracks": [
            {"id": id, "type": kind, "properties": _properties(
                codec, channels, language, name, commentary, default)}
            for id, kind, codec, channels, language, name, commentary, default
            in FIXTURE]}

        class Done:
            returncode = 0
            stdout = json.dumps(document).encode()
        monkeypatch.setattr(rules.subprocess, "run", lambda *a, **k: Done())
        monkeypatch.setattr(rules, "_object_flags",
                            lambda path, found: _name_only(found))
        monkeypatch.setattr(run_module.dolbyvision, "read_video_info",
                            lambda path, **_: {"PROFILE": "", "SETTINGS": "",
                                          "HDR": "", "TRANSFER": "",
                                          "FPS_SPEC": "", "STREAM_SIZE": ""})
        monkeypatch.setattr(run_module.dolbyvision, "normalise_config_level",
                            lambda *a, **k: 0)
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        monkeypatch.setattr(run_module.ramscratch, "ram_scratch_dir_for",
                            lambda *a, **k: (str(scratch), False, 0))
        monkeypatch.setattr(run_module.ramscratch, "add_exit_cleanup",
                            lambda paths: None)
        monkeypatch.setattr(run_module.ramscratch, "release_exit_cleanup",
                            lambda paths: None)

        recorded = []

        def stub(args):
            recorded.append(args)
            out = args[args.index("-o") + 1]
            os.makedirs(os.path.dirname(out), exist_ok=True)
            open(out, "w").close()
            return 0, ""
        monkeypatch.setattr(run_module, "_mkvmerge", stub)

        state = run_module.Run(script_dir="", ram_root=ram,
                               skips=None, fragments_file="", whisper={})
        run_module.improve_main_movies(state, str(tmp_path))
        return recorded[0] if recorded else []

    def test_the_same_audio_survives(self, argv):
        assert _after(argv, "-a") == "1,7,8,9,10"

    def test_the_same_subtitles_survive(self, argv):
        assert _after(argv, "-s") == "6,11"

    def test_and_the_same_track_order_comes_out(self, argv):
        assert _after(argv, "--track-order") == \
            "1:0,0:1,0:6,0:9,0:10,0:7,0:8,0:11,2:0,3:0"


def _properties(codec, channels, language, name, commentary, default):
    """One track's properties as mkvmerge writes them - a subtitle carrying no
    channel count at all, rather than a null one."""
    properties = {"codec_id": codec, "language": language, "track_name": name,
                  "flag_commentary": commentary == "true",
                  "default_track": default == "true", "forced_track": False}
    if channels != "null":
        properties["audio_channels"] = int(channels)
    return properties


class TestTheLibraryWalk:
    """Which folders a pass picks a main movie out of.

    Every other case here runs one film, which leaves the walk itself untested:
    the guard that skips bonus folders, the folders there is no telling a feature
    from, and that one film's decision does not leak into the next.
    """

    @pytest.fixture
    def walked(self, tmp_path, monkeypatch):
        """The films the pass actually reached."""
        reached = []
        monkeypatch.setattr(run_module.Run, "improve_main_movie",
                            lambda self, movie: reached.append(movie))
        state = run_module.Run(script_dir="")
        return reached, state, tmp_path

    def test_a_film_folders_single_mkv_is_the_main_movie(self, walked):
        reached, state, root = walked
        (root / "Film (2020)").mkdir()
        open(str(root / "Film (2020)" / "Film (2020).mkv"), "w").close()
        run_module.improve_main_movies(state, str(root))
        assert reached == [str(root / "Film (2020)" / "Film (2020).mkv")]

    @pytest.mark.parametrize("category",
                             [name for name, _k in rules.BONUS_CATEGORIES]
                             + ["Featurettes"])
    def test_a_bonus_folder_is_skipped(self, walked, category):
        """An extra is not a main movie. Asserted against the live table: a
        category added to it that the guard does not cover would have its extras
        remuxed as if each were a feature film."""
        reached, state, root = walked
        folder = root / "Film (2020)" / category
        folder.mkdir(parents=True)
        open(str(folder / "A trailer.mkv"), "w").close()
        run_module.improve_main_movies(state, str(root))
        assert str(folder / "A trailer.mkv") not in reached

    def test_a_folder_with_several_mkvs_is_ambiguous_and_skipped(self, walked):
        """There is no telling which one is the feature."""
        reached, state, root = walked
        folder = root / "Film (2020)"
        folder.mkdir()
        open(str(folder / "Part One.mkv"), "w").close()
        open(str(folder / "Part Two.mkv"), "w").close()
        run_module.improve_main_movies(state, str(root))
        assert reached == []

    def test_a_folder_with_no_mkv_at_all_is_skipped(self, walked):
        reached, state, root = walked
        (root / "Film (2020)").mkdir()
        open(str(root / "Film (2020)" / "notes.txt"), "w").close()
        run_module.improve_main_movies(state, str(root))
        assert reached == []

    def test_an_already_improved_folder_is_skipped(self, walked):
        """The "(old)" sibling is what makes a second pass a no-op."""
        reached, state, root = walked
        folder = root / "Film (2020)"
        folder.mkdir()
        open(str(folder / "Film (2020).mkv"), "w").close()
        open(str(folder / "Film (2020) (old).mkv"), "w").close()
        run_module.improve_main_movies(state, str(root))
        assert reached == []

    def test_an_improved_film_tagged_afterwards_is_still_skipped(self, walked):
        """Tagging is the last phase, so an earlier run's "(old)" copy kept the
        untagged name while the film beside it now carries the id."""
        reached, state, root = walked
        folder = root / "Film (2020) {imdb-tt0120737}"
        folder.mkdir()
        open(str(folder / "Film (2020) {imdb-tt0120737}.mkv"), "w").close()
        open(str(folder / "Film (2020) (old).mkv"), "w").close()
        run_module.improve_main_movies(state, str(root))
        assert reached == []

    def test_the_old_copy_does_not_itself_count_as_a_second_mkv(self, walked):
        """Or a folder holding one would read as ambiguous rather than as
        finished."""
        reached, state, root = walked
        folder = root / "Film (2020)"
        folder.mkdir()
        open(str(folder / "Film (2020).mkv"), "w").close()
        open(str(folder / "Something (old).mkv"), "w").close()
        run_module.improve_main_movies(state, str(root))
        assert reached == [str(folder / "Film (2020).mkv")]

    def test_every_tagged_edition_of_one_film_is_improved(self, walked):
        """Several files, one film: each edition is its own container with its
        own tracks, and the tags are what say they belong together."""
        reached, state, root = walked
        folder = root / "The Movie (1999) {imdb-tt0000001}"
        folder.mkdir()
        for edition in ("Colorized", "Original Mono Track"):
            open(str(folder / ("The Movie (1999) {imdb-tt0000001} {edition-%s}.mkv"
                               % edition)), "w").close()
        run_module.improve_main_movies(state, str(root))
        assert len(reached) == 2

    def test_the_parts_of_a_split_film_are_each_improved(self, walked):
        reached, state, root = walked
        folder = root / "The Movie (1968)"
        folder.mkdir()
        for part in ("Part1", "Part2"):
            open(str(folder / ("The Movie (1968) %s.mkv" % part)), "w").close()
        run_module.improve_main_movies(state, str(root))
        assert len(reached) == 2

    def test_versions_not_yet_tagged_are_still_ambiguous(self, walked):
        """Tagging is the last phase, so the run that writes the editions is the
        run after the one that finds them - until then there is no telling a
        second version from a second feature."""
        reached, state, root = walked
        folder = root / "The Movie (1999)"
        folder.mkdir()
        open(str(folder / "The Movie (1999) colorized.mkv"), "w").close()
        open(str(folder / "The Movie (1999) (Reissue).mkv"), "w").close()
        run_module.improve_main_movies(state, str(root))
        assert reached == []

    def test_an_edition_improved_before_the_tagging_is_not_improved_again(
            self, walked):
        """Its kept copy is the one file tagging leaves alone, so it is matched
        by the name it would be given rather than the name it has."""
        reached, state, root = walked
        folder = root / "The Movie (1999) {imdb-tt0000001}"
        folder.mkdir()
        open(str(folder / "The Movie (1999) {imdb-tt0000001} "
                          "{edition-Colorized}.mkv"), "w").close()
        open(str(folder / "The Movie (1999) colorized (old).mkv"), "w").close()
        run_module.improve_main_movies(state, str(root))
        assert reached == []

    def test_a_stray_kept_copy_does_not_mark_the_film_as_improved(self, walked):
        reached, state, root = walked
        folder = root / "Film (2020) {imdb-tt0120737}"
        folder.mkdir()
        movie = folder / "Film (2020) {imdb-tt0120737}.mkv"
        open(str(movie), "w").close()
        open(str(folder / "Something Else (old).mkv"), "w").close()
        run_module.improve_main_movies(state, str(root))
        assert reached == [str(movie)]

    def test_several_films_are_all_reached_in_one_pass(self, walked):
        reached, state, root = walked
        for title in ("Film A (2019)", "Film B (2020)", "Film C (2021)"):
            (root / title).mkdir()
            open(str(root / title / (title + ".mkv")), "w").close()
        run_module.improve_main_movies(state, str(root))
        assert len(reached) == 3

    def test_a_box_set_is_walked_to_its_depth(self, walked):
        reached, state, root = walked
        folder = root / "Box Set" / "Film (1999)"
        folder.mkdir(parents=True)
        open(str(folder / "Film (1999).mkv"), "w").close()
        run_module.improve_main_movies(state, str(root))
        assert reached == [str(folder / "Film (1999).mkv")]

