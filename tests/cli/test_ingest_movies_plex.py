"""The Plex comparison: each film found in the library by its id (or by its
title and year), its library copies printed, and the verdict said - and -p,
which is that phase and nothing else.

The server and the files are stood in for: what the comparison weighs is
pinned in tests/lib/test_plexcompare.py."""

from __future__ import annotations

import pytest

from medialib.cli import ingest_movies_plex as phase
from medialib.cli import ingest_movies_run as run
from medialib.lib import plexcompare, plexserver
from medialib.lib.filmmatch import Film

pytestmark = pytest.mark.fs


def _film(root, folder: str, stem: str = ""):
    path = root / folder
    path.mkdir(parents=True, exist_ok=True)
    movie = path / ((stem or folder) + ".mkv")
    movie.touch()
    return movie


def _profile(path, width=1920, commentaries=()):
    return plexcompare.Profile(str(path), 6000.0, width, 800, "SDR",
                               (plexcompare.Audio(0, "eng", 6, False, False, ""),),
                               tuple(commentaries), (), 0, False, "")


@pytest.fixture
def library(monkeypatch, tmp_path):
    """A server holding whatever the test puts in ``copies``, and profiles
    read from ``profiles`` by path."""
    held = {"copies": [], "profiles": {}, "fail": None}

    class Server:
        url = "http://plex:32400"
        token = "t"

        def copies(self):
            if held["fail"]:
                raise plexserver.PlexError(held["fail"])
            return held["copies"]

    monkeypatch.setattr(plexserver, "local", Server)
    monkeypatch.setattr(phase.plexcompare, "read_profile",
                        lambda path, edition="": held["profiles"].get(str(path)))
    monkeypatch.setattr(phase.plexcompare, "measure_offset", lambda *a: plexcompare.Offset(
        (1.0, 2.0, 3.0), (0, 0, 0)))
    monkeypatch.setattr(phase.chapterdb, "existing_chapters", lambda path: None)
    return held


def _compare(tmp_path, *roots):
    said: list = []
    status = phase.compare_roots([str(root) for root in roots], said.append)
    return status, said


class TestTheVerdicts:

    def test_a_film_not_in_the_library(self, library, tmp_path):
        _film(tmp_path / "in", "Lantern (2007) {imdb-tt0101000}")
        status, said = _compare(tmp_path, tmp_path / "in")
        assert status == 0
        assert "  not in the library (looked for by its id {imdb-tt0101000})" in said
        assert said[-1] == "Plex: 1 not in the library"

    def test_a_mixed_one_is_located_and_listed_again(self, library, tmp_path):
        new = _film(tmp_path / "in", "Lantern (2007) {imdb-tt0101000}")
        old = _film(tmp_path / "lib", "Lantern (2007) {imdb-tt0101000}")
        library["copies"] = [plexserver.Copy(
            "1", Film("Lantern", "2007", tmdb="4242", imdb="tt0101000"),
            "Films", "", (str(old),))]
        library["profiles"] = {
            str(new): _profile(new, width=3840),
            str(old): _profile(old, commentaries=[
                plexcompare.Audio(1, "eng", 2, False, False, "Commentary")])}
        _status, said = _compare(tmp_path, tmp_path / "in")
        assert "    " + str(old) in said
        assert "  MIXED: each has something the other lacks" in said
        assert "    new has the better resolution: 2160p vs 1080p" in said
        assert "    existing has the better commentaries: 1 (Commentary) vs none" in said
        assert "    the same cut, the existing file's tracks +0 ms off" in said
        assert ('    an ingest would carry from it: the commentary "Commentary", '
                "whisper transcribing it") in said
        assert said[-2:] == ["Plex: MIXED, needs a look: " + str(new),
                             "Plex:   the library's: " + str(old)]

    def test_an_untagged_film_is_found_by_title_and_year(self, library, tmp_path):
        new = _film(tmp_path / "in", "Lantern (2007)")
        library["copies"] = [plexserver.Copy(
            "1", Film("Lantern", "2007"), "Films", "", ("/elsewhere/Lantern.mkv",))]
        library["profiles"] = {str(new): _profile(new)}
        _status, said = _compare(tmp_path, tmp_path / "in")
        assert any("found by title and year" in line for line in said)
        assert any("cannot be read from here" in line for line in said)
        assert said[-2:] == ["Plex: not compared: " + str(new),
                             "Plex:   the library's: /elsewhere/Lantern.mkv"]

    def test_the_copy_in_the_films_own_folder_is_not_a_duplicate(
            self, library, tmp_path):
        new = _film(tmp_path / "lib", "Lantern (2007) {imdb-tt0101000}")
        library["copies"] = [plexserver.Copy(
            "1", Film("Lantern", "2007", imdb="tt0101000"), "Films", "", (str(new),))]
        _status, said = _compare(tmp_path, tmp_path / "lib")
        assert said[-1] == "Plex: 1 not in the library"

    @pytest.fixture
    def twice(self, library, tmp_path, monkeypatch):
        """A film with a better picture than the library's copy, which has a
        commentary, and what the offsets between them are."""
        new = _film(tmp_path / "in", "Lantern (2007) {imdb-tt0101000}")
        old = _film(tmp_path / "lib", "Lantern (2007) {imdb-tt0101000}")
        library["copies"] = [plexserver.Copy(
            "1", Film("Lantern", "2007", imdb="tt0101000"), "Films", "",
            (str(old),))]
        library["profiles"] = {
            str(new): _profile(new, width=3840),
            str(old): _profile(old, commentaries=[
                plexcompare.Audio(1, "eng", 2, False, False, "Commentary")])}

        def said(*ms):
            monkeypatch.setattr(
                phase.plexcompare, "measure_offset", lambda *a: plexcompare.Offset(
                    (600.0, 3000.0, 5400.0), ms))
            return _compare(tmp_path, tmp_path / "in")[1]
        return said

    def test_what_could_not_be_carried_says_why(self, twice):
        said = twice(None, 9000, None)
        assert any(line.startswith("    not in sync: too few stretches of the "
                                   "two soundtracks matched") for line in said)
        assert any(line.startswith('    an ingest would not carry: the '
                                   'commentary "Commentary", whisper '
                                   "transcribing it: the two cannot be put in "
                                   "sync") for line in said)

    def test_one_cut_differently_inside_is_another_version(self, twice):
        said = twice(0, 9000, 9000)
        assert any(line.startswith("    the offset changes along the film")
                   for line in said)
        assert "  " + phase._VERDICTS["different"][0] in said
        assert not any("can go" in line or "would" in line for line in said)

    @pytest.mark.parametrize("ms", [(0, 0, 0), (0, 110, 0)])
    def test_an_edition_the_library_does_not_name_is_the_same_one(
            self, twice, library, ms):
        new, old = library["profiles"]
        library["profiles"][new] = library["profiles"][new]._replace(
            edition="Extended Cut")
        said = twice(*ms)
        assert "  " + phase._VERDICTS["mixed"][0] in said
        assert ("    only one of them names its edition (Extended Cut), and their "
                "soundtracks show one cut") in said

    def test_a_carry_over_made_is_said_rather_than_guessed(
            self, library, tmp_path):
        new = _film(tmp_path / "in", "Lantern (2007) {imdb-tt0101000}")
        old = _film(tmp_path / "lib", "Lantern (2007) {imdb-tt0101000}")
        library["copies"] = [plexserver.Copy(
            "1", Film("Lantern", "2007", imdb="tt0101000"), "Films", "",
            (str(old),))]
        library["profiles"] = {str(new): _profile(new, width=3840),
                               str(old): _profile(old)}
        made = phase.plexcarry.NOTHING._replace(
            library=str(old), timing=plexcompare.Timing(1.5, 1.0),
            carried=("the 12 named chapters, to the new file's time",),
            left=("the better eng soundtrack (7.1 against 5.1): ...",))
        said: list = []
        phase.compare_roots([str(tmp_path / "in")], said.append,
                            carried={phase.folder_key(str(new)): made})
        assert "    the same cut, the existing file's tracks +1500 ms off" in said
        assert ("    carried from it: the 12 named chapters, to the new "
                "file's time") in said
        assert ("    not carried: the better eng soundtrack (7.1 against "
                "5.1): ...") in said

    def test_an_unreachable_server_skips_the_phase(self, library, tmp_path):
        library["fail"] = "connection refused"
        status, said = _compare(tmp_path, tmp_path)
        assert status == 1
        assert said[-1] == ("Plex: SKIPPED, the server could not be asked "
                            "(connection refused) - set plexUrl and plexToken")

    def test_a_wrong_server_match_is_left_out_and_warned_at_the_end(
            self, library, tmp_path):
        new = _film(tmp_path / "in", "Lantern (2007) {imdb-tt0101000}")
        wrong = _film(tmp_path / "lib", "Copper Gate (1971)")
        right = _film(tmp_path / "lib", "Lantern (2007)")
        library["copies"] = [
            plexserver.Copy("1", Film("Lantern", "2007", imdb="tt0101000"),
                            "Films", "", (str(wrong),)),
            plexserver.Copy("2", Film("Lantern", "2007", imdb="tt0101000"),
                            "Films", "", (str(right),))]
        library["profiles"] = {str(new): _profile(new, width=3840),
                               str(right): _profile(right)}
        _status, said = _compare(tmp_path, tmp_path / "in")
        assert any("left out; fix the match on the server" in line
                   for line in said)
        assert any(str(right) in line for line in said)
        assert not any("    " + str(wrong) == line for line in said)
        assert any("1 library match(es) to fix on the server:" in line
                   for line in said)

    def test_a_misfiled_movie_is_found_by_its_path_and_warned(
            self, library, tmp_path):
        new = _film(tmp_path / "in", "Lantern (2007) {imdb-tt0101000}")
        misfiled = _film(tmp_path / "lib", "The Lantern (2007)")
        library["copies"] = [plexserver.Copy(
            "1", Film("Lanterns", "2019", imdb="tt0999999"),
            "Films", "", (str(misfiled),))]
        library["profiles"] = {str(new): _profile(new, width=3840),
                               str(misfiled): _profile(misfiled)}
        _status, said = _compare(tmp_path, tmp_path / "in")
        assert any('under "Lanterns (2019)"' in line for line in said)
        assert any("NEW file is better" in line for line in said)
        assert any("1 library match(es) to fix on the server:" in line
                   for line in said)

    def test_a_film_folder_with_its_original_title_is_kept(
            self, library, tmp_path):
        new = _film(tmp_path / "in", "Spirited Away (2001) {tmdb-129}")
        old = _film(tmp_path / "lib", "Sen to Chihiro no Kamikakushi (2001)")
        library["copies"] = [plexserver.Copy(
            "1", Film("Spirited Away", "2001", tmdb="129",
                      aliases=("Sen to Chihiro no Kamikakushi",)),
            "Films", "", (str(old),))]
        library["profiles"] = {str(new): _profile(new, width=3840),
                               str(old): _profile(old)}
        _status, said = _compare(tmp_path, tmp_path / "in")
        assert not any("left out; fix the match" in line for line in said)
        assert any("NEW file is better" in line for line in said)

    def test_a_moved_movie_file_is_located_and_rescanned(
            self, library, tmp_path, monkeypatch):
        new = _film(tmp_path / "in", "Lantern (2007) {imdb-tt0101000}")
        now = _film(tmp_path / "lib", "Lantern (2007) {imdb-tt0101000}")
        stale = str(tmp_path / "lib" / "Lantern (2007)" / "Lantern.mkv")
        library["copies"] = [plexserver.Copy(
            "1", Film("Lantern", "2007", imdb="tt0101000"),
            "Films", "", (stale,))]
        library["profiles"] = {str(new): _profile(new, width=3840),
                               str(now): _profile(now)}
        asked: list = []

        class Server:
            url = "http://plex:32400"
            token = "t"

            def copies(self):
                return library["copies"]

            def rescan(self, folder):
                asked.append(folder)

        monkeypatch.setattr(plexserver, "local", Server)
        said: list = []
        assert phase.compare_roots([str(tmp_path / "in")], said.append) == 0
        assert any("has not scanned" in line for line in said)
        assert asked == [str(now.parent)]

    def test_a_split_film_folder_is_detected_and_reported(
            self, library, tmp_path):
        new = _film(tmp_path / "in", "Lantern (2007) {imdb-tt0101000}")
        folder = tmp_path / "lib" / "LTN (2007)"
        folder.mkdir(parents=True)
        a = folder / "a.mkv"
        b = folder / "b.mkv"
        a.write_bytes(b"")
        b.write_bytes(b"")
        library["copies"] = [
            plexserver.Copy("1", Film("Lantern", "2007", imdb="tt0101000"),
                            "Films", "", (str(a),)),
            plexserver.Copy("2", Film("Lanterns", "2019", imdb="tt0999999"),
                            "Films", "Director's Cut", (str(b),))]
        library["profiles"] = {str(new): _profile(new, width=3840),
                               str(a): _profile(a),
                               str(b): _profile(b)}
        _status, said = _compare(tmp_path, tmp_path / "in")
        assert any("splits this folder" in line for line in said)
        assert any('under "Lanterns (2019)"' in line for line in said)


class TestTheMode:

    @pytest.fixture
    def stubbed(self, monkeypatch, tmp_path):
        calls: list = []
        monkeypatch.setattr(run.tooldeps, "require_tools", lambda *_a: 0)
        monkeypatch.setattr(run.plexphase, "compare_roots",
                            lambda roots, _log, **_kw: calls.append(roots) or 0)
        return calls

    def test_p_compares_and_does_nothing_else(self, stubbed, tmp_path):
        (tmp_path / "Films").mkdir()
        assert run.main(["-O", "plex", str(tmp_path / "Films")],
                        script_dir=str(tmp_path / "script")) == 0
        assert stubbed == [[str(tmp_path / "Films")]]


