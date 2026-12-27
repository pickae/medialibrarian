"""Extras whose file names say nothing named after what they are -
medialib.cli.ingest_movies_extras. The file probe, the listing and the model
are stood in for."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from medialib.cli import ingest_extras
from medialib.cli import ingest_movies_extras as extrasnames
from medialib.cli import ingest_movies_state as runstate
from medialib.lib import aidiscextras, filmrecord, redo, runcontext, safety
from medialib.lib.discimages import Title

pytestmark = pytest.mark.fs


def _touch(path, content: bytes = b"x") -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(content)
    return str(path)


class _Listing:
    def __init__(self, lines=()):
        self.lines = list(lines)
        self.asked = []

    def extras(self, title, year, kind):
        self.asked.append((title, year, kind))
        return self.lines


def _state(tmp_path, listing=()):
    return runstate.State(script_dir=str(tmp_path / "data"),
                           fragments_file="", skips=safety.RunSkipLog(),
                           disc_listing_site=_Listing(listing))


@pytest.fixture
def film(tmp_path):
    folder = tmp_path / "Films" / "Nightfall Harbour (1987)"
    _touch(folder / "Nightfall Harbour (1987).mkv", b"film" * 100)
    return folder


@pytest.fixture
def lengths(monkeypatch):
    """Each file's length by its name; the film a 1080p one."""
    table: dict = {}

    def probe(path, index=0):
        name = os.path.basename(path)
        return Title(index, source=name, seconds=table.get(name, 0),
                     size=os.path.getsize(path),
                     height=1080 if name.startswith("Nightfall") else 480)

    monkeypatch.setattr(ingest_extras, "probe", probe)
    return table


@pytest.fixture
def model(monkeypatch):
    """The model: answers ``names`` by file name, and says whether it was
    asked, unless ``silent`` (no model under -A)."""
    stand_in = SimpleNamespace(names={}, asked=[], silent=False)

    def name_titles(film, year, kind, disc_names, titles, listing=(),
                    on_answer=None, **_more):
        stand_in.asked.append(sorted(title.source for title in titles))
        if stand_in.silent:
            return {}
        if on_answer:
            on_answer()
        return {title.key: stand_in.names[title.source] for title in titles
                if title.source in stand_in.names}

    monkeypatch.setattr(aidiscextras, "enabled", lambda: True)
    monkeypatch.setattr(aidiscextras, "name_titles", name_titles)
    return stand_in


class TestFinding:
    def test_only_the_names_that_say_nothing_are_found(self, film):
        generic = [_touch(film / "Featurettes" / "title_t03.mkv"),
                   _touch(film / "Extras" / "Nightfall Harbour (1987)_t05.mkv"),
                   _touch(film / "Other" / "VTS_01_1.mkv")]
        _touch(film / "Featurettes" / "Making Waves.mkv")
        found = extrasnames.generic_extras(str(film.parent))
        assert {key: sorted(value) for key, value in found.items()} == {
            str(film): sorted(generic)}

    def test_a_folder_with_no_film_beside_it_holds_no_extras(self, tmp_path):
        root = tmp_path / "Films"
        _touch(root / "Shelf" / "Extras" / "title_t03.mkv")
        assert extrasnames.generic_extras(str(root)) == {}


class TestNaming:
    def test_the_listing_names_a_file_by_its_length(self, tmp_path, film,
                                                    lengths, model):
        extra = _touch(film / "Featurettes" / "title_t03.mkv")
        _touch(film / "Featurettes" / "title_t03.en.srt")
        lengths["title_t03.mkv"] = 302
        state = _state(tmp_path, ['"Making Waves" featurette (5:02)'])
        assert extrasnames.name_extras(state, str(film.parent)) == 1
        assert sorted(os.listdir(film / "Featurettes")) == [
            "Making Waves featurette.en.srt", "Making Waves featurette.mkv"]
        assert not os.path.exists(extra)
        # asked as the film and the disc its picture says it came from
        assert state.disc_listing_site.asked == [
            ("Nightfall Harbour", "1987", "bluray")]
        assert model.asked == []

    def test_the_model_names_the_rest_once(self, tmp_path, film, lengths,
                                           model):
        _touch(film / "Featurettes" / "Extra 01.mkv", b"one")
        _touch(film / "Featurettes" / "Extra 02.mkv", b"two")
        model.names = {"Extra 01.mkv": "Harbour Lights"}
        state = _state(tmp_path)
        assert extrasnames.name_extras(state, str(film.parent)) == 1
        assert sorted(os.listdir(film / "Featurettes")) == [
            "Extra 02.mkv", "Harbour Lights.mkv"]
        assert model.asked == [["Extra 01.mkv", "Extra 02.mkv"]]

        # the file the model did not know is not asked about again
        extrasnames.name_extras(_state(tmp_path), str(film.parent))
        assert model.asked == [["Extra 01.mkv", "Extra 02.mkv"]]

    def test_other_instructions_ask_about_it_again(self, tmp_path, film,
                                                   lengths, model):
        _touch(film / "Featurettes" / "Extra 02.mkv", b"two")
        for text in ("", "in German", "in German", "in French", ""):
            runcontext.settle(runcontext.INSTRUCTIONS_VARIABLE, text)
            extrasnames.name_extras(_state(tmp_path), str(film.parent))
        assert len(model.asked) == 3

    def test_r_asks_about_it_again_once(self, tmp_path, film, lengths, model,
                                        capsys):
        _touch(film / "Featurettes" / "Extra 02.mkv", b"two")
        extrasnames.name_extras(_state(tmp_path), str(film.parent))

        def again():
            state = _state(tmp_path)
            state.again = redo.Redo("ingest-movies", str(tmp_path), ["names"])
            extrasnames.name_extras(state, str(film.parent))

        model.silent = True
        again()                        # no answer: not done yet
        model.silent = False
        again()
        assert len(model.asked) == 3
        again()                        # the run was stopped: it goes on
        assert len(model.asked) == 3
        said = capsys.readouterr()
        assert "Doing the names of 1 file(s) again (-R)." \
            in said.out + said.err

    def test_no_model_to_ask_leaves_it_for_a_run_with_one(self, tmp_path, film,
                                                          lengths, model):
        _touch(film / "Featurettes" / "Extra 01.mkv")
        model.silent = True
        extrasnames.name_extras(_state(tmp_path), str(film.parent))
        model.silent = False
        model.names = {"Extra 01.mkv": "Harbour Lights"}
        extrasnames.name_extras(_state(tmp_path), str(film.parent))
        assert os.listdir(film / "Featurettes") == ["Harbour Lights.mkv"]

    def test_a_name_taken_is_counted_clear_of_it(self, tmp_path, film,
                                                 lengths, model):
        _touch(film / "Featurettes" / "Harbour Lights.mkv", b"kept")
        _touch(film / "Featurettes" / "title_t04.mkv", b"new")
        model.names = {"title_t04.mkv": "Harbour Lights"}
        extrasnames.name_extras(_state(tmp_path), str(film.parent))
        assert sorted(os.listdir(film / "Featurettes")) == [
            "Harbour Lights (2).mkv", "Harbour Lights.mkv"]


class TestProbe:
    def test_what_mkvmerge_reads_of_a_file(self, tmp_path, monkeypatch):
        path = _touch(tmp_path / "title_t03.mkv", b"x" * 10)
        document = {
            "container": {"properties": {"duration": 302_400_000_000,
                                         "title": "MAKING_WAVES"}},
            "chapters": [{"num_entries": 4}],
            "tracks": [
                {"type": "video", "properties": {"pixel_dimensions": "720x480"}},
                {"type": "audio", "properties": {"language": "eng"}},
                {"type": "subtitles", "properties": {"language": "fre"}},
            ]}
        monkeypatch.setattr(filmrecord, "output", lambda argv, path: SimpleNamespace(
            stdout=json.dumps(document).encode()))
        item = ingest_extras.probe(path, 3)
        assert (item.index, item.seconds, item.name, item.chapters, item.height,
                item.audio, item.subtitles, item.size) == (
            3, 302, "MAKING_WAVES", 4, 480, ["eng"], ["fre"], 10)

    @pytest.mark.parametrize("height,kind", [
        (2160, "uhd"), (1080, "bluray"), (576, "dvd"), (0, "")])
    def test_the_disc_a_picture_comes_from(self, height, kind):
        assert ingest_extras.kind_of(height) == kind


class TestSortedAgain:
    def test_a_renamed_extra_is_sorted_by_its_new_name(self, tmp_path, film,
                                                       lengths, model):
        from medialib.cli import ingest_movies_layout as layoutphase

        _touch(film / "Featurettes" / "title_t03.mkv")
        model.names = {"title_t03.mkv": "Deleted Scenes Montage"}
        state = _state(tmp_path)
        extrasnames.name_extras(state, str(film.parent))
        layoutphase.extras_into_subfolders(str(film.parent), state.skips)
        assert os.listdir(film / "Deleted Scenes") == [
            "Deleted Scenes Montage.mkv"]

    def test_one_sorted_earlier_by_its_old_name_is_sorted_again(
            self, tmp_path, film, lengths, model):
        from medialib.cli import ingest_movies_layout as layoutphase

        _touch(film / "Other" / "Extra 01.mkv", b"one")
        _touch(film / "Other" / "Extra 02.mkv", b"two")
        model.names = {"Extra 01.mkv": "Theatrical Trailer",
                       "Extra 02.mkv": "Harbour Lights"}
        state = _state(tmp_path)
        extrasnames.name_extras(state, str(film.parent))
        layoutphase.extras_into_subfolders(str(film.parent), state.skips)
        assert os.listdir(film / "Trailers") == ["Theatrical Trailer.mkv"]
        # a new name no keyword places stays where the earlier sorting put it
        assert os.listdir(film / "Other") == ["Harbour Lights.mkv"]
