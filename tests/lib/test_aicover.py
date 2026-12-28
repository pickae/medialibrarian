"""Tests for asking a language model to search the web for a book's cover -
medialib.lib.aicover.

The model is a stand-in that records what it was told and answers with
image addresses; the download is a stand-in that writes an image or does
not. What is pinned: the model is told the folder, the tags, the output name,
what the book probably is and what a good cover is; only a model that can
search is asked; its answer is read leniently, and the first address that
downloads as an image is the cover; and what it was asked is counted.
"""

import contextlib
import os
import pathlib
import threading
import time

import pytest

from medialib.lib import (
    aicover,
    llmclient,
    llmroster,
    modelmeter,
    onlinecover,
    runcontext,
)

pytestmark = pytest.mark.pure

_JPEG = b"\xff\xd8\xff" + b"\0" * 4000


class _Model:
    """A model that can search, answering ``answer`` - or raising it - and,
    where it ``sees``, answering ``look`` when it is shown pictures."""

    def __init__(self, answer, can_search=True, sees=False, look=""):
        self.answer = answer
        self.can_search = can_search
        self.asked = []
        self.shown = []
        self.purpose = ""
        self.name = "stand-in"
        self.model = "stand-in"
        self.vision = "auto"
        self.sees = sees
        self.look = look

    def searching(self, purpose=""):
        self.purpose = purpose
        return self if self.can_search else None

    @contextlib.contextmanager
    def serving(self, log):
        yield self

    def sees_images(self):
        return self.sees

    def ask(self, system, prompt, tally=None, images=()):
        if images:
            self.shown.append((prompt, [pathlib.Path(p).read_bytes() for p in images]))
            if tally is not None:
                tally.add(1.0, 10)
            return self.look
        self.asked.append((system, prompt))
        if isinstance(self.answer, Exception):
            raise self.answer
        if tally is not None:
            tally.add(2.0, 40, 900)
        return self.answer


def _lookers(model):
    """The model as the look's ladder, where it sees; no ladder where not."""
    return [model] if model.sees else []


def _book(tmp_path):
    folder = tmp_path / "Ann Mirelle" / "The Quiet Orchard (Unabridged)"
    (folder / "CD1").mkdir(parents=True)
    (folder / "CD1" / "01 Opening.mp3").write_bytes(b"x" * 10)
    (folder / "CD1" / "02 The Gate.mp3").write_bytes(b"x" * 10)
    (folder / "notes.txt").write_text("read by a cast of four")
    return folder


def _tags(path):
    return {"album": "The Quiet Orchard", "artist": "Ann Mirelle",
            "title": os.path.basename(path), "language": "deu"}


def _download(good):
    tried = []

    def download(url, dest):
        tried.append(url)
        if url not in good:
            return False
        with open(dest, "wb") as handle:
            handle.write(_JPEG)
        return True
    download.tried = tried
    return download


def _tracks(folder):
    return sorted(str(p) for p in folder.rglob("*.mp3"))


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv(aicover.SWITCH_VARIABLE, "on")


def test_the_model_is_told_everything_the_run_knows(tmp_path):
    folder = _book(tmp_path)
    # The tags are the stand-in's, not ffprobe's.
    subject = onlinecover.subject_for(folder.name, 5 * 3600,
                                      tag_titles=["The Quiet Orchard"],
                                      tag_creators=["Ann Mirelle"])
    text = aicover.prompt(str(folder), "The Quiet Orchard", _tracks(folder),
                          subject, _tags)
    assert "The Quiet Orchard (Unabridged)" in text
    assert "Ann Mirelle" in text
    assert "CD1/01 Opening.mp3" in text and "notes.txt" in text
    assert "language: deu" in text
    assert "joined into one file named: The Quiet Orchard" in text
    assert "probably an audiobook, because of a length of 5:00:00" in text
    assert "not certainly" in text
    assert "audible" in text


def test_the_preferences_are_in_the_system_prompt():
    for wanted in ("own language", "audiobook edition", "High resolution",
                   "Any image format", "worse than none"):
        assert wanted in aicover.SYSTEM


def test_a_long_folder_is_listed_in_part(tmp_path, monkeypatch):
    monkeypatch.setattr(aicover, "MAX_LISTED_FILES", 2)
    folder = _book(tmp_path)
    assert aicover._listing(str(folder))[-1] == "... and 1 more file(s)"


def test_the_answer_is_read_leniently():
    answer = ('Here you go:\n```json\n{"images": [{"url": "https://a.test/x.jpg"},'
              ' "https://b.test/y.png", {"url": "file:///etc/passwd"}, 7]}\n```')
    assert [c["url"] for c in aicover.candidates(answer)] == [
        "https://a.test/x.jpg", "https://b.test/y.png"]
    assert aicover.candidates("nothing found") == []
    assert aicover.candidates('{"images": []}') == []


def test_the_first_address_that_is_an_image_is_the_cover(tmp_path):
    folder = _book(tmp_path)
    model = _Model('{"images": [{"url": "https://a.test/page"}, '
                   '{"url": "https://b.test/cover.jpg", "title": "Orchard"}]}')
    download = _download({"https://b.test/cover.jpg"})
    meter = tmp_path / "meter"
    image = aicover.book_cover(str(folder), "The Quiet Orchard", _tracks(folder),
                               5 * 3600, str(tmp_path / "out"), searchers=[model],
                               lookers=_lookers(model),
                               meter_file=str(meter), download=download,
                               probe=_tags)
    assert image == str(tmp_path / "out.jpg")
    assert download.tried == ["https://a.test/page", "https://b.test/cover.jpg"]
    assert model.purpose == "cover"
    spans, tally = modelmeter.gathered(str(meter))
    assert (tally.requests, tally.tokens, tally.read) == (1, 40, 900)


def test_nothing_that_downloads_is_no_cover(tmp_path):
    folder = _book(tmp_path)
    model = _Model('{"images": [{"url": "https://a.test/x.jpg"}]}')
    assert aicover.book_cover(str(folder), "x", _tracks(folder), 0,
                              str(tmp_path / "out"), searchers=[model], lookers=_lookers(model),
                              download=_download(set()), probe=_tags) == ""


def test_a_model_that_cannot_search_is_not_asked(tmp_path):
    folder = _book(tmp_path)
    model = _Model('{"images": ["https://a.test/x.jpg"]}', can_search=False)
    assert aicover.book_cover(str(folder), "x", _tracks(folder), 0,
                              str(tmp_path / "out"), searchers=[model], lookers=_lookers(model),
                              download=_download({"https://a.test/x.jpg"}),
                              probe=_tags) == ""
    assert model.asked == []


def test_the_switch_keeps_the_model_unasked(tmp_path, monkeypatch):
    monkeypatch.setenv(aicover.SWITCH_VARIABLE, "off")
    folder = _book(tmp_path)
    model = _Model('{"images": ["https://a.test/x.jpg"]}')
    assert aicover.book_cover(str(folder), "x", _tracks(folder), 0,
                              str(tmp_path / "out"), searchers=[model], lookers=_lookers(model),
                              probe=_tags) == ""
    assert model.asked == []


def test_no_model_set_up_is_no_cover(tmp_path, monkeypatch):
    for name in (llmclient.API_VARIABLE, llmclient.URL_VARIABLE,
                 llmclient.HARNESS_VARIABLE):
        monkeypatch.delenv(name, raising=False)
    folder = _book(tmp_path)
    assert aicover.book_cover(str(folder), "x", _tracks(folder), 0,
                              str(tmp_path / "out"), probe=_tags) == ""


def test_a_model_that_fails_is_no_cover_and_is_still_counted(tmp_path):
    folder = _book(tmp_path)
    model = _Model(llmclient.LlmError("no answer"))
    meter = tmp_path / "meter"
    assert aicover.book_cover(str(folder), "x", _tracks(folder), 0,
                              str(tmp_path / "out"), searchers=[model], lookers=_lookers(model),
                              meter_file=str(meter), probe=_tags) == ""
    assert modelmeter.gathered(str(meter))[1].requests == 0


_THREE = ('{"images": [{"url": "https://a.test/1.jpg", "title": "Orchard Live"},'
          ' {"url": "https://b.test/2.jpg", "title": "The Quiet Orchard",'
          ' "edition": "audiobook"}, {"url": "https://c.test/3.jpg"}]}')


def _all():
    """A download that writes each address's own picture."""
    def download(url, dest):
        with open(dest, "wb") as handle:
            handle.write(_JPEG + url.encode())
        return True
    return download


def _as_is(path, dest):
    return path


def _cover(tmp_path, model, **kwargs):
    folder = _book(tmp_path)
    return aicover.book_cover(str(folder), "The Quiet Orchard", _tracks(folder),
                              5 * 3600, str(tmp_path / "out"), searchers=[model],
                              lookers=_lookers(model),
                              download=_all(), probe=_tags, prepare=_as_is,
                              **kwargs)


class TestTheLook:
    """A model that sees is shown the candidates and picks one, or none."""

    def test_the_model_picks_among_the_pictures(self, tmp_path):
        model = _Model(_THREE, sees=True,
                       look='{"choice": 2, "why": "the title is printed on it"}')
        meter = tmp_path / "meter"
        image = _cover(tmp_path, model, meter_file=str(meter))
        assert pathlib.Path(image).read_bytes().endswith(b"https://b.test/2.jpg")
        prompt, pictures = model.shown[0]
        assert len(pictures) == 3
        assert "2. from b.test - title: The Quiet Orchard, edition: audiobook" in prompt
        assert "probably an audiobook" in prompt
        # The search and the look, each recorded for the run.
        assert modelmeter.gathered(str(meter))[1].requests == 2
        assert sorted(os.listdir(tmp_path)) == ["Ann Mirelle", "meter", "out.jpg"]

    def test_the_model_is_told_each_size_and_to_judge_it(self, tmp_path,
                                                         monkeypatch):
        # Told the size it was found at, the model can tell a picture blown
        # up from a small one from a sharp one, which it is shown shrunk.
        sizes = iter([(3000, 3000), (0, 0), (1400, 1400)])
        monkeypatch.setattr(onlinecover, "embedded_cover_size",
                            lambda path: next(sizes))
        model = _Model(_THREE, sees=True, look='{"choice": 1}')
        _cover(tmp_path, model)
        prompt = model.shown[0][0]
        assert "1. from a.test, 3000x3000 pixels - title:" in prompt
        assert "2. from b.test - title:" in prompt
        assert "3. from c.test, 1400x1400 pixels" in prompt
        assert "shrunk to at most 1024 pixels" in prompt
        assert "fake high resolution" in prompt
        assert "large blocks of flat colour" in prompt
        assert "middle of a large canvas" in prompt

    def test_the_model_is_told_to_pass_over_made_up_title_cards(self,
                                                              tmp_path):
        # A site with no cover makes one up from the title on a plain
        # background; that is no cover, but lettering by design still is.
        model = _Model(_THREE, sees=True, look='{"choice": 1}')
        _cover(tmp_path, model)
        prompt = model.shown[0][0]
        assert "plain font on a uniform" in prompt
        assert "Do not take such a placeholder" in prompt
        assert "clearly made up by a computer" in prompt
        assert "is the original art" in prompt

    def test_none_plausible_is_no_cover_and_leaves_nothing(self, tmp_path):
        model = _Model(_THREE, sees=True,
                       look='{"choice": null, "why": "all three are banners"}')
        assert _cover(tmp_path, model) == ""
        assert sorted(os.listdir(tmp_path)) == ["Ann Mirelle"]

    @pytest.mark.parametrize("look", ["I cannot tell", '{"choice": 9}'])
    def test_an_answer_that_is_no_choice_takes_the_first(self, tmp_path, look):
        model = _Model(_THREE, sees=True, look=look)
        image = _cover(tmp_path, model)
        assert pathlib.Path(image).read_bytes().endswith(b"https://a.test/1.jpg")

    def test_a_model_that_does_not_see_is_not_shown_them(self, tmp_path):
        model = _Model(_THREE, sees=False, look='{"choice": 2}')
        image = _cover(tmp_path, model)
        assert pathlib.Path(image).read_bytes().endswith(b"https://a.test/1.jpg")
        assert model.shown == []

    def test_no_more_than_a_few_are_shown(self, tmp_path, monkeypatch):
        monkeypatch.setattr(aicover, "MAX_LOOKED_AT", 2)
        model = _Model(_THREE, sees=True, look='{"choice": 1}')
        _cover(tmp_path, model)
        assert len(model.shown[0][1]) == 2


def _episode(tmp_path, name="20240105 Flying in Winter.opus"):
    folder = tmp_path / "Podcasts" / "Kite Talk"
    folder.mkdir(parents=True, exist_ok=True)
    track = folder / name
    track.write_bytes(b"x" * 10)
    return track


def _episode_tags(path):
    return {"album": "Kite Talk", "artist": "Ann Mirelle",
            "title": "Flying in Winter", "language": "eng"}


class TestTrackCover:
    """Per-track (podcast episode) covers: search plus mandatory vision look."""

    def test_episode_prompt_includes_show_title_and_date_from_filename(self, tmp_path):
        track = _episode(tmp_path, "20240105 Flying in Winter.opus")
        subject = onlinecover.track_subject(str(track), 45 * 60,
                                            tags=_episode_tags(str(track)))
        text = aicover.track_prompt(str(track), subject, _episode_tags)
        assert "Show: Kite Talk; Ann Mirelle" in text
        assert "Episode title: Flying in Winter" in text
        assert "Date: 2024-01-05" in text
        assert "Parent folder: Kite Talk" in text
        assert "File: 20240105 Flying in Winter.opus" in text
        assert "probably a podcast or a podcast episode" in text

    def test_episode_prompt_uses_parent_folder_and_date_tag_when_undated(self, tmp_path):
        track = _episode(tmp_path, "Flying in Winter.opus")
        tags = {"artist": "Ann Mirelle", "title": "Flying in Winter",
                "date": "2024-03-19"}
        subject = onlinecover.track_subject(str(track), 45 * 60, tags=tags)
        text = aicover.track_prompt(str(track), subject, lambda _p: tags)
        assert "Show: Ann Mirelle; Kite Talk" in text
        assert "Episode title: Flying in Winter" in text
        assert "Date: 2024-03-19" in text

    def test_a_model_asked_straight_away_is_not_told_the_catalogues_failed(
            self, tmp_path):
        track = _episode(tmp_path)
        subject = onlinecover.track_subject(str(track), 45 * 60,
                                            tags=_episode_tags(str(track)))
        assert "## Already tried" in aicover.track_prompt(
            str(track), subject, _episode_tags)
        subject.catalogues_tried = False
        assert "## Already tried" not in aicover.track_prompt(
            str(track), subject, _episode_tags)

    def test_episode_prompt_asks_whether_each_image_is_the_episodes_or_the_shows(
            self, tmp_path):
        track = _episode(tmp_path)
        subject = onlinecover.track_subject(str(track), 45 * 60,
                                            tags=_episode_tags(str(track)))
        text = aicover.track_prompt(str(track), subject, _episode_tags)
        assert '"edition" as "episode"' in text
        assert 'as "show"' in text

    def test_the_edition_of_the_image_picked_is_told(self, tmp_path):
        track = _episode(tmp_path)
        searcher = _Model(
            '{"images": [{"url": "https://a.test/1.jpg", "edition": "episode"},'
            ' {"url": "https://b.test/2.jpg", "title": "Kite Talk",'
            ' "edition": "show"}]}', can_search=True, sees=False)
        looker = _Model("", can_search=False, sees=True,
                        look='{"choice": 2, "why": "the show artwork"}')
        meta = {}
        image = aicover.track_cover(
            str(track), 45 * 60, str(tmp_path / "out"),
            searchers=[searcher], lookers=[looker], found_meta=meta,
            download=_all(), probe=_episode_tags, prepare=_as_is)
        assert image
        assert meta == {"title": "Kite Talk", "edition": "show"}
        assert onlinecover.is_series_art(meta)

    def test_vision_look_accepts_returns_accepted_image_and_records_meter(self, tmp_path):
        track = _episode(tmp_path)
        searcher = _Model(_THREE, can_search=True, sees=False)
        looker = _Model("", can_search=False, sees=True,
                        look='{"choice": 2, "why": "episode artwork matches"}')
        meter = tmp_path / "meter"
        image = aicover.track_cover(
            str(track), 45 * 60, str(tmp_path / "out"),
            searchers=[searcher], lookers=[looker],
            meter_file=str(meter), download=_all(),
            probe=_episode_tags, prepare=_as_is)
        assert image == str(tmp_path / "out.jpg")
        assert pathlib.Path(image).read_bytes().endswith(b"https://b.test/2.jpg")
        assert len(searcher.asked) == 1
        assert len(looker.shown) == 1
        _spans, tally = modelmeter.gathered(str(meter))
        assert (tally.requests, tally.tokens, tally.read) == (2, 50, 900)
        assert sorted(os.listdir(tmp_path)) == ["Podcasts", "meter", "out.jpg"]

    @pytest.mark.parametrize("look", [
        '{"choice": null, "why": "none is this episode"}',
        "I cannot tell",
        '{"choice": 9}',
        '{"choice": true}',
    ])
    def test_vision_look_rejects_or_gives_no_valid_choice_returns_no_cover(
            self, tmp_path, look):
        track = _episode(tmp_path)
        model = _Model(_THREE, can_search=True, sees=True, look=look)
        image = aicover.track_cover(
            str(track), 45 * 60, str(tmp_path / "out"),
            searchers=[model], lookers=[model],
            download=_all(), probe=_episode_tags, prepare=_as_is)
        assert image == ""
        assert sorted(os.listdir(tmp_path)) == ["Podcasts"]

    def test_no_vision_model_available_skips_search_and_returns_no_cover(self, tmp_path):
        track = _episode(tmp_path)
        searcher = _Model(_THREE, can_search=True, sees=False)
        image = aicover.track_cover(
            str(track), 45 * 60, str(tmp_path / "out"),
            searchers=[searcher], lookers=[],
            download=_all(), probe=_episode_tags, prepare=_as_is)
        assert image == ""
        assert searcher.asked == []

    def test_no_vision_model_in_roster_skips_search(self, tmp_path, monkeypatch):
        track = _episode(tmp_path)
        searcher = _Model(_THREE, can_search=True, sees=False)
        monkeypatch.setattr(aicover.llmroster, "optional",
                            lambda task: ([], "no vision model"))
        image = aicover.track_cover(
            str(track), 45 * 60, str(tmp_path / "out"),
            searchers=[searcher], lookers=None,
            download=_all(), probe=_episode_tags, prepare=_as_is)
        assert image == ""
        assert searcher.asked == []

    def test_looker_that_does_not_see_at_runtime_returns_no_cover(self, tmp_path):
        track = _episode(tmp_path)
        searcher = _Model(_THREE, can_search=True, sees=False)
        blind = _Model("", can_search=False, sees=False, look='{"choice": 1}')
        image = aicover.track_cover(
            str(track), 45 * 60, str(tmp_path / "out"),
            searchers=[searcher], lookers=[blind],
            download=_all(), probe=_episode_tags, prepare=_as_is)
        assert image == ""
        assert blind.shown == []
        assert sorted(os.listdir(tmp_path)) == ["Podcasts"]

    def test_cover_search_llm_off_skips_quietly(self, tmp_path, monkeypatch):
        monkeypatch.setenv(aicover.SWITCH_VARIABLE, "off")
        track = _episode(tmp_path)
        model = _Model(_THREE, can_search=True, sees=True, look='{"choice": 1}')
        meter = tmp_path / "meter"
        image = aicover.track_cover(
            str(track), 45 * 60, str(tmp_path / "out"),
            searchers=[model], lookers=[model],
            meter_file=str(meter), download=_all(),
            probe=_episode_tags, prepare=_as_is)
        assert image == ""
        assert model.asked == []
        assert model.shown == []


_SERIES = ('{"show": [{"url": "https://s.test/show.jpg", "title": "Kite Talk"}],'
           ' "episodes": [{"n": 2, "images": [{"url": "https://e.test/2.jpg"}]},'
           ' {"n": 1, "images": [{"url": "https://e.test/1s.jpg",'
           ' "edition": "show"}, {"url": "https://e.test/1.jpg"}]},'
           ' {"n": 9, "images": [{"url": "https://e.test/9.jpg"}]},'
           ' {"n": true, "images": [{"url": "https://e.test/t.jpg"}]}]}')


class TestSeriesCovers:
    """The episodes of one series asked for in one search."""

    def _episodes(self, tmp_path, count=2):
        episodes = []
        for day in range(count):
            track = _episode(tmp_path, "202401%02d Part %d.opus"
                             % (day + 1, day + 1))
            subject = onlinecover.track_subject(
                str(track), 45 * 60, tags=_episode_tags(str(track)),
                classifiers=[])
            episodes.append((str(track), subject, _episode_tags(str(track))))
        return episodes

    def _covers(self, tmp_path, model, episodes, **kw):
        return aicover.series_covers(
            episodes, str(tmp_path / "scratch"), searchers=[model],
            lookers=[model], download=_all(), prepare=_as_is, **kw)

    def test_one_search_names_whose_each_image_is(self, tmp_path):
        (tmp_path / "scratch").mkdir()
        episodes = self._episodes(tmp_path)
        model = _Model(_SERIES, sees=True, look='{"choice": 1}')
        images, show = self._covers(tmp_path, model, episodes)
        assert len(model.asked) == 1
        system, prompt = model.asked[0]
        assert system == aicover.SERIES_SYSTEM
        assert "separate works" in system
        assert ("1. 20240101 Part 1.opus - title: Flying in Winter; "
                "date: 2024-01-01") in prompt
        assert "2. 20240102 Part 2.opus" in prompt
        assert 'give it under "show"' in prompt
        # The show's image given for episode 1 is not its own; numbers that
        # are no episode's are passed over.
        assert pathlib.Path(images[episodes[0][0]]).read_bytes().endswith(
            b"https://e.test/1.jpg")
        assert pathlib.Path(images[episodes[1][0]]).read_bytes().endswith(
            b"https://e.test/2.jpg")
        assert pathlib.Path(show).read_bytes().endswith(
            b"https://s.test/show.jpg")
        # Each episode's candidates, and the show's, are looked at apart.
        assert len(model.shown) == 3

    def test_the_images_download_a_few_at_once(self, tmp_path, monkeypatch):
        (tmp_path / "scratch").mkdir()
        monkeypatch.setattr(onlinecover, "DOWNLOADS_AT_ONCE", 2)
        lock = threading.Lock()
        running, most = [0], [0]
        write = _all()

        def slow(url, dest):
            with lock:
                running[0] += 1
                most[0] = max(most[0], running[0])
            time.sleep(0.2)
            with lock:
                running[0] -= 1
            return write(url, dest)
        episodes = self._episodes(tmp_path)
        model = _Model(_SERIES, sees=True, look='{"choice": 1}')
        images, show = aicover.series_covers(
            episodes, str(tmp_path / "scratch"), searchers=[model],
            lookers=[model], download=slow, prepare=_as_is)
        # The episodes' and the show's downloads overlap, never more than
        # the limit, and each is still its own.
        assert most[0] == 2
        assert pathlib.Path(images[episodes[1][0]]).read_bytes().endswith(
            b"https://e.test/2.jpg")
        assert pathlib.Path(show).read_bytes().endswith(
            b"https://s.test/show.jpg")

    def test_the_show_not_wanted_is_not_asked_for(self, tmp_path):
        (tmp_path / "scratch").mkdir()
        model = _Model(_SERIES, sees=True, look='{"choice": 1}')
        images, show = self._covers(tmp_path, model, self._episodes(tmp_path),
                                    want_show=False)
        assert 'Give "show": []' in model.asked[0][1]
        assert show == ""
        assert len(images) == 2

    def test_many_episodes_are_asked_in_batches(self, tmp_path, monkeypatch):
        (tmp_path / "scratch").mkdir()
        monkeypatch.setenv(llmroster.COVER_SEARCH_BATCH_VARIABLE, "2")
        model = _Model(_SERIES, sees=True, look='{"choice": 1}')
        images, show = self._covers(tmp_path, model,
                                    self._episodes(tmp_path, 3))
        assert len(model.asked) == 2
        # The show's artwork found with the first batch is not asked again.
        assert 'Give "show": []' in model.asked[1][1]
        assert "1. 20240103 Part 3.opus" in model.asked[1][1]
        assert len(images) == 3 and show

    def test_no_vision_model_asks_nothing(self, tmp_path):
        model = _Model(_SERIES, sees=False)
        assert aicover.series_covers(
            self._episodes(tmp_path), str(tmp_path), searchers=[model],
            lookers=[], download=_all(), prepare=_as_is) == ({}, "")
        assert model.asked == []

    def test_a_rejected_look_takes_nothing(self, tmp_path):
        (tmp_path / "scratch").mkdir()
        model = _Model(_SERIES, sees=True, look='{"choice": null}')
        assert self._covers(tmp_path, model, self._episodes(tmp_path)) \
            == ({}, "")
        assert os.listdir(tmp_path / "scratch") == []


class TestFolderCoverLook:
    """Looking at a folder's unnamed image files to pick the front cover."""

    @pytest.fixture(autouse=True)
    def _enable_look(self, monkeypatch):
        monkeypatch.setenv(aicover.LOOK_SWITCH_VARIABLE, "on")

    def _images(self, tmp_path, names=("scan01.jpg", "cd.jpg", "booklet3.jpg")):
        folder = tmp_path / "The Quiet Orchard"
        folder.mkdir()
        paths = []
        for at, name in enumerate(names, start=1):
            path = folder / name
            path.write_bytes(_JPEG + bytes([at]))
            paths.append(str(path))
        return folder, paths

    def test_prompt_lists_folder_name_and_images_with_sizes(self, tmp_path):
        folder, paths = self._images(tmp_path)
        text = aicover.folder_look_prompt(str(folder), paths)
        assert "The Quiet Orchard" in text
        assert "1. scan01.jpg" in text
        assert "2. cd.jpg" in text
        assert "3. booklet3.jpg" in text
        assert '{"choice":' in text

    def test_caps_images_at_max_folder_looked_at(self, tmp_path, monkeypatch):
        monkeypatch.setattr(aicover, "MAX_FOLDER_LOOKED_AT", 2)
        folder, paths = self._images(tmp_path, ("a.jpg", "b.jpg", "c.jpg", "d.jpg"))
        model = _Model("", sees=True, look='{"choice": 2, "why": "second"}')
        picked = aicover.choose_folder_cover(
            str(folder), paths, lookers=[model], prepare=_as_is)
        assert picked == paths[1]
        assert len(model.shown[0][1]) == 2
        assert "3. c.jpg" not in model.shown[0][0]

    def test_prepared_temp_files_live_in_scratch_and_are_cleaned_up(self, tmp_path):
        folder, paths = self._images(tmp_path, ("scan01.jpg", "scan02.jpg"))
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        written = []

        def prepare(src, dest):
            written.append(dest)
            pathlib.Path(dest).write_bytes(pathlib.Path(src).read_bytes())
            return dest

        model = _Model("", sees=True, look='{"choice": 2, "why": "front"}')
        picked = aicover.choose_folder_cover(
            str(folder), paths, lookers=[model], scratch_dir=str(scratch),
            prepare=prepare)
        assert picked == paths[1]
        assert len(written) == 2
        # Prepared files went into scratch (never the input folder) and were removed.
        assert all(pathlib.Path(p).parent.parent == scratch for p in written)
        assert all(not pathlib.Path(p).exists() for p in written)
        assert list(scratch.iterdir()) == []
        assert sorted(p.name for p in folder.iterdir()) == ["scan01.jpg", "scan02.jpg"]

    def test_skips_non_vision_model_and_uses_next_in_ladder(self, tmp_path):
        folder, paths = self._images(tmp_path, ("scan01.jpg", "scan02.jpg"))
        blind = _Model("", sees=False, look='{"choice": 1}')
        sighted = _Model("", sees=True, look='{"choice": 2, "why": "cover"}')
        picked = aicover.choose_folder_cover(
            str(folder), paths, lookers=[blind, sighted], prepare=_as_is)
        assert picked == paths[1]
        assert blind.shown == []
        assert len(sighted.shown) == 1

    def test_llm_error_returns_empty_without_raising(self, tmp_path):
        folder, paths = self._images(tmp_path, ("scan01.jpg", "scan02.jpg"))
        meter = tmp_path / "meter"

        class _Failing(_Model):
            def ask(self, system, prompt, tally=None, images=()):
                raise llmclient.LlmError("server down")

        picked = aicover.choose_folder_cover(
            str(folder), paths, lookers=[_Failing("", sees=True)],
            meter_file=str(meter), prepare=_as_is)
        assert picked == ""
        assert modelmeter.gathered(str(meter))[1].requests == 0



class TestJudgingACoverThereIs:
    """A cover a recording already has is shown to a model that sees, by the
    rules a cover found on the web is taken by, and kept or not."""

    SUBJECT = onlinecover.Subject(["The Quiet Orchard"], ["Ann Mirelle"], [],
                                  5 * 3600, "audiobook")

    def _judge(self, tmp_path, look, sees=True, **kwargs):
        picture = tmp_path / "cover.jpg"
        picture.write_bytes(_JPEG)
        model = _Model("", can_search=False, sees=sees, look=look)
        verdict = aicover.judge_cover(str(picture), "The Quiet Orchard",
                                      self.SUBJECT, lookers=[model],
                                      prepare=_as_is, **kwargs)
        return verdict, model

    def test_one_the_model_takes_is_kept(self, tmp_path):
        (fit, why), model = self._judge(
            tmp_path, '{"choice": 1, "why": "the title is on it"}')
        assert (fit, why) == (True, "the title is on it")
        prompt, pictures = model.shown[0]
        assert pictures == [_JPEG]
        assert "kept with this recording as its cover" in prompt
        assert "1. from" not in prompt
        # The rules of a cover found: its art, its real detail, no canvas.
        assert "fake high resolution" in prompt
        assert "middle of a large canvas" in prompt

    def test_one_it_does_not_is_unfit(self, tmp_path):
        (fit, why), _model = self._judge(
            tmp_path, '{"choice": null, "why": "a blurry blow-up"}')
        assert (fit, why) == (False, "a blurry blow-up")

    @pytest.mark.parametrize("look", ["I cannot tell", '{"choice": 2}',
                                      '{"choice": true}'])
    def test_an_answer_that_is_no_verdict_judges_nothing(self, tmp_path,
                                                         look):
        (fit, _why), _model = self._judge(tmp_path, look)
        assert fit is None

    def test_a_model_that_does_not_see_judges_nothing(self, tmp_path):
        (fit, _why), model = self._judge(tmp_path, '{"choice": null}',
                                         sees=False)
        assert fit is None
        assert model.shown == []

    def test_no_model_judges_nothing(self, tmp_path):
        picture = tmp_path / "cover.jpg"
        picture.write_bytes(_JPEG)
        assert aicover.judge_cover(str(picture), "x", self.SUBJECT,
                                   lookers=[])[0] is None

    def test_the_look_is_counted_for_the_run(self, tmp_path):
        meter = tmp_path / "meter"
        self._judge(tmp_path, '{"choice": 1}', meter_file=str(meter))
        assert modelmeter.gathered(str(meter))[1].requests == 1


class TestTheUsersInstructions:
    """What -P says reaches every question about a cover, and nothing does
    without it."""

    SAID = "the original edition's, 100% of {them}"

    @pytest.fixture(autouse=True)
    def _look(self, monkeypatch):
        monkeypatch.setenv(aicover.LOOK_SWITCH_VARIABLE, "on")

    def _asked(self, tmp_path):
        """What a model was told: in a search, its look, a look at a cover
        there is, and a look at a folder's images."""
        model = _Model(_THREE, sees=True, look='{"choice": 1}')
        track = _episode(tmp_path, "20240101 Part 1.opus")
        tags = _episode_tags(str(track))
        subject = onlinecover.track_subject(str(track), 45 * 60, tags=tags,
                                            classifiers=[])
        aicover.track_cover(
            str(track), 45 * 60, str(tmp_path / "found"), searchers=[model],
            lookers=[model], probe=_episode_tags, download=_all(),
            prepare=_as_is)
        pictures = []
        for name in ("a.jpg", "b.jpg"):
            (tmp_path / name).write_bytes(_JPEG)
            pictures.append(str(tmp_path / name))
        aicover.judge_cover(pictures[0], "Part 1", subject, lookers=[model],
                            prepare=_as_is)
        aicover.choose_folder_cover(str(tmp_path), pictures, lookers=[model],
                                    prepare=_as_is)
        return [system for system, _prompt in model.asked] + [
            prompt for prompt, _pictures in model.shown]

    def test_each_question_carries_them(self, tmp_path, monkeypatch):
        monkeypatch.setenv(runcontext.INSTRUCTIONS_VARIABLE, self.SAID)
        said = self._asked(tmp_path)
        assert len(said) == 4
        assert all(text.count(self.SAID) == 1 for text in said)

    def test_none_does_without_them(self, tmp_path):
        said = self._asked(tmp_path)
        assert len(said) == 4
        assert not any("<<<" in text for text in said)

    def test_the_tasks_are_those_the_settings_leave_on(self, monkeypatch):
        search, look = llmroster.COVER_SEARCH, llmroster.COVER_LOOK
        assert aicover.tasks() == [search, look]
        monkeypatch.setenv(aicover.SWITCH_VARIABLE, "off")
        assert aicover.tasks() == [look]
        monkeypatch.setenv(aicover.LOOK_SWITCH_VARIABLE, "off")
        assert aicover.tasks() == []
