"""Tests for the guarded LLM fallback for commentary track matching and
disc-page disambiguation - medialib.lib.aicommentarynames.

What is pinned: the switch (`commentaryNamesLlm`) gates both operations;
prompts include the opening ~10 minutes of transcript / film identifiers and
offered candidates; answers are strictly guarded so invented listings, bad
permutations, invented page fids, booleans and "unsure" all refuse safely;
usage is recorded through `Usage` and `modelmeter`; and web-capable models
use `searching` while direct models fall back to `serving`.
"""

import json
import threading
from contextlib import contextmanager
from dataclasses import replace

import pytest

from medialib.lib import (
    aicommentarynames,
    commentarynames,
    dvdcompare,
    llmclient,
)
from medialib.lib.commentarynames import FileCommentary

pytestmark = pytest.mark.pure


DIRECTOR = "Audio commentary by director Wenna Castellane"
CAST = "Audio commentary with actors Oriel Pask and Tamsin Voller"
CRITIC = "Audio commentary by film historian Maren Halvorsen"


def _srt(*cues: tuple[str, str, str]) -> str:
    return "\n".join(
        "%d\n%s --> %s\n%s\n" % (index, start, end, text)
        for index, (start, end, text) in enumerate(cues, start=1))


def _fake_model(name: str = "test-model", *, web: bool = False) -> llmclient.Llm:
    return llmclient.Llm(
        url="http://localhost:9/v1", model=name, name=name,
        api="anthropic" if web else "openai")


class _StubServer:
    """Fake ``llm.serving`` / ``llm.searching`` that records calls and returns
    scripted text replies (or raises scripted errors)."""

    def __init__(self, script, *, web: bool = False):
        self.script = list(script)
        self.web = web
        self.calls: list[dict] = []

    def install(self, monkeypatch, model: llmclient.Llm) -> None:
        @contextmanager
        def _serve(detail=None):
            self.calls.append({"mode": "serving", "model": model.name})
            yield model

        def _search(purpose):
            if not self.web:
                return None
            self.calls.append({"mode": "searching", "purpose": purpose,
                               "model": model.name})
            return model

        def _ask(system, prompt, tally=None, **_kwargs):
            self.calls.append({"mode": "ask", "model": model.name,
                               "system": system, "prompt": prompt})
            next_item = self.script.pop(0)
            if isinstance(next_item, Exception):
                raise next_item
            if tally is not None:
                tally.add(0.25, 42)
            return next_item

        monkeypatch.setattr(model, "serving", _serve)
        monkeypatch.setattr(model, "searching", _search)
        monkeypatch.setattr(model, "ask", _ask)


class TestTheSwitch:
    def test_on_by_default_when_unset(self, monkeypatch):
        monkeypatch.delenv(aicommentarynames.SWITCH_VARIABLE, raising=False)
        assert aicommentarynames.enabled() is True

    def test_off_disables_it(self, monkeypatch):
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "off")
        assert aicommentarynames.enabled() is False

    def test_on_enables_it(self, monkeypatch):
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "on")
        assert aicommentarynames.enabled() is True


class TestTracksPromptAndParsing:
    def test_prompt_includes_film_candidates_and_opening_transcripts(self):
        tracks = [FileCommentary("2", "Commentary 1"),
                  FileCommentary("3", "Commentary 2")]
        candidates = [
            ((DIRECTOR, CAST), ["Region A"]),
            ((DIRECTOR, CRITIC), ["Region B"]),
        ]
        openings = [
            commentarynames.opening_text(_srt(
                ("00:00:05,000", "00:00:10,000", "Welcome everyone."),
                ("00:15:00,000", "00:15:05,000", "Later past ten minutes."))),
            commentarynames.opening_text(_srt(
                ("00:00:12,000", "00:00:18,000", "Hallo zusammen."))),
        ]
        prompt = aicommentarynames.tracks_prompt(
            tracks, candidates, openings, "Nightfall Harbour",
            year="1987", disc_kind="bluray")

        assert "Nightfall Harbour (1987) [bluray]" in prompt
        assert "Listing 1 (Region A):" in prompt
        assert "Listing 2 (Region B):" in prompt
        assert DIRECTOR in prompt
        assert CRITIC in prompt
        assert "Welcome everyone." in prompt
        assert "Later past ten minutes." not in prompt
        assert "Hallo zusammen." in prompt

    def test_prompt_truncates_huge_transcripts(self):
        tracks = [FileCommentary("2", "Commentary 1")]
        huge = "word " * 5000
        prompt = aicommentarynames.tracks_prompt(
            tracks, [((DIRECTOR,), ["Region A"])], [huge], "Film")
        assert "[...]" in prompt

    def test_parse_accepts_valid_json_even_in_markdown_fence(self):
        # Listing 2, Track 1 -> entry 2, Track 2 -> entry 1 => order=(1, 0)
        text = 'Sure:\n```json\n{"listing": 2, "tracks": [2, 1], "why": "matched voices"}\n```'
        assert aicommentarynames.parse_tracks_answer(text, 2, 2) == (
            1, (1, 0), "matched voices", False)

    def test_parse_converts_track_mapping_to_entry_indexed_order(self):
        # 3 tracks: track 1 -> entry 3, track 2 -> entry 1, track 3 -> entry 2
        # entry 1 sits on track 1 (idx 1), entry 2 on track 2 (idx 2), entry 3 on track 0 (idx 0)
        text = '{"listing": 1, "tracks": [3, 1, 2], "why": "three speakers"}'
        assert aicommentarynames.parse_tracks_answer(text, 1, 3) == (
            0, (1, 2, 0), "three speakers", False)

    def test_parse_handles_unsure(self):
        text = '{"unsure": true, "why": "neither speaker gave a name"}'
        assert aicommentarynames.parse_tracks_answer(text, 2, 2) == (
            None, None, "neither speaker gave a name", True)

    @pytest.mark.parametrize("payload", [
        {"listing": 3, "tracks": [1, 2], "why": "listing out of range"},
        {"listing": 0, "tracks": [1, 2], "why": "zero listing"},
        {"listing": True, "tracks": [1, 2], "why": "bool listing"},
        {"listing": 1, "tracks": [1, 1], "why": "duplicate entry"},
        {"listing": 1, "tracks": [1], "why": "wrong length"},
        {"listing": 1, "tracks": [1, 3], "why": "entry out of range"},
        {"listing": 1, "tracks": [False, True], "why": "bools in tracks"},
        {"listing": "1", "tracks": [1, 2], "why": "string listing"},
        {"listing": 1, "tracks": "1,2", "why": "non-list tracks"},
    ])
    def test_parse_rejects_invalid_or_invented_mappings(self, payload):
        listing, order, _why, unsure = aicommentarynames.parse_tracks_answer(
            json.dumps(payload), 2, 2)
        assert listing is None and order is None and unsure is False

    def test_parse_rejects_non_json(self):
        listing, order, _why, unsure = aicommentarynames.parse_tracks_answer(
            "I think track 1 is 2", 2, 2)
        assert listing is None and order is None and unsure is False


class TestPagePromptAndParsing:
    FITTING = [
        dvdcompare.SearchEntry("101", ("Nightfall Harbour",), "bluray", "1987", False),
        dvdcompare.SearchEntry("202", ("Nightfall Harbour", "Nachthafen"), "bluray", "1987", False),
    ]

    def test_prompt_includes_film_ids_aliases_and_all_candidates(self):
        prompt = aicommentarynames.page_prompt(
            self.FITTING, "Nightfall Harbour", "1987", "bluray",
            tmdb_id="55123", imdb_id="tt0093123",
            aliases=("Nachthafen", "Port de nuit"))
        assert "Nightfall Harbour" in prompt
        assert "1987" in prompt
        assert "TMDb id: 55123" in prompt
        assert "IMDb id: tt0093123" in prompt
        assert "Nachthafen" in prompt
        assert "Port de nuit" in prompt
        assert "fid=101" in prompt and "fid=202" in prompt

    def test_parse_accepts_offered_fid_string_or_int(self):
        allowed = ["101", "202"]
        assert aicommentarynames.parse_page_answer(
            '{"fid": "202", "why": "matches TMDb entry"}', allowed) == (
            "202", "matches TMDb entry", False)
        assert aicommentarynames.parse_page_answer(
            '{"fid": 101, "why": "correct film"}', allowed) == (
            "101", "correct film", False)

    def test_parse_rejects_invented_fid_or_bool(self):
        allowed = ["101", "202"]
        fid, _why, unsure = aicommentarynames.parse_page_answer(
            '{"fid": "999", "why": "invented"}', allowed)
        assert fid == "" and unsure is False
        fid, _why, unsure = aicommentarynames.parse_page_answer(
            '{"fid": true, "why": "bool"}', allowed)
        assert fid == "" and unsure is False

    def test_parse_handles_null_or_unsure(self):
        allowed = ["101", "202"]
        assert aicommentarynames.parse_page_answer(
            '{"fid": null, "why": "both could fit"}', allowed) == (
            "", "both could fit", True)
        assert aicommentarynames.parse_page_answer(
            '{"unsure": true, "why": "ambiguous"}', allowed) == (
            "", "ambiguous", True)


class TestMatchTracksAndPickPage:
    def test_match_tracks_returns_empty_when_switch_off(self, monkeypatch):
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "off")
        model = _fake_model("m1")
        stub = _StubServer(['{"listing": 1, "tracks": [2, 1]}'])
        stub.install(monkeypatch, model)
        result = aicommentarynames.match_tracks(
            [FileCommentary("2", "Commentary 1"),
             FileCommentary("3", "Commentary 2")],
            [((DIRECTOR, CAST), ["Region A"])],
            [_srt(("00:00:05,000", "00:00:10,000", "Hello")),
             _srt(("00:00:05,000", "00:00:10,000", "Hi"))],
            "Nightfall Harbour", models=[model])
        assert result == (None, None, "")
        assert stub.calls == []

    def test_match_tracks_uses_searching_for_web_model_and_records_meter(
            self, monkeypatch, tmp_path):
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "on")
        meter = tmp_path / "meter.txt"
        model = _fake_model("claude-web", web=True)
        stub = _StubServer([
            '{"listing": 1, "tracks": [2, 1], "why": "German intro names actors on track 1"}',
        ], web=True)
        stub.install(monkeypatch, model)

        usage = aicommentarynames.Usage()
        logged: list[str] = []
        listing, order, note = aicommentarynames.match_tracks(
            [FileCommentary("2", "Commentary 1"),
             FileCommentary("3", "Commentary 2")],
            [((DIRECTOR, CAST), ["Region A"])],
            [_srt(("00:00:05,000", "00:00:10,000", "Guten Tag, hier sind Oriel und Tamsin.")),
             _srt(("00:00:05,000", "00:00:10,000", "Guten Tag, ich bin die Regisseurin."))],
            "Nightfall Harbour", year="1987", disc_kind="bluray",
            models=[model], usage=usage, meter_file=str(meter),
            log=logged.append)

        assert (listing, order) == (0, (1, 0))
        assert "claude-web" in note
        assert "German intro" in note
        assert any(c.get("mode") == "searching" for c in stub.calls)
        assert not any(c.get("mode") == "serving" for c in stub.calls)
        assert usage.requests == 1
        assert "commentary" in usage.line()
        assert meter.is_file() and meter.read_text(encoding="utf-8").strip()

    def test_match_tracks_uses_serving_when_no_web_and_falls_back_on_error(
            self, monkeypatch):
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "on")
        first = _fake_model("broken-model")
        second = _fake_model("backup-model")
        stub1 = _StubServer([llmclient.LlmError("timeout")], web=False)
        stub2 = _StubServer([
            '{"unsure": true, "why": "no names spoken"}',
        ], web=False)
        stub1.install(monkeypatch, first)
        stub2.install(monkeypatch, second)

        usage = aicommentarynames.Usage()
        logged: list[str] = []
        listing, order, note = aicommentarynames.match_tracks(
            [FileCommentary("2", "Commentary 1"),
             FileCommentary("3", "Commentary 2")],
            [((DIRECTOR, CAST), ["Region A"])],
            [_srt(("00:00:05,000", "00:00:10,000", "Music plays.")),
             _srt(("00:00:05,000", "00:00:10,000", "More music."))],
            "Nightfall Harbour", models=[first, second],
            usage=usage, log=logged.append)

        assert (listing, order) == (None, None)
        assert "unsure" in note and "backup-model" in note
        assert any(c.get("mode") == "serving" for c in stub2.calls)
        assert usage.requests == 1
        assert any("timeout" in line for line in logged)

    def test_match_tracks_refuses_invented_order(self, monkeypatch):
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "on")
        model = _fake_model("m1")
        _StubServer(['{"listing": 1, "tracks": [1, 1]}']).install(
            monkeypatch, model)
        listing, order, note = aicommentarynames.match_tracks(
            [FileCommentary("2", "Commentary 1"),
             FileCommentary("3", "Commentary 2")],
            [((DIRECTOR, CAST), ["Region A"])],
            [_srt(("00:00:05,000", "00:00:10,000", "A")),
             _srt(("00:00:05,000", "00:00:10,000", "B"))],
            "Nightfall Harbour", models=[model])
        assert (listing, order) == (None, None)
        assert "unusable" in note and "m1" in note

    def test_pick_page_picks_valid_fid_and_records_usage(self, monkeypatch, tmp_path):
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "on")
        meter = tmp_path / "meter.txt"
        model = _fake_model("claude-picker", web=True)
        _StubServer([
            '{"fid": "202", "why": "1987 UK thriller matching TMDb 55123"}',
        ], web=True).install(monkeypatch, model)

        fitting = [
            dvdcompare.SearchEntry("101", ("Nightfall Harbour",), "bluray", "1987", False),
            dvdcompare.SearchEntry("202", ("Nightfall Harbour",), "bluray", "1987", False),
        ]
        usage = aicommentarynames.Usage()
        logged: list[str] = []
        fid, note = aicommentarynames.pick_page(
            fitting, "Nightfall Harbour", "1987", "bluray",
            tmdb_id="55123", aliases=("Nachthafen",),
            models=[model], usage=usage, meter_file=str(meter),
            log=logged.append)

        assert fid == "202"
        assert "fid=202" in note and "claude-picker" in note
        assert usage.requests == 1
        assert meter.is_file()

    def test_pick_page_rejects_invented_fid(self, monkeypatch):
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "on")
        model = _fake_model("m1")
        _StubServer(['{"fid": "999", "why": "made up"}']).install(
            monkeypatch, model)
        fitting = [
            dvdcompare.SearchEntry("101", ("Nightfall Harbour",), "bluray", "1987", False),
            dvdcompare.SearchEntry("202", ("Nightfall Harbour",), "bluray", "1987", False),
        ]
        fid, note = aicommentarynames.pick_page(
            fitting, "Nightfall Harbour", "1987", "bluray", models=[model])
        assert fid == ""
        assert "unusable" in note and "m1" in note

    def test_pick_page_noop_when_switch_off_or_fewer_than_two(self, monkeypatch):
        one = [dvdcompare.SearchEntry("101", ("Nightfall Harbour",), "bluray", "1987", False)]
        two = one + [dvdcompare.SearchEntry("202", ("Nightfall Harbour",), "bluray", "1987", False)]
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "on")
        assert aicommentarynames.pick_page(
            [], "Nightfall Harbour", "1987", "bluray",
            models=[_fake_model()]) == ("", "")
        assert aicommentarynames.pick_page(
            one, "Nightfall Harbour", "1987", "bluray",
            models=[_fake_model()]) == ("101", "")
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "off")
        assert aicommentarynames.pick_page(
            two, "Nightfall Harbour", "1987", "bluray",
            models=[_fake_model()]) == ("", "")


class TestFilmInfo:
    def test_reads_id_from_tag_without_api_key(self, monkeypatch):
        from medialib.lib import tmdbidentify

        monkeypatch.delenv("tmdbApiKey", raising=False)
        assert tmdbidentify.film_info("Nightfall Harbour", "1987", "{tmdb-55123}") == (
            tmdbidentify.FilmInfo(tmdb="55123"))
        assert tmdbidentify.film_info("Nightfall Harbour", "1987", "{imdb-tt0093123}") == (
            tmdbidentify.FilmInfo(imdb="tt0093123"))

    def test_fetches_aliases_and_external_ids_when_key_set(self, monkeypatch):
        from medialib.lib import tmdbclient, tmdbidentify

        monkeypatch.setenv("tmdbApiKey", "test-key")
        detail = {
            "title": "Nightfall Harbour",
            "original_title": "Nachthafen",
            "alternative_titles": {"titles": [{"title": "Port de nuit"}]},
            "translations": {"translations": [{"data": {"title": "Nachthafen"}}]},
            "external_ids": {"imdb_id": "tt0093123"},
        }
        monkeypatch.setattr(tmdbclient, "_curl", lambda *_a, **_k: json.dumps(detail))
        info = tmdbidentify.film_info("Nightfall Harbour", "1987", "{tmdb-55123}")
        assert info.tmdb == "55123"
        assert info.imdb == "tt0093123"
        assert "Nachthafen" in info.aliases
        assert "Port de nuit" in info.aliases


class TestIntroNaming:
    def test_parse_intro_answer_accepts_high_confidence_and_guards_bad(self):
        title, why, unsure = aicommentarynames.parse_intro_answer(
            '{"name": "Audio commentary by director Wenna Castellane", '
            '"confidence": "high", "why": "Wenna introduces herself"}')
        assert title == "Commentary by director Wenna Castellane"
        assert "Wenna" in why and unsure is False

        # Rejects medium/low confidence, null, and generic labels.
        assert aicommentarynames.parse_intro_answer(
            '{"name": "Commentary by Wenna", "confidence": "medium", '
            '"why": "guessed"}')[0] == ""
        assert aicommentarynames.parse_intro_answer(
            '{"name": "Commentary 1", "confidence": "high", '
            '"why": "generic"}')[:3:2] == ("", False)
        assert aicommentarynames.parse_intro_answer(
            '{"name": null, "confidence": "low", "why": "no intro"}')[2] is True

    def test_name_from_intro_uses_first_five_minutes_and_respects_switch(
            self, monkeypatch):
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "on")
        model = _fake_model("intro-model")
        stub = _StubServer([
            '{"name": "Commentary with director Wenna Castellane", '
            '"confidence": "high", "why": "She introduces herself at 0:15"}',
        ])
        stub.install(monkeypatch, model)

        srt = _srt(
            ("00:00:15,000", "00:00:20,000", "Hi, I'm director Wenna Castellane."),
            ("00:06:00,000", "00:06:05,000", "Late guest after 5 minutes."),
        )
        name, note = aicommentarynames.name_from_intro(
            srt, title="Nightfall Harbour", year="1987",
            track_name="Commentary", models=[model])
        assert name == "Commentary with director Wenna Castellane"
        assert "intro-model" in note
        asks = [c for c in stub.calls if c.get("mode") == "ask"]
        assert len(asks) == 1
        assert "Late guest" not in asks[0]["prompt"]
        assert "Wenna Castellane" in asks[0]["prompt"]

        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "off")
        assert aicommentarynames.name_from_intro(
            srt, title="Nightfall Harbour", models=[model]) == ("", "")


def _intro_srt(text: str) -> str:
    return _srt(("00:00:15,000", "00:00:20,000", text))


def _batch_answer(*entries) -> str:
    return json.dumps({"tracks": list(entries)})


class TestIntroLanes:
    """The tracks shared out among as many requests at once as the model
    takes, each holding fewer, none more than the setting."""

    INTROS = [aicommentarynames.Intro(_intro_srt("Hi, I'm Speaker %d." % at),
                                      "Commentary 1", "Quillfeather Lane")
              for at in range(1, 6)]

    def _run(self, monkeypatch, jobs: int, setting: str) -> list[int]:
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "on")
        monkeypatch.setenv("commentaryNamesBatch", setting)
        asked: list[int] = []
        lock = threading.Lock()

        def ask(models, system, request, **_kw):
            tracks = request.count("Track ")
            with lock:
                asked.append(tracks)
            return _batch_answer(*[
                {"n": n, "name": "Commentary by Speaker %d" % n,
                 "confidence": "high", "why": "named"}
                for n in range(1, tracks + 1)]), "lane-model"

        monkeypatch.setattr(aicommentarynames, "_ask", ask)
        monkeypatch.setattr(aicommentarynames, "name_from_intro",
                            lambda *a, **k: ("Commentary alone", "lane-model"))
        model = replace(_fake_model("lane-model"), jobs=jobs)
        results = aicommentarynames.names_from_intros(
            self.INTROS, title="Quillfeather Lane", models=[model])
        assert all(name for name, _note in results)
        return sorted(asked, reverse=True)

    def test_as_many_requests_as_the_model_takes(self, monkeypatch):
        # Five tracks that one request could hold, and two lanes: three and
        # two at once.
        assert self._run(monkeypatch, jobs=2, setting="8") == [3, 2]

    def test_more_requests_where_the_setting_holds_fewer(self, monkeypatch):
        # Five tracks at most two a request: three requests, two at a time.
        assert self._run(monkeypatch, jobs=2, setting="2") == [2, 2]

    def test_one_lane_asks_as_few_requests_as_the_setting_allows(
            self, monkeypatch):
        assert self._run(monkeypatch, jobs=1, setting="8") == [5]
        # Evened out where it takes more than one: three and two, not four
        # and one.
        assert self._run(monkeypatch, jobs=1, setting="4") == [3, 2]


class TestIntroBatching:
    """One request at a time (``jobs`` 1), so the stub answers in order;
    sharing out among several is :class:`TestIntroLanes`."""

    INTROS = [
        aicommentarynames.Intro(_intro_srt("Hi, I'm director Wenna Castellane."),
                                "Commentary 1", "Quillfeather Lane S01E01"),
        aicommentarynames.Intro(_intro_srt("This is actor Oriel Pask."),
                                "Commentary 1", "Quillfeather Lane S01E02"),
        aicommentarynames.Intro(_intro_srt("Hello, Maren Halvorsen here."),
                                "Commentary 1", "Quillfeather Lane S01E03"),
    ]

    def _asks(self, stub):
        return [call for call in stub.calls if call.get("mode") == "ask"]

    def test_tracks_are_grouped_by_the_setting_and_named_by_number(
            self, monkeypatch):
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "on")
        monkeypatch.setenv("commentaryNamesBatch", "2")
        model = replace(_fake_model("batch-model"), jobs=1)
        stub = _StubServer([
            # Answered out of order: each name still goes to its own number.
            _batch_answer(
                {"n": 2, "name": "Commentary with actor Oriel Pask",
                 "confidence": "high", "why": "Oriel introduces himself"},
                {"n": 1, "name": "Commentary by director Wenna Castellane",
                 "confidence": "high", "why": "Wenna introduces herself"}),
            '{"name": "Commentary by film historian Maren Halvorsen", '
            '"confidence": "high", "why": "Maren introduces herself"}',
        ])
        stub.install(monkeypatch, model)

        results = aicommentarynames.names_from_intros(
            self.INTROS, title="Quillfeather Lane", year="2004",
            models=[model])

        assert [name for name, _note in results] == [
            "Commentary by director Wenna Castellane",
            "Commentary with actor Oriel Pask",
            "Commentary by film historian Maren Halvorsen"]
        assert all("batch-model" in note for _name, note in results)
        asks = self._asks(stub)
        assert len(asks) == 2
        # Two tracks in one request, the show said once; the third alone.
        assert asks[0]["system"] == aicommentarynames.INTROS_SYSTEM
        assert asks[0]["prompt"].count("Quillfeather Lane (2004)") == 1
        assert "Track 1" in asks[0]["prompt"] and "Track 2" in asks[0]["prompt"]
        assert "S01E02" in asks[0]["prompt"]
        assert "Maren" not in asks[0]["prompt"]
        assert asks[1]["system"] == aicommentarynames.INTRO_SYSTEM

    def test_bad_entries_are_dropped_and_left_out_tracks_asked_alone(
            self, monkeypatch):
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "on")
        monkeypatch.setenv("commentaryNamesBatch", "3")
        model = llmclient.Llm(url="http://localhost:9/v1", model="batch-model",
                              name="batch-model", api="openai",
                              context_tokens=200000, jobs=1)
        overlong = ("Commentary by " + "Maren Halvorsen " * 12).strip()
        stub = _StubServer([
            _batch_answer(
                {"n": 1, "name": "Commentary 1", "confidence": "high",
                 "why": "generic"},
                {"n": 1, "name": "Commentary by director Wenna Castellane",
                 "confidence": "high", "why": "second answer for 1"},
                {"n": 2, "name": "Commentary with actor Oriel Pask",
                 "confidence": "medium", "why": "maybe"},
                {"n": 4, "name": "Commentary by Nobody Invented",
                 "confidence": "high", "why": "no such track"},
                {"n": True, "name": "Commentary by Nobody Invented",
                 "confidence": "high", "why": "not a number"}),
            # Track 3 was left out of the answer: asked on its own.
            json.dumps({"name": overlong, "confidence": "high",
                        "why": "too long"}),
        ])
        stub.install(monkeypatch, model)

        results = aicommentarynames.names_from_intros(
            self.INTROS, title="Quillfeather Lane", models=[model])

        assert [name for name, _note in results] == ["", "", ""]
        assert "unusable name" in results[0][1]
        assert "no clear introduction" in results[1][1]
        assert "unusable name" in results[2][1]
        asks = self._asks(stub)
        assert [ask["system"] for ask in asks] == [
            aicommentarynames.INTROS_SYSTEM, aicommentarynames.INTRO_SYSTEM]
        assert "Maren Halvorsen" in asks[1]["prompt"]
        assert "Oriel Pask" not in asks[1]["prompt"]

    def test_an_unreadable_batch_is_asked_one_track_at_a_time(
            self, monkeypatch):
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "on")
        monkeypatch.setenv("commentaryNamesBatch", "2")
        model = replace(_fake_model("batch-model"), jobs=1)
        stub = _StubServer([
            "I could not decide.",
            '{"name": "Commentary by director Wenna Castellane", '
            '"confidence": "high", "why": "she says so"}',
            '{"name": null, "confidence": "low", "why": "nobody named"}',
        ])
        stub.install(monkeypatch, model)
        usage = aicommentarynames.Usage()

        results = aicommentarynames.names_from_intros(
            self.INTROS[:2], title="Quillfeather Lane", models=[model],
            usage=usage)

        assert results[0][0] == "Commentary by director Wenna Castellane"
        assert results[1][0] == "" and "no clear introduction" in results[1][1]
        assert [ask["system"] for ask in self._asks(stub)] == [
            aicommentarynames.INTROS_SYSTEM, aicommentarynames.INTRO_SYSTEM,
            aicommentarynames.INTRO_SYSTEM]
        # Every request is counted, the unreadable batch's too.
        assert usage.requests == 3

    def test_a_failed_batch_is_asked_one_track_at_a_time(self, monkeypatch):
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "on")
        monkeypatch.setenv("commentaryNamesBatch", "2")
        model = replace(_fake_model("batch-model"), jobs=1)
        stub = _StubServer([
            llmclient.LlmError("server went away"),
            '{"name": "Commentary by director Wenna Castellane", '
            '"confidence": "high", "why": "she says so"}',
            '{"name": "Commentary with actor Oriel Pask", '
            '"confidence": "high", "why": "he says so"}',
        ])
        stub.install(monkeypatch, model)

        results = aicommentarynames.names_from_intros(
            self.INTROS[:2], title="Quillfeather Lane", models=[model],
            log=lambda _line: None)

        assert [name for name, _note in results] == [
            "Commentary by director Wenna Castellane",
            "Commentary with actor Oriel Pask"]

    def test_tracks_without_openings_and_the_switch_ask_nothing(
            self, monkeypatch):
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "on")
        model = replace(_fake_model("batch-model"), jobs=1)
        stub = _StubServer([])
        stub.install(monkeypatch, model)
        late = _srt(("00:07:00,000", "00:07:05,000", "Too late to count."))
        assert aicommentarynames.names_from_intros(
            [aicommentarynames.Intro(late), aicommentarynames.Intro("")],
            models=[model]) == [("", ""), ("", "")]
        monkeypatch.setenv(aicommentarynames.SWITCH_VARIABLE, "off")
        assert aicommentarynames.names_from_intros(
            self.INTROS, models=[model]) == [("", "")] * 3
        assert self._asks(stub) == []

    def test_parse_intros_answer_needs_a_list_of_tracks(self):
        assert aicommentarynames.parse_intros_answer("no json", 2) is None
        assert aicommentarynames.parse_intros_answer('{"name": "x"}', 2) is None
        parsed = aicommentarynames.parse_intros_answer(_batch_answer(
            {"n": 2, "name": "Commentary by director Wenna Castellane",
             "confidence": "high", "why": "intro"},
            "not an entry", {"n": "1", "name": "x", "confidence": "high"}), 2)
        assert parsed == {2: ("Commentary by director Wenna Castellane",
                              "intro", False)}



