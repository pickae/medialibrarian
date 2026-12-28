"""Tests for report-only Letterboxd match suggestions - medialib.lib.ailetterboxd.

What is pinned:
- prompt construction for ambiguous matches (both directions) and unmatched
  Letterboxd entries (with close Plex candidates and with none);
- strict JSON parsing and guards rejecting invented candidate indices,
  non-integer/non-positive TMDb ids, and conflicting TMDb ids;
- report formatting saying every model decision clearly as report-only;
- full sync-run integration verifying suggestions reach the report while Plex
  and sync state are NEVER mutated;
- switch off, no model available, LlmError handling/fallback, and modelmeter
  recording;
- batching: entries split by the ``letterboxdMatchBatch`` setting, a batch
  answer mapped to its entries by number with unknown or duplicate numbers
  dropped, and a failed or unstructured batch asked one entry at a time.
"""

from __future__ import annotations

import contextlib
import json
import zipfile

import pytest

from medialib.cli import videoserver_sync as sync
from medialib.lib import ailetterboxd, llmclient, modelmeter, syncplex
from medialib.lib.filmmatch import Film, Found
from medialib.lib.plexserver import Library, Movie

pytestmark = pytest.mark.pure


class _Model:
    """Stand-in model recording prompts and returning canned answers or errors."""

    def __init__(self, answers, *, can_search: bool = True, name: str = "stand-in"):
        self._answers = list(answers) if isinstance(answers, list) else [answers]
        self.can_search = can_search
        self.name = self.model = name
        self.asked: list[tuple[str, str]] = []
        self.purpose = ""
        self.used_search = False

    def searching(self, purpose: str = ""):
        self.purpose = purpose
        if self.can_search:
            self.used_search = True
            return self
        return None

    @contextlib.contextmanager
    def serving(self, log):
        yield self

    def ask(self, system: str, prompt: str, tally=None):
        self.asked.append((system, prompt))
        reply = self._answers.pop(0) if len(self._answers) > 1 else self._answers[0]
        if isinstance(reply, Exception):
            raise reply
        if tally is not None:
            tally.add(1.5, 35, 400)
        return reply


def _movie(key: str, title: str, year: str, *, played: bool = False,
           tmdb: str = "", imdb: str = "", aliases: tuple = ()) -> Movie:
    return Movie(key, Film(title, year, tmdb=tmdb, imdb=imdb, aliases=aliases),
                 played, "Films")


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv(ailetterboxd.SWITCH_VARIABLE, "on")


# --- candidate collection & prompt construction -------------------------------

class TestPromptAndCandidates:
    def test_prompt_for_ambiguous_plex_candidates(self):
        entry = ailetterboxd.Entry(
            status="ambiguous",
            subject=Film("Crash", ""),
            candidates=(
                Film("Crash", "1996", tmdb="883"),
                Film("Crash", "2004", tmdb="1640", aliases=("L.A. Crash",)),
            ),
            direction="plex",
            how="title, no year to compare",
        )
        text = ailetterboxd.prompt(entry)
        assert "Letterboxd film matched more than one Plex film" in text
        assert "title, no year to compare" in text
        assert "Crash (year unknown)" in text
        assert "1. Crash (1996) [tmdb:883]" in text
        assert "2. Crash (2004) aka: L.A. Crash [tmdb:1640]" in text
        assert "<1..2 or null>" in text

    def test_prompt_for_ambiguous_letterboxd_candidates(self):
        entry = ailetterboxd.Entry(
            status="ambiguous",
            subject=Film("Harbour Tales", "1977"),
            candidates=(
                Film("The Harbour Tales", "1977"),
                Film("Harbour Tales, The", "1977"),
            ),
            direction="letterboxd",
            how="title",
        )
        text = ailetterboxd.prompt(entry)
        assert "Plex film matched more than one Letterboxd film" in text
        assert "## Plex entry" in text
        assert "## Candidate Letterboxd films" in text
        assert "1. The Harbour Tales (1977)" in text
        assert "2. Harbour Tales, The (1977)" in text

    def test_prompt_for_unmatched_entry_with_and_without_candidates(self):
        with_cands = ailetterboxd.Entry(
            status="unmatched",
            subject=Film("Spirited Away", "2001"),
            candidates=(Film("Sen to Chihiro no Kamikakushi", "2001", tmdb="129"),),
        )
        text = ailetterboxd.prompt(with_cands)
        assert "had no automatic match in Plex" in text
        assert "1. Sen to Chihiro no Kamikakushi (2001) [tmdb:129]" in text
        assert "<1..1 or null>" in text

        no_cands = ailetterboxd.Entry(
            status="unmatched",
            subject=Film("Obscure Film", "1961"),
            candidates=(),
        )
        empty_text = ailetterboxd.prompt(no_cands)
        assert "no close candidate films were found" in empty_text
        assert "(none)" in empty_text
        assert '"choice": null' in empty_text

    def test_close_candidates_finds_translated_same_year_and_subtitle_matches(self):
        pool = [
            Film("Sen to Chihiro no Kamikakushi", "2001", tmdb="129"),
            Film("Birdman or (The Unexpected Virtue of Ignorance)", "2014", tmdb="194662"),
            Film("Totally Unrelated", "1985"),
            Film("Wrong Id Same Year", "2001", tmdb="999"),
        ]
        # Same year surfaces translated title; conflicting TMDb id is vetoed.
        found_2001 = ailetterboxd.close_candidates(
            Film("Spirited Away", "2001", tmdb="129"), pool)
        assert [f.title for f in found_2001] == ["Sen to Chihiro no Kamikakushi"]

        # Subtitle containment surfaces Birdman (2014) at #1.
        found_birdman = ailetterboxd.close_candidates(Film("Birdman", "2014"), pool)
        assert [f.title for f in found_birdman] == [
            "Birdman or (The Unexpected Virtue of Ignorance)"]

        # Distant film not in Plex yields no candidates.
        assert ailetterboxd.close_candidates(Film("Silent Era Classic", "1927"), pool) == ()

    def test_collect_entries_gathers_ambiguous_before_unmatched(self):
        movies = [
            _movie("1", "Harbour Tales", "1977"),
            _movie("2", "Sen to Chihiro no Kamikakushi", "2001", tmdb="129"),
            _movie("3", "Matched Already", "2020"),
        ]
        films = [
            Film("The Harbour Tales", "1977"),
            Film("Harbour Tales, The", "1977"),
            Film("Spirited Away", "2001"),
            Film("Matched Already", "2020"),
            Film("Not In Library", "1952"),
        ]
        entries = ailetterboxd.collect_entries(movies, films, [
            (movies[0].film, Found(None, tuple(films[:2]), "title"))])
        assert len(entries) == 2
        assert entries[0].status == "ambiguous"
        assert entries[0].direction == "letterboxd"
        assert entries[0].subject.title == "Harbour Tales"
        assert entries[1].status == "unmatched"
        assert entries[1].subject.title == "Spirited Away"
        assert [c.title for c in entries[1].candidates] == [
            "Sen to Chihiro no Kamikakushi"]


# --- strict JSON parsing & guards --------------------------------------------

class TestStrictParsingAndGuards:
    def _entry(self, count: int = 2) -> ailetterboxd.Entry:
        cands = (
            Film("Crash", "1996", tmdb="883"),
            Film("Crash", "2004", tmdb="1640"),
        )[:count]
        return ailetterboxd.Entry(
            status="ambiguous" if count > 1 else "unmatched",
            subject=Film("Crash", ""),
            candidates=cands,
        )

    def test_valid_candidate_choice_wrapped_in_fence(self):
        raw = (
            'Sure:\n```json\n{"choice": 2, "tmdb": 1640, "confidence": "HIGH", '
            '"reason": "  Matches the 2004 ensemble film.  "}\n```'
        )
        suggestion = ailetterboxd.parse_answer(raw, self._entry(2), model="m")
        assert suggestion.rejected == ""
        assert suggestion.choice_index == 2
        assert suggestion.choice == Film("Crash", "2004", tmdb="1640")
        assert suggestion.tmdb == "1640"
        assert suggestion.confidence == "high"
        assert suggestion.reason == "Matches the 2004 ensemble film."

    def test_valid_null_choice_with_positive_integer_tmdb(self):
        entry = ailetterboxd.Entry(status="unmatched", subject=Film("Spirited Away", "2001"))
        s_int = ailetterboxd.parse_answer(
            '{"choice": null, "tmdb": 129, "confidence": "high", "reason": "TMDb 129."}',
            entry)
        assert s_int.rejected == ""
        assert s_int.choice is None
        assert s_int.tmdb == "129"

        s_str = ailetterboxd.parse_answer(
            '{"choice": "none", "tmdb": "00129", "confidence": "medium", "reason": "ok"}',
            entry)
        assert s_str.rejected == ""
        assert s_str.choice is None
        assert s_str.tmdb == "129"

    def test_valid_explicit_no_match(self):
        suggestion = ailetterboxd.parse_answer(
            '{"choice": null, "tmdb": null, "confidence": "high", '
            '"reason": "Neither candidate is this film."}',
            self._entry(2))
        assert suggestion.rejected == ""
        assert suggestion.choice is None
        assert suggestion.tmdb == ""
        assert suggestion.reason == "Neither candidate is this film."

    @pytest.mark.parametrize("bad_choice", [0, -1, 3, 99, True, False, 1.5, "2", "Crash", [1]])
    def test_rejects_invented_or_invalid_candidate_index(self, bad_choice):
        import json
        raw = json.dumps({"choice": bad_choice, "tmdb": 1640,
                          "confidence": "high", "reason": "guessed"})
        suggestion = ailetterboxd.parse_answer(raw, self._entry(2))
        assert suggestion.rejected
        assert suggestion.choice is None
        assert suggestion.choice_index is None
        assert suggestion.tmdb == ""

    def test_rejects_choice_when_no_candidates_offered(self):
        entry = ailetterboxd.Entry(status="unmatched", subject=Film("Solo", "2018"))
        suggestion = ailetterboxd.parse_answer(
            '{"choice": 1, "tmdb": 348350, "confidence": "high", "reason": "picked"}',
            entry)
        assert "no candidates offered" in suggestion.rejected
        assert suggestion.choice is None
        assert suggestion.tmdb == ""

    @pytest.mark.parametrize(
        "bad_tmdb", [0, -12, True, False, 12.5, "tt0245429", "tmdb-129", "abc", "0"])
    def test_rejects_non_integer_or_non_positive_tmdb_id(self, bad_tmdb):
        import json
        raw = json.dumps({"choice": None, "tmdb": bad_tmdb,
                          "confidence": "medium", "reason": "bad id"})
        suggestion = ailetterboxd.parse_answer(raw, self._entry(2))
        assert "TMDb id" in suggestion.rejected
        assert suggestion.choice is None
        assert suggestion.tmdb == ""

    def test_rejects_tmdb_id_conflicting_with_candidate_or_subject(self):
        # Candidate 1 has tmdb="883", model claims 9999.
        conflict_cand = ailetterboxd.parse_answer(
            '{"choice": 1, "tmdb": 9999, "confidence": "high", "reason": "x"}',
            self._entry(2))
        assert "conflicts with candidate" in conflict_cand.rejected
        assert conflict_cand.choice is None
        assert conflict_cand.tmdb == ""

        # Subject already has tmdb="129", model claims 555.
        entry = ailetterboxd.Entry(
            status="unmatched", subject=Film("Spirited Away", "2001", tmdb="129"))
        conflict_subj = ailetterboxd.parse_answer(
            '{"choice": null, "tmdb": 555, "confidence": "high", "reason": "x"}',
            entry)
        assert "conflicts with entry" in conflict_subj.rejected
        assert conflict_subj.tmdb == ""

    @pytest.mark.parametrize("raw", ["not json at all", "[1, 2, 3]", "{}"])
    def test_rejects_non_json_or_empty_object(self, raw):
        suggestion = ailetterboxd.parse_answer(raw, self._entry(2))
        assert suggestion.rejected
        assert suggestion.choice is None
        assert suggestion.tmdb == ""


# --- execution, switch, errors, modelmeter -----------------------------------

class TestExecutionAndMetering:
    def test_switch_off_asks_no_model(self, monkeypatch):
        monkeypatch.setenv(ailetterboxd.SWITCH_VARIABLE, "off")
        entry = ailetterboxd.Entry(
            status="unmatched",
            subject=Film("Spirited Away", "2001"),
            candidates=(Film("Sen to Chihiro no Kamikakushi", "2001", tmdb="129"),),
        )
        model = _Model('{"choice": 1, "tmdb": 129, "confidence": "high", "reason": "ok"}')
        assert ailetterboxd.suggest_matches([entry], models=[model]) == []
        assert model.asked == []

    def test_no_model_available_returns_empty(self, monkeypatch):
        for name in (llmclient.API_VARIABLE, llmclient.URL_VARIABLE,
                     llmclient.HARNESS_VARIABLE):
            monkeypatch.delenv(name, raising=False)
        entry = ailetterboxd.Entry(
            status="unmatched",
            subject=Film("Spirited Away", "2001"),
            candidates=(Film("Sen to Chihiro no Kamikakushi", "2001", tmdb="129"),),
        )
        assert ailetterboxd.suggest_matches([entry]) == []

    def test_records_modelmeter_and_uses_search_when_available(self, tmp_path):
        entry = ailetterboxd.Entry(
            status="unmatched",
            subject=Film("Spirited Away", "2001"),
            candidates=(Film("Sen to Chihiro no Kamikakushi", "2001", tmdb="129"),),
        )
        model = _Model('{"choice": 1, "tmdb": 129, "confidence": "high", '
                       '"reason": "Original Japanese title."}', can_search=True)
        meter = tmp_path / "meter"
        suggestions = ailetterboxd.suggest_matches(
            [entry], models=[model], meter_file=str(meter))
        assert len(suggestions) == 1
        assert suggestions[0].choice == entry.candidates[0]
        assert model.used_search is True
        assert model.purpose == ailetterboxd.PURPOSE
        _spans, tally = modelmeter.gathered(str(meter))
        assert (tally.requests, tally.tokens, tally.read) == (1, 35, 400)

    def test_model_without_web_search_still_reasons_directly(self):
        entry = ailetterboxd.Entry(
            status="unmatched",
            subject=Film("Birdman", "2014"),
            candidates=(Film("Birdman or (The Unexpected Virtue of Ignorance)", "2014"),),
        )
        model = _Model('{"choice": 1, "tmdb": null, "confidence": "high", '
                       '"reason": "Same film with full subtitle."}', can_search=False)
        suggestions = ailetterboxd.suggest_matches([entry], models=[model])
        assert len(suggestions) == 1
        assert suggestions[0].choice == entry.candidates[0]
        assert model.used_search is False
        assert len(model.asked) == 1

    def test_llm_error_falls_back_to_next_model_or_reports_error(self, tmp_path):
        entry = ailetterboxd.Entry(
            status="unmatched",
            subject=Film("Spirited Away", "2001"),
            candidates=(Film("Sen to Chihiro no Kamikakushi", "2001", tmdb="129"),),
        )
        broken = _Model(llmclient.LlmError("server down"), name="first")
        backup = _Model('{"choice": 1, "tmdb": 129, "confidence": "high", '
                        '"reason": "Original title."}', name="second")
        suggestions = ailetterboxd.suggest_matches([entry], models=[broken, backup])
        assert suggestions[0].choice == entry.candidates[0]
        assert suggestions[0].model == "second"

        meter = tmp_path / "meter"
        failed = ailetterboxd.suggest_matches(
            [entry], models=[_Model(llmclient.LlmError("timeout"), name="only")],
            meter_file=str(meter))
        assert len(failed) == 1
        assert "timeout" in failed[0].rejected
        assert failed[0].choice is None
        assert modelmeter.gathered(str(meter))[1].requests == 0


# --- batching ----------------------------------------------------------------

def _invented_entries() -> list[ailetterboxd.Entry]:
    """Three unmatched entries with invented films, two candidates each."""
    return [
        ailetterboxd.Entry(
            status="unmatched", subject=Film(title, year),
            candidates=(Film(first, year), Film(second, year, tmdb=tmdb)))
        for title, year, first, second, tmdb in (
            ("The Copper Lantern", "2011", "Copper Lantern", "Lantern Hill", "7101"),
            ("Quiet Harbour", "1998", "Harbour of Quiet", "Harbour Lights", "7102"),
            ("Marrow Street", "2005", "Marrow Lane", "Rue Marrow", "7103"),
        )
    ]


def _batch_answer(*items: dict) -> str:
    import json
    return json.dumps({"entries": list(items)})


class TestBatching:
    def test_entries_split_into_batches_by_the_setting(self, monkeypatch):
        monkeypatch.setenv("letterboxdMatchBatch", "2")
        entries = _invented_entries()
        model = _Model([
            _batch_answer({"n": 1, "choice": 1, "tmdb": None,
                           "confidence": "high", "reason": "a"},
                          {"n": 2, "choice": None, "tmdb": None,
                           "confidence": "low", "reason": "b"}),
            '{"choice": 2, "tmdb": 7103, "confidence": "medium", "reason": "c"}',
        ])
        suggestions = ailetterboxd.suggest_matches(entries, models=[model])
        assert [system for system, _prompt in model.asked] == [
            ailetterboxd.BATCH_SYSTEM, ailetterboxd.SYSTEM]
        first_prompt = model.asked[0][1]
        assert "# Entry 1 (choice: 1..2 or null)" in first_prompt
        assert "# Entry 2" in first_prompt and "# Entry 3" not in first_prompt
        assert "The Copper Lantern (2011)" in first_prompt
        assert "Quiet Harbour (1998)" in first_prompt
        assert "Marrow Street (2005)" in model.asked[1][1]
        assert [s.entry for s in suggestions] == entries
        assert suggestions[0].choice == entries[0].candidates[0]
        assert suggestions[1].choice is None and not suggestions[1].rejected
        assert suggestions[2].choice == entries[2].candidates[1]

    def test_batch_answer_mapped_to_entries_by_number(self, monkeypatch):
        monkeypatch.setenv("letterboxdMatchBatch", "3")
        entries = _invented_entries()
        model = _Model(_batch_answer(
            {"n": 3, "choice": 2, "tmdb": 7103, "confidence": "high", "reason": "c"},
            {"n": 1, "choice": 2, "tmdb": None, "confidence": "low", "reason": "a"},
            {"n": 2, "choice": 1, "tmdb": None, "confidence": "medium", "reason": "b"},
        ), name="batcher")
        suggestions = ailetterboxd.suggest_matches(entries, models=[model])
        assert len(model.asked) == 1
        assert [s.choice for s in suggestions] == [
            entries[0].candidates[1], entries[1].candidates[0],
            entries[2].candidates[1]]
        assert [s.reason for s in suggestions] == ["a", "b", "c"]
        assert {s.model for s in suggestions} == {"batcher"}

    def test_unknown_duplicate_and_missing_numbers(self, monkeypatch):
        monkeypatch.setenv("letterboxdMatchBatch", "3")
        entries = _invented_entries()
        model = _Model(_batch_answer(
            {"n": 1, "choice": 1, "tmdb": None, "confidence": "high", "reason": "kept"},
            {"n": 1, "choice": 2, "tmdb": None, "confidence": "high", "reason": "dup"},
            {"n": 4, "choice": 1, "tmdb": None, "confidence": "high", "reason": "x"},
            {"n": True, "choice": 1, "tmdb": None, "confidence": "high", "reason": "x"},
            {"n": "2", "choice": 1, "tmdb": None, "confidence": "high", "reason": "x"},
            {"n": 3, "choice": 5, "tmdb": None, "confidence": "high", "reason": "x"},
        ))
        suggestions = ailetterboxd.suggest_matches(entries, models=[model])
        assert len(model.asked) == 1
        assert suggestions[0].choice == entries[0].candidates[0]
        assert suggestions[0].reason == "kept"
        assert "left it out" in suggestions[1].rejected
        assert suggestions[1].choice is None
        assert "invented candidate index 5" in suggestions[2].rejected
        assert suggestions[2].choice is None

    def test_batch_guards_match_a_single_answer(self):
        entries = _invented_entries()
        answer = _batch_answer(
            {"n": 1, "choice": 1, "tmdb": 0, "confidence": "high", "reason": "x"},
            {"n": 2, "choice": 2, "tmdb": 9999, "confidence": "high", "reason": "x"},
            {"n": 3, "choice": "2", "tmdb": None, "confidence": "high", "reason": "x"},
        )
        batched = ailetterboxd.parse_batch_answer(answer, entries)
        assert batched is not None
        import json
        for suggestion, item, entry in zip(
                batched, json.loads(answer)["entries"], entries, strict=True):
            single = ailetterboxd.parse_answer(json.dumps(item), entry)
            assert suggestion.rejected and suggestion.rejected == single.rejected

    @pytest.mark.parametrize("raw", [
        "not json", '{"choice": 1}', '{"entries": {"n": 1}}',
        '{"entries": [{"n": 9, "choice": 1}]}', "[]"])
    def test_unstructured_batch_answer_is_none(self, raw):
        assert ailetterboxd.parse_batch_answer(raw, _invented_entries()) is None

    def test_failed_batch_falls_back_to_one_at_a_time(self, monkeypatch, tmp_path):
        monkeypatch.setenv("letterboxdMatchBatch", "3")
        entries = _invented_entries()
        model = _Model([
            llmclient.LlmError("too long"),
            '{"choice": 1, "tmdb": null, "confidence": "high", "reason": "a"}',
            '{"choice": null, "tmdb": null, "confidence": "low", "reason": "b"}',
            '{"choice": 2, "tmdb": 7103, "confidence": "high", "reason": "c"}',
        ])
        meter = tmp_path / "meter"
        suggestions = ailetterboxd.suggest_matches(
            entries, models=[model], meter_file=str(meter))
        assert [system for system, _prompt in model.asked] == [
            ailetterboxd.BATCH_SYSTEM] + [ailetterboxd.SYSTEM] * 3
        assert [s.reason for s in suggestions] == ["a", "b", "c"]
        assert suggestions[2].choice == entries[2].candidates[1]
        assert modelmeter.gathered(str(meter))[1].requests == 3

    def test_unparsed_batch_answer_falls_back_to_one_at_a_time(self, monkeypatch):
        monkeypatch.setenv("letterboxdMatchBatch", "2")
        entries = _invented_entries()[:2]
        model = _Model([
            "I could not decide.",
            '{"choice": 1, "tmdb": null, "confidence": "high", "reason": "a"}',
            '{"choice": 2, "tmdb": 7102, "confidence": "high", "reason": "b"}',
        ])
        suggestions = ailetterboxd.suggest_matches(entries, models=[model])
        assert len(model.asked) == 3
        assert [s.choice for s in suggestions] == [
            entries[0].candidates[0], entries[1].candidates[1]]

    def test_batch_falls_to_the_next_model_before_one_at_a_time(self, monkeypatch):
        monkeypatch.setenv("letterboxdMatchBatch", "3")
        entries = _invented_entries()
        broken = _Model(llmclient.LlmError("server down"), name="first")
        backup = _Model(_batch_answer(
            *({"n": n, "choice": 1, "tmdb": None, "confidence": "high",
               "reason": "r%d" % n} for n in (1, 2, 3))), name="second")
        suggestions = ailetterboxd.suggest_matches(entries, models=[broken, backup])
        assert len(backup.asked) == 1
        assert [s.model for s in suggestions] == ["second"] * 3


# --- report formatting & report-only guarantee in full sync ------------------

class _Server:
    account = "1"

    def __init__(self, *movies: Movie):
        self._movies = list(movies)
        self.marked: list[str] = []
        self.rated: list[tuple[str, int]] = []
        self.watchlist_added: list[str] = []

    def library(self, cache, whole=False):
        return Library(list(self._movies), {"movies": []}, cache is None or whole)

    def mark_played(self, movie: Movie):
        self.marked.append(movie.key)

    def rate(self, movie: Movie, rating: int):
        self.rated.append((movie.key, rating))

    def catalogue_key(self, film: Film):
        return ""

    def add_to_watchlist(self, key: str):
        self.watchlist_added.append(key)


def test_format_suggestions_covers_every_decision_kind():
    s_pick = ailetterboxd.Suggestion(
        entry=ailetterboxd.Entry(
            status="unmatched",
            subject=Film("Spirited Away", "2001"),
            candidates=(Film("Sen to Chihiro no Kamikakushi", "2001", tmdb="129"),),
        ),
        choice=Film("Sen to Chihiro no Kamikakushi", "2001", tmdb="129"),
        choice_index=1,
        tmdb="129",
        confidence="high",
        reason="Japanese original title.",
    )
    s_tmdb = ailetterboxd.Suggestion(
        entry=ailetterboxd.Entry(status="unmatched", subject=Film("Obscure", "1999")),
        tmdb="4242",
        confidence="medium",
        reason="Matched by year and title.",
    )
    s_none = ailetterboxd.Suggestion(
        entry=ailetterboxd.Entry(
            status="ambiguous",
            subject=Film("Harbour Tales", "1977"),
            candidates=(Film("The Harbour Tales", "1977"), Film("Harbour Tales, The", "1977")),
            direction="letterboxd",
        ),
        confidence="low",
        reason="Not enough detail to distinguish.",
    )
    s_bad = ailetterboxd.Suggestion(
        entry=ailetterboxd.Entry(status="unmatched", subject=Film("Broken", "2005")),
        rejected="invented candidate index 9 (no candidates offered)",
    )
    lines = ailetterboxd.format_suggestions([s_pick, s_tmdb, s_none, s_bad])
    assert "report only - nothing changed in Plex" in lines[0]
    assert "4 entry(s) reviewed" in lines[0]
    assert "Plex: Sen to Chihiro no Kamikakushi (2001) [tmdb:129]" in lines[1]
    assert "(high confidence)" in lines[1]
    assert "suggested tmdb:4242" in lines[2]
    assert "-> no match" in lines[3]
    assert "rejected: invented candidate index 9" in lines[4]


def test_without_a_model_the_library_is_not_searched_for_candidates(monkeypatch):
    monkeypatch.setattr(ailetterboxd.llmroster, "optional",
                        lambda task: ([], "no -A"))
    monkeypatch.setattr(ailetterboxd, "collect_entries", lambda *a, **k: 1 / 0)
    assert ailetterboxd.suggest_for_sync(
        [_movie("1", "Lantern", "2007")], [Film("Lanterns", "2007")]) == []


def test_sync_reports_model_suggestions_without_ever_mutating_plex_or_state(
        monkeypatch, tmp_path, capsys):
    # Export has Spirited Away (2001) rated 4.5 stars, which does NOT match
    # Plex's Japanese-titled movie deterministically.
    export = tmp_path / "export.zip"
    with zipfile.ZipFile(export, "w") as archive:
        archive.writestr(
            "watched.csv",
            "Date,Name,Year,Letterboxd URI\n"
            "2024-01-02,Spirited Away,2001,https://boxd.it/sa\n",
        )
        archive.writestr(
            "ratings.csv",
            "Date,Name,Year,Letterboxd URI,Rating\n"
            "2024-01-02,Spirited Away,2001,https://boxd.it/sa,4.5\n",
        )

    server = _Server(
        _movie("42", "Sen to Chihiro no Kamikakushi", "2001", played=False, tmdb="129"),
    )
    model = _Model(
        '{"choice": 1, "tmdb": 129, "confidence": "high", '
        '"reason": "Sen to Chihiro no Kamikakushi is Spirited Away."}',
        name="stub-reasoner",
    )
    monkeypatch.setattr(syncplex.plexserver, "from_environment",
                        lambda _account: server)
    monkeypatch.setattr(sync.tooldeps, "require_tools", lambda *a, **k: 0)
    monkeypatch.delenv("tmdbApiKey", raising=False)
    monkeypatch.setattr(
        ailetterboxd.llmroster, "optional", lambda task: ([model], ""))

    assert sync.main(["-w", "--from", "letterboxd=%s" % export, "--to", "plex",
                      "-S", str(tmp_path)]) == 0

    # CRITICAL GUARD: Plex was NEVER marked, rated, or added to watchlist.
    assert server.marked == []
    assert server.rated == []
    assert server.watchlist_added == []

    # State keeps Spirited Away with NO model-injected TMDb id.
    kept = json.loads((tmp_path / "letterboxd.json").read_text())
    assert [(film["title"], film["tmdb"]) for film in kept["read"]["films"]] == [
        ("Spirited Away", "")]
    assert kept["ids"] == {}

    # Suggestion and modelmeter rate line appear in the run output.
    output = capsys.readouterr().err
    assert "Model match suggestions (report only - nothing changed in Plex)" in output
    assert (
        "Spirited Away (2001) [unmatched] -> "
        "Plex: Sen to Chihiro no Kamikakushi (2001) [tmdb:129]"
    ) in output
    assert "(high confidence)" in output
    assert "letterboxd:" in output
