"""Tests for TMDb-backed IMDb id lookup and Plex/Jellyfin id tagging -
medialib.lib.tmdblookup and the modules it reads through: tmdbclient,
tmdbidentify, filmfolders and tmdbworklists.

What is pinned here: the exact certainty rule of the id lookup over the jq
null/empty edge cases (a missing primary title is the
literal word "null", an empty-string title is dropped, an empty alternative is
skipped while a null one is not), the curl argv the lookup hands the network, the
safety skips a rename records, and the no-key warning.

What the lookup does with a widened match is here - which candidate it settles
on, and which of the catalogue's spellings the folder is then renamed onto. What
COUNTS as the same title is not.
"""

import itertools
import json
import os
import pathlib
import re
import subprocess

import pytest

from medialib.lib import (
    aieditions,
    aifilmyear,
    aitmdb,
    filmfolders,
    imdbdata,
    titlematch,
    tmdbclient,
    tmdbidentify,
    tmdblookup,
    tmdbworklists,
    webfetch,
    webqueue,
)
from medialib.lib.safety import SkipLog

pytestmark = pytest.mark.stubbed

_BASE = tmdbclient._BASE


# --- the one way out to the network -------------------------------------------


class TestTheCallItselfKeepsTheKeyOffArgv:
    """argv is not private: /proc/<pid>/cmdline is readable by every account on
    the machine, and ingest-movies opens that window once per candidate folder.
    The config goes to curl on stdin, where nothing else can read it."""

    def _record(self, monkeypatch, rc=0, out=b"{}"):
        seen = {}

        def fake_run(argv, input=None, **_kwargs):
            seen["argv"] = argv
            seen["input"] = input
            return subprocess.CompletedProcess(argv, rc, out, b"")

        monkeypatch.setattr(subprocess, "run", fake_run)
        return seen

    def test_no_argument_carries_the_key_or_the_query(self, monkeypatch):
        seen = self._record(monkeypatch)
        tmdbclient._curl("https://example.test/search",
                         [("api_key", "SECRET"), ("query", "Some Movie")])
        assert seen["argv"] == ["curl", "--config", "-"]
        assert not any("SECRET" in argument for argument in seen["argv"])
        assert b"SECRET" in seen["input"]

    def test_the_config_asks_for_what_the_flags_did(self, monkeypatch):
        seen = self._record(monkeypatch)
        tmdbclient._curl("https://example.test/search", [("year", "2001")])
        lines = seen["input"].decode().splitlines()
        assert lines[0] == 'url = "https://example.test/search"'
        # -G -f -s -S, by their long names
        assert {"get", "fail", "silent", "show-error"} <= set(lines)
        assert 'data-urlencode = "year=2001"' in lines

    def test_a_stalled_connection_is_given_up_on(self, monkeypatch):
        """A connection that stops answering would otherwise hold the whole
        run; given up on, it is a failing curl like any other."""
        seen = self._record(monkeypatch)
        tmdbclient._curl("https://example.test/search", [])
        assert "max-time = 30" in seen["input"].decode().splitlines()

    def test_a_failing_curl_is_no_answer(self, monkeypatch):
        self._record(monkeypatch, rc=22)
        assert tmdbclient._curl("https://example.test/x", []) is None

    def _counting(self, monkeypatch, rcs):
        calls = []

        def fake_run(argv, input=None, **_kwargs):
            calls.append(input)
            return subprocess.CompletedProcess(argv, rcs[len(calls) - 1],
                                               b"{}", b"")

        monkeypatch.setattr(subprocess, "run", fake_run)
        monkeypatch.setattr(tmdbclient, "_PACER",
                            webqueue.Pacer(0))
        return calls

    def test_a_run_that_asks_to_remembers_the_answers(self, monkeypatch):
        """A full ingest asks the tagging's questions ahead and again at the
        end: the second asking is free."""
        calls = self._counting(monkeypatch, [0, 0])
        tmdbclient.remember_answers()
        try:
            for _ in range(2):
                assert tmdbclient._curl("https://example.test/a",
                                        [("q", "x")]) == "{}"
            assert tmdbclient._curl("https://example.test/a",
                                    [("q", "y")]) == "{}"
        finally:
            tmdbclient.remember_answers(False)
        assert len(calls) == 2

    def test_no_answer_is_not_remembered(self, monkeypatch):
        calls = self._counting(monkeypatch, [22, 0])
        tmdbclient.remember_answers()
        try:
            assert tmdbclient._curl("https://example.test/a", []) is None
            assert tmdbclient._curl("https://example.test/a", []) == "{}"
        finally:
            tmdbclient.remember_answers(False)
        assert len(calls) == 2

    def test_nothing_is_remembered_unless_asked(self, monkeypatch):
        calls = self._counting(monkeypatch, [0, 0])
        tmdbclient._curl("https://example.test/a", [])
        tmdbclient._curl("https://example.test/a", [])
        assert len(calls) == 2

    @pytest.mark.parametrize("raw,quoted", [
        ("plain", '"plain"'),
        ('say "hi"', '"say \\"hi\\""'),
        ("back\\slash", '"back\\\\slash"'),
        ("two\nlines", '"two\\nlines"'),
        ("a\tb", '"a\\tb"'),
    ])
    def test_a_value_is_quoted_the_way_the_config_syntax_reads_it(
            self, raw, quoted):
        """A title carries whatever the folder was named, and an unescaped quote
        in one would end the value early and turn the rest into directives."""
        assert webfetch.config_value(raw) == quoted


class TestTheIdInAUrlPath:
    """The value comes out of the API's own JSON and is spliced into a URL PATH,
    where a "/" or a "#" asks for something else entirely."""

    def test_a_number_is_itself(self):
        assert tmdbidentify._id_token(550) == "550"

    def test_a_missing_id_is_the_word_jq_prints(self):
        assert tmdbidentify._id_token(None) == "null"

    @pytest.mark.parametrize("value", ["../../other", "1/2", "1#x", "1 2", ""])
    def test_anything_that_is_not_a_number_is_not_an_id(self, value):
        assert tmdbidentify._id_token(value) == "null"


class TestTheTagASettledMatchCarries:
    """The id tag the tagging writes the film with, in the style the
    mediaServerNaming setting writes for."""

    def test_an_imdb_id_is_written_its_way(self, monkeypatch):
        match = tmdbidentify.Match(imdb="tt0120737")
        assert match.tag == "{imdb-tt0120737}"
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        assert match.tag == "[imdbid-tt0120737]"

    def test_a_film_imdb_never_catalogued_is_tagged_with_tmdb_s_own(self,
                                                                     monkeypatch):
        match = tmdbidentify.Match(tmdb="12345")
        assert match.tag == "{tmdb-12345}"
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        assert match.tag == "[tmdbid-12345]"

    def test_and_no_match_carries_no_tag(self):
        assert tmdbidentify.Match().tag == ""


# --- the id lookup's certainty rule -------------------------------------------


def _row(rid, title, original=None, date="1999-06-23"):
    return {"id": rid, "title": title, "original_title": original,
            "release_date": date}


def _detail(rid, alt_titles, ext_ids, runtimes, years):
    """One film document the way the lookup asks for it: its alternative
    titles, its external ids and every country's release date, appended to the
    film itself."""
    return json.dumps({
        "runtime": (runtimes or {}).get(rid),
        "alternative_titles": {"titles": [{"title": title}
                                          for title in alt_titles.get(rid, [])]},
        "external_ids": {"imdb_id": ext_ids.get(rid)},
        "release_dates": {"results": [
            {"iso_3166_1": "XX",
             "release_dates": [{"release_date": year + "-01-01T00:00:00.000Z"}]}
            for year in (years or {}).get(rid, [])]},
    })


def _install(monkeypatch, search, alt_titles, ext_ids, key="apikey",
             runtimes=None, years=None, second=None):
    """Stand the network in with canned answers and record the calls.

    ``search`` is the raw search body (or None for a curl that fails), and
    ``second`` the body of the ask that follows it when the first found nothing
    (the same body again when it is not given). ``alt_titles`` maps a candidate
    id to the alternative titles its document carries, ``ext_ids`` to its
    imdb_id, ``runtimes`` to the minutes TMDb states for it, and ``years`` to
    the release years its release_dates hold besides its primary one.
    """
    monkeypatch.setenv("tmdbApiKey", key)
    calls = []

    def fake_curl(url, params):
        calls.append((url, list(params)))
        if url == _BASE + "/search/movie":
            if second is not None and not any(k == "year" for k, _v in params):
                return second
            return search
        match = re.match(r"^" + re.escape(_BASE) + r"/movie/(\d+)$", url)
        if match:
            return _detail(int(match.group(1)), alt_titles, ext_ids, runtimes,
                           years)
        return None

    monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
    return calls


def _detail_url(rid) -> str:
    return _BASE + "/movie/%d" % rid


class TestTmdbImdbId:
    def test_no_key_is_no_answer(self, monkeypatch):
        calls = _install(monkeypatch, None, {}, {}, key="")
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == ""
        assert calls == []

    def test_an_unnormalisable_title_is_no_answer(self, monkeypatch):
        calls = _install(monkeypatch, None, {}, {})
        assert tmdbidentify.tmdb_imdb_id("!!!", "1999") == ""
        assert calls == []

    def test_a_failed_search_is_no_answer(self, monkeypatch):
        calls = _install(monkeypatch, None, {}, {})
        with pytest.raises(webqueue.NoAnswer):
            tmdbidentify.tmdb_imdb_id("Nighthawk", "1999")
        assert len(calls) == 1 and calls[0][0] == _BASE + "/search/movie"

    def test_a_namesake_that_did_not_answer_leaves_the_question_open(
            self, monkeypatch):
        """Two films of one title and year, one document that never came: the
        other one is not the film for want of a rival."""
        search = json.dumps({"results": [_row(1, "Nighthawk"),
                                         _row(2, "Nighthawk")]})
        _install(monkeypatch, search, {1: [], 2: []}, {1: "tt1", 2: "tt2"})
        answering = tmdbclient._curl
        monkeypatch.setattr(
            tmdbclient, "_curl", lambda url, params:
            None if url == _detail_url(2) else answering(url, params))
        with pytest.raises(webqueue.NoAnswer):
            tmdbidentify.tmdb_imdb_id("Nighthawk", "1999")

    def test_the_search_argv(self, monkeypatch):
        calls = _install(monkeypatch, json.dumps({"results": []}), {}, {})
        tmdbidentify.tmdb_imdb_id("Some Movie", "2001")
        url, params = calls[0]
        assert url == _BASE + "/search/movie"
        assert params == [("api_key", "apikey"), ("query", "Some Movie"),
                          ("year", "2001"), ("include_adult", "false")]

    def test_nothing_at_all_for_that_year_is_asked_again_without_one(
            self, monkeypatch):
        """The search that finds a film whose folder carries a year no release
        of it happened in. What the year is then worth is the rule's business,
        not the search's."""
        calls = _install(monkeypatch, json.dumps({"results": []}), {}, {})
        assert tmdbidentify.tmdb_imdb_id("Some Movie", "2001") == ""
        assert [params for _url, params in calls] == [
            [("api_key", "apikey"), ("query", "Some Movie"), ("year", "2001"),
             ("include_adult", "false")],
            [("api_key", "apikey"), ("query", "Some Movie"),
             ("include_adult", "false")]]

    def test_a_year_nothing_was_released_near_is_no_answer(self, monkeypatch):
        # both carry the title, so both are worth a document - and neither
        # document names a year anywhere near the one on the folder
        search = json.dumps({"results": [
            _row(1, "Nighthawk", date="1966-06-23"),
            _row(2, "Nighthawk", date="2005-06-23")]})
        calls = _install(monkeypatch, search, {1: [], 2: []}, {1: "tt1"})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1989") == ""
        assert [url for url, _params in calls] == [
            _BASE + "/search/movie", _detail_url(1), _detail_url(2)]

    def test_zero_matching_titles_is_no_answer(self, monkeypatch):
        search = json.dumps({"results": [_row(1, "Not Nighthawk")]})
        calls = _install(monkeypatch, search, {1: []}, {})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == ""
        # one candidate in the year, so its document was read
        assert [url for url, _params in calls] == [
            _BASE + "/search/movie", _detail_url(1)]

    def test_the_document_is_asked_for_in_one_call(self, monkeypatch):
        calls = _install(monkeypatch, json.dumps({"results": [_row(1, "Nighthawk")]}),
                         {1: []}, {1: "tt0120737"})
        tmdbidentify.tmdb_imdb_id("Nighthawk", "1999")
        url, params = calls[1]
        assert url == _detail_url(1)
        assert params == [("api_key", "apikey"),
                          ("append_to_response",
                           "alternative_titles,translations,external_ids,release_dates")]

    def test_a_single_match_returns_the_id(self, monkeypatch):
        search = json.dumps({"results": [
            _row(1, "Nighthawk"), _row(2, "Other", date="1998-01-01")]})
        calls = _install(monkeypatch, search, {1: [], 2: []}, {1: "tt0120737"})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == "tt0120737"
        # the other release is near enough the year to be worth reading, and
        # turns out to carry a different title
        assert [url for url, _params in calls] == [
            _BASE + "/search/movie", _detail_url(1), _detail_url(2)]

    @pytest.mark.parametrize("imdb", [
        "tt../../etc", "tt0120737/../x", "tt", "tt0120737\n", "tt12a"])
    def test_an_id_that_is_not_one_is_no_answer(self, monkeypatch, imdb):
        """The id goes into a folder name and a path: what TMDb holds is taken
        only when it is IMDb's own shape."""
        search = json.dumps({"results": [_row(1, "Nighthawk")]})
        _install(monkeypatch, search, {1: []}, {1: imdb})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == ""

    def test_two_matching_candidates_is_no_answer(self, monkeypatch):
        # the second carries the title only on its original title - the whole
        # point of the alternative/original scan
        search = json.dumps({"results": [
            _row(1, "Nighthawk"), _row(2, "The Grey Rider", original="Nighthawk")]})
        # Both carry an id, so both are answers this could settle on and the
        # pair of them is what makes it uncertain.
        calls = _install(monkeypatch, search, {1: [], 2: []},
                         {1: "tt1", 2: "tt2"})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == ""
        assert [url for url, _params in calls] == [
            _BASE + "/search/movie", _detail_url(1), _detail_url(2)]

    def test_an_alternative_title_is_a_match(self, monkeypatch):
        search = json.dumps({"results": [_row(1, "The Movie")]})
        _install(monkeypatch, search, {1: ["Nighthawk"]}, {1: "tt0000001"})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == "tt0000001"

    def test_an_original_title_is_a_match(self, monkeypatch):
        search = json.dumps({"results": [_row(1, "The Grey Rider",
                                              original="Nighthawk")]})
        _install(monkeypatch, search, {1: []}, {1: "tt0000002"})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == "tt0000002"

    def test_a_missing_primary_is_the_word_null_not_a_match(self, monkeypatch):
        # jq -r prints the literal "null" for a missing title; it is compared
        # (and missed) like any other title, not skipped as if it were empty
        search = json.dumps({"results": [_row(1, None, original="Nighthawk")]})
        _install(monkeypatch, search, {1: []}, {1: "tt0000003"})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == "tt0000003"

    def test_a_null_alternative_is_skipped_not_matched(self, monkeypatch):
        # `.title // empty`: a null/missing alternative is skipped, whereas the
        # search's missing primary above is not
        monkeypatch.setenv("tmdbApiKey", "apikey")

        def fake_curl(url, _params):
            if url == _BASE + "/search/movie":
                return json.dumps({"results": [_row(1, "The Movie")]})
            if url == _detail_url(1):
                # an alternative with no title key at all
                return json.dumps({"alternative_titles": {"titles": [{}]},
                                   "external_ids": {"imdb_id": "tt0000004"}})
            return None
        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
        # the null alternative is skipped; the primary "The Movie" does not match
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == ""

    def test_a_non_tt_imdb_id_is_no_answer(self, monkeypatch):
        search = json.dumps({"results": [_row(1, "Nighthawk")]})
        _install(monkeypatch, search, {1: []}, {1: "not-an-id"})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == ""

    def test_a_missing_imdb_id_is_no_answer(self, monkeypatch):
        search = json.dumps({"results": [_row(1, "Nighthawk")]})
        _install(monkeypatch, search, {1: []}, {})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == ""

    def test_a_document_that_cannot_be_read_is_no_answer(self, monkeypatch):
        """The one call carries the titles, the id and the dates together, so a
        candidate TMDb no longer has is a candidate nothing is known about -
        and nothing is what it matches on."""
        calls = []

        def fake_curl(url, _params):
            calls.append(url)
            if url == _BASE + "/search/movie":
                return json.dumps({"results": [_row(1, "Nighthawk")]})
            return ""  # the document is not there
        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
        monkeypatch.setenv("tmdbApiKey", "apikey")
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == ""
        assert calls[-1] == _detail_url(1)


class TestImdbOfTmdb:
    def _install(self, monkeypatch, body, key="apikey"):
        if key:
            monkeypatch.setenv("tmdbApiKey", key)
        else:
            monkeypatch.delenv("tmdbApiKey", raising=False)
        calls = []

        def fake_curl(url, params):
            calls.append((url, list(params)))
            return body

        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
        return calls

    def test_the_external_ids_are_asked_for_that_film(self, monkeypatch):
        calls = self._install(monkeypatch, '{"imdb_id": "tt0000003"}')
        assert tmdbidentify.imdb_of_tmdb("12345") == "tt0000003"
        assert calls == [(_BASE + "/movie/12345/external_ids",
                          [("api_key", "apikey")])]

    def test_no_key_asks_nothing(self, monkeypatch):
        calls = self._install(monkeypatch, '{"imdb_id": "tt0000003"}', key="")
        assert tmdbidentify.imdb_of_tmdb("12345") == ""
        assert calls == []

    @pytest.mark.parametrize("body", [
        "", "not json", '{"imdb_id": null}', '{"imdb_id": ""}',
        '{"imdb_id": "nm0000001"}', '{"imdb_id": "tt../../etc"}',
        '{"imdb_id": "tt"}', '{"imdb_id": "tt0000003\\n"}'])
    def test_no_usable_answer_is_no_id(self, monkeypatch, body):
        self._install(monkeypatch, body)
        assert tmdbidentify.imdb_of_tmdb("12345") == ""

    def test_a_number_that_is_not_one_is_never_put_in_the_url(self, monkeypatch):
        calls = self._install(monkeypatch, '{"imdb_id": "tt0000003"}')
        assert tmdbidentify.imdb_of_tmdb("../search") == ""
        assert calls == []


class TestWhatTheLengthSettles:
    """The rule past the plain one: what a release year elsewhere answers for,
    and what the film's own length is - and is not - allowed to decide."""

    def test_a_release_year_elsewhere_answers_for_the_folder(self, monkeypatch):
        """The primary date is the premiere and the folder was named from the
        release a year later. One film, two true years, and no length needed to
        say so."""
        search = json.dumps({"results": [_row(1, "Nighthawk", date="1998-09-01")]})
        _install(monkeypatch, search, {1: []}, {1: "tt0000001"},
                 years={1: ["1999"]})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == "tt0000001"

    def test_two_films_of_one_title_and_year_are_told_apart_by_length(
            self, monkeypatch):
        search = json.dumps({"results": [_row(1, "Nighthawk"), _row(2, "Nighthawk")]})
        _install(monkeypatch, search, {1: [], 2: []}, {1: "tt1", 2: "tt2"},
                 runtimes={1: 90, 2: 150})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999",
                                       lambda: 150 * 60.0) == "tt2"

    def test_a_candidate_nobody_can_measure_keeps_it_uncertain(self, monkeypatch):
        """The film on the disk fits one of them, and the other states no
        runtime at all - so nothing rules it out, and one of two is still not
        an answer."""
        search = json.dumps({"results": [_row(1, "Nighthawk"), _row(2, "Nighthawk")]})
        _install(monkeypatch, search, {1: [], 2: []}, {1: "tt1", 2: "tt2"},
                 runtimes={1: 150})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999",
                                       lambda: 150 * 60.0) == ""

    def test_and_so_does_a_film_nothing_on_disk_can_measure(self, monkeypatch):
        search = json.dumps({"results": [_row(1, "Nighthawk"), _row(2, "Nighthawk")]})
        _install(monkeypatch, search, {1: [], 2: []}, {1: "tt1", 2: "tt2"},
                 runtimes={1: 90, 2: 150})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999", lambda: 0.0) == ""

    def test_a_length_that_fits_neither_is_no_answer(self, monkeypatch):
        search = json.dumps({"results": [_row(1, "Nighthawk"), _row(2, "Nighthawk")]})
        _install(monkeypatch, search, {1: [], 2: []}, {1: "tt1", 2: "tt2"},
                 runtimes={1: 90, 2: 150})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999",
                                       lambda: 200 * 60.0) == ""

    def test_a_year_off_by_one_is_named_when_the_length_agrees(self, monkeypatch):
        """No release of it happened in the year on the folder, so the year has
        been given up on - and the length is what stands in its place."""
        second = json.dumps({"results": [_row(1, "Nighthawk", date="2000-06-23")]})
        _install(monkeypatch, json.dumps({"results": []}), {1: []},
                 {1: "tt0000009"}, runtimes={1: 120}, second=second)
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999",
                                       lambda: 121 * 60.0) == "tt0000009"

    def test_and_is_not_named_without_a_length_to_agree(self, monkeypatch):
        second = json.dumps({"results": [_row(1, "Nighthawk", date="2000-06-23")]})
        _install(monkeypatch, json.dumps({"results": []}), {1: []},
                 {1: "tt0000009"}, runtimes={1: 120}, second=second)
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == ""

    def test_nor_when_the_length_disagrees(self, monkeypatch):
        second = json.dumps({"results": [_row(1, "Nighthawk", date="2000-06-23")]})
        _install(monkeypatch, json.dumps({"results": []}), {1: []},
                 {1: "tt0000009"}, runtimes={1: 120}, second=second)
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999",
                                       lambda: 90 * 60.0) == ""

    def test_a_year_further_off_than_one_is_not_reached_by_a_length(
            self, monkeypatch):
        second = json.dumps({"results": [_row(1, "Nighthawk", date="2003-06-23")]})
        _install(monkeypatch, json.dumps({"results": []}), {1: []},
                 {1: "tt0000009"}, runtimes={1: 120}, second=second)
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999",
                                       lambda: 120 * 60.0) == ""

    def test_the_disk_is_not_read_when_the_year_settled_it(self, monkeypatch):
        """The probe costs an ffprobe of every film in the library, so it is
        asked for only by the ones the plain rule could not name."""
        search = json.dumps({"results": [_row(1, "Nighthawk")]})
        _install(monkeypatch, search, {1: []}, {1: "tt0000001"})
        asked = []

        def measure():
            asked.append(True)
            return 7200.0
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999", measure) == "tt0000001"
        assert asked == []

    def test_nor_when_there_is_nothing_left_to_settle(self, monkeypatch):
        search = json.dumps({"results": [_row(1, "Not Nighthawk")]})
        _install(monkeypatch, search, {1: []}, {1: "tt0000001"})
        asked = []

        def measure():
            asked.append(True)
            return 7200.0
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999", measure) == ""
        assert asked == []

    def test_only_the_first_handful_of_results_cost_a_request(self, monkeypatch):
        """Twenty answers to one title is TMDb saying it does not know which;
        every one of them would be a request, and the ones past the first few
        are not what a certainty rule turns on."""
        search = json.dumps({"results": [_row(n, "Nighthawk")
                                         for n in range(1, 21)]})
        calls = _install(monkeypatch, search, {}, {})
        tmdbidentify.tmdb_imdb_id("Nighthawk", "1999")
        documents = [url for url, _params in calls
                     if url != _BASE + "/search/movie"]
        assert len(documents) == tmdbidentify.MAX_CANDIDATES

    @pytest.mark.parametrize("seconds,minutes,verdict", [
        (100 * 60.0, 100, True),          # exactly what it says
        (100 * 60.0 + 420, 100, True),    # seven percent of a long film
        (100 * 60.0 + 421, 100, False),
        (30 * 60.0 + 300, 30, True),      # five minutes, where the fraction is less
        (30 * 60.0 + 301, 30, False),
        (0.0, 100, None),                 # nothing on disk could say
        (100 * 60.0, 0, None),            # and nothing at TMDb does either
    ])
    def test_the_tolerance_is_five_minutes_or_seven_percent(
            self, seconds, minutes, verdict):
        assert tmdbidentify._runtime_agrees(seconds, minutes) is verdict


class TestTheLengthOfAFolder:
    """Which of a folder's files the length is taken from, and when none is."""

    def _measured(self, monkeypatch):
        seen = []
        monkeypatch.setattr(tmdblookup.durationcheck, "running_time",
                            lambda paths: seen.append(list(paths)) or 7200.0)
        return seen

    def test_one_film_is_the_film(self, monkeypatch, tmp_path):
        seen = self._measured(monkeypatch)
        assert tmdblookup._folder_runtime(
            str(tmp_path), "The Movie (1999)",
            ["The Movie (1999).mkv", "The Movie (1999).en.srt"]) == 7200.0
        assert seen == [[str(tmp_path / "The Movie (1999).mkv")]]

    def test_a_split_film_is_its_parts_added_up(self, monkeypatch, tmp_path):
        seen = self._measured(monkeypatch)
        assert tmdblookup._folder_runtime(
            str(tmp_path), "The Movie (1999)",
            ["The Movie (1999) Part1.mkv",
             "The Movie (1999) Part2.mkv"]) == 7200.0
        assert seen == [[str(tmp_path / "The Movie (1999) Part1.mkv"),
                         str(tmp_path / "The Movie (1999) Part2.mkv")]]

    def test_a_folder_of_named_editions_says_nothing(self, monkeypatch, tmp_path):
        """Which of a theatrical and an extended cut the one stated runtime is
        for is exactly what is not known, so the folder abstains rather than
        offering a length that may be the other one's."""
        seen = self._measured(monkeypatch)
        assert tmdblookup._folder_runtime(
            str(tmp_path), "The Movie (1999)",
            ["The Movie (1999).mkv",
             "The Movie (1999) {edition-Extended}.mkv"]) == 0.0
        assert seen == []

    def test_and_neither_does_a_folder_with_no_film_in_it(self, monkeypatch,
                                                          tmp_path):
        seen = self._measured(monkeypatch)
        assert tmdblookup._folder_runtime(
            str(tmp_path), "The Movie (1999)",
            ["The Movie (1999).en.srt"]) == 0.0
        assert seen == []


# --- tagging a folder tree ----------------------------------------------------


def _tree(root, *folders):
    """A library of movie folders: each (base, fileNames...) becomes a folder
    holding the named files."""
    for spec in folders:
        base, files = spec
        (root / base).mkdir(parents=True)
        for name in files:
            (root / base / name).touch()


def _stub_network(monkeypatch, matches, base="1999-06-23"):
    """Stand the network so that, for each title in ``matches`` that resolves
    to an id, its search returns one same-year same-title result whose document
    carries that id; every other title is a miss."""
    monkeypatch.setenv("tmdbApiKey", "apikey")
    by_title = {}
    for index, (title, imdb) in enumerate(matches.items()):
        if imdb:
            by_title[title] = (index + 1, imdb)
    calls = []

    def fake_curl(url, params):
        calls.append(url)
        kv = dict(params)
        if url == _BASE + "/search/movie":
            hit = by_title.get(kv["query"])
            if hit is None:
                return json.dumps({"results": []})
            rid, _ = hit
            return json.dumps({"results": [_row(rid, kv["query"], date=base)]})
        match = re.match(r"^" + re.escape(_BASE) + r"/movie/(\d+)$", url)
        if match:
            rid = int(match.group(1))
            for _t, (r2, imdb) in by_title.items():
                if r2 == rid:
                    return json.dumps({"external_ids": {"imdb_id": imdb}})
        return None
    monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
    return calls


class TestTheYearNothingCanRead:
    """A folder that carries a year, written where the reader cannot see one.

    Every one of these is a name that is wrong on the disk, so it is renamed
    before anything is looked up rather than read around.
    """

    @pytest.mark.parametrize("broken", [
        "The Movie-(1999)", "The Movie.(1999)", "The Movie_(1999)",
        "The Movie:(1999)", "The Movie|(1999)", "The Movie\u2013(1999)",
        "The Movie\u2014(1999)", "The Movie -(1999)", "The Movie--(1999)",
    ])
    def test_a_separator_where_the_space_should_be(self, broken):
        assert filmfolders.repair_year(broken) == "The Movie (1999)"

    @pytest.mark.parametrize("broken", ["The Movie  (1999)",
                                        "The Movie   (1999)"])
    def test_a_run_of_spaces_where_one_should_be(self, broken):
        """This one IS read as a film folder - and the title it hands every
        lookup and every rename carries a trailing space."""
        assert filmfolders.repair_year(broken) == "The Movie (1999)"

    def test_only_the_run_against_the_bracket_is_touched(self):
        """A separator with a space already on either side of it is readable,
        whatever else it is - so the spacing is settled and the separator is
        left where the name put it."""
        assert filmfolders.repair_year("The Movie -  (1999)") \
            == "The Movie - (1999)"

    @pytest.mark.parametrize("broken", ["The Movie (1999 )", "The Movie ( 1999)",
                                        "The Movie  ( 1999 )"])
    def test_a_space_inside_the_brackets(self, broken):
        assert filmfolders.repair_year(broken) == "The Movie (1999)"

    @pytest.mark.parametrize("broken", ["The Movie (1999", "The Movie 1999)"])
    def test_a_year_missing_half_its_brackets(self, broken):
        assert filmfolders.repair_year(broken) == "The Movie (1999)"

    @pytest.mark.parametrize("name", [
        "The Movie (1999)",
        # A year needs a bracket to be one. Nothing here is from the year 2049.
        "The Movie 2049",
        # The greedy title takes up to the LAST year, and the first one is part
        # of the title rather than a year written badly.
        "Nighthawk (1999) (2005)",
        # The separator is the one BEFORE the bracket, and this one has a space
        # there already - the dot belongs to the title.
        "The Movie Jr. (2020)",
        # A separator inside the title is the title's, however it is spaced.
        "Movie - The Movie (1999)",
        # Four digits in a bracket that is not a year's.
        "The Movie (1080p)",
        # Not a film folder at all, and not made into one.
        "Extras",
    ])
    def test_a_year_already_readable_is_left_alone(self, name):
        assert filmfolders.repair_year(name) == name

    def test_the_folder_is_renamed_and_then_tagged(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie-(1999)", ["The Movie-(1999).mkv"]))
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        tagged = tmp_path / "The Movie (1999) {imdb-tt0120737}"
        assert (tagged / "The Movie (1999) {imdb-tt0120737}.mkv").is_file()
        assert logs[0] == ('  "The Movie-(1999)" wrote its year where nothing '
                           'could read it - renamed it "The Movie (1999)"')

    def test_a_folder_read_as_a_film_is_renamed_too(self, monkeypatch,
                                                    tmp_path):
        """The run of spaces is the one of the four that does not stop the
        tagging - it is renamed on the same pass all the same, because the
        title everything is asked under is the one the folder name holds."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie  (1999)", ["The Movie  (1999).mkv"]))
        # The catalogue here answers to "The Movie" and to nothing else, so a
        # folder still holding its trailing space asks under a title that is
        # not one and comes back unnamed.
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        tagged = tmp_path / "The Movie (1999) {imdb-tt0120737}"
        assert (tagged / "The Movie (1999) {imdb-tt0120737}.mkv").is_file()

    def test_a_folder_no_catalogue_can_name_is_repaired_all_the_same(
            self, monkeypatch, tmp_path):
        """The reason the repair is a rename and not a reading: the folders
        that most need their names put right are the ones nothing will tag."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie-(1999)", ["The Movie-(1999).mkv"]))
        _stub_network(monkeypatch, {})
        unmatched = []
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(), unmatched=unmatched)
        assert (tmp_path / "The Movie (1999)").is_dir()
        assert unmatched == ["The Movie (1999)"]

    def test_a_broken_folder_deeper_in_a_library_is_found(self, monkeypatch,
                                                           tmp_path):
        """A recursive walk does not stop at a broken name and it does not
        descend past a repaired one: the repair runs first, so the folder that
        the walk would have gone looking INSIDE is a film by the time it gets
        there."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Unsorted/The Movie-(1999)",
                         ["The Movie-(1999).mkv"]))
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(), recursive=True)
        tagged = tmp_path / "Unsorted/The Movie (1999) {imdb-tt0120737}"
        assert (tagged / "The Movie (1999) {imdb-tt0120737}.mkv").is_file()

    def test_a_dry_run_says_what_it_would_rename_and_moves_nothing(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie-(1999)", ["The Movie-(1999).mkv"]))
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog(), dry_run=True)
        assert (tmp_path / "The Movie-(1999)").is_dir()
        assert logs == [
            '  "The Movie-(1999)" writes its year where nothing can read it',
            '    would rename: "The Movie-(1999)" -> "The Movie (1999)"']

    def test_a_repair_that_would_land_on_a_folder_that_is_there_is_refused(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie-(1999)", ["The Movie-(1999).mkv"]),
              ("The Movie (1999)", ["The Movie (1999).mkv"]))
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        skip = SkipLog()
        tmdblookup.tag_plex_ids(".", [].append, skip)
        assert (tmp_path / "The Movie-(1999)/The Movie-(1999).mkv").is_file()
        assert skip.skips == [("./The Movie-(1999)", "./The Movie (1999)")]

    def test_the_id_a_folder_already_carries_survives_the_repair(
            self, monkeypatch, tmp_path):
        """The tag is not part of the name being put right, and a folder that
        keeps it is not looked up a second time."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie-(1999) {imdb-tt0120737}",
                         ["The Movie-(1999).mkv"]))
        calls = _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        tagged = tmp_path / "The Movie (1999) {imdb-tt0120737}"
        assert (tagged / "The Movie (1999) {imdb-tt0120737}.mkv").is_file()
        assert calls == []


class TestTheEditionAFolderNames:
    """A folder that says which release it holds after its year.

    The words are a release naming itself, exactly as they are when a FILE
    carries them - so the folder is a film folder, and what it said is written
    where Plex reads it rather than being dropped or left to stop the lookup.

    Mostly they are the film's own words said twice, because the phase that
    gives a loose film a folder names that folder after the file. Those the
    folder simply sheds; only words no film in the folder claims are carried
    onto the films.
    """

    @pytest.mark.parametrize("name,base,edition", [
        ("The Movie (1999) Extended Edition", "The Movie (1999)",
         "Extended Edition"),
        # Wrapped, and given the capital a picker entry wants - read exactly as
        # the same words on a file beside it would be.
        ("The Movie (1999) (director's cut)", "The Movie (1999)",
         "Director's cut"),
        # Nothing but separator is not a name, and comes off as tidying.
        ("The Movie (1999) - ", "The Movie (1999)", ""),
        # The greedy title still takes the LAST year.
        ("Nighthawk (1999) (2005)", "Nighthawk (1999) (2005)", ""),
    ])
    def test_the_folder_stops_at_its_year(self, name, base, edition):
        read = filmfolders.read_folder(name)
        assert (read[0], read[4]) == (base, edition)

    def test_the_folder_is_looked_up_and_sheds_the_words(self, monkeypatch,
                                                         tmp_path):
        """The title asked about is the film's, not the film's plus the
        release's - which is what the silence was: no year at the end, no film
        folder, no question asked."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999) Extended Edition",
                         ["The Movie (1999) Extended Edition.mkv",
                          "The Movie (1999) Extended Edition.en.srt"]))
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        tagged = tmp_path / "The Movie (1999) {imdb-tt0120737}"
        assert sorted(item.name for item in tagged.iterdir()) == [
            "The Movie (1999) {imdb-tt0120737} "
            "{edition-Extended Edition}.en.srt",
            "The Movie (1999) {imdb-tt0120737} "
            "{edition-Extended Edition}.mkv"]
        assert logs == ['  match: "The Movie (1999)" -> {imdb-tt0120737}, '
                        "editions: Extended Edition"]

    def test_a_film_that_names_no_release_takes_the_folders(self, monkeypatch,
                                                            tmp_path):
        """The one thing the rename may not do is lose the words: the folder is
        about to stop carrying them, and no film in it says them."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999) Extended Edition",
                         ["The Movie (1999).mkv", "The Movie (1999).en.srt"]))
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        tagged = tmp_path / "The Movie (1999) {imdb-tt0120737}"
        assert sorted(item.name for item in tagged.iterdir()) == [
            "The Movie (1999) {imdb-tt0120737} "
            "{edition-Extended Edition}.en.srt",
            "The Movie (1999) {imdb-tt0120737} "
            "{edition-Extended Edition}.mkv"]

    def test_a_film_that_names_its_own_keeps_it(self, monkeypatch, tmp_path):
        """Two answers, and the file's is the nearer one."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999) Extended Edition",
                         ["The Movie (1999) colorized.mkv"]))
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        assert (tmp_path / "The Movie (1999) {imdb-tt0120737}"
                / "The Movie (1999) {imdb-tt0120737} "
                  "{edition-Colorized}.mkv").is_file()

    def test_a_film_saying_nothing_beside_one_that_does_stays_silent(
            self, monkeypatch, tmp_path):
        """The theatrical cut kept beside the extended one. The folder's words
        are the extended cut's, said twice - handing them to the file that
        deliberately says nothing would put two files under one name."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999) Extended Edition",
                         ["The Movie (1999).mkv",
                          "The Movie (1999) Extended Edition.mkv"]))
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        skip = SkipLog()
        tmdblookup.tag_plex_ids(".", [].append, skip)
        tagged = tmp_path / "The Movie (1999) {imdb-tt0120737}"
        assert sorted(item.name for item in tagged.iterdir()) == [
            "The Movie (1999) {imdb-tt0120737} "
            "{edition-Extended Edition}.mkv",
            "The Movie (1999) {imdb-tt0120737}.mkv"]
        assert skip.skips == []

    def test_the_copy_an_improved_remux_left_is_still_left_alone(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999) Extended Edition",
                         ["The Movie (1999) Extended Edition.mkv",
                          "The Movie (1999) Extended Edition (old).mkv"]))
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        tagged = tmp_path / "The Movie (1999) {imdb-tt0120737}"
        assert (tagged
                / "The Movie (1999) Extended Edition (old).mkv").is_file()

    def test_tagging_it_twice_changes_nothing_the_second_time(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999) Extended Edition",
                         ["The Movie (1999) Extended Edition.mkv"]))
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        calls = _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        assert (tmp_path / "The Movie (1999) {imdb-tt0120737}"
                / "The Movie (1999) {imdb-tt0120737} "
                  "{edition-Extended Edition}.mkv").is_file()
        assert (logs, calls) == ([], [])

    def test_a_folder_of_films_is_still_looked_inside(self, monkeypatch,
                                                      tmp_path):
        """The words after a year are also how a shelf of films names what they
        have in common, and a box set read as one film is every film in it
        lost. Which it is, is on the disk: a film folder holds the film."""
        monkeypatch.chdir(tmp_path)
        shelf = tmp_path / "Boxed Films (1999) Collection"
        _tree(shelf, ("The Movie (1999)", ["The Movie (1999).mkv"]),
              ("Another Movie (1999)", ["Another Movie (1999).mkv"]))
        _stub_network(monkeypatch, {"The Movie": "tt0120737",
                                    "Another Movie": "tt0120738"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(), recursive=True)
        assert (shelf / "The Movie (1999) {imdb-tt0120737}"
                / "The Movie (1999) {imdb-tt0120737}.mkv").is_file()
        assert (shelf / "Another Movie (1999) {imdb-tt0120738}"
                / "Another Movie (1999) {imdb-tt0120738}.mkv").is_file()


class TestWhatMaySitInsideAnEditionedFolder:
    """A folder whose year has words after it is read as a film only while what
    is under it is one film's own material: the film itself, and below it the
    folders Plex reads extras out of, one level deep and no more.

    Everything else is a folder of FILMS whose name happens to say something
    after its year. Looked up as one, it would be renamed onto whatever single
    answer came back, with every film under it still inside.
    """

    def _shelf(self, root, *folders):
        shelf = root / "The Movie (1999) Collection"
        _tree(shelf, *folders)
        return shelf

    def test_the_bonus_folders_plex_reads_are_a_films_own(self, monkeypatch,
                                                          tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999) Extended Edition",
                         ["The Movie (1999) Extended Edition.mkv"]))
        folder = tmp_path / "The Movie (1999) Extended Edition"
        for bonus in ("Featurettes", "Deleted Scenes", "Movie Trailers"):
            (folder / bonus).mkdir()
            (folder / bonus / "An extra.mkv").touch()
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        assert (tmp_path / "The Movie (1999) {imdb-tt0120737}"
                / "The Movie (1999) {imdb-tt0120737} "
                  "{edition-Extended Edition}.mkv").is_file()

    def test_a_folder_plex_does_not_read_extras_out_of_is_not_a_films(
            self, monkeypatch, tmp_path):
        """A "Subs" beside the film, a second disc, a working folder someone
        left - none of them is a name Plex knows, so this folder is not one
        whose shape this can vouch for."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999) Extended Edition",
                         ["The Movie (1999) Extended Edition.mkv"]))
        (tmp_path / "The Movie (1999) Extended Edition" / "Subs").mkdir()
        calls = _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        assert (tmp_path / "The Movie (1999) Extended Edition"
                / "The Movie (1999) Extended Edition.mkv").is_file()
        assert calls == []

    def test_a_second_level_under_a_bonus_folder_is_not_a_films_material(
            self, monkeypatch, tmp_path):
        """Plex reads one level of extras. A tree deeper than that was laid out
        for something else, and what the deeper folders hold is not known."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999) Extended Edition",
                         ["The Movie (1999) Extended Edition.mkv"]))
        nested = (tmp_path / "The Movie (1999) Extended Edition"
                  / "Featurettes" / "Disc 2")
        nested.mkdir(parents=True)
        calls = _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        assert (tmp_path / "The Movie (1999) Extended Edition"
                / "The Movie (1999) Extended Edition.mkv").is_file()
        assert calls == []

    def test_a_shelf_of_films_is_walked_into_rather_than_looked_up(
            self, monkeypatch, tmp_path):
        """The film folders under it name no year the shelf could be confused
        for - and it is each of them that gets asked about."""
        monkeypatch.chdir(tmp_path)
        shelf = self._shelf(
            tmp_path, ("The Movie (1999)", ["The Movie (1999).mkv"]))
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(), recursive=True)
        assert (shelf / "The Movie (1999) {imdb-tt0120737}"
                / "The Movie (1999) {imdb-tt0120737}.mkv").is_file()
        assert shelf.name == "The Movie (1999) Collection"

    def test_a_shelf_holding_a_stray_film_of_its_own_is_still_a_shelf(
            self, monkeypatch, tmp_path):
        """Holding a film is not enough on its own: a box set with a loose copy
        beside its folders is read the way the folders say, not the copy."""
        monkeypatch.chdir(tmp_path)
        shelf = self._shelf(
            tmp_path, ("Another Movie (1999)", ["Another Movie (1999).mkv"]))
        (shelf / "The Movie (1999).mkv").touch()
        _stub_network(monkeypatch, {"Another Movie": "tt0120738"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(), recursive=True)
        assert (shelf / "Another Movie (1999) {imdb-tt0120738}"
                / "Another Movie (1999) {imdb-tt0120738}.mkv").is_file()
        assert (shelf / "The Movie (1999).mkv").is_file()

    def test_a_folder_whose_shape_cannot_be_read_is_not_a_film(self, tmp_path):
        missing = tmp_path / "The Movie (1999) Extended Edition"
        assert filmfolders.is_film_folder(_Entry(missing)) is False

    def test_a_folder_saying_nothing_after_its_year_is_a_film_unasked(
            self, tmp_path):
        """The shape is only asked about where the NAME left a doubt. A plain
        "Title (Year)" is a film folder whatever is under it, which is what it
        has always been."""
        folder = tmp_path / "The Movie (1999)"
        (folder / "Working Files" / "Deeper").mkdir(parents=True)
        assert filmfolders.is_film_folder(_Entry(folder)) is True


class _Entry:
    """The two things :func:`filmfolders.is_film_folder` reads off a scandir
    entry, for the folders a scandir cannot produce - one that is not there."""

    def __init__(self, path):
        self.path = str(path)
        self.name = os.path.basename(self.path)


class TestTheIdList:
    """The file someone fills in for the films TMDb cannot name on its own."""

    @pytest.mark.parametrize("written,expected", [
        ("tt0000002", "{imdb-tt0000002}"),
        ("imdb-tt0000002", "{imdb-tt0000002}"),
        ("{imdb-tt0000002}", "{imdb-tt0000002}"),
        ("  tt0000002  ", "{imdb-tt0000002}"),
        ("TT0000002", "{imdb-tt0000002}"),
        ("12345", "{tmdb-12345}"),
        ("tmdb-12345", "{tmdb-12345}"),
    ])
    def test_an_id_is_read_the_way_someone_has_it_to_hand(self, written,
                                                          expected):
        assert tmdbworklists.id_tag_for(written) == expected

    @pytest.mark.parametrize("written", ["", "   ", "nonsense", "tt", "-",
                                         "{imdb-}", "tt12ab34"])
    def test_and_anything_else_is_not_an_id(self, written):
        assert tmdbworklists.id_tag_for(written) == ""

    def test_the_id_is_written_the_way_the_server_reads_it(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        assert tmdbworklists.id_tag_for("tt0000002") == "[imdbid-tt0000002]"
        assert tmdbworklists.id_tag_for("12345") == "[tmdbid-12345]"

    def test_a_line_still_blank_is_one_still_to_do(self, tmp_path):
        path = tmp_path / "ids.tsv"
        path.write_text("# a comment\n\nDone (1999)\ttt0000001\n"
                        "Not Yet (2001)\t\n", encoding="utf-8")
        blank: list = []
        assert tmdbworklists.read_id_list(str(path), blank) == {
            "Done (1999)": "{imdb-tt0000001}"}
        assert blank == ["Not Yet (2001)"]

    def test_but_a_file_that_cannot_be_read_is_not_an_empty_one(self,
                                                                tmp_path):
        """The two are different answers. Read as "no ids", a path typed wrong
        throws away every id in the real file and asks the catalogue all the
        questions it has already failed."""
        assert tmdbworklists.read_id_list(str(tmp_path / "nothing.tsv")) is None
        path = tmp_path / "empty.tsv"
        path.write_text("# nothing filled in yet\n", encoding="utf-8")
        assert tmdbworklists.read_id_list(str(path)) == {}

    def test_what_was_filled_in_survives_being_rewritten(self, tmp_path):
        """The ids someone looked up by hand are the only record of them
        anywhere: dropping them would un-identify the film on the next run."""
        path = str(tmp_path / "ids.tsv")
        tmdbworklists.write_id_list(path, ["Still Unknown (2001)"],
                                 {"Done (1999)": "{imdb-tt0000001}"})
        assert tmdbworklists.read_id_list(path) == {
            "Done (1999)": "{imdb-tt0000001}"}
        with open(path, encoding="utf-8") as handle:
            written = handle.read()
        body = [line for line in written.splitlines()
                if line and not line.startswith("#")]
        assert body == ["Done (1999)\t{imdb-tt0000001}", "Still Unknown (2001)\t"]

    def test_a_film_named_from_the_list_never_reaches_the_network(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Unknown Film (2010)", ["Unknown Film (2010).mkv"]))
        monkeypatch.setenv("tmdbApiKey", "apikey")
        calls = []
        monkeypatch.setattr(tmdbclient, "_curl",
                            lambda url, params: calls.append(url))
        logs = []
        unmatched: list = []
        tmdblookup.tag_plex_ids(
            ".", logs.append, SkipLog(),
            ids={"Unknown Film (2010)": "{imdb-tt0000002}"},
            unmatched=unmatched)
        assert calls == []
        assert unmatched == []
        assert (tmp_path / "Unknown Film (2010) {imdb-tt0000002}").is_dir()
        assert logs == ['  from the id list: "Unknown Film (2010)" -> '
                        "{imdb-tt0000002}"]

    def test_and_a_row_left_blank_never_reaches_it_either(self, monkeypatch,
                                                          tmp_path):
        """The pass that put the row on the list is the one that already failed
        to name it: the same question of the same catalogue has a known answer
        and is not worth a round trip. The row stays, being the work to do."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Unknown Film (2010)", ["Unknown Film (2010).mkv"]))
        monkeypatch.setenv("tmdbApiKey", "apikey")
        calls = []
        monkeypatch.setattr(tmdbclient, "_curl",
                            lambda url, params: calls.append(url))
        logs = []
        unmatched: list = []
        tmdblookup.tag_plex_ids(
            ".", logs.append, SkipLog(), unmatched=unmatched,
            skip={"Unknown Film (2010)"})
        assert calls == []
        assert unmatched == ["Unknown Film (2010)"]
        assert (tmp_path / "Unknown Film (2010)").is_dir()
        assert logs == []

    def test_but_an_id_beats_a_blank_row_of_the_same_name(self, monkeypatch,
                                                          tmp_path):
        """Filling the row in is what makes it answer. The two collections are
        read in the one order that leaves no way to fill in a row and have it
        skipped for being blank."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Unknown Film (2010)", ["Unknown Film (2010).mkv"]))
        monkeypatch.setenv("tmdbApiKey", "apikey")
        monkeypatch.setattr(tmdbclient, "_curl",
                            lambda url, params: None)
        unmatched: list = []
        tmdblookup.tag_plex_ids(
            ".", lambda _line: None, SkipLog(), unmatched=unmatched,
            ids={"Unknown Film (2010)": "{imdb-tt0000002}"},
            skip={"Unknown Film (2010)"})
        assert unmatched == []
        assert (tmp_path / "Unknown Film (2010) {imdb-tt0000002}").is_dir()



_LIST_WRITERS = {
    "renames": lambda path, log: tmdbworklists.write_rename_list(
        path, [], "/library", log),
    "conflicts": lambda path, log: tmdbworklists.write_conflict_list(
        path, [], "/library", log),
    "duplicates": lambda path, log: tmdbworklists.write_duplicate_list(
        path, [], log),
    "ambiguous": lambda path, log: tmdbworklists.write_ambiguous_list(
        path, [], "/library", log),
    "near misses": lambda path, log: tmdbworklists.write_near_miss_list(
        path, [], "/library", log),
    "aliases": lambda path, log: tmdbworklists.write_alias_list(
        path, [], "/library", log),
    "ids": lambda path, log: tmdbworklists.write_id_list(path, [], None, log),
}


class TestAListThatCannotBeWritten:
    """The lists go to logs/ after the run has done its work. A logs/ that
    will not take them is a warning naming the file and a False the caller
    reads, and never a traceback that ends the run before its summary."""

    @pytest.mark.parametrize("writer", _LIST_WRITERS.values(),
                             ids=_LIST_WRITERS.keys())
    def test_it_is_a_warning_and_not_a_crash(self, writer, tmp_path):
        # A file where the folder should be refuses the write even for root.
        (tmp_path / "logs").write_text("not a folder")
        path = str(tmp_path / "logs" / "list.txt")
        said: list = []
        assert writer(path, said.append) is False
        assert len(said) == 1
        assert said[0].startswith("WARNING: could not write ")
        assert path in said[0]

    @pytest.mark.parametrize("writer", _LIST_WRITERS.values(),
                             ids=_LIST_WRITERS.keys())
    def test_and_one_that_can_says_nothing(self, writer, tmp_path):
        path = tmp_path / "list.txt"
        said: list = []
        assert writer(str(path), said.append) is True
        assert said == []
        assert path.is_file()


class TestTheRateLimit:
    """TMDb asks for no more than about ten requests a second, and one film
    costs several - the search, an alternative-titles call per candidate, and
    the external-ids call."""

    def test_requests_are_spaced_at_the_limit(self, monkeypatch):
        tmdbclient.reset_rate_limit()
        ticks = [0.0]
        slept = []
        monkeypatch.setattr(webqueue.time, "time", lambda: ticks[0])

        def fake_sleep(seconds):
            slept.append(seconds)
            ticks[0] += seconds
        monkeypatch.setattr(webqueue.time, "sleep", fake_sleep)
        monkeypatch.setattr(subprocess, "run",
                            lambda *a, **k: _Done())
        for _call in range(3):
            tmdbclient._curl(_BASE + "/search/movie", [])
        # the first goes straight out, each one after it waits its slot
        assert slept == [pytest.approx(0.1)] * 2

    def test_a_caller_that_took_its_time_waits_for_nothing(self, monkeypatch):
        tmdbclient.reset_rate_limit()
        ticks = [0.0]
        slept = []
        monkeypatch.setattr(webqueue.time, "time", lambda: ticks[0])
        monkeypatch.setattr(webqueue.time, "sleep", slept.append)
        monkeypatch.setattr(subprocess, "run",
                            lambda *a, **k: _Done())
        tmdbclient._curl(_BASE + "/search/movie", [])
        ticks[0] = 5.0
        tmdbclient._curl(_BASE + "/search/movie", [])
        assert slept == []


class _Done:
    returncode = 0
    stdout = b"{}"


class TestTagPlexIds:
    def _env(self, monkeypatch, matches, base="1999-06-23"):
        return _stub_network(monkeypatch, matches, base)

    def test_without_a_key_it_warns_and_touches_nothing(self, monkeypatch, tmp_path):
        monkeypatch.setenv("tmdbApiKey", "")
        _tree(tmp_path, ("The Movie (1999)", ["The Movie (1999).mkv"]))
        logs = []
        skip = SkipLog()
        tmdblookup.tag_plex_ids(".", logs.append, skip)
        assert logs == ["WARNING: tmdbApiKey not set, skipping IMDb id tagging"]
        assert skip.skips == []
        assert (tmp_path / "The Movie (1999)/The Movie (1999).mkv").is_file()

    def test_a_matched_folder_its_file_and_sidecars_are_tagged(self, monkeypatch,
                                                                tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999).mkv", "The Movie (1999).en.srt"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        skip = SkipLog()
        tmdblookup.tag_plex_ids(".", logs.append, skip)
        tagged = tmp_path / "The Movie (1999) {imdb-tt0120737}"
        assert tagged.is_dir()
        assert (tagged / "The Movie (1999) {imdb-tt0120737}.mkv").is_file()
        assert (tagged / "The Movie (1999) {imdb-tt0120737}.en.srt").is_file()
        assert not (tmp_path / "The Movie (1999)").exists()
        assert logs == ['  match: "The Movie (1999)" -> {imdb-tt0120737}']
        assert skip.skips == []

    def test_the_library_is_tagged_where_it_is_and_not_where_the_run_started(
            self, monkeypatch, tmp_path):
        """The library is an argument, so a run started from anywhere else
        renames each film beside itself rather than moving it to the caller."""
        library = tmp_path / "library"
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        _tree(library, ("The Movie (1999)", ["The Movie (1999).mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(str(library), [].append, SkipLog())
        tagged = library / "The Movie (1999) {imdb-tt0120737}"
        assert (tagged / "The Movie (1999) {imdb-tt0120737}.mkv").is_file()
        assert list(elsewhere.iterdir()) == []

    def test_the_old_copy_an_improved_remux_left_keeps_its_name(self,
                                                                monkeypatch,
                                                                tmp_path):
        """Tagging runs after the improved copies are made; the original kept
        beside one is not renamed with it."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999).mkv",
                          "The Movie (1999) (old).mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        skip = SkipLog()
        tmdblookup.tag_plex_ids(".", [].append, skip)
        tagged = tmp_path / "The Movie (1999) {imdb-tt0120737}"
        assert (tagged / "The Movie (1999) {imdb-tt0120737}.mkv").is_file()
        assert (tagged / "The Movie (1999) (old).mkv").is_file()
        assert skip.skips == []

    def test_several_versions_of_one_film_become_named_editions(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999) (Original Mono Track).mkv",
                          "The Movie (1999) (Original Mono Track).en.srt",
                          "The Movie (1999) (Original Mono Track) 2 "
                          "Commentary.srt",
                          "The Movie (1999) colorized.mkv",
                          "The Movie (1999) colorized.nl.srt"]))
        self._env(monkeypatch, {"The Movie": "tt0000001"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        tagged = tmp_path / "The Movie (1999) {imdb-tt0000001}"
        assert sorted(p.name for p in tagged.iterdir()) == [
            "The Movie (1999) {imdb-tt0000001} {edition-Colorized}.mkv",
            "The Movie (1999) {imdb-tt0000001} {edition-Colorized}.nl.srt",
            "The Movie (1999) {imdb-tt0000001} "
            "{edition-Original Mono Track}.2 Commentary.srt",
            "The Movie (1999) {imdb-tt0000001} "
            "{edition-Original Mono Track}.en.srt",
            "The Movie (1999) {imdb-tt0000001} "
            "{edition-Original Mono Track}.mkv"]

    def test_a_split_film_keeps_its_stacking_token_last(self, monkeypatch,
                                                         tmp_path):
        """Plex reads the stacking suffix at the end of the name, so the id goes
        in front of it and not after."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1968)",
                         ["The Movie (1968) Part1.mkv", "The Movie (1968) Part2.mkv",
                          "The Movie (1968) Part1.en.srt"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"}, base="1968-01-01")
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        tagged = tmp_path / "The Movie (1968) {imdb-tt0120737}"
        assert sorted(p.name for p in tagged.iterdir()) == [
            "The Movie (1968) {imdb-tt0120737} Part1.en.srt",
            "The Movie (1968) {imdb-tt0120737} Part1.mkv",
            "The Movie (1968) {imdb-tt0120737} Part2.mkv"]

    def test_a_tagged_folder_whose_files_were_missed_is_put_right(
            self, monkeypatch, tmp_path):
        """The library an earlier version left half-renamed: the folder carries
        the id, the files do not, and no second lookup is needed to finish it."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999) {imdb-tt0120737}",
                         ["The Movie (1999).mkv", "The Movie (1999).en.srt"]))
        calls = self._env(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        tagged = tmp_path / "The Movie (1999) {imdb-tt0120737}"
        assert sorted(p.name for p in tagged.iterdir()) == [
            "The Movie (1999) {imdb-tt0120737}.en.srt",
            "The Movie (1999) {imdb-tt0120737}.mkv"]
        assert calls == []
        # Said, because it HAD work to do. A rename the run cannot account for
        # reads as a rename nobody asked for.
        assert logs == ['  already {imdb-tt0120737}: "The Movie (1999)" - '
                        "bringing its files into line"]

    def test_but_a_tagged_folder_with_nothing_to_do_stays_quiet(
            self, monkeypatch, tmp_path):
        """The other half of it. Most of a library is already named, and a line
        per folder saying so would be the whole output for the rest of its
        life."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999) {imdb-tt0120737}",
                         ["The Movie (1999) {imdb-tt0120737}.mkv",
                          "The Movie (1999) {imdb-tt0120737}.en.srt"]))
        logs = []
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        assert logs == []

    def test_a_folder_whose_files_all_spell_it_better_takes_their_spelling(
            self, monkeypatch, tmp_path):
        """The slip is the folder's: more names say the films' spelling than
        say the folder's, and renaming the files onto the folder would write
        its mistake over every name that had it right."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Moive (1999) {imdb-tt0120737}",
                         ["The Movie (1999) {imdb-tt0120737}.mkv",
                          "The Movie (1999) {imdb-tt0120737}.en.srt"]))
        logs = []
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        assert (tmp_path / "The Movie (1999) {imdb-tt0120737}").is_dir()
        assert sorted(
            path.name for path in
            (tmp_path / "The Movie (1999) {imdb-tt0120737}").iterdir()) == [
            "The Movie (1999) {imdb-tt0120737}.en.srt",
            "The Movie (1999) {imdb-tt0120737}.mkv"]
        assert any("has the slip in it" in line for line in logs)

    def test_but_one_file_against_the_folder_outvotes_nothing(
            self, monkeypatch, tmp_path):
        """One name each, and nothing in the two strings says which of them is
        the slip. The folder stays the answer there, which is the reading a
        file with a typo in it has always been given - see
        ``test_and_a_typo_in_the_file_is_read_against_the_settled_folder``.
        Only being outnumbered moves it."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Moive (1999) {imdb-tt0120737}",
                         ["The Movie (1999) {imdb-tt0120737}.mkv"]))
        logs = []
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        assert (tmp_path / "The Moive (1999) {imdb-tt0120737}").is_dir()
        assert not any("has the slip in it" in line for line in logs)

    def test_a_second_run_over_a_tagged_library_changes_nothing(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999) colorized.mkv",
                          "The Movie (1999) colorized.en.srt",
                          "The Movie (1999) (old).mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0000001"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        before = sorted(str(p.relative_to(tmp_path))
                        for p in tmp_path.rglob("*"))
        skip = SkipLog()
        tmdblookup.tag_plex_ids(".", [].append, skip)
        assert sorted(str(p.relative_to(tmp_path))
                      for p in tmp_path.rglob("*")) == before
        assert skip.skips == []

    def test_a_folder_whose_tagged_name_is_taken_is_left_whole(self, monkeypatch,
                                                               tmp_path):
        """A library holding both the film and an already-tagged copy of it.

        Renaming the files anyway would leave them spelled for a folder they
        are not in, beside the folder they are spelled for - which reads, to
        anyone looking, as the film having left the place it was.
        """
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path,
              ("The Movie (1999)",
               ["The Movie (1999).mkv", "The Movie (1999).en.srt"]),
              ("The Movie (1999) {imdb-tt0120737}",
               ["The Movie (1999) {imdb-tt0120737}.mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        skip = SkipLog()
        tmdblookup.tag_plex_ids(".", logs.append, skip)
        assert sorted(p.name for p in (tmp_path / "The Movie (1999)").iterdir()) \
            == ["The Movie (1999).en.srt", "The Movie (1999).mkv"]
        assert skip.skips == [
            ("./The Movie (1999)",
             "./The Movie (1999) {imdb-tt0120737}")]
        assert logs[-1] == ('  "The Movie (1999) {imdb-tt0120737}" is already '
                            'there, left "The Movie (1999)" untouched')

    def test_a_film_is_never_tagged_into_a_hidden_name(self, monkeypatch,
                                                        tmp_path):
        """A folder already hidden keeps its films where they are: tagging it
        would rename every file to a name starting with a dot, and a film that
        drops out of the listing is worse than one left untagged."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, (".The Movie (1999)", [".The Movie (1999).mkv"]))
        self._env(monkeypatch, {".The Movie": "tt0120737"})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        assert (tmp_path / ".The Movie (1999)/.The Movie (1999).mkv").is_file()
        assert not (tmp_path / ".The Movie (1999) {imdb-tt0120737}").exists()

    def test_a_dry_run_hands_back_every_rename_it_would_make(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999).mkv", "The Movie (1999).en.srt"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        planned: list = []
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(), dry_run=True,
                                planned=planned)
        assert planned == [
            ("./The Movie (1999)/The Movie (1999).en.srt",
             "./The Movie (1999)/The Movie (1999) {imdb-tt0120737}.en.srt"),
            ("./The Movie (1999)/The Movie (1999).mkv",
             "./The Movie (1999)/The Movie (1999) {imdb-tt0120737}.mkv"),
            ("./The Movie (1999)",
             "./The Movie (1999) {imdb-tt0120737}")]

    def test_a_real_run_collects_no_such_list(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)", ["The Movie (1999).mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        planned: list = []
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(), planned=planned)
        assert planned == []
        assert (tmp_path / "The Movie (1999) {imdb-tt0120737}").is_dir()

    def test_a_refused_rename_is_not_one_it_would_make(self, monkeypatch,
                                                        tmp_path):
        """It is recorded as a safety skip, and the preview says only what
        would really happen."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999).mkv",
                          "The Movie (1999) {imdb-tt0120737}.mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        planned: list = []
        skip = SkipLog()
        tmdblookup.tag_plex_ids(".", [].append, skip, dry_run=True,
                                planned=planned)
        assert [t for _s, t in planned] == ["./The Movie (1999) {imdb-tt0120737}"]
        assert len(skip.skips) == 1

    def test_a_dry_run_says_what_it_would_do_and_does_none_of_it(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999) colorized.mkv",
                          "The Movie (1999) colorized.en.srt"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        before = sorted(str(p.relative_to(tmp_path))
                        for p in tmp_path.rglob("*"))
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog(), dry_run=True)
        assert sorted(str(p.relative_to(tmp_path))
                      for p in tmp_path.rglob("*")) == before
        assert logs == [
            '  match: "The Movie (1999)" -> {imdb-tt0120737}, '
            "editions: Colorized",
            '    would rename: "The Movie (1999) colorized.en.srt" -> '
            '"The Movie (1999) {imdb-tt0120737} {edition-Colorized}.en.srt"',
            '    would rename: "The Movie (1999) colorized.mkv" -> '
            '"The Movie (1999) {imdb-tt0120737} {edition-Colorized}.mkv"',
            '    would rename: "The Movie (1999)" -> '
            '"The Movie (1999) {imdb-tt0120737}"']

    def test_files_that_do_not_share_the_base_are_untouched(self, monkeypatch,
                                                             tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999).mkv", "cover.jpg"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        tagged = tmp_path / "The Movie (1999) {imdb-tt0120737}"
        assert (tagged / "The Movie (1999) {imdb-tt0120737}.mkv").is_file()
        assert (tagged / "cover.jpg").is_file()

    def test_a_folder_already_tagged_is_left_alone(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999) {imdb-tt0000000}",
                         ["The Movie (1999) {imdb-tt0000000}.mkv"]))
        self._env(monkeypatch, {"The Movie (1999)": "tt0120737"})
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        assert logs == []
        assert (tmp_path / "The Movie (1999) {imdb-tt0000000}").is_dir()

    def test_a_folder_without_a_year_is_asked_about_and_reported(
            self, monkeypatch, tmp_path):
        """Not passed over in silence: with nothing on the disk to measure, the
        one candidate carrying its title is not certain enough - and the
        folder is SAID to be unmatched, rather than never appearing at all."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Just A Movie", ["Just A Movie.mkv"]))
        self._env(monkeypatch, {"Just A Movie": "tt0120737"})
        logs = []
        unmatched: list = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog(),
                                unmatched=unmatched)
        assert logs == ['  no confident TMDb match: "Just A Movie" - left as '
                        "it is"]
        assert unmatched == ["Just A Movie"]
        assert (tmp_path / "Just A Movie/Just A Movie.mkv").is_file()

    def test_the_films_it_could_not_name_are_collected(self, monkeypatch,
                                                        tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Unknown Film (2010)", ["Unknown Film (2010).mkv"]),
              ("The Movie (1999)", ["The Movie (1999).mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737", "Unknown Film": None})
        unmatched: list = []
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(), unmatched=unmatched)
        assert unmatched == ["Unknown Film (2010)"]

    def test_a_film_the_year_could_not_name_is_named_by_its_length(
            self, monkeypatch, tmp_path):
        """The folder carries a year no release of the film happened in, and
        the film on the disk is as long as the one TMDb offers a year later -
        which is what the tagging hands the lookup to settle it with."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)", ["The Movie (1999).mkv"]))
        monkeypatch.setenv("tmdbApiKey", "apikey")

        def fake_curl(url, params):
            if url == _BASE + "/search/movie":
                if any(key == "year" for key, _value in params):
                    return json.dumps({"results": []})
                return json.dumps({"results": [
                    _row(1, "The Movie", date="2000-06-23")]})
            if url == _detail_url(1):
                return json.dumps({"runtime": 120,
                                   "external_ids": {"imdb_id": "tt0000123"}})
            return None
        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
        monkeypatch.setattr(tmdblookup.durationcheck, "running_time",
                            lambda _paths: 120 * 60.0)
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        assert (tmp_path / "The Movie (1999) {imdb-tt0000123}").is_dir()
        assert logs == ['  match: "The Movie (1999)" -> {imdb-tt0000123}']

    def test_a_folder_tmdB_rejects_is_left_alone_and_says_so(self, monkeypatch,
                                                              tmp_path):
        """Said rather than passed over in silence: a film that came back
        untagged is the thing people go looking for in the log."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Unknown Film (2010)", ["Unknown Film (2010).mkv"]))
        self._env(monkeypatch, {"Unknown Film": None})
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        assert logs == ['  no confident TMDb match: "Unknown Film (2010)" '
                        "- left as it is"]
        assert (tmp_path / "Unknown Film (2010)/Unknown Film (2010).mkv").is_file()

    def test_a_film_tmdB_rejects_is_left_whole(self, monkeypatch, tmp_path):
        """Nothing is renamed for a film nothing could name: the editions would
        be guesses about a film that has not been identified, and the folder is
        reported instead so someone can give it an id."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Unknown Film (2010)",
                         ["Unknown Film (2010) colorized.mkv",
                          "Unknown Film (2010) (Uncut).mkv"]))
        self._env(monkeypatch, {"Unknown Film": None})
        logs = []
        unmatched: list = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog(),
                                unmatched=unmatched)
        folder = tmp_path / "Unknown Film (2010)"
        assert sorted(p.name for p in folder.iterdir()) == [
            "Unknown Film (2010) (Uncut).mkv",
            "Unknown Film (2010) colorized.mkv"]
        assert unmatched == ["Unknown Film (2010)"]
        assert logs == ['  no confident TMDb match: "Unknown Film (2010)" '
                        "- left as it is"]

    def test_a_folder_holding_a_film_that_is_not_its_own_is_reported(
            self, monkeypatch, tmp_path):
        """A name that EXTENDS the folder's own is one of this film's releases.
        One that does not is something else, and which film it is is not
        something a tag may guess."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999).mkv", "Some Other Film.mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        ambiguous: list = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog(),
                                ambiguous=ambiguous)
        assert (tmp_path / "The Movie (1999)/The Movie (1999).mkv").is_file()
        assert [(reason, names) for _path, reason, names in ambiguous] == [
            ("holds a film that is not its own", ["Some Other Film.mkv"])]
        assert logs == ['  "The Movie (1999)" holds 1 file(s) that are not '
                        "this film - left as it is"]

    def test_a_film_in_parts_that_will_not_stack_is_left_alone(
            self, monkeypatch, tmp_path):
        """Plex reads a part from the END of the name, and these have a title
        after the token. Tagged as editions they would read as three separate
        releases of the film rather than one film in three files."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1934)",
                         ["The Movie (1934) Part 1 - The First Half.mkv",
                          "The Movie (1934) Part 1 - The First Half.en.srt",
                          "The Movie (1934) Part 2 - The Others.mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        ambiguous: list = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog(),
                                ambiguous=ambiguous)
        # Left exactly as it was. It IS looked up - the catalogue is what
        # settles a folder holding one film under several of its titles, and
        # that cannot be known before asking - but an id this run found is
        # never put on a name it cannot account for.
        assert sorted(p.name for p in (tmp_path / "The Movie (1934)").iterdir()) \
            == ["The Movie (1934) Part 1 - The First Half.en.srt",
                "The Movie (1934) Part 1 - The First Half.mkv",
                "The Movie (1934) Part 2 - The Others.mkv"]
        assert [(reason, names) for _path, reason, names in ambiguous] == [
            ("is one film in parts that do not stack",
             ["The Movie (1934) Part 1 - The First Half.mkv",
              "The Movie (1934) Part 2 - The Others.mkv"])]
        assert logs == ['  "The Movie (1934)" is in parts that Plex will not '
                        "stack - left as it is"]

    def test_a_part_written_the_way_plex_reads_it_still_stacks(
            self, monkeypatch, tmp_path):
        """The token last and its number against it: that one Plex stacks, so
        it is named rather than reported."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1934)",
                         ["The Movie (1934) Part1.mkv",
                          "The Movie (1934) Part2.mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"},
                  base="1934-02-01")
        ambiguous: list = []
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(),
                                ambiguous=ambiguous)
        assert ambiguous == []
        assert (tmp_path / "The Movie (1934) {imdb-tt0120737}"
                / "The Movie (1934) {imdb-tt0120737} Part1.mkv").is_file()

    def test_several_releases_of_the_one_film_are_not_ambiguous(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999).mkv",
                          "The Movie (1999) Theatrical Cut.mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        ambiguous: list = []
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(),
                                ambiguous=ambiguous)
        assert ambiguous == []
        assert (tmp_path / "The Movie (1999) {imdb-tt0120737}"
                / "The Movie (1999) {imdb-tt0120737} "
                  "{edition-Theatrical Cut}.mkv").is_file()

    def test_a_match_with_editions_names_both(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999) colorized.mkv",
                          "The Movie (1999) (Uncut).mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        assert logs == ['  match: "The Movie (1999)" -> {imdb-tt0120737}, '
                        "editions: Colorized, Uncut"]

    def test_a_title_spanning_a_year_keeps_the_last_year(self, monkeypatch,
                                                          tmp_path):
        # "Nighthawk (1999) (2005)": the greedy title takes up to the LAST year, so
        # the film is "Nighthawk (1999)" of 2005, and that is what is searched
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Nighthawk (1999) (2005)", ["Nighthawk (1999) (2005).mkv"]))
        self._env(monkeypatch, {"Nighthawk (1999)": "tt0000009"}, base="2005-05-01")
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        assert (tmp_path / "Nighthawk (1999) (2005) {imdb-tt0000009}").is_dir()
        assert logs == ['  match: "Nighthawk (1999) (2005)" -> {imdb-tt0000009}']

    def test_a_collision_is_skipped_and_recorded(self, monkeypatch, tmp_path):
        # the target file name is already taken, so the file rename is refused
        # and recorded rather than overwriting
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999).mkv",
                          "The Movie (1999) {imdb-tt0120737}.mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        skip = SkipLog()
        tmdblookup.tag_plex_ids(".", logs.append, skip)
        assert skip.skips == [
            ("./The Movie (1999)/The Movie (1999).mkv",
             "./The Movie (1999)/The Movie (1999) {imdb-tt0120737}.mkv")]

    def test_a_symlinked_folder_is_not_descended_through(self, monkeypatch,
                                                          tmp_path):
        """find -P -type d: a link to a folder is a link, not a folder. The
        film below the real one is tagged once, through the path that is
        really there, and the link is left as a link rather than becoming a
        second way to reach the same film."""
        monkeypatch.chdir(tmp_path)
        real = tmp_path / "Real"
        _tree(real, ("The Movie (1999)", ["The Movie (1999).mkv"]))
        (tmp_path / "Link").symlink_to("Real")
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog(), recursive=True)
        assert logs == ['  match: "The Movie (1999)" -> {imdb-tt0120737}']
        assert (real / "The Movie (1999) {imdb-tt0120737}").is_dir()
        assert (tmp_path / "Link").is_symlink()

    def test_a_library_that_keeps_its_films_a_level_down_is_walked(
            self, monkeypatch, tmp_path):
        """An "Unsorted" or a box set between the root and the films: the
        folders in between are not films, so they are walked through."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path / "Unsorted", ("The Movie (1999)",
                                      ["The Movie (1999).mkv"]))
        _tree(tmp_path / "Box Set" / "Deeper", ("Another Film (2014)",
                                                ["Another Film (2014).mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737",
                                "Another Film": "tt0000003"},
                  base="1999-06-23")
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(), recursive=True)
        assert (tmp_path / "Unsorted/The Movie (1999) {imdb-tt0120737}"
                "/The Movie (1999) {imdb-tt0120737}.mkv").is_file()

    def test_and_a_full_ingest_reads_one_level_as_it_always_did(
            self, monkeypatch, tmp_path):
        """The phases around this one inside a full run read that same one
        level, and the caller is pointed at the folder holding the films."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path / "Unsorted", ("The Movie (1999)",
                                      ["The Movie (1999).mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        assert logs == []
        assert (tmp_path / "Unsorted/The Movie (1999)").is_dir()

    def test_what_sits_inside_a_film_is_not_another_film(self, monkeypatch,
                                                          tmp_path):
        """A film folder is not descended into: its extras are its own
        material, and a bonus folder that happens to carry a year is not a
        second feature to look up."""
        monkeypatch.chdir(tmp_path)
        folder = tmp_path / "The Movie (1999)" / "Deleted Scenes (1999)"
        folder.mkdir(parents=True)
        (folder / "A scene.mkv").touch()
        (tmp_path / "The Movie (1999)" / "The Movie (1999).mkv").touch()
        self._env(monkeypatch, {"The Movie": "tt0120737",
                                "Deleted Scenes": "tt0000009"})
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        assert logs == ['  match: "The Movie (1999)" -> {imdb-tt0120737}']
        assert (tmp_path / "The Movie (1999) {imdb-tt0120737}"
                / "Deleted Scenes (1999)").is_dir()

    def test_the_report_lists_the_refused_renames(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999).mkv",
                          "The Movie (1999) {imdb-tt0120737}.mkv"]))
        self._env(monkeypatch, {"The Movie": "tt0120737"})
        logs = []
        skip = SkipLog()
        tmdblookup.tag_plex_ids(".", logs.append, skip)
        assert skip.report() == [
            "Safety: skipped 1 rename(s) to avoid overwrite",
            "Safety skip details:",
            "  ./The Movie (1999)/The Movie (1999).mkv -> "
            "./The Movie (1999)/The Movie (1999) {imdb-tt0120737}.mkv"]


class TestWhatAModelPickNamesTheFolder:
    """A folder TMDb could not settle and a model then named: the pick IS the
    match, and a matched film is named by the match - the catalogue's own
    writing of it and the year it dates it to, whatever the folder's name said
    before. A release name is no title: the words a release wraps around a
    film are not one, and naming a folder by them kept every scrap of the
    release in the name of a film the id already settled."""

    def _model(self, monkeypatch, offer, reason):
        """Stand the model in with one accepted pick, and record what it was
        asked about."""
        asked = []

        def fake_identify(folder_path, base, names, offered, notes, **kwargs):
            asked.append((base, tuple(offered)))
            return aitmdb.Verdict(offer=offer, confidence="high",
                                  reason=reason, accepted=True, asked=True)

        monkeypatch.setattr(tmdblookup.aitmdb, "identify_film",
                            fake_identify)
        # No web-searching model for an undated folder's year: the film is
        # dated through the pick instead.
        monkeypatch.setenv(aifilmyear.SWITCH_VARIABLE, "off")
        # The fixtures' files are empty and measure nothing, which keeps
        # every runtime question honest rather than shelling out to fail.
        monkeypatch.setattr(tmdblookup.durationcheck, "running_time",
                            lambda paths: 0.0)
        return asked

    def test_a_release_name_folder_is_renamed_onto_the_catalogues_writing(
            self, monkeypatch, tmp_path):
        junk = "The Ember Harvest 2026 MA DDP5 1 DV H 265-Ashfall"
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, (junk, [junk + ".mkv", junk + ".de.srt",
                                junk + ".nl.srt", junk + " - old.mkv"]))
        search = json.dumps({"results": [
            _row(424242, "Ember Harvest", date="2026-11-20"),
            _row(424243, "Kindling: The Making of Ember Harvest",
                 date="2026-06-01")]})
        _install(monkeypatch, search, {424242: [], 424243: []},
                 {424242: "tt4242420"}, runtimes={424242: 118})
        offer = tmdbidentify.Offer(
            imdb="tt4242420", tmdb="424242",
            titles=("Ember Harvest", "Ember Harvest (Extended Cut)"),
            years=("2026",), released="2026", runtime=118 * 60,
            source="tmdb-search")
        asked = self._model(monkeypatch, offer,
                            "The cut on disk is the feature, not the doc.")
        logs = []
        skip = SkipLog()
        tmdblookup.tag_plex_ids(".", logs.append, skip)
        # It WAS asked, with candidates in hand: the certainty rules refused
        # them all, which is the one road to a pick.
        assert len(asked) == 1
        assert asked[0][0] == junk
        assert asked[0][1], "the model was asked with nothing offered"
        spelled = "Ember Harvest (2026)"
        named = tmp_path / (spelled + " {imdb-tt4242420}")
        assert named.is_dir()
        assert not (tmp_path / junk).exists()
        assert sorted(p.name for p in named.iterdir()) == [
            spelled + " {imdb-tt4242420}.de.srt",
            spelled + " {imdb-tt4242420}.mkv",
            spelled + " {imdb-tt4242420}.nl.srt",
            junk + " - old.mkv"]
        assert any(line.startswith("  model matched (high")
                   and '"%s"' % spelled in line for line in logs)
        assert skip.skips == []

    def test_a_pick_rewrites_a_folder_to_the_year_it_dates_the_film(
            self, monkeypatch, tmp_path):
        """The folder says 1989; the film the model settled on is the one the
        catalogue dates 1999. The id in the name points at THAT film, so the
        name takes the catalogue's year rather than contradicting the id."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Nighthawk (1989)", ["Nighthawk (1989).mkv"]))
        search = json.dumps({"results": [_row(7, "Nighthawk",
                                              date="1999-06-23")]})
        _install(monkeypatch, search, {7: []}, {7: "tt0000007"})
        offer = tmdbidentify.Offer(imdb="tt0000007", titles=("Nighthawk",),
                                   years=("1999",), released="1999",
                                   runtime=105 * 60, source="tmdb-search")
        asked = self._model(monkeypatch, offer,
                            "Only the 1999 cut runs this long.")
        logs = []
        skip = SkipLog()
        tmdblookup.tag_plex_ids(".", logs.append, skip)
        assert len(asked) == 1
        assert asked[0][1], "the model was asked with nothing offered"
        named = tmp_path / "Nighthawk (1999) {imdb-tt0000007}"
        assert named.is_dir()
        assert not (tmp_path / "Nighthawk (1989)").exists()
        assert sorted(p.name for p in named.iterdir()) == [
            "Nighthawk (1999) {imdb-tt0000007}.mkv"]
        assert skip.skips == []


class TestWhatASpellingSettles:
    """The folders a dry run over a real library reported, and what the module
    does with them now.

    Each of these was "holds a film that is not its own", "is one film in parts
    that do not stack" or "holds a duplicate marked only by a number" - and each
    of them was one film all along, written by two hands.
    """

    def _network(self, monkeypatch, title, imdb, spelled=None, year="1961"):
        """A catalogue that knows one film, under ``spelled`` (its own writing
        of the title) whatever it is asked."""
        monkeypatch.setenv("tmdbApiKey", "apikey")
        queries = []

        def fake_curl(url, params):
            kv = dict(params)
            if url == _BASE + "/search/movie":
                queries.append(kv["query"])
                # Exactly the fold and no reading beyond it: what is being
                # exercised is which SPELLINGS the lookup goes asking under, so
                # a catalogue that answered to all of them would prove nothing.
                if titlematch.normalize_title(kv["query"]) \
                        != titlematch.normalize_title(title):
                    return json.dumps({"results": []})
                return json.dumps({"results": [
                    _row(1, spelled or title, date=year + "-06-23")]})
            if url == _BASE + "/movie/1":
                return json.dumps({"external_ids": {"imdb_id": imdb}})
            return None

        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
        return queries

    def _run(self, monkeypatch, tmp_path, folder, files, **network):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, (folder, files))
        queries = self._network(monkeypatch, **network)
        logs, ambiguous = [], []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog(),
                                ambiguous=ambiguous)
        return logs, ambiguous, queries

    def _listing(self, tmp_path):
        return sorted(str(path.relative_to(tmp_path))
                      for path in tmp_path.rglob("*"))

    def test_a_film_written_two_ways_is_one_film(self, monkeypatch, tmp_path):
        """The file said the same title as its folder, in another hand - and
        the folder was reported as holding a film that is not its own."""
        _logs, ambiguous, _q = self._run(
            monkeypatch, tmp_path, "Le seigneur de Val-Mont (1961)",
            ["le seigneur de val mont (1961).mkv"],
            title="Le seigneur de Val-Mont", imdb="tt0054824")
        assert ambiguous == []
        assert self._listing(tmp_path) == [
            "Le seigneur de Val-Mont (1961) {imdb-tt0054824}",
            "Le seigneur de Val-Mont (1961) {imdb-tt0054824}/"
            "Le seigneur de Val-Mont (1961) {imdb-tt0054824}.mkv"]

    def test_a_film_in_parts_that_now_stack(self, monkeypatch, tmp_path):
        """"Part 1" is the token Plex stacks on, written with the number held
        off."""
        _logs, ambiguous, _q = self._run(
            monkeypatch, tmp_path, "Le seigneur de Val-Mont (1961)",
            ["Le seigneur de Val-Mont (1961) Part 1.mkv",
             "Le seigneur de Val-Mont (1961) Part 2.mkv"],
            title="Le seigneur de Val-Mont", imdb="tt0054824")
        assert ambiguous == []
        tagged = "Le seigneur de Val-Mont (1961) {imdb-tt0054824}"
        assert self._listing(tmp_path) == [
            tagged, tagged + "/" + tagged + " Part1.mkv",
            tagged + "/" + tagged + " Part2.mkv"]

    def test_a_lone_copy_loses_its_marker(self, monkeypatch, tmp_path):
        _logs, ambiguous, _q = self._run(
            monkeypatch, tmp_path, "The Movie (1999)",
            ["The Movie (1999) (1).mkv"],
            title="The Movie", imdb="tt0120737", year="1999")
        assert ambiguous == []
        tagged = "The Movie (1999) {imdb-tt0120737}"
        assert self._listing(tmp_path) == [tagged, tagged + "/" + tagged + ".mkv"]

    def test_but_two_copies_are_still_two_files(self, monkeypatch, tmp_path):
        """Which of them to keep is not a naming question."""
        _logs, ambiguous, _q = self._run(
            monkeypatch, tmp_path, "The Movie (1999)",
            ["The Movie (1999).mkv", "The Movie (1999) (1).mkv"],
            title="The Movie", imdb="tt0120737", year="1999")
        assert [reason for _p, reason, _n in ambiguous] \
            == ["holds a duplicate marked only by a number"]

    def test_a_year_missing_half_its_brackets_is_repaired(self, monkeypatch,
                                                           tmp_path):
        _logs, ambiguous, _q = self._run(
            monkeypatch, tmp_path, "The Movie (1999",
            ["The Movie (1999.mkv"],
            title="The Movie", imdb="tt0120737", year="1999")
        assert ambiguous == []
        tagged = "The Movie (1999) {imdb-tt0120737}"
        assert self._listing(tmp_path) == [tagged, tagged + "/" + tagged + ".mkv"]

    def test_the_catalogues_own_spelling_is_what_everything_is_written_under(
            self, monkeypatch, tmp_path):
        """The folder matched through an equivalence, so the spelling that is
        known to be right is the catalogue's and not the disk's."""
        logs, _a, _q = self._run(
            monkeypatch, tmp_path, "LE SEIGNEUR DE VAL MONT (1961)",
            ["LE SEIGNEUR DE VAL MONT (1961).mkv"],
            title="Le seigneur de Val-Mont", imdb="tt0054824",
            spelled="Le seigneur de Val-Mont")
        tagged = "Le seigneur de Val-Mont (1961) {imdb-tt0054824}"
        assert self._listing(tmp_path) == [tagged, tagged + "/" + tagged + ".mkv"]
        assert '  TMDb spells it "Le seigneur de Val-Mont" - renaming ' \
            '"LE SEIGNEUR DE VAL MONT (1961)" onto it' in logs

    def test_a_film_found_under_its_own_language_keeps_it(self, monkeypatch,
                                                           tmp_path):
        """The catalogue's primary title is English and the folder's is not, so
        the English one folds to keys this folder never had - it is not a
        spelling the film was found under, and not one it is renamed to."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Le seigneur de Val-Mont (1961)",
                         ["Le seigneur de Val-Mont (1961).mkv"]))
        monkeypatch.setenv("tmdbApiKey", "apikey")

        def fake_curl(url, params):
            if url == _BASE + "/search/movie":
                return json.dumps({"results": [
                    _row(1, "The Lord of Val-Mont",
                         original="Le seigneur de Val-Mont",
                         date="1961-06-23")]})
            if url == _BASE + "/movie/1":
                return json.dumps({"external_ids": {"imdb_id": "tt0054824"}})
            return None

        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog())
        assert (tmp_path / "Le seigneur de Val-Mont (1961) "
                           "{imdb-tt0054824}").is_dir()

    def test_a_spelling_no_file_can_be_named_after_is_not_used(self):
        """Trade/Off is a real film and not a real folder, and the id is still
        worth having."""
        candidate = tmdbidentify._Candidate(
            years=frozenset({"1997"}), titles=tmdbidentify.title_keys("Trade/Off"),
            spellings=("Trade/Off",),
            own=frozenset({tmdbidentify.normalize_title("Trade/Off")}),
            runtime=0.0, imdb="tt0119094")
        settled = tmdbidentify._matched(candidate,
                                      tmdbidentify.title_keys("Trade Off"))
        assert (settled.imdb, settled.title) == ("tt0119094", "")

    def test_the_filler_a_library_wrote_in_front_is_asked_around(
            self, monkeypatch, tmp_path):
        _logs, ambiguous, queries = self._run(
            monkeypatch, tmp_path, "Movie - The Movie (1999)",
            ["Movie - The Movie (1999).mkv"],
            title="The Movie", imdb="tt0120737", year="1999")
        assert ambiguous == []
        assert queries[0] == "Movie - The Movie"
        assert "The Movie" in queries
        # And the filler goes with it: the spelling the film was FOUND under is
        # the catalogue's, and that is what the folder is written under.
        assert (tmp_path / "The Movie (1999) {imdb-tt0120737}").is_dir()


class TestTheFolderNothingCanRename:
    """Which file is which release cannot be guessed. Which FILM they are is not
    a guess at all when every id already in the folder is the same id."""

    def _run(self, monkeypatch, tmp_path, folder, files):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("tmdbApiKey", "apikey")
        # The lookup runs before the folder is judged now, so the network is
        # reached; what these cases are about is that it settles nothing here.
        monkeypatch.setattr(tmdbclient, "_curl",
                            lambda *_a, **_k: json.dumps({"results": []}))
        _tree(tmp_path, (folder, files))
        logs, ambiguous = [], []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog(),
                                ambiguous=ambiguous)
        return logs, ambiguous

    def _reasons(self, ambiguous):
        return [reason for _p, reason, _n in ambiguous]

    def test_a_second_film_in_the_folder_still_gets_the_agreed_id(
            self, monkeypatch, tmp_path):
        tag = "{imdb-tt0054824}"
        _logs, ambiguous = self._run(
            monkeypatch, tmp_path, "Le seigneur de Val-Mont (1961) " + tag,
            ["Le seigneur de Val-Mont (1961) " + tag + ".mkv",
             "La fuite.mkv"])
        assert (tmp_path / ("Le seigneur de Val-Mont (1961) " + tag)
                / ("La fuite " + tag + ".mkv")).is_file()
        # And it is STILL on the list: the id is no longer missing, the names
        # still are, and whether they really could not be settled is the thing
        # somebody has to look at.
        assert self._reasons(ambiguous) == [
            "holds a film that is not its own" + tmdbworklists.TAGGED_ANYWAY]

    def test_a_part_with_a_title_after_it_gets_it_too(self, monkeypatch,
                                                       tmp_path):
        tag = "{imdb-tt0054824}"
        folder = "The Film (1961) " + tag
        _logs, ambiguous = self._run(
            monkeypatch, tmp_path, folder,
            ["The Film (1961) " + tag + " Part 1 - The Escape.mkv",
             "The Film (1961) Part 2 - The Revenge.mkv"])
        assert self._reasons(ambiguous) == [
            "is one film in parts that do not stack" + tmdbworklists.TAGGED_ANYWAY]
        assert (tmp_path / folder
                / ("The Film (1961) " + tag + " Part 2 - The Revenge.mkv")
                ).is_file()

    def test_two_ids_that_disagree_stop_it_dead(self, monkeypatch, tmp_path):
        """Two ids in a folder is how a sequel ends up filed under the film
        before it."""
        folder = "The Film (1961) {imdb-tt0000001}"
        _logs, ambiguous = self._run(
            monkeypatch, tmp_path, folder,
            ["The Film (1961) {imdb-tt0000001}.mkv",
             "Another Film {imdb-tt0000002}.mkv"])
        assert [reason for _p, reason, _n in ambiguous] \
            == ["holds a film that is not its own"]
        assert (tmp_path / folder / "Another Film {imdb-tt0000002}.mkv").is_file()

    def test_and_so_does_having_no_id_to_agree_on(self, monkeypatch, tmp_path):
        _logs, ambiguous = self._run(
            monkeypatch, tmp_path, "The Film (1961)",
            ["The Film (1961).mkv", "Another Film.mkv"])
        assert [reason for _p, reason, _n in ambiguous] \
            == ["holds a film that is not its own"]

    def test_a_folder_already_tagged_throughout_is_no_work(self, monkeypatch,
                                                            tmp_path):
        tag = "{imdb-tt0054824}"
        folder = "The Film (1961) " + tag
        logs, ambiguous = self._run(
            monkeypatch, tmp_path, folder,
            ["The Film (1961) " + tag + ".mkv",
             "Another Film " + tag + ".mkv"])
        assert logs == []
        assert (tmp_path / folder / ("Another Film " + tag + ".mkv")).is_file()
        # No work to do, and still reported: a run that says nothing about it
        # would be a folder that quietly stopped being on anyone's list.
        assert self._reasons(ambiguous) == [
            "holds a film that is not its own" + tmdbworklists.TAGGED_ANYWAY]

    def test_one_film_under_two_spellings_is_reported_as_twice(
            self, monkeypatch, tmp_path):
        """The respelling of the one is the name the other already has, so it
        cannot be made - and that makes it the same film kept twice, not a
        film that is not the folder's."""
        tag = "{imdb-tt0054824}"
        folder = "Starfall Vol. 2 (2017) " + tag
        logs, ambiguous = self._run(
            monkeypatch, tmp_path, folder,
            ["Starfall Vol 2 (2017) " + tag + ".mkv",
             "Starfall Vol. 2 (2017).mkv"])
        assert [(reason, names) for _p, reason, names in ambiguous] == [(
            "holds the same film twice, spelled two ways"
            + tmdbworklists.TAGGED_ANYWAY,
            ["Starfall Vol 2 (2017) " + tag + ".mkv",
             "Starfall Vol. 2 (2017).mkv"])]
        # Said once, however many things the tagging then does.
        assert sum("tagging only" in line for line in logs) == 1

    def test_a_real_stray_beside_a_twin_is_still_a_stray(self, monkeypatch,
                                                          tmp_path):
        tag = "{imdb-tt0054824}"
        _logs, ambiguous = self._run(
            monkeypatch, tmp_path, "Starfall Vol. 2 (2017) " + tag,
            ["Starfall Vol 2 (2017) " + tag + ".mkv",
             "Starfall Vol. 2 (2017).mkv",
             "Moonrise.mkv"])
        assert [(reason, names) for _p, reason, names in ambiguous] == [
            ("holds a film that is not its own" + tmdbworklists.TAGGED_ANYWAY,
             ["Moonrise.mkv"])]


class TestTheNamesAReportAndAProbeSee:
    """Nothing has been renamed while the folder is still being read, so both
    of them have to name the file that is actually there."""

    def test_a_report_names_the_file_on_disk_and_not_the_one_it_would_be(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("tmdbApiKey", "apikey")
        monkeypatch.setattr(tmdbclient, "_curl",
                            lambda *_a, **_k: json.dumps({"results": []}))
        _tree(tmp_path, ("The Film (1961)",
                         ["the film (1961) part 1 - the escape.mkv",
                          "the film (1961) part 2 - the revenge.mkv"]))
        ambiguous = []
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                ambiguous=ambiguous)
        _path, reason, listed = ambiguous[0]
        assert reason == "is one film in parts that do not stack"
        for name in listed:
            assert (tmp_path / "The Film (1961)" / name).is_file(), name

    def test_the_length_is_read_off_the_file_that_is_there(self, monkeypatch,
                                                            tmp_path):
        """The parts are respelled onto the folder's own name, and the probe
        still has to open them under the names they arrived with."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("tmdbApiKey", "apikey")
        _tree(tmp_path, ("The Film (1961)",
                         ["the film (1961) part 1.mkv",
                          "the film (1961) part 2.mkv"]))
        opened = []

        def fake_duration(paths):
            # Asked while the folder still has its old name, which is the only
            # moment the answer means anything.
            opened.extend((name, pathlib.Path(name).is_file()) for name in paths)
            return 7200.0

        monkeypatch.setattr(tmdblookup.durationcheck, "running_time",
                            fake_duration)
        search = json.dumps({"results": [_row(1, "The Film", date="1962-01-01"),
                                         _row(2, "The Film", date="1962-01-01")]})
        _install(monkeypatch, search, {}, {1: "tt0000001", 2: "tt0000002"},
                 runtimes={1: 120, 2: 30})
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog())
        assert opened == [
            ("./The Film (1961)/the film (1961) part 1.mkv", True),
            ("./The Film (1961)/the film (1961) part 2.mkv", True)]
        assert (tmp_path / "The Film (1961) {imdb-tt0000001}").is_dir()


class TestHowCloseItCame:
    """The list a dry run leaves so that "no confident match" can be read
    rather than taken on trust."""

    def _asked(self, monkeypatch, tmp_path, folder, rows, runtimes=None):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, (folder, [folder + ".mkv"]))
        search = json.dumps({"results": rows})
        _install(monkeypatch, search, {},
                 {row["id"]: "tt000000%d" % row["id"] for row in rows},
                 runtimes=runtimes)
        near = []
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                dry_run=True, near_misses=near)
        return near

    def test_a_candidate_refused_for_its_year_says_so(self, monkeypatch,
                                                       tmp_path):
        near = self._asked(monkeypatch, tmp_path, "Some Film (1988)",
                           [_row(1, "Some Film", date="1991-01-01"),
                            _row(2, "Some Film", date="1992-01-01")])
        _path, reason, notes = near[0]
        assert reason == "no confident TMDb match"
        assert '    "Some Film" (1991) tt0000001 - carries the title, but ' \
            "came out 1991, not 1988" in notes

    def test_a_candidate_refused_for_its_title_says_which_titles_it_has(
            self, monkeypatch, tmp_path):
        """The line that says a reading is missing."""
        near = self._asked(monkeypatch, tmp_path, "Some Film (1991)",
                           [_row(1, "A Wholly Other Film", date="1991-01-01")])
        _path, _reason, notes = near[0]
        assert any("no title of its meets this folder's: A Wholly Other Film"
                   in note for note in notes)

    def test_a_candidate_with_no_title_is_not_called_null(self, monkeypatch,
                                                           tmp_path):
        """jq's word for a missing title is not a name to list films under."""
        near = self._asked(monkeypatch, tmp_path, "Some Film (1988)",
                           [{"id": 1, "title": None, "original_title": None,
                             "release_date": "1991-01-01"}])
        _path, _reason, notes = near[0]
        assert not any('"null"' in note for note in notes)

    def test_a_folder_another_list_accounts_for_is_not_in_here(
            self, monkeypatch, tmp_path):
        """One folder, one list. A folder read twice is a folder looked at
        twice, and the ambiguous list is where this one belongs."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("tmdbApiKey", "apikey")
        monkeypatch.setattr(tmdbclient, "_curl", lambda *_a, **_k: "{}")
        _tree(tmp_path, ("Box (1999)", ["Box (1999).mkv", "Other Film.mkv"]))
        near, ambiguous = [], []
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                dry_run=True, near_misses=near,
                                ambiguous=ambiguous)
        assert near == []
        assert [reason for _p, reason, _n in ambiguous] \
            == ["holds a film that is not its own"]

    def test_a_folder_nothing_was_answered_about_is_in_no_list(
            self, monkeypatch, tmp_path):
        """A row with no id tells the next run not to ask, and this film was
        never answered for."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("tmdbApiKey", "apikey")
        monkeypatch.setattr(tmdbclient, "_curl", lambda *_a, **_k: None)
        _tree(tmp_path, ("Box (1999)", ["Box (1999).mkv"]))
        near, unmatched, said = [], [], []
        tmdblookup.tag_plex_ids(".", said.append, SkipLog(),
                                near_misses=near, unmatched=unmatched)
        assert near == [] and unmatched == []
        assert any("TMDb did not answer" in line for line in said)
        assert (tmp_path / "Box (1999)" / "Box (1999).mkv").exists()

    def test_and_the_folds_are_shown_where_it_IS_listed(self, tmp_path):
        """The comparison that says whether it was really unfixable goes with
        the folder, in the one list that has it."""
        listing = tmp_path / "ambiguous.txt"
        tmdbworklists.write_ambiguous_list(
            str(listing),
            [(str(tmp_path / "Box (1999)"), "holds a film that is not its own",
              ["Other Film.mkv"])],
            str(tmp_path))
        body = [line for line in listing.read_text(encoding="utf-8").splitlines()
                if line and not line.startswith("#")]
        assert body == ["Box (1999)  -  holds a film that is not its own",
                        "    the folder reads as: box 1999",
                        "    Other Film.mkv",
                        "        reads as: other film"]

    def test_nothing_is_collected_when_no_list_was_passed(self, monkeypatch,
                                                           tmp_path):
        """A real run pays none of it."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Some Film (1988)", ["Some Film (1988).mkv"]))
        calls = _install(monkeypatch, json.dumps({"results": []}), {}, {})
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog())
        assert calls


class TestWhichResultsTheBudgetGoesOn:
    """Eight documents is what one film is worth asking for, and TMDb answers
    most popular first - so a common word of a title fills the page with films
    that merely contain it."""

    _CROWD = ("Onward", "Homeward", "Skyward", "Inward", "Outward",
              "Backward", "Forward", "Downward", "Upward")

    def _page(self, title, year):
        """A page of results the way the service hands one over: the popular
        films that merely carry the word, and the film itself at the bottom."""
        rows = [_row(number, "%s %s" % (title, word), date=year + "-01-01")
                for number, word in enumerate(self._CROWD, start=1)]
        return rows + [_row(99, title, date=year + "-01-01")]

    def test_a_result_carrying_the_title_is_asked_about_first(self,
                                                              monkeypatch):
        """The folder "Sprint" was offered a page of results, the budget went
        on the most popular films with "sprint" somewhere in their names, and
        the one called exactly that sat at the bottom of the page unread.
        Popularity is the catalogue's ordering and carries no opinion about
        which film this folder holds."""
        rows = self._page("Sprint", "2020")
        _install(monkeypatch, json.dumps({"results": rows}), {},
                 {row["id"]: "tt%07d" % row["id"] for row in rows})
        assert tmdbidentify.tmdb_imdb_id("Sprint", "2020") == "tt0000099"

    def test_and_the_ones_it_did_not_reach_say_which_of_the_two_they_are(
            self, monkeypatch):
        """Two reasons a result was never asked about, and telling them apart
        is the point: one is that it was nothing like this film, the other that
        the budget had gone on results that were closer - which is a line to
        read as "raise the budget", not as "the rule is too narrow"."""
        rows = self._page("Sprint", "2020")
        rows.append(_row(50, "A Wholly Other Film", date="1961-01-01"))
        _install(monkeypatch, json.dumps({"results": rows}), {},
                 {row["id"]: "tt%07d" % row["id"] for row in rows})
        notes: list = []
        tmdbidentify.identify("Sprint", "2020", notes=notes)
        crowded = [note for note in notes if "were closer" in note]
        assert len(crowded) == 2 and all("Sprint " in note for note in crowded)
        assert '    passed over: "A Wholly Other Film" (1961) - neither its ' \
            "title nor its year was close" in notes

    def test_and_the_rest_go_in_order_of_how_near_their_names_are(
            self, monkeypatch):
        """The film reached only by one of its OTHER titles cannot land in the
        first list - nothing the search said about it matches - so the budget
        has to reach it on its own name being near, or the miss is not fixable
        at all."""
        crowd = ["Sunfall Divided", "Reckoning Day", "The Long Sunfall",
                 "Reckoning of the Deep", "Sunfall Over Kirren",
                 "A Reckoning", "Sunfall and Shadow", "The Last Reckoning",
                 "Reckoning Hill"]
        rows = [_row(number, title, date="2019-04-02")
                for number, title in enumerate(crowd, start=1)]
        # Last of ten, and nothing the search says about it matches: its own
        # title says one word more than the folder does.
        rows.append(_row(99, "Sunfall Reckoning Redux", date="2019-04-02"))
        _install(monkeypatch, json.dumps({"results": rows}),
                 {99: ["Sunfall Reckoning"]},
                 {row["id"]: "tt%07d" % row["id"] for row in rows})
        assert tmdbidentify.tmdb_imdb_id("Sunfall Reckoning", "2019") \
            == "tt0000099"

    def test_a_result_that_says_less_besides_the_title_is_the_nearer_one(self):
        """Both carry the whole of a folder called "Border"; only one of them
        is mostly about something else."""
        tight = _row(1, "Hard Border", date="2018-01-01")
        loose = _row(2, "Wad: surviving on the border of water and land",
                     date="2018-01-01")
        order = tmdbidentify._worth_asking(
            [loose, tight], "2018", titlematch.title_keys("Border"),
            frozenset({"border"}))
        assert [row["id"] for row in order] == [1, 2]

    def test_but_a_name_that_BEGINS_the_folder_s_is_nearer_than_either(self):
        """Two names running together from the left until one of them stops is
        the shape of a subtitle, of a market's title run on after the film's
        own, and of a label somebody added. Scattered words that happen to
        coincide are not that shape however many of them there are - so where
        the shape and the count disagree, the shape is the one read.

        The first here shares LESS of the two names than the second does. What
        puts it in front is where the words it shares are.
        """
        begins = _row(1, "Sunfall Reckoning of the Long Grey Winter",
                      date="2019-01-01")
        scattered = _row(2, "The Reckoning of Sunfall", date="2019-01-01")
        order = tmdbidentify._worth_asking(
            [scattered, begins], "2019",
            titlematch.title_keys("Sunfall Reckoning"),
            frozenset({"sunfall reckoning"}))
        assert [row["id"] for row in order] == [1, 2]

    def test_and_the_shape_holds_whichever_of_the_two_keeps_going(self):
        """The folder is the longer name as often as the catalogue is, so it is
        one name beginning the other and not the result being the longer.

        The first shares less of the two names than the second again.
        """
        begins = _row(1, "Sunfall", date="2019-01-01")
        scattered = _row(2, "Redux of the Reckoning", date="2019-01-01")
        order = tmdbidentify._worth_asking(
            [scattered, begins], "2019",
            titlematch.title_keys("Sunfall Reckoning Redux"),
            frozenset({"sunfall reckoning redux"}))
        assert [row["id"] for row in order] == [1, 2]

    def test_the_film_it_settled_on_with_no_id_is_written_down(self,
                                                               monkeypatch):
        """It settled on the film under the folder's own name, had nothing to
        answer with, and went on asking as though the query had come back
        empty - leaving a report that showed only what came of the rest."""
        search = json.dumps({"results": [
            _row(1, "Gorse and Gallows - Part 2", date="2012-01-01")]})
        calls = _install(monkeypatch, search, {}, {})
        notes: list = []
        assert tmdbidentify.identify("Gorse and Gallows - Part 2", "2012",
                                   notes=notes).imdb == ""
        assert any("no IMDb id for it" in note for note in notes)
        # and the tail of that name was never a question worth asking
        assert [dict(params).get("query") for url, params in calls
                if url == _BASE + "/search/movie"] \
            == ["Gorse and Gallows - Part 2"]


class TestTheFolderAboveAsTheFirstHalfOfTheTitle:
    """A library that keeps a franchise in a folder of its own writes half the
    title on each, and neither half is the title a catalogue has."""

    def _network(self, monkeypatch, known):
        """A catalogue that answers only to the titles in ``known``, folded
        exactly - so what is being exercised is which spellings are asked."""
        monkeypatch.setenv("tmdbApiKey", "apikey")
        asked = []

        def fake_curl(url, params):
            kv = dict(params)
            if url == _BASE + "/search/movie":
                asked.append(kv["query"])
                for wanted, (rid, _imdb, year) in known.items():
                    if titlematch.normalize_title(kv["query"]) \
                            == titlematch.normalize_title(wanted):
                        return json.dumps({"results": [
                            _row(rid, wanted, date=year + "-05-01")]})
                return json.dumps({"results": []})
            match = re.match(r"^" + re.escape(_BASE) + r"/movie/(\d+)$", url)
            if match:
                for _t, (rid, imdb, _y) in known.items():
                    if rid == int(match.group(1)):
                        return json.dumps({"external_ids": {"imdb_id": imdb}})
            return None

        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
        return asked

    def test_the_two_halves_together_name_the_film(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "Nordwind" / "Episode IV - Der Sturm (1977)").mkdir(
            parents=True)
        (tmp_path / "Nordwind" / "Episode IV - Der Sturm (1977)"
         / "Episode IV - Der Sturm (1977).mkv").touch()
        asked = self._network(monkeypatch, {
            "Nordwind: Episode IV - Der Sturm": (1, "tt0076759", "1977")})
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                recursive=True)
        # Asked under its own name first, and only then under the two halves.
        assert asked[0] == "Episode IV - Der Sturm"
        assert "Nordwind Episode IV - Der Sturm" in asked
        # And written under the spelling that answered.
        assert (tmp_path / "Nordwind"
                / "Nordwind: Episode IV - Der Sturm (1977) {imdb-tt0076759}"
                ).is_dir()

    def test_and_the_films_own_name_still_comes_first(self, monkeypatch,
                                                      tmp_path):
        """A film findable under its own name never pays for the reading."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "Nordwind" / "Der Sturm (1977)").mkdir(parents=True)
        (tmp_path / "Nordwind" / "Der Sturm (1977)"
         / "Der Sturm (1977).mkv").touch()
        asked = self._network(monkeypatch, {"Der Sturm": (1, "tt0076759",
                                                           "1977")})
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                recursive=True)
        assert asked == ["Der Sturm"]
        assert (tmp_path / "Nordwind"
                / "Der Sturm (1977) {imdb-tt0076759}").is_dir()

    def test_the_folder_the_run_was_pointed_at_is_not_a_franchise(
            self, monkeypatch, tmp_path):
        """It is the library, named by whoever typed it, and gluing it to every
        title underneath would ask about "Films Rivertown" once per film."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Der Sturm (1977)", ["Der Sturm (1977).mkv"]))
        asked = self._network(monkeypatch, {})
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                recursive=True)
        assert not any(query.startswith(os.path.basename(str(tmp_path)))
                       for query in asked)

    def test_a_tag_an_earlier_run_left_on_the_folder_above_is_not_a_title(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        above = tmp_path / "Nordwind {imdb-tt0076759}" / "Der Sturm (1977)"
        above.mkdir(parents=True)
        (above / "Der Sturm (1977).mkv").touch()
        asked = self._network(monkeypatch, {})
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                recursive=True)
        assert "Nordwind Der Sturm" in asked
        assert not any("imdb" in query for query in asked)

    def test_the_reading_is_offered_to_the_matching_and_not_only_the_search(
            self, monkeypatch, tmp_path):
        """A candidate found under the film's own name still has to carry a
        title this folder answers to - and with the folder above read in, the
        full title is one of them."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "Seewolf" / "Wiederkehr (1997)").mkdir(parents=True)
        (tmp_path / "Seewolf" / "Wiederkehr (1997)"
         / "Wiederkehr (1997).mkv").touch()
        self._network(monkeypatch, {"Seewolf Wiederkehr": (1, "tt0118583",
                                                           "1997")})
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                recursive=True)
        assert (tmp_path / "Seewolf"
                / "Seewolf Wiederkehr (1997) {imdb-tt0118583}").is_dir()


class TestAFolderNamedWithTwoOfItsTitles:
    """A library that could not choose between a film's names wrote both of
    them, with an "aka" between. That name is not a name any catalogue holds,
    so it comes apart and each title is asked about in turn."""

    def _network(self, monkeypatch, known):
        """The same catalogue as above: it answers only to the titles in
        ``known``, folded exactly, so what is exercised is which spellings are
        asked and in what order."""
        monkeypatch.setenv("tmdbApiKey", "apikey")
        asked = []

        def fake_curl(url, params):
            kv = dict(params)
            if url == _BASE + "/search/movie":
                asked.append(kv["query"])
                for wanted, (rid, _imdb, year) in known.items():
                    if titlematch.normalize_title(kv["query"]) \
                            == titlematch.normalize_title(wanted):
                        return json.dumps({"results": [
                            _row(rid, wanted, date=year + "-05-01")]})
                return json.dumps({"results": []})
            match = re.match(r"^" + re.escape(_BASE) + r"/movie/(\d+)$", url)
            if match:
                for _t, (rid, imdb, _y) in known.items():
                    if rid == int(match.group(1)):
                        return json.dumps({"external_ids": {"imdb_id": imdb}})
            return None

        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
        return asked

    def _folder(self, tmp_path, base):
        _tree(tmp_path, (base, [base + ".mkv"]))

    def test_the_title_on_the_right_names_the_film(self, monkeypatch,
                                                    tmp_path):
        """The one the catalogue has need not be the one the librarian led
        with."""
        monkeypatch.chdir(tmp_path)
        self._folder(tmp_path, "Falcons Forever aka Nordwind Rising (1998)")
        asked = self._network(monkeypatch,
                              {"Nordwind Rising": (1, "tt0120737", "1998")})
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog())
        assert (tmp_path
                / "Nordwind Rising (1998) {imdb-tt0120737}").is_dir()
        # The name holding both was never a query: no film was released under
        # it, so asking would buy two requests and no answer.
        assert not any("aka" in query.lower() for query in asked)

    def test_and_they_are_asked_from_left_to_right(self, monkeypatch,
                                                   tmp_path):
        """The order they were written in, which is the order whoever named the
        folder thought they were worth."""
        monkeypatch.chdir(tmp_path)
        self._folder(tmp_path, "Falcons Forever aka Nordwind Rising (1998)")
        asked = self._network(monkeypatch, {})
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog())
        # A query that found nothing for the year is asked again without one,
        # so what says the order is the queries themselves and not the requests.
        assert list(dict.fromkeys(asked)) == ["Falcons Forever",
                                              "Nordwind Rising"]

    def test_the_first_that_answers_is_the_answer(self, monkeypatch, tmp_path):
        """A film found under the name it was led with never pays for the
        rest."""
        monkeypatch.chdir(tmp_path)
        self._folder(tmp_path, "Falcons Forever aka Nordwind Rising (1998)")
        asked = self._network(monkeypatch,
                              {"Falcons Forever": (1, "tt0120737", "1998")})
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog())
        assert asked == ["Falcons Forever"]
        assert (tmp_path
                / "Falcons Forever (1998) {imdb-tt0120737}").is_dir()

    def test_the_matching_is_told_of_both_titles_and_not_only_the_search(
            self, monkeypatch, tmp_path):
        """Reaching the candidate is half of it: a film offered under one of
        the two names has to be RECOGNISED under it, and the folder's own keys
        are what does the recognising."""
        monkeypatch.chdir(tmp_path)
        self._folder(tmp_path, "Falcons Forever aka Nordwind Rising (1998)")
        # Answers to the left-hand title with the right-hand film, the way a
        # search that reaches past the exact words does.
        self._network(monkeypatch,
                      {"Falcons Forever": (1, "tt0000001", "1998"),
                       "Nordwind Rising": (1, "tt0000001", "1998")})
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog())
        assert (tmp_path
                / "Falcons Forever (1998) {imdb-tt0000001}").is_dir()

    def test_a_film_whose_name_merely_holds_the_word_is_left_whole(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        self._folder(tmp_path, "Nakamura Lane (1998)")
        asked = self._network(monkeypatch,
                              {"Nakamura Lane": (1, "tt0120737", "1998")})
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog())
        assert asked == ["Nakamura Lane"]
        assert (tmp_path / "Nakamura Lane (1998) {imdb-tt0120737}").is_dir()


class TestTheFoldsAReportShows:
    def test_a_tag_is_not_folded_into_what_a_name_says(self, monkeypatch,
                                                        tmp_path):
        """Two names that differ only in that one already carries its id would
        otherwise read as two different films, with the id the loudest thing on
        the line."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("tmdbApiKey", "apikey")
        monkeypatch.setattr(tmdbclient, "_curl", lambda *_a, **_k: None)
        tag = "{imdb-tt0054824}"
        _tree(tmp_path, ("The Film (1961) " + tag,
                         ["The Film (1961) " + tag + " Part 1 - The Escape.mkv",
                          "The Film (1961) Part 2 - The Revenge.mkv"]))
        ambiguous = []
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                dry_run=True, ambiguous=ambiguous)
        listing = tmp_path / "ambiguous.txt"
        tmdbworklists.write_ambiguous_list(str(listing), ambiguous, str(tmp_path))
        written = listing.read_text(encoding="utf-8")
        # The name on disk is quoted verbatim, tag and all - it is what the
        # file is called. What must not carry the tag is the FOLD after it.
        folds = [line.split("reads as: ", 1)[1]
                 for line in written.splitlines() if "reads as: " in line]
        assert not any("imdb" in fold for fold in folds)
        assert sorted(folds) == ["the film 1961",
                                 "the film 1961 part 1 the escape",
                                 "the film 1961 part 2 the revenge"]


class TestOneFilmUnderSeveralOfItsTitles:
    """A folder whose files are the same film named in other languages. Nothing
    about the strings can say so - "Die Blaue Stunde" and "L'Ora Blu" share not
    a syllable with each other or with "The Blue Hour" - and the catalogue's own
    alternative titles can."""

    TITLES = ("The Blue Hour", "Die Blaue Stunde", "L'Ora Blu")

    def _catalogue(self, monkeypatch, titles, imdb="tt0079068", year="1979"):
        monkeypatch.setenv("tmdbApiKey", "apikey")

        def fake_curl(url, params):
            kv = dict(params)
            if url == _BASE + "/search/movie":
                if not any(titlematch.equivalent(kv["query"], t)
                           for t in titles):
                    return json.dumps({"results": []})
                return json.dumps({"results": [
                    _row(1, titles[0], date=year + "-04-01")]})
            if url == _BASE + "/movie/1":
                return json.dumps({
                    "external_ids": {"imdb_id": imdb},
                    "alternative_titles": {
                        "titles": [{"title": t} for t in titles[1:]]},
                    "release_dates": {"results": []}})
            return None

        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)

    def test_the_folder_is_tagged_and_every_file_keeps_its_own_language(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Blue Hour (1979)",
                         ["Die Blaue Stunde (1979).mkv",
                          "L'Ora Blu (1979).mkv"]))
        self._catalogue(monkeypatch, self.TITLES)
        aliases, ambiguous = [], []
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                aliases=aliases, ambiguous=ambiguous)
        tagged = tmp_path / "The Blue Hour (1979) {imdb-tt0079068}"
        assert tagged.is_dir()
        assert ambiguous == []
        # Each keeps the language it was named in, and gains only the id.
        assert sorted(path.name for path in tagged.iterdir()) == [
            "Die Blaue Stunde (1979) {imdb-tt0079068}.mkv",
            "L'Ora Blu (1979) {imdb-tt0079068}.mkv"]

    def test_and_it_is_announced(self, monkeypatch, tmp_path):
        """Nothing was renamed away, so no other list would mention it."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Blue Hour (1979)",
                         ["Die Blaue Stunde (1979).mkv",
                          "L'Ora Blu (1979).mkv"]))
        self._catalogue(monkeypatch, self.TITLES)
        aliases = []
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                aliases=aliases)
        (_path, base, tag, known), = aliases
        assert (base, tag) == ("The Blue Hour (1979)",
                               "{imdb-tt0079068}")
        assert sorted(known) == ["Die Blaue Stunde (1979).mkv",
                                 "L'Ora Blu (1979).mkv"]

    def test_a_file_the_catalogue_does_not_know_keeps_the_folder_ambiguous(
            self, monkeypatch, tmp_path):
        """One name the catalogue accounts for does not vouch for another it
        does not: a second feature is still a second feature."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Blue Hour (1979)",
                         ["Die Blaue Stunde (1979).mkv",
                          "A Wholly Different Film.mkv"]))
        self._catalogue(monkeypatch, self.TITLES)
        aliases, ambiguous = [], []
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                aliases=aliases, ambiguous=ambiguous)
        assert aliases == []
        assert [reason for _p, reason, _n in ambiguous] \
            == ["holds a film that is not its own"]
        # And nothing was renamed, so neither file was tagged as the other.
        assert (tmp_path / "The Blue Hour (1979)"
                / "A Wholly Different Film.mkv").is_file()

    def test_an_id_this_run_found_is_never_put_on_a_name_it_cannot_account_for(
            self, monkeypatch, tmp_path):
        """The whole safety of the alias path: only names the CATALOGUE
        vouched for get the folder's id."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Blue Hour (1979)",
                         ["The Blue Hour (1979).mkv",
                          "A Wholly Different Film.mkv"]))
        self._catalogue(monkeypatch, self.TITLES)
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog())
        held = sorted(path.name for path in
                      (tmp_path / "The Blue Hour (1979)").iterdir())
        assert held == ["A Wholly Different Film.mkv",
                        "The Blue Hour (1979).mkv"]


class TestAYearWithADigitWrong:
    def test_it_is_reported_as_a_date_and_not_as_a_duplicate(self, monkeypatch,
                                                              tmp_path):
        """One is a second file nobody meant to keep, the other is one file
        with a digit wrong, and reporting the second as the first sends
        somebody looking for a duplicate that was never there."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("tmdbApiKey", "apikey")
        monkeypatch.setattr(tmdbclient, "_curl",
                            lambda *_a, **_k: json.dumps({"results": []}))
        _tree(tmp_path, ("Falcons Forever (1988)",
                         ["Falcons Forever (1998).mkv"]))
        ambiguous = []
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                ambiguous=ambiguous)
        assert [reason for _p, reason, _n in ambiguous] \
            == ["holds the same film under another year"]

    def test_and_a_real_copy_marker_still_reads_as_one(self, monkeypatch,
                                                        tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("tmdbApiKey", "apikey")
        monkeypatch.setattr(tmdbclient, "_curl",
                            lambda *_a, **_k: json.dumps({"results": []}))
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999).mkv", "The Movie (1999) (1).mkv"]))
        ambiguous = []
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                ambiguous=ambiguous)
        assert [reason for _p, reason, _n in ambiguous] \
            == ["holds a duplicate marked only by a number"]

    def test_a_homoglyph_is_not_a_film_of_its_own(self, monkeypatch, tmp_path):
        """The file's name is the folder's name on the screen; only one letter
        came from another keyboard."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Tempest - Rising (2017)",
                         ["Тempest - Rising (2017) IMAX.mkv"]))
        self._knows_the_film(monkeypatch)
        ambiguous = []
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                ambiguous=ambiguous)
        assert ambiguous == []
        tagged = tmp_path / "Tempest - Rising (2017) {imdb-tt3501632}"
        assert tagged.is_dir()
        assert [path.name for path in tagged.iterdir()] == [
            "Tempest - Rising (2017) {imdb-tt3501632} {edition-IMAX}.mkv"]

    def _knows_the_film(self, monkeypatch):
        monkeypatch.setenv("tmdbApiKey", "apikey")

        def fake_curl(url, params):
            kv = dict(params)
            if url == _BASE + "/search/movie":
                if not titlematch.equivalent(kv["query"], "Tempest: Rising"):
                    return json.dumps({"results": []})
                return json.dumps({"results": [
                    _row(1, "Tempest - Rising", date="2017-10-25")]})
            return json.dumps({"external_ids": {"imdb_id": "tt3501632"}})

        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)


class TestEvidenceOfDifferentStrength:
    """Two candidates are not equally likely just because both survived the
    rules. Weighing them as though they were is what left obvious films
    unnamed."""

    def test_a_title_as_written_beats_one_reached_through_a_reading(
            self, monkeypatch):
        """The folder "1815" was offered the film "1815" - which folds to
        exactly what the folder does - alongside a "Bramble '15" that only
        reached the list through a reading, and both their lengths fit."""
        search = json.dumps({"results": [
            _row(1, "1815", date="2019-01-10"),
            _row(2, "Bramble '15", date="2019-01-10")]})
        # The second reaches the list only through the article reading, which
        # is the whole distinction: its titles fold to "the 1815", never to the
        # "1815" the folder is written as.
        _install(monkeypatch, search, {2: ["The 1815"]},
                 {1: "tt8579674", 2: "tt7520286"},
                 runtimes={1: 119, 2: 124})
        assert tmdbidentify.tmdb_imdb_id("1815", "2019",
                                       lambda: 119 * 60.0) == "tt8579674"

    def test_but_a_second_that_also_carries_it_as_written_still_stops_it(
            self, monkeypatch):
        """If a catalogue really does hold both films under one title, two
        candidates whose lengths both fit are two candidates."""
        search = json.dumps({"results": [
            _row(1, "1815", date="2019-01-10"),
            _row(2, "Bramble '15", original="1815", date="2019-01-10")]})
        _install(monkeypatch, search, {}, {1: "tt8579674", 2: "tt7520286"},
                 runtimes={1: 119, 2: 124})
        assert tmdbidentify.tmdb_imdb_id("1815", "2019",
                                       lambda: 119 * 60.0) == ""

    def test_a_films_own_name_beats_one_of_the_names_it_is_also_known_by(
            self, monkeypatch):
        """A catalogue's alternative titles hold every market's poster name,
        and one of them is bound to be somebody's whole title. The folder
        "Bleak Friday" was offered the film of that name alongside an unrelated
        one carrying it down its alternatives, with not a word of the folder's
        in either of its own two titles - and both their lengths fit."""
        search = json.dumps({"results": [
            _row(1, "Bleak Friday", date="1980-05-09"),
            _row(2, "Touch and Leave", date="1980-08-01")]})
        _install(monkeypatch, search, {2: ["Bleak Friday"]},
                 {1: "tt0080761", 2: "tt0081645"},
                 runtimes={1: 95, 2: 93})
        assert tmdbidentify.tmdb_imdb_id("Bleak Friday", "1980",
                                       lambda: 95.5 * 60.0) == "tt0080761"

    def test_and_a_translated_title_is_one_of_a_films_own_names(self,
                                                                monkeypatch):
        """The catalogue leads with the title of the asking language, so a
        Swedish film catalogued in English carries the English name among its
        own two and is not set aside by this."""
        search = json.dumps({"results": [
            _row(1, "The Boundary", original="Gränsen", date="2018-09-27"),
            _row(2, "Far Afield", date="2018-02-02")]})
        _install(monkeypatch, search, {2: ["The Boundary"]},
                 {1: "tt5501104", 2: "tt11007024"},
                 runtimes={1: 110, 2: 96})
        assert tmdbidentify.tmdb_imdb_id("The Boundary", "2018",
                                       lambda: 105.4 * 60.0) == "tt5501104"

    def test_two_that_both_carry_it_as_written_are_still_two(self,
                                                             monkeypatch):
        """It narrows and never widens."""
        search = json.dumps({"results": [_row(1, "Nighthawk", date="1999-01-10"),
                                         _row(2, "Nighthawk", date="1999-01-10")]})
        _install(monkeypatch, search, {}, {1: "tt0000001", 2: "tt0000002"})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == ""

    def test_and_where_none_carries_it_as_written_they_all_stand(self,
                                                                 monkeypatch):
        search = json.dumps({"results": [_row(1, "The Nighthawk",
                                              date="1999-01-10")]})
        _install(monkeypatch, search, {}, {1: "tt0000001"})
        assert tmdbidentify.tmdb_imdb_id("Nighthawk", "1999") == "tt0000001"

    def test_a_re_release_does_not_answer_for_the_film_it_was_timed_to(
            self, monkeypatch):
        """"A Light Is Lit" from 1976 went back into cinemas in 2018 because
        "A Light Is Lit" from 2018 came out."""
        search = json.dumps({"results": [
            _row(1, "A Light Is Lit", date="2018-10-03"),
            _row(2, "A Light Is Lit", date="1976-12-17")]})
        _install(monkeypatch, search, {}, {1: "tt1517451", 2: "tt0075265"},
                 runtimes={1: 136, 2: 140},
                 years={1: ["2018", "2019", "2021"],
                        2: ["1976", "1977", "1982", "2018"]})
        assert tmdbidentify.tmdb_imdb_id("A Light Is Lit", "2018",
                                       lambda: 135.8 * 60.0) == "tt1517451"

    def test_a_premiere_a_year_before_the_release_is_not_a_re_release(
            self, monkeypatch):
        """Around the wanted year, not exactly on it: the festival premiere and
        the general release a year apart are the case the year rule exists
        for."""
        search = json.dumps({"results": [_row(1, "The Film", date="2017-09-01")]})
        _install(monkeypatch, search, {}, {1: "tt0000001"},
                 years={1: ["2017", "2018"]})
        assert tmdbidentify.tmdb_imdb_id("The Film", "2018") == "tt0000001"

    def test_and_where_every_candidate_is_equally_old_they_all_stand(
            self, monkeypatch):
        search = json.dumps({"results": [
            _row(1, "The Film", date="1976-01-01"),
            _row(2, "The Film", date="1976-01-01")]})
        _install(monkeypatch, search, {}, {1: "tt0000001", 2: "tt0000002"},
                 years={1: ["1976", "2018"], 2: ["1976", "2018"]})
        assert tmdbidentify.tmdb_imdb_id("The Film", "2018") == ""


class TestWhichListAFolderBelongsTo:
    """Four reports, each folder in exactly one - except the hand-fill list,
    which is meant to hold the near misses so they can be looked up by hand."""

    def _library(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("tmdbApiKey", "apikey")
        _tree(tmp_path,
              ("Ordinary (1999)", ["Ordinary (1999).mkv"]),
              ("Box (1999)", ["Box (1999).mkv", "Other Film.mkv"]),
              ("Unknowable (1899)", ["Unknowable (1899).mkv"]),
              ("Bluehour (1979)", ["Blaue (1979).mkv"]))

        def fake_curl(url, params):
            kv = dict(params)
            if url == _BASE + "/search/movie":
                for rid, title, year in ((1, "Ordinary", "1999"),
                                         (2, "Box", "1999"),
                                         (4, "Bluehour", "1979")):
                    if titlematch.normalize_title(kv["query"]) \
                            == titlematch.normalize_title(title):
                        return json.dumps({"results": [
                            _row(rid, title, date=year + "-01-01")]})
                return json.dumps({"results": []})
            match = re.match(r"^" + re.escape(_BASE) + r"/movie/(\d+)$", url)
            rid = int(match.group(1)) if match else 0
            body = {"external_ids": {"imdb_id": "tt000000%d" % rid},
                    "release_dates": {"results": []},
                    "alternative_titles": {"titles": []}}
            if rid == 4:
                body["alternative_titles"] = {"titles": [{"title": "Blaue"}]}
            return json.dumps(body)

        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)

    def test_each_folder_is_named_by_exactly_one_report(self, monkeypatch,
                                                         tmp_path):
        self._library(monkeypatch, tmp_path)
        unmatched, ambiguous, planned, near, aliases = [], [], [], [], []
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                dry_run=True, recursive=True,
                                unmatched=unmatched, ambiguous=ambiguous,
                                planned=planned, near_misses=near,
                                aliases=aliases)
        seen = {
            "ambiguous": {os.path.basename(path) for path, _r, _n in ambiguous},
            "nearmiss": {os.path.basename(path) for path, _r, _n in near},
            "othertitles": {os.path.basename(path)
                            for path, _b, _t, _k in aliases},
            # A rename is either of a film folder or of a file inside one, so
            # the folder it is about is one of those two parts.
            "renames": {part for source, _target in planned
                        for part in (os.path.basename(source),
                                     os.path.basename(os.path.dirname(source)))
                        if part in ("Ordinary (1999)", "Box (1999)",
                                    "Unknowable (1899)", "Bluehour (1979)")},
        }
        assert seen["ambiguous"] == {"Box (1999)"}
        assert seen["nearmiss"] == {"Unknowable (1899)"}
        assert seen["othertitles"] == {"Bluehour (1979)"}
        assert seen["renames"] == {"Ordinary (1999)"}
        for one, other in itertools.combinations(seen, 2):
            assert not seen[one] & seen[other], (one, other)

    def test_but_the_hand_fill_list_still_holds_the_near_misses(
            self, monkeypatch, tmp_path):
        """It is the file somebody types an id into, so the films to look up
        have to be in it."""
        self._library(monkeypatch, tmp_path)
        unmatched, near = [], []
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                dry_run=True, recursive=True,
                                unmatched=unmatched, near_misses=near)
        assert unmatched == ["Unknowable (1899)"]
        assert [os.path.basename(path) for path, _r, _n in near] \
            == ["Unknowable (1899)"]


class TestACandidateThatCouldNotBeTheAnswer:
    """What is being asked for is an IMDb id. A candidate with none was never a
    possible answer, and the only thing it can do is stand beside one that is
    and make the pair look uncertain."""

    def test_the_one_with_an_id_is_taken(self, monkeypatch):
        """A folder called "Re Made" was offered the film it is and an idol
        video with no id, both lengths fitting."""
        search = json.dumps({"results": [
            _row(1, "RE:MADE", date="2016-09-10"),
            _row(2, "忍野さら/Re-Made", date="2016-01-01")]})
        _install(monkeypatch, search, {}, {1: "tt5678110"},
                 runtimes={1: 101, 2: 102})
        assert tmdbidentify.tmdb_imdb_id("Re Made", "2016",
                                       lambda: 100 * 60.0) == "tt5678110"

    def test_where_none_of_them_has_one_they_all_stand(self, monkeypatch):
        """There is nothing to answer with either way, and the reports should
        still say what was offered."""
        search = json.dumps({"results": [_row(1, "Re Made", date="2016-09-10"),
                                         _row(2, "Re Made", date="2016-01-01")]})
        _install(monkeypatch, search, {}, {}, runtimes={1: 101, 2: 102})
        near: list = []
        assert tmdbidentify.identify("Re Made", "2016", lambda: 100 * 60.0,
                                   near).imdb == ""
        assert any("does not fit" in note or "fits" in note for note in near)

    def test_and_it_is_said_in_the_report(self, monkeypatch):
        search = json.dumps({"results": [
            _row(1, "Re Made", date="2016-09-10"),
            _row(2, "Re Made", date="2016-01-01"),
            _row(3, "Re Made", date="2016-02-01")]})
        _install(monkeypatch, search, {}, {1: "tt0000001"},
                 runtimes={1: 101, 2: 102, 3: 103})
        near: list = []
        tmdbidentify.identify("Re Made", "2016", lambda: 0.0, near)
        assert sum("no IMDb id, so it could not be the answer" in note
                   for note in near) == 2

    def test_and_it_stops_blocking_as_an_unmeasurable_one(self, monkeypatch):
        """Worse than standing beside a fit: a candidate with no runtime is
        never ruled OUT by a length, so one that could not have been the answer
        kept the answer at "not certain" all by itself."""
        search = json.dumps({"results": [
            _row(1, "Mr. Blue", date="2015-04-01"),
            _row(2, "Mr. Blue", date="2015-01-01"),
            _row(3, "我的Mr. Blue", date="2015-01-01")]})
        _install(monkeypatch, search, {},
                 {1: "tt2091935", 2: "tt3812348"},
                 runtimes={1: 95, 2: 79})
        assert tmdbidentify.tmdb_imdb_id("Mr. Blue", "2015",
                                       lambda: 95.5 * 60.0) == "tt2091935"

    def test_but_one_that_could_have_been_still_blocks(self, monkeypatch):
        """The rule this rests on is unchanged: a candidate nobody can measure
        is not ruled out by a length, so as long as one is standing the answer
        is still "not certain"."""
        search = json.dumps({"results": [
            _row(1, "Mr. Blue", date="2015-04-01"),
            _row(2, "Mr. Blue", date="2015-01-01")]})
        _install(monkeypatch, search, {},
                 {1: "tt2091935", 2: "tt3812348"}, runtimes={1: 95})
        assert tmdbidentify.tmdb_imdb_id("Mr. Blue", "2015",
                                       lambda: 95.5 * 60.0) == ""


class TestAFolderNamedInAThirdLanguage:
    """A library that holds a film under two languages usually names the folder
    in a third, and that third is the one being looked up. The files are then
    the only names a catalogue has ever heard of."""

    TITLES = ("Die Blaue Stunde", "The Blue Hour", "L'Ora Blu")

    def _catalogue(self, monkeypatch, titles, imdb="tt0071877", year="1974"):
        monkeypatch.setenv("tmdbApiKey", "apikey")
        asked = []

        def fake_curl(url, params):
            kv = dict(params)
            if url == _BASE + "/search/movie":
                asked.append(kv["query"])
                for rid, group in enumerate(titles, start=1):
                    if any(titlematch.equivalent(kv["query"], t) for t in group):
                        return json.dumps({"results": [
                            _row(rid, group[0], date=year + "-03-01")]})
                return json.dumps({"results": []})
            match = re.match(r"^" + re.escape(_BASE) + r"/movie/(\d+)$", url)
            rid = int(match.group(1)) if match else 1
            group = titles[rid - 1]
            return json.dumps({
                "external_ids": {"imdb_id": imdb if rid == 1
                                 else "tt000000%d" % rid},
                "alternative_titles": {"titles": [{"title": t} for t in group]},
                "release_dates": {"results": []}})

        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
        return asked

    def _run(self, monkeypatch, tmp_path, files, titles=None):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Twee Misdienaars (1974)", files))
        asked = self._catalogue(monkeypatch, titles or [self.TITLES])
        aliases, ambiguous, unmatched = [], [], []
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                aliases=aliases, ambiguous=ambiguous,
                                unmatched=unmatched)
        return asked, aliases, ambiguous, unmatched

    def test_the_files_name_the_film_the_folder_could_not(self, monkeypatch,
                                                           tmp_path):
        asked, aliases, ambiguous, unmatched = self._run(
            monkeypatch, tmp_path,
            ["Die Blaue Stunde (1974).mkv", "L'Ora Blu (1974).mkv"])
        assert ambiguous == [] and unmatched == []
        # The folder's own name first, and only then the files' own.
        assert asked[0] == "Twee Misdienaars"
        assert "L'Ora Blu" in asked
        tagged = tmp_path / "Twee Misdienaars (1974) {imdb-tt0071877}"
        assert tagged.is_dir()
        # Every name is its own still; only the id is added.
        assert sorted(path.name for path in tagged.iterdir()) == [
            "Die Blaue Stunde (1974) {imdb-tt0071877}.mkv",
            "L'Ora Blu (1974) {imdb-tt0071877}.mkv"]

    def test_and_it_is_announced_with_what_each_answered_under(
            self, monkeypatch, tmp_path):
        _asked, aliases, _amb, _un = self._run(
            monkeypatch, tmp_path,
            ["Die Blaue Stunde (1974).mkv", "L'Ora Blu (1974).mkv"])
        (_path, base, tag, known), = aliases
        assert (base, tag) == ("Twee Misdienaars (1974)", "{imdb-tt0071877}")
        assert known["L'Ora Blu (1974).mkv"] == "L'Ora Blu"

    def test_two_films_that_answer_to_different_ids_settle_nothing(
            self, monkeypatch, tmp_path):
        """A folder whose films answer to two ids is a folder holding two
        films, which is exactly the thing an id must not be guessed over."""
        _asked, aliases, ambiguous, _un = self._run(
            monkeypatch, tmp_path,
            ["L'Ora Blu (1974).mkv", "Een Andere Film (1974).mkv"],
            titles=[self.TITLES, ("Een Andere Film",)])
        assert aliases == []
        assert [reason for _p, reason, _n in ambiguous] \
            == ["holds a film that is not its own"]

    def test_and_so_does_one_the_catalogue_cannot_name_at_all(
            self, monkeypatch, tmp_path):
        """Every one of them has to answer, or the folder is not settled."""
        _asked, aliases, ambiguous, unmatched = self._run(
            monkeypatch, tmp_path,
            ["L'Ora Blu (1974).mkv", "Nobody Knows This (1974).mkv"])
        assert aliases == []
        assert ambiguous or unmatched

    def test_a_folder_whose_own_name_answers_never_asks_its_files(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("L'Ora Blu (1974)",
                         ["L'Ora Blu (1974).mkv"]))
        asked = self._catalogue(monkeypatch, [self.TITLES])
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog())
        assert asked == ["L'Ora Blu"]


class TestALanguageWrittenAsAnEdition:
    """A file named in one language with the language written after the year,
    in a folder named in another. The suffix is an edition, and once it is
    written as one Plex collapses the files into one film with a picker."""

    TITLES = ("Le Seigneur de Val-Mont", "The Lord of Val-Mont")

    def _run(self, monkeypatch, tmp_path, files):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("tmdbApiKey", "apikey")
        _tree(tmp_path, ("Le Seigneur de Val-Mont (1961)", files))

        def fake_curl(url, params):
            kv = dict(params)
            if url == _BASE + "/search/movie":
                if not any(titlematch.equivalent(kv["query"], t)
                           for t in self.TITLES):
                    return json.dumps({"results": []})
                return json.dumps({"results": [
                    _row(1, self.TITLES[1], date="1961-06-23")]})
            return json.dumps({
                "external_ids": {"imdb_id": "tt0054824"},
                "alternative_titles": {"titles": [{"title": t}
                                                  for t in self.TITLES]},
                "release_dates": {"results": []}})

        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
        ambiguous: list = []
        tmdblookup.tag_plex_ids(".", lambda _line: None, SkipLog(),
                                ambiguous=ambiguous)
        return ambiguous

    def test_both_languages_become_editions_of_one_film(self, monkeypatch,
                                                         tmp_path):
        ambiguous = self._run(
            monkeypatch, tmp_path,
            ["The Lord of Val-Mont (1961) English.mkv",
             "Le Seigneur de Val-Mont (1961) French.mkv"])
        assert ambiguous == []
        tagged = tmp_path / "Le Seigneur de Val-Mont (1961) {imdb-tt0054824}"
        assert sorted(path.name for path in tagged.iterdir()) == [
            "Le Seigneur de Val-Mont (1961) {imdb-tt0054824} "
            "{edition-English}.mkv",
            "Le Seigneur de Val-Mont (1961) {imdb-tt0054824} "
            "{edition-French}.mkv"]

    def test_but_a_language_that_is_only_the_title_keeps_its_name(
            self, monkeypatch, tmp_path):
        """Nothing else distinguishes it, so rewriting the title would throw
        away which language the file is."""
        ambiguous = self._run(monkeypatch, tmp_path,
                              ["The Lord of Val-Mont (1961).mkv"])
        assert ambiguous == []
        tagged = tmp_path / "Le Seigneur de Val-Mont (1961) {imdb-tt0054824}"
        assert [path.name for path in tagged.iterdir()] == [
            "The Lord of Val-Mont (1961) {imdb-tt0054824}.mkv"]


def _film(rid, imdb, year, titles, found_under=()):
    """One film a stubbed catalogue holds: the titles it CARRIES, and the
    queries its search happens to answer to besides them.

    The two are separate on purpose. TMDb's own search is fuzzy and its titles
    are not, so a misspelt query reaching the right film is the service's
    doing, while whether that film is then accepted as the folder's is the
    module's - and only the second is being tested.
    """
    return {"id": rid, "imdb": imdb, "year": year, "titles": tuple(titles),
            "found_under": tuple(found_under)}


class TestTheFoldersARealLibraryLeft:
    """More folders a dry run over a real library reported, each one a film all
    along. The reports they left: "holds a film that is not its own", "is one
    film in parts that do not stack", "holds the same film under another year".
    """

    def _catalogue(self, monkeypatch, *films):
        """Stand TMDb in with the films given, answering a search by the fold
        of any title it carries or is found under, and honouring the year the
        search was filtered by the way the service does."""
        monkeypatch.setenv("tmdbApiKey", "apikey")
        asked = []

        def fake_curl(url, params):
            kv = dict(params)
            if url == _BASE + "/search/movie":
                asked.append(kv["query"])
                folded = titlematch.normalize_title(kv["query"])
                rows = [
                    _row(film["id"], film["titles"][0],
                         original=film["titles"][-1],
                         date=film["year"] + "-06-23")
                    for film in films
                    if any(titlematch.normalize_title(one) == folded
                           for one in film["titles"] + film["found_under"])
                    and kv.get("year", film["year"]) == film["year"]]
                return json.dumps({"results": rows})
            match = re.match(r"^" + re.escape(_BASE) + r"/movie/(\d+)$", url)
            for film in films if match else []:
                if film["id"] != int(match.group(1)):
                    continue
                return json.dumps({
                    "alternative_titles": {
                        "titles": [{"title": one}
                                   for one in film["titles"][1:]]},
                    "external_ids": {"imdb_id": film["imdb"]},
                    "release_dates": {"results": []}})
            return None

        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
        return asked

    def _run(self, monkeypatch, tmp_path, folder, files):
        """The tagging over one film folder, which may sit any depth down."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / folder).mkdir(parents=True)
        for name in files:
            (tmp_path / folder / name).touch()
        logs, ambiguous = [], []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog(),
                                ambiguous=ambiguous, recursive=True)
        return logs, [reason for _p, reason, _n in ambiguous]

    def _listing(self, tmp_path):
        return sorted(str(path.relative_to(tmp_path)).replace(os.sep, "/")
                      for path in tmp_path.rglob("*"))

    def test_a_single_typo_in_the_folder_is_the_catalogues_to_correct(
            self, monkeypatch, tmp_path):
        """And the "colorized" the file said besides it is an edition, which is
        the only thing it ever was."""
        self._catalogue(monkeypatch, _film(
            1, "tt0026578", "1935", ["Thinner Than Air"],
            found_under=["Thinner Then Air"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path, "Classics/Thinner Then Air (1935)",
            ["Thinner Than Air (1935) colorized.mkv"])
        assert reasons == []
        tagged = "Thinner Than Air (1935) {imdb-tt0026578}"
        assert self._listing(tmp_path) == [
            "Classics", "Classics/" + tagged,
            "Classics/" + tagged + "/" + tagged + " {edition-Colorized}.mkv"]

    def test_and_a_typo_in_the_file_is_read_against_the_settled_folder(
            self, monkeypatch, tmp_path):
        self._catalogue(monkeypatch,
                        _film(1, "tt0026578", "1935", ["Thinner Than Air"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path, "Classics/Thinner Than Air (1935)",
            ["Thinner Then Air (1935).mkv"])
        assert reasons == []
        tagged = "Thinner Than Air (1935) {imdb-tt0026578}"
        assert self._listing(tmp_path) == [
            "Classics", "Classics/" + tagged,
            "Classics/" + tagged + "/" + tagged + ".mkv"]

    def test_but_a_sequel_a_digit_away_is_not_a_typo(self, monkeypatch,
                                                     tmp_path):
        self._catalogue(monkeypatch,
                        _film(1, "tt0000002", "1964", ["Falkenauge 2"]),
                        _film(2, "tt0000003", "1965", ["Falkenauge 3"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path, "Series/Falkenauge 2 (1964)",
            ["Falkenauge 3 (1965).mkv"])
        assert reasons == ["holds a film that is not its own"]

    def test_a_label_written_into_the_middle_of_the_file_name(
            self, monkeypatch, tmp_path):
        """The folder numbered the film and the file labelled it, and neither
        is on the catalogue's side of the name."""
        self._catalogue(monkeypatch, _film(
            1, "tt4600952", "2016",
            ["Sunstriker the Movie - Ember and the Clockwork Wonder"],
            found_under=["Sunstriker 19 - Ember and the Clockwork Wonder"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path,
            "Manga/Sunstriker/Sunstriker 19 - Ember and the Clockwork "
            "Wonder (2016)",
            ["Sunstriker the Movie - Ember and the Clockwork Wonder "
             "(2016).mkv"])
        assert reasons == []
        tagged = ("Sunstriker the Movie - Ember and the Clockwork Wonder "
                  "(2016) {imdb-tt4600952}")
        assert self._listing(tmp_path) == [
            "Manga", "Manga/Sunstriker", "Manga/Sunstriker/" + tagged,
            "Manga/Sunstriker/" + tagged + "/" + tagged + ".mkv"]

    def test_a_bare_source_after_the_year_is_no_edition_at_all(
            self, monkeypatch, tmp_path):
        """Which disc the file came off is what the download says about
        itself, not a cut of the film: the source comes off the name and
        nothing stands in its place - nor is it a broken part."""
        self._catalogue(monkeypatch, _film(
            1, "tt0281203", "2001", ["Hare and Hound - The Silver Ring"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path,
            "Animation/Hare and Hound/Hare and Hound - The Silver Ring (2001)",
            ["Hare and Hound - The Silver Ring (2001) DVD.mkv"])
        assert reasons == []
        tagged = "Hare and Hound - The Silver Ring (2001) {imdb-tt0281203}"
        assert (tmp_path / "Animation" / "Hare and Hound" / tagged
                / (tagged + ".mkv")).is_file()

    def test_the_folder_above_said_the_artist_and_the_file_did_not(
            self, monkeypatch, tmp_path):
        """The heading is written twice on the way down and not at all in the
        catalogue - and a misspelling of it is the same heading twice over."""
        self._catalogue(monkeypatch,
                        _film(1, "tt9024136", "2019", ["Sunfall"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path,
            "Music/Classic/Marekk Halvor/Marek Halvor - Sunfall (2019)",
            ["Sunfall (2019).mkv"])
        assert reasons == []
        tagged = "Sunfall (2019) {imdb-tt9024136}"
        assert (tmp_path / "Music" / "Classic" / "Marekk Halvor" / tagged
                / (tagged + ".mkv")).is_file()

    def test_and_a_heading_no_folder_above_says_is_half_the_title(
            self, monkeypatch, tmp_path):
        """Plenty of real titles have a dash in them and mean both halves."""
        self._catalogue(monkeypatch,
                        _film(1, "tt9024136", "2019", ["Sunfall"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path, "Music/Marek Halvor - Sunfall (2019)",
            ["Sunfall (2019).mkv"])
        assert reasons == []
        # The film was named by its own file, which is a different reading
        # and the right one here: what it does NOT do is decide that the
        # heading was a franchise and write the folder without it.
        assert (tmp_path / "Music"
                / "Marek Halvor - Sunfall (2019) {imdb-tt9024136}").is_dir()

    def test_a_translated_title_split_into_parts(self, monkeypatch, tmp_path):
        """Parts work and translated titles are matched; the two stacked were
        what eloped."""
        self._catalogue(monkeypatch, _film(
            1, "tt0103924", "1992", ["The Bright Road", "Den Ljusa Vagen"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path, "Author/Vance/The Bright Road (1992)",
            ["Den Ljusa Vagen 1992 Part%d.mkv" % part for part in (1, 2, 3)])
        assert reasons == []
        tagged = "The Bright Road (1992) {imdb-tt0103924}"
        assert self._listing(tmp_path) == [
            "Author", "Author/Vance", "Author/Vance/" + tagged] + [
            "Author/Vance/%s/%s Part%d.mkv" % (tagged, tagged, part)
            for part in (1, 2, 3)]

    def test_a_year_one_off_between_folder_and_file_is_one_film(
            self, monkeypatch, tmp_path):
        self._catalogue(monkeypatch,
                        _film(1, "tt0045566", "1953", ["Dust and Distance"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path, "Author/Rennick/Dust and Distance (1953)",
            ["Dust and Distance (1952).mkv"])
        assert reasons == []
        tagged = "Dust and Distance (1953) {imdb-tt0045566}"
        assert (tmp_path / "Author" / "Rennick" / tagged
                / (tagged + ".mkv")).is_file()

    def test_and_the_folder_takes_the_year_the_catalogue_knows(
            self, monkeypatch, tmp_path):
        """Nothing answered under the folder's year and the film answered under
        the file's: the FOLDER is the one with the digit wrong."""
        self._catalogue(monkeypatch,
                        _film(1, "tt0045566", "1952", ["Dust and Distance"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path, "Author/Rennick/Dust and Distance (1953)",
            ["Dust and Distance (1952).mkv"])
        assert reasons == []
        tagged = "Dust and Distance (1952) {imdb-tt0045566}"
        assert (tmp_path / "Author" / "Rennick" / tagged
                / (tagged + ".mkv")).is_file()

    def test_but_two_films_a_year_apart_are_left_for_someone_to_split(
            self, monkeypatch, tmp_path):
        """A remake released the year after its original is exactly what an
        off-by-one pair looks like."""
        self._catalogue(monkeypatch,
                        _film(1, "tt0045566", "1953", ["Dust and Distance"]),
                        _film(2, "tt0044444", "1952", ["Dust and Distance"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path, "Author/Rennick/Dust and Distance (1953)",
            ["Dust and Distance (1952).mkv"])
        assert reasons == ["holds the same film under another year"]

    def test_the_franchise_from_the_folder_and_the_number_the_file_left_out(
            self, monkeypatch, tmp_path):
        """Each reading worked on its own and the pair of them did not: the
        folder above says the franchise, the file leaves the series number out,
        and the catalogue writes both plus the word that labels the number."""
        self._catalogue(monkeypatch, _film(
            1, "tt0095179", "1988",
            ["Falkenauge Part VII - The New Blood"],
            found_under=["The New Blood", "Falkenauge The New Blood"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path, "Horror/Falkenauge/The New Blood (1988)",
            ["The New Blood (1988).mkv"])
        assert reasons == []
        tagged = "Falkenauge Part VII - The New Blood (1988) {imdb-tt0095179}"
        assert (tmp_path / "Horror" / "Falkenauge" / tagged
                / (tagged + ".mkv")).is_file()

    def test_the_word_labelling_a_number_only_the_catalogue_wrote(
            self, monkeypatch, tmp_path):
        self._catalogue(monkeypatch, _film(
            1, "tt0089274", "1985", ["The Hills Beyond Part 2"],
            found_under=["The Hills Beyond 2"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path,
            "Horror/The Hills Beyond/The Hills Beyond 2 (1985)",
            ["The Hills Beyond 2 (1985).mkv"])
        assert reasons == []
        tagged = "The Hills Beyond Part 2 (1985) {imdb-tt0089274}"
        assert (tmp_path / "Horror" / "The Hills Beyond" / tagged
                / (tagged + ".mkv")).is_file()

    def test_the_name_a_sequel_has_of_its_own_and_nobody_says(
            self, monkeypatch, tmp_path):
        """The number already says which film of the series this is, so the
        subtitle after it is a half of the name one side may leave out."""
        self._catalogue(monkeypatch, _film(
            1, "tt0089604", "1985", ["Missing Since 2 - The Beginning"],
            found_under=["Missing Since 2"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path, "Action/Iron Vale/Missing Since 2 (1985)",
            ["Missing Since 2 (1985).mkv"])
        assert reasons == []
        tagged = "Missing Since 2 - The Beginning (1985) {imdb-tt0089604}"
        assert (tmp_path / "Action" / "Iron Vale" / tagged
                / (tagged + ".mkv")).is_file()

    def test_the_kind_of_thing_the_file_is_written_on_to_its_name(
            self, monkeypatch, tmp_path):
        self._catalogue(monkeypatch, _film(
            1, "tt3121964", "2014", ["Looking for Group"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path,
            "Doku/Games/Looking for Group Documentary (2014)",
            ["Looking for Group Documentary (2014).mkv"])
        assert reasons == []
        tagged = "Looking for Group (2014) {imdb-tt3121964}"
        assert (tmp_path / "Doku" / "Games" / tagged
                / (tagged + ".mkv")).is_file()

    def test_and_a_tail_that_is_only_a_number_is_never_a_question(
            self, monkeypatch, tmp_path):
        """A catalogue asked for "Part 2" answers with every film that was ever
        released in halves, and the report filled up with them."""
        asked = self._catalogue(monkeypatch, _film(
            1, "tt2215477", "2012", ["Gorse and Gallows - Part 2"]))
        _logs, reasons = self._run(
            monkeypatch, tmp_path,
            "Bollywood/Misc/Gorse and Gallows - Part 2 (2012)",
            ["Gorse and Gallows - Part 2 (2012).mkv"])
        assert reasons == []
        assert "Part 2" not in asked


class TestANameThatWillNotFit:
    """The id tag is seventeen characters a folder's names did not have, and a
    commentary transcript is named after the whole of what the track announces
    itself as. Where the two meet, the filesystem refuses the rename outright.

    A commentary is cut back into the track's own name, which is where the
    transcription cuts it too. Anything else is a folder left exactly as it was,
    and the films after it are named as usual - one name that will not fit is
    one film's, and never the library's.
    """

    FOLDER = "Harbour Lights (1979)"
    TAG = "{imdb-tt0000001}"

    def _spoken(self, characters: int) -> str:
        return ("Commentary by the director and the cast recorded in 2003 "
                * 10)[:characters]

    def _longest(self, middle: str, suffix: str = ".en.srt") -> str:
        """A sidecar as long as one may be: a name that fits now, and that the
        id tag and nothing else pushes past the limit."""
        room = tmdblookup.plexnames.NAME_MAX_BYTES \
            - len("%s%s%s" % (self.FOLDER, middle, suffix))
        return "%s%s%s%s" % (self.FOLDER, middle, self._spoken(room), suffix)

    def _run(self, monkeypatch, tmp_path, *folders):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("tmdbApiKey", "apikey")
        # Every id is hand-written, so nothing here asks the network what these
        # films are: what is being tested is what their names do.
        monkeypatch.setattr(tmdbclient, "_curl",
                            lambda *_a, **_k: json.dumps({"results": []}))
        _tree(tmp_path, *folders)
        logs: list = []
        long_names = tmdblookup.LongNames()
        tmdblookup.tag_plex_ids(
            ".", logs.append, SkipLog(), long_names=long_names,
            ids={base: self.TAG for base, _files in folders})
        return logs, long_names

    def test_a_commentary_is_renamed_with_its_track_name_cut_to_fit(
            self, monkeypatch, tmp_path):
        name = self._longest(" 2 ")
        _logs, long_names = self._run(
            monkeypatch, tmp_path,
            (self.FOLDER, [self.FOLDER + ".mkv", name]))
        tagged = tmp_path / ("%s %s" % (self.FOLDER, self.TAG))
        assert tagged.is_dir()
        cut = [entry.name for entry in tagged.iterdir()
               if entry.name.endswith(".en.srt")]
        assert len(cut) == 1
        assert cut[0].startswith("%s %s.2 Commentary by" % (self.FOLDER,
                                                            self.TAG))
        assert long_names.refused == []
        assert [target for _path, target in long_names.cropped] == cut

    def test_and_the_run_closes_by_saying_so(self, monkeypatch, tmp_path):
        _logs, long_names = self._run(
            monkeypatch, tmp_path,
            (self.FOLDER, [self.FOLDER + ".mkv", self._longest(" 2 ")]))
        report = long_names.report()
        assert report[0].startswith("WARNING: 1 commentary file(s)")
        assert not any(line.startswith("ERROR") for line in report)

    def test_a_name_that_may_not_be_cut_leaves_the_whole_folder_alone(
            self, monkeypatch, tmp_path):
        """No track number in it, so nothing says which part of this name a cut
        could reach - and the film's own name is not up for cutting."""
        stray = self._longest(" ")
        logs, long_names = self._run(
            monkeypatch, tmp_path,
            (self.FOLDER, [self.FOLDER + ".mkv", stray]))
        assert (tmp_path / self.FOLDER / stray).is_file()
        assert (tmp_path / self.FOLDER / (self.FOLDER + ".mkv")).is_file()
        assert not (tmp_path / ("%s %s" % (self.FOLDER, self.TAG))).exists()
        assert [name for _folder, name, _why in long_names.refused] == [stray]
        assert long_names.report()[0].startswith("ERROR: 1 folder(s)")
        assert any("file name limit" in line for line in logs)

    def test_and_the_films_after_it_are_named_as_usual(self, monkeypatch,
                                                       tmp_path):
        """The whole point of holding one folder back rather than stopping."""
        other = "Dust and Distance (1953)"
        _logs, long_names = self._run(
            monkeypatch, tmp_path,
            (self.FOLDER, [self.FOLDER + ".mkv", self._longest(" ")]),
            (other, [other + ".mkv"]))
        tagged = tmp_path / ("%s %s" % (other, self.TAG))
        assert (tagged / ("%s %s.mkv" % (other, self.TAG))).is_file()
        assert len(long_names.refused) == 1

    def test_a_run_where_everything_fitted_closes_with_nothing_to_say(
            self, monkeypatch, tmp_path):
        _logs, long_names = self._run(
            monkeypatch, tmp_path,
            (self.FOLDER, [self.FOLDER + ".mkv", self.FOLDER + ".en.srt"]))
        assert long_names.report() == []

    def test_a_rename_the_system_refuses_is_one_film_and_not_the_run(
            self, monkeypatch, tmp_path):
        """Whatever the reason - and there are reasons no name can be read
        beforehand - the library behind this folder still has its names to
        gain."""
        other = "Dust and Distance (1953)"
        real = os.rename

        def refuse(source, target):
            if self.FOLDER in os.path.basename(source):
                raise OSError(36, "File name too long")
            real(source, target)

        monkeypatch.setattr(tmdblookup.os, "rename", refuse)
        _logs, long_names = self._run(
            monkeypatch, tmp_path,
            (self.FOLDER, [self.FOLDER + ".mkv"]),
            (other, [other + ".mkv"]))
        assert (tmp_path / ("%s %s" % (other, self.TAG))).is_dir()
        # The folder is left where it is, too: renaming it over contents that
        # did not move would file them under a name they do not carry.
        assert (tmp_path / self.FOLDER).is_dir()
        assert [why for _folder, _name, why in long_names.refused] \
            == ["[Errno 36] File name too long"]


# --- a folder that says no year ----------------------------------------------


def _catalogue(monkeypatch, films, found_under=None):
    """Stand TMDb in with ``films``: {id: (title, date, minutes, imdb,
    translations)}. Every search answers every film - or, where
    ``found_under`` is given, only a query it names - and each film's document
    carries its runtime, its id and its translated titles."""
    monkeypatch.setenv("tmdbApiKey", "apikey")
    calls = []

    def fake_curl(url, params):
        calls.append((url, dict(params)))
        if url == _BASE + "/search/movie":
            query = dict(params)["query"]
            if found_under is not None and query not in found_under:
                return json.dumps({"results": []})
            return json.dumps({"results": [
                _row(rid, title, date=date)
                for rid, (title, date, _m, _i, _t) in films.items()]})
        match = re.match(r"^" + re.escape(_BASE) + r"/movie/(\d+)$", url)
        if not match:
            return None
        title, date, minutes, imdb, translations = films[int(match.group(1))]
        return json.dumps({
            "title": title, "original_title": title, "release_date": date,
            "runtime": minutes, "external_ids": {"imdb_id": imdb},
            "translations": {"translations": [
                {"iso_639_1": "de", "data": {"title": one}}
                for one in translations]}})
    monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
    return calls


class TestAFolderThatSaysNoYear:
    """A film whose folder nobody dated: "Moss Harbour" holding "Moss Harbour.mkv".

    The year is what most of the rule narrows on. With none, the length of the
    film on the disk has to pick one candidate out and rule every other out,
    and the folder takes the year the catalogue dates that one to.
    """

    def _measured(self, monkeypatch, minutes):
        monkeypatch.setattr(tmdblookup.durationcheck, "running_time",
                            lambda _paths: minutes * 60.0)

    def test_the_length_picks_it_out_and_the_catalogue_dates_it(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Moss Harbour", ["Moss Harbour.mkv",
                                          "Moss Harbour.de.srt"]))
        _catalogue(monkeypatch, {
            1: ("Moss Harbour", "1953-03-01", 80, "tt0000101", ()),
            2: ("Moss Harbour", "2008-03-01", 58, "tt0000102", ())})
        self._measured(monkeypatch, 79)
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        folder = tmp_path / "Moss Harbour (1953) {imdb-tt0000101}"
        assert sorted(p.name for p in folder.iterdir()) == [
            "Moss Harbour (1953) {imdb-tt0000101}.de.srt",
            "Moss Harbour (1953) {imdb-tt0000101}.mkv"]
        assert logs[0] == ('  "Moss Harbour" says no year, and TMDb dates it '
                           '1953 - renaming it "Moss Harbour (1953)"')

    def test_a_length_several_candidates_fit_names_none(self, monkeypatch,
                                                         tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Moss Harbour", ["Moss Harbour.mkv"]))
        _catalogue(monkeypatch, {
            1: ("Moss Harbour", "1953-03-01", 80, "tt0000101", ()),
            2: ("Moss Harbour", "1978-03-01", 78, "tt0000102", ())})
        self._measured(monkeypatch, 79)
        unmatched: list = []
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(), unmatched=unmatched)
        assert unmatched == ["Moss Harbour"]
        assert (tmp_path / "Moss Harbour" / "Moss Harbour.mkv").is_file()

    def test_a_candidate_nobody_can_measure_is_not_ruled_out(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Moss Harbour", ["Moss Harbour.mkv"]))
        _catalogue(monkeypatch, {
            1: ("Moss Harbour", "1953-03-01", 80, "tt0000101", ()),
            2: ("Moss Harbour", "1978-03-01", None, "tt0000102", ())})
        self._measured(monkeypatch, 79)
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        assert (tmp_path / "Moss Harbour").is_dir()

    def test_a_candidate_the_budget_never_reached_is_not_ruled_out(
            self, monkeypatch):
        """A title a dozen films share is exactly where the one that was not
        asked about is as likely as the one that fitted."""
        films = {rid: ("Moss Harbour", "%d-03-01" % (1950 + rid),
                       80 if rid == 1 else 20, "tt00001%02d" % rid, ())
                 for rid in range(1, tmdbidentify.MAX_CANDIDATES + 2)}
        _catalogue(monkeypatch, films)
        notes: list = []
        assert tmdbidentify.identify("Moss Harbour", "", lambda: 79 * 60.0,
                                   notes).imdb == ""
        assert any("never asked about" in note for note in notes)

    def test_the_year_its_film_carries_is_the_folders(self, monkeypatch,
                                                      tmp_path):
        """No length is needed where the file says the year the folder did
        not: it is looked up as though the folder had said it."""
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Moss Harbour", ["Moss Harbour (1978).mkv"]))
        _catalogue(monkeypatch, {
            1: ("Moss Harbour", "1953-03-01", 80, "tt0000101", ()),
            2: ("Moss Harbour", "1978-03-01", None, "tt0000102", ())})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        folder = tmp_path / "Moss Harbour (1978) {imdb-tt0000102}"
        assert (folder / "Moss Harbour (1978) {imdb-tt0000102}.mkv").is_file()

    def test_a_folder_holding_another_film_is_not_asked_about(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Moss Harbour", ["Something Else.mkv"]))
        calls = _catalogue(monkeypatch, {
            1: ("Moss Harbour", "1953-03-01", 80, "tt0000101", ())})
        self._measured(monkeypatch, 80)
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        assert calls == []

    def test_a_folder_of_film_folders_is_still_walked_into(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Shelf/Moss Harbour (1953)",
                         ["Moss Harbour (1953).mkv"]))
        _catalogue(monkeypatch, {
            1: ("Moss Harbour", "1953-03-01", 80, "tt0000101", ())})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(), recursive=True)
        assert (tmp_path / "Shelf" / "Moss Harbour (1953) {imdb-tt0000101}"
                ).is_dir()

    def test_a_folder_already_tagged_is_left_as_it_was(self, monkeypatch,
                                                      tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Moss Harbour {imdb-tt0000101}",
                         ["Moss Harbour.mkv"]))
        calls = _catalogue(monkeypatch, {
            1: ("Moss Harbour", "1953-03-01", 80, "tt0000101", ())})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        assert calls == []
        assert (tmp_path / "Moss Harbour {imdb-tt0000101}").is_dir()


class TestAYearGluedOntoTheTitle:
    """"Moss Harbour(1953)": the year is there, with no space before it.

    Asked about as the title and the year it most likely is, and renamed only
    once the catalogue answers - a title that really ends that way is asked
    under its own name too, and is left as it was when nothing answers.
    """

    def test_it_is_asked_unglued_and_renamed_on_the_match(self, monkeypatch,
                                                          tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Moss Harbour(1953)", ["Moss Harbour(1953).mkv",
                                                "Moss Harbour(1953).de.srt"]))
        _catalogue(monkeypatch, {
            1: ("Moss Harbour", "1953-03-01", 80, "tt0000101", ())},
            found_under={"Moss Harbour"})
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        folder = tmp_path / "Moss Harbour (1953) {imdb-tt0000101}"
        assert sorted(p.name for p in folder.iterdir()) == [
            "Moss Harbour (1953) {imdb-tt0000101}.de.srt",
            "Moss Harbour (1953) {imdb-tt0000101}.mkv"]
        assert logs[0] == ('  "Moss Harbour(1953)" has its year glued onto its '
                           'title, and TMDb knows it as that - renaming it '
                           '"Moss Harbour (1953)"')

    def test_with_no_match_it_is_left_and_listed_as_it_was(self, monkeypatch,
                                                            tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Moss Harbour(1953)", ["Moss Harbour(1953).mkv"]))
        _catalogue(monkeypatch, {
            1: ("Moss Harbour", "1953-03-01", 80, "tt0000101", ())},
            found_under=set())
        unmatched: list = []
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(), unmatched=unmatched)
        assert unmatched == ["Moss Harbour(1953)"]
        assert (tmp_path / "Moss Harbour(1953)" / "Moss Harbour(1953).mkv"
                ).is_file()


class TestAYearNoFilmCanHave:
    """"Moss Harbour (2099)": a layout that bracketed the number a title ends
    on. No film is dated 2099, so it is the undated "Moss Harbour 2099", and
    the catalogue dates it."""

    def test_it_is_asked_as_the_title_and_dated_by_the_catalogue(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Moss Harbour (2099)", ["Moss Harbour (2099).mkv"]))
        _catalogue(monkeypatch, {
            1: ("Moss Harbour 2099", "2017-03-01", 80, "tt0000101", ())},
            found_under={"Moss Harbour 2099"})
        monkeypatch.setattr(tmdblookup.durationcheck, "running_time",
                            lambda _paths: 80 * 60.0)
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        folder = tmp_path / "Moss Harbour 2099 (2017) {imdb-tt0000101}"
        assert sorted(p.name for p in folder.iterdir()) == [
            "Moss Harbour 2099 (2017) {imdb-tt0000101}.mkv"]


class TestTheTranslatedTitles:
    """TMDb's search reads a film's translations, and so must its document:
    a film found under its German title may hold that title nowhere else."""

    def test_the_document_asks_for_them(self, monkeypatch):
        calls = _catalogue(monkeypatch, {
            1: ("Moss Harbour", "1953-03-01", 80, "tt0000101", ())})
        tmdbidentify.identify("Moss Harbour", "1953")
        assert "translations" in calls[1][1]["append_to_response"].split(",")

    def test_a_title_only_a_translation_carries_is_the_films(
            self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("The Pebble Prince", "1983-03-01", 85, "tt0000101",
                ("Der Kieselprinz",))})
        settled = tmdbidentify.identify("Der Kieselprinz", "1983")
        assert (settled.imdb, settled.title) == ("tt0000101", "Der Kieselprinz")

    def test_but_it_loses_to_a_film_whose_own_primary_title_it_is(
            self, monkeypatch):
        """A documentary whose translations write its title plain stood beside
        the film of that name, both lengths fitting, and the folder was left
        unnamed."""
        _catalogue(monkeypatch, {
            1: ("Gull Tide", "2006-05-24", 123, "tt0000101", ()),
            2: ("Gull Tide: A Portrait", "2006-11-13", 120, "tt0000102",
                ("Gull Tide",))})
        assert tmdbidentify.identify("Gull Tide", "2006",
                                     lambda: 123 * 60.0).imdb == "tt0000101"

    def test_an_empty_translation_says_nothing(self):
        detail = {"translations": {"translations": [
            {"data": {"title": ""}}, {"data": {}}, {}, "junk",
            {"data": {"title": "Der Kieselprinz"}}]}}
        assert tmdbidentify._translated_titles(detail) == ["Der Kieselprinz"]


class TestTheUmlautsWrittenBack:
    """A search that does not fold "oe" into "ö" is asked under the "ö"."""

    def test_the_spelled_out_title_is_asked_again_with_its_umlauts(
            self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Moosröschen", "1971-03-01", 70, "tt0000101", ())},
            found_under={"Moosröschen"})
        assert tmdbidentify.identify("Moosroeschen", "1971").imdb == "tt0000101"


class TestTheYearTheCatalogueGives:
    """Where the folder's year and the catalogue's disagree by more than a
    festival's worth, and something else vouches for the film."""

    def test_a_year_written_into_the_title_is_the_title(self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Kestrel Vane 2017", "2017-03-01", 60, "tt0000101", ())})
        settled = tmdbidentify.identify("Kestrel Vane", "2017")
        assert (settled.imdb, settled.title) == ("tt0000101",
                                                 "Kestrel Vane 2017")

    def test_a_concert_named_for_its_night_is_dated_by_it(self, monkeypatch):
        """Released decades after it was recorded, and named for the night -
        which is the year the folder carries."""
        _catalogue(monkeypatch, {
            1: ("Moss Harbour: Live at the Pier 1970", "2009-03-01", 60,
                "tt0000101", ()),
            2: ("Moss Harbour: Live at the Pier", "1971-03-01", 60,
                "tt0000102", ())})
        assert tmdbidentify.identify("Moss Harbour Live at the Pier",
                                   "1970").imdb == "tt0000101"

    def test_a_length_vouches_for_a_year_further_out(self, monkeypatch,
                                                     tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Moss Harbour (2021)", ["Moss Harbour (2021).mkv"]))
        _catalogue(monkeypatch, {
            1: ("Moss Harbour", "2018-03-01", 64, "tt0000101", ())})
        monkeypatch.setattr(tmdblookup.durationcheck, "running_time",
                            lambda _paths: 64 * 60.0)
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        folder = tmp_path / "Moss Harbour (2018) {imdb-tt0000101}"
        assert (folder / "Moss Harbour (2018) {imdb-tt0000101}.mkv").is_file()
        assert logs[0] == ('  "Moss Harbour (2021)" is dated 2018 by TMDb, and '
                           'its length agrees - renaming it "Moss Harbour '
                           '(2018)"')

    @pytest.mark.parametrize("minutes", [0, 90])
    def test_without_a_length_that_fits_the_far_year_is_no_answer(
            self, monkeypatch, minutes):
        _catalogue(monkeypatch, {
            1: ("Moss Harbour", "2018-03-01", 64, "tt0000101", ())})
        assert tmdbidentify.identify("Moss Harbour", "2021",
                                   lambda: minutes * 60.0).imdb == ""

    def test_further_out_than_that_is_no_answer_at_all(self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Moss Harbour", "2010-03-01", 64, "tt0000101", ())})
        assert tmdbidentify.identify("Moss Harbour", "2021",
                                   lambda: 64 * 60.0).imdb == ""


class TestOnePartOfTheName:
    """A catalogue name that is the folder's title with a subtitle after it or
    a heading in front of it."""

    @pytest.mark.parametrize("catalogued", [
        "Minimal Rooms: A Film About Empty Shelves",
        "The Harbour Opera: Minimal Rooms",
        "Minimal Rooms - Das Märchen von der Tür"])
    def test_a_whole_segment_is_the_title(self, monkeypatch, catalogued):
        _catalogue(monkeypatch, {
            1: (catalogued, "2015-03-01", 60, "tt0000101", ())})
        settled = tmdbidentify.identify("Minimal Rooms", "2015")
        # the folder keeps the name it was found under
        assert (settled.imdb, settled.title) == ("tt0000101", "")

    def test_words_somewhere_inside_are_not_a_segment(self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Beyond Minimal Rooms Forever", "2015-03-01", 60, "tt0000101",
                ())})
        assert tmdbidentify.identify("Minimal Rooms", "2015").imdb == ""

    def test_a_film_carrying_the_title_whole_comes_first(self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Minimal Rooms: The Sequel", "2015-03-01", 60, "tt0000101", ()),
            2: ("Minimal Rooms", "2015-03-01", 60, "tt0000102", ())})
        assert tmdbidentify.identify("Minimal Rooms", "2015").imdb == "tt0000102"

    def test_two_films_with_it_as_half_their_name_are_two(self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Minimal Rooms: The First", "2015-03-01", 60, "tt0000101", ()),
            2: ("Minimal Rooms: The Second", "2015-03-01", 60, "tt0000102",
                ())})
        assert tmdbidentify.identify("Minimal Rooms", "2015").imdb == ""


class TestAFilmImdbNeverCatalogued:
    """TMDb knows it and IMDb does not: a television special, a concert disc.
    It is named by TMDb's own number."""

    def test_it_is_tagged_with_tmdbs_id(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("Moss Harbour (2009)", ["Moss Harbour (2009).mkv"]))
        _catalogue(monkeypatch, {
            7: ("Moss Harbour", "2009-03-01", 60, None, ())})
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())
        folder = tmp_path / "Moss Harbour (2009) {tmdb-7}"
        assert (folder / "Moss Harbour (2009) {tmdb-7}.mkv").is_file()

    def test_one_imdb_did_catalogue_is_still_preferred(self, monkeypatch):
        _catalogue(monkeypatch, {
            7: ("Moss Harbour", "2009-03-01", 60, None, ()),
            8: ("Moss Harbour", "2009-03-01", 60, "tt0000108", ())})
        assert tmdbidentify.identify("Moss Harbour", "2009").tag \
            == "{imdb-tt0000108}"

    def test_a_match_says_which_tag_it_is(self):
        assert tmdbidentify.Match(imdb="tt1").tag == "{imdb-tt1}"
        assert tmdbidentify.Match(tmdb="7").tag == "{tmdb-7}"
        assert tmdbidentify.Match(imdb="tt1", tmdb="7").tag == "{imdb-tt1}"
        assert tmdbidentify.Match().tag == ""


class TestOnePartOfTheNameAnchored:
    """The other two shapes a name holding the folder's title can have: running
    on from it or leading up to it, and sharing its subtitle."""

    def test_a_name_running_on_from_the_whole_title_carries_it(
            self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Harbour Tales: Giant Tin Soldier of the Clock Castle",
                "2006-03-01", 90, "tt0000101", ())})
        assert tmdbidentify.identify("Harbour Tales Giant Tin Soldier",
                                   "2006").imdb == "tt0000101"

    def test_a_name_leading_up_to_the_whole_title_carries_it(
            self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Vane and the Giant Kettle", "2011-03-01", 60, "tt0000101", ())})
        assert tmdbidentify.identify("Giant Kettle", "2011").imdb == "tt0000101"

    def test_an_article_is_not_a_word_to_anchor_on(self, monkeypatch):
        """ "The Alps" is one word that says anything, and a horror film ending
        in it is not the documentary."""
        _catalogue(monkeypatch, {
            1: ("Moss Curse of the Alps", "2011-03-01", 90, "tt0000101", ())})
        assert tmdbidentify.identify("The Alps", "2011").imdb == ""

    def test_the_folders_subtitle_under_another_heading_of_the_franchise(
            self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Turn Harbour II: Moonlight Wake", "2002-03-01", 90,
                "tt0000101", ())})
        assert tmdbidentify.identify("MSH - Turn Harbour - Movie 02 - "
                                   "Moonlight Wake", "2002").imdb == "tt0000101"

    def test_the_same_subtitle_under_another_band_is_another_night(
            self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Kestrel Vane - Live at the Pier", "1970-03-01", 90, None, ())})
        assert tmdbidentify.identify("The Moss - Live at the Pier",
                                   "1970").tag == ""


    def test_not_where_a_narrower_query_found_films_carrying_it_whole(
            self, monkeypatch):
        """Two films carrying the title is an answer of "not certain", and a
        wider query that reaches past both of them is not a title nothing
        carries."""
        monkeypatch.setenv("tmdbApiKey", "apikey")

        def fake_curl(url, params):
            if url == _BASE + "/search/movie":
                if dict(params)["query"] == "Moss Harbour Two":
                    return json.dumps({"results": [
                        _row(1, "Moss Harbour Two", date="2019-01-01"),
                        _row(2, "Moss Harbour Two", date="2019-01-01")]})
                return json.dumps({"results": [
                    _row(3, "From Zero to Moss Harbour Two",
                         date="2019-01-01")]})
            rid = int(url.rsplit("/", 1)[1])
            return json.dumps({"external_ids": {"imdb_id": "tt000010%d" % rid}})
        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)
        monkeypatch.setattr(tmdblookup.titlematch, "search_titles",
                            lambda title: [title, "Moss Harbour 2"])
        assert tmdbidentify.identify("Moss Harbour Two", "2019").imdb == ""


class TestTitlesInAnotherScript:
    """For a folder named in Latin letters, a title in another script is no
    evidence: what it folds to is the digits and the Latin-shaped letters."""

    def test_a_title_that_folds_to_its_number_does_not_name_the_film(
            self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("\u0e14\u0e23\u0e32\u0e01\u0e49\u0e2d\u0e19 09: "
                "\u0e1d\u0e48\u0e32", "1993-03-01", 50, "tt0000101", ())})
        assert tmdbidentify.identify("Movie 09 - Moss Unbound", "1993").imdb \
            == ""

    def test_nor_is_it_the_spelling_the_folder_is_renamed_onto(
            self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Moss Unbound", "1993-03-01", 50, "tt0000101",
                ("\u0e14\u0e23\u0e32 09",))})
        settled = tmdbidentify.identify("Moss Unbound", "1993")
        assert (settled.imdb, settled.title) == ("tt0000101", "Moss Unbound")
        assert all(titlematch.in_latin_script(one) for one in settled.aliases)

    def test_a_folder_in_that_script_still_meets_it(self, monkeypatch):
        cyrillic = "\u041a\u043e\u0440\u0430\u0431\u043b\u044c"
        _catalogue(monkeypatch, {
            1: (cyrillic, "1993-03-01", 50, "tt0000101", ())})
        assert tmdbidentify.identify(cyrillic, "1993").imdb == "tt0000101"


def _imdb_row(tconst, title, year, minutes, kind="movie", akas=()):
    return {"tconst": tconst, "kind": kind, "year": year, "minutes": minutes,
            "primary_title": title, "original_title": title,
            "titles": [title, *akas]}


class TestTheLocalImdbLists:
    """The last question, asked only where TMDb could not answer under any
    spelling, and settled by the same rule."""

    def _lists(self, monkeypatch, rows):
        asked = []

        def titles_under(database, keys):
            asked.append((database, set(keys)))
            return rows
        monkeypatch.setattr(imdbdata, "titles_under", titles_under)
        return asked

    def test_what_tmdb_cannot_find_the_lists_can(self, monkeypatch):
        _catalogue(monkeypatch, {}, found_under=set())
        asked = self._lists(monkeypatch, [
            _imdb_row("tt0000101", "Moss Harbour", 2016, 177)])
        settled = tmdbidentify.identify("Moss Harbour", "2016", imdb="db")
        assert (settled.imdb, settled.title) == ("tt0000101", "Moss Harbour")
        assert asked[0][0] == "db" and "mossharbour" in asked[0][1]

    def test_the_lists_are_not_asked_when_tmdb_answers(self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Moss Harbour", "2016-03-01", 90, "tt0000101", ())})
        asked = self._lists(monkeypatch, [])
        assert tmdbidentify.identify("Moss Harbour", "2016",
                                   imdb="db").imdb == "tt0000101"
        assert asked == []

    def test_nor_without_a_database(self, monkeypatch):
        _catalogue(monkeypatch, {}, found_under=set())
        asked = self._lists(monkeypatch, [
            _imdb_row("tt0000101", "Moss Harbour", 2016, 177)])
        assert tmdbidentify.identify("Moss Harbour", "2016").imdb == ""
        assert asked == []

    def test_their_runtimes_settle_a_folder_with_no_year(self, monkeypatch):
        _catalogue(monkeypatch, {}, found_under=set())
        self._lists(monkeypatch, [
            _imdb_row("tt0000101", "Moss Harbour", 1954, 90),
            _imdb_row("tt0000102", "Moss Harbour", 2008, 58)])
        settled = tmdbidentify.identify("Moss Harbour", "", lambda: 57 * 60.0,
                                      imdb="db")
        assert (settled.imdb, settled.year) == ("tt0000102", "2008")

    def test_a_short_stating_no_runtime_is_not_a_feature(self, monkeypatch):
        _catalogue(monkeypatch, {}, found_under=set())
        self._lists(monkeypatch, [
            _imdb_row("tt0000101", "Moss Harbour", 1954, 90),
            _imdb_row("tt0000102", "Moss Harbour", 1925, None, kind="short")])
        assert tmdbidentify.identify("Moss Harbour", "", lambda: 88 * 60.0,
                                   imdb="db").imdb == "tt0000101"

    def test_but_it_still_stands_beside_a_short_on_the_disk(self,
                                                            monkeypatch):
        _catalogue(monkeypatch, {}, found_under=set())
        self._lists(monkeypatch, [
            _imdb_row("tt0000101", "Moss Harbour", 1954, 20),
            _imdb_row("tt0000102", "Moss Harbour", 1925, None, kind="short")])
        assert tmdbidentify.identify("Moss Harbour", "", lambda: 20 * 60.0,
                                   imdb="db").imdb == ""


class TestNotAfterTheFile:
    """A film cannot have been written to disk before it came out."""

    def test_a_film_newer_than_the_file_is_set_aside(self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Moss Harbour", "1952-03-01", 94, "tt0000101", ()),
            2: ("Moss Harbour", "2024-03-01", 84, "tt0000102", ())})
        notes: list = []
        assert tmdbidentify.identify("Moss Harbour", "", lambda: 85 * 60.0,
                                   notes, written=lambda: "2020").imdb == ""
        assert any("came out after 2020" in note for note in notes)

    def test_without_a_date_the_length_decides_as_before(self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Moss Harbour", "1952-03-01", 94, "tt0000101", ()),
            2: ("Moss Harbour", "2024-03-01", 84, "tt0000102", ())})
        assert tmdbidentify.identify("Moss Harbour", "", lambda: 85 * 60.0,
                                   written=lambda: "").imdb == "tt0000102"

    @pytest.mark.parametrize("stamp,year", [
        ("2020-08-13T11:52:14.000000Z", "2020"),
        # a container dated before Matroska existed was not dated at all
        ("1970-01-01T00:00:00.000000Z", ""),
        ("", ""),
    ])
    def test_the_containers_own_date_is_the_year(self, monkeypatch, stamp,
                                                 year):
        class Done:
            stdout = stamp.encode()
        monkeypatch.setattr(subprocess, "run",
                            lambda *_a, **_k: Done())
        assert tmdbidentify._written_year(["film.mkv"]) == year

    def test_the_earliest_of_several_files_is_the_one(self, monkeypatch):
        stamps = iter([b"2021-01-01T00:00:00Z", b"2019-05-01T00:00:00Z"])

        class Done:
            def __init__(self):
                self.stdout = next(stamps)
        monkeypatch.setattr(subprocess, "run",
                            lambda *_a, **_k: Done())
        assert tmdbidentify._written_year(["a.mkv", "b.mkv"]) == "2019"


class TestTheSpellingToRenameOnto:
    """Of the catalogue's titles that met the folder, the one written most
    like it - or the folder's own, where none is written like it at all."""

    def test_the_one_written_like_the_folder_wins(self):
        assert tmdbidentify._nearest_spelling(
            ["Harbour Tales 6: Wishmoth, Mestre dos Desejos",
             "Harbour Tales 6: Wishmoth Wish Keeper"],
            frozenset({"harbour tales 6 wishmoth wish keeper"})) \
            == "Harbour Tales 6: Wishmoth Wish Keeper"

    @pytest.mark.parametrize("spelling,folder", [
        ("Die Mühlwiese", "die muehlwiese"),
        ("New York", "newyork"),
    ])
    def test_another_keyboards_spelling_is_still_the_folders(self, spelling,
                                                             folder):
        assert tmdbidentify._nearest_spelling([spelling], frozenset({folder})) \
            == spelling

    def test_none_written_like_the_folder_keeps_the_folders_name(self):
        assert tmdbidentify._nearest_spelling(
            ["Harbour Tales 6: Wishmoth, o efhopoios"],
            frozenset({"harbour tales 6 wishmoth le gardien des voeux"})) == ""


class TestASlipAwayInTheImdbLists:
    """The typo reading, handed the near misses TMDb's search never returned:
    one slip exactly, and only where nothing anywhere carries the title."""

    def _lists(self, monkeypatch, under=(), near=()):
        asked = []

        def titles_under(_database, keys):
            asked.append("under")
            return list(under)

        def titles_near(_database, keys):
            asked.append(("near", frozenset(keys)))
            return list(near)
        monkeypatch.setattr(imdbdata, "titles_under", titles_under)
        monkeypatch.setattr(imdbdata, "titles_near", titles_near)
        return asked

    def test_a_slip_nothing_found_is_reached_and_corrected(self, monkeypatch):
        _catalogue(monkeypatch, {}, found_under=set())
        asked = self._lists(monkeypatch, near=[
            _imdb_row("tt0000101", "Kestrelmoor", 2006, 111)])
        settled = tmdbidentify.identify("Kestelmoor", "2006", imdb="db")
        assert (settled.imdb, settled.title) == ("tt0000101", "Kestrelmoor")
        assert ("near", frozenset({"kestelmoor", "kestelmoor2006"})) \
            in asked

    def test_not_where_tmdb_found_films_carrying_the_title(self, monkeypatch):
        _catalogue(monkeypatch, {
            1: ("Moss Harbour", "2019-03-01", 90, "tt0000101", ()),
            2: ("Moss Harbour", "2019-03-01", 90, "tt0000102", ())})
        asked = self._lists(monkeypatch, near=[
            _imdb_row("tt0000103", "Moss Harbours", 2019, 90)])
        assert tmdbidentify.identify("Moss Harbour", "2019", imdb="db").imdb == ""
        assert not any(isinstance(one, tuple) for one in asked)

    def test_nor_where_the_lists_carry_it_under_its_own_keys(self, monkeypatch):
        _catalogue(monkeypatch, {}, found_under=set())
        asked = self._lists(
            monkeypatch,
            under=[_imdb_row("tt0000101", "Moss Harbour", 2019, 90),
                   _imdb_row("tt0000102", "Moss Harbour", 2019, 90)],
            near=[_imdb_row("tt0000103", "Moss Harbours", 2019, 90)])
        assert tmdbidentify.identify("Moss Harbour", "2019", imdb="db").imdb == ""
        assert not any(isinstance(one, tuple) for one in asked)

    def test_a_digit_is_never_a_slip(self, monkeypatch):
        _catalogue(monkeypatch, {}, found_under=set())
        self._lists(monkeypatch, near=[
            _imdb_row("tt0000101", "Harbour Tales 3", 2019, 90)])
        assert tmdbidentify.identify("Harbour Tales 2", "2019",
                                   imdb="db").imdb == ""

    def test_two_near_misses_are_two(self, monkeypatch):
        _catalogue(monkeypatch, {}, found_under=set())
        self._lists(monkeypatch, near=[
            _imdb_row("tt0000101", "Joseph Harbour", 2018, 90),
            _imdb_row("tt0000102", "Joseph Harbour", 2018, 95)])
        assert tmdbidentify.identify("Joesph Harbour", "2018",
                                   imdb="db").imdb == ""

    def test_and_the_year_still_has_to_agree(self, monkeypatch):
        _catalogue(monkeypatch, {}, found_under=set())
        self._lists(monkeypatch, near=[
            _imdb_row("tt0000101", "Kestrelmoor", 1980, 111)])
        assert tmdbidentify.identify("Kestelmoor", "2006", imdb="db").imdb == ""

    def test_a_slip_is_not_also_read_as_part_of_a_name(self, monkeypatch):
        """One guess per candidate: a title reached a slip away is not then
        weighed as holding the folder's title as half its name as well."""
        _catalogue(monkeypatch, {}, found_under=set())
        self._lists(monkeypatch, near=[
            _imdb_row("tt0000101", "Moss Harbour: The Tale", 2019, 90)])
        assert tmdbidentify.identify("Moss Harbour", "2019", imdb="db").imdb == ""



class TestTheSameFilmKeptTwice:
    """A film whose id two separate folders carry is kept twice, nearly always
    by accident; the files inside one folder are its versions, and never
    counted."""

    def test_two_folders_in_different_places_are_a_duplicate(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path,
              ("Disk1/The Movie (1999) {imdb-tt0000001}",
               ["The Movie (1999) {imdb-tt0000001}.mkv"]),
              ("Disk2/Unsorted/The Movie (1999)", ["The Movie (1999).mkv"]))
        _stub_network(monkeypatch, {"The Movie": "tt0000001"})
        tagged: dict = {}
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(), dry_run=True,
                                recursive=True, tagged=tagged)
        assert tmdblookup.duplicate_films(tagged) == [(
            "{imdb-tt0000001}",
            [str(tmp_path / "Disk1/The Movie (1999) {imdb-tt0000001}"),
             str(tmp_path / "Disk2/Unsorted/The Movie (1999)")])]

    def test_and_across_the_folders_of_separate_walks(self, monkeypatch,
                                                      tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path,
              ("A/The Movie (1999) {imdb-tt0000001}", ["x.mkv"]),
              ("B/The Movie (1999) {imdb-tt0000001}", ["y.mkv"]))
        _stub_network(monkeypatch, {})
        tagged: dict = {}
        for root in ("A", "B"):
            tmdblookup.tag_plex_ids(root, [].append, SkipLog(), dry_run=True,
                                    tagged=tagged)
        assert [tag for tag, _ in tmdblookup.duplicate_films(tagged)] == [
            "{imdb-tt0000001}"]

    def test_several_versions_in_one_folder_are_not(self, monkeypatch,
                                                    tmp_path):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999) {imdb-tt0000001}", [
            "The Movie (1999) {imdb-tt0000001} {edition-Extended}.mkv",
            "The Movie (1999) {imdb-tt0000001} {edition-Theatrical}.mkv"]))
        _stub_network(monkeypatch, {})
        tagged: dict = {}
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(), dry_run=True,
                                tagged=tagged)
        assert tagged == {"{imdb-tt0000001}": [
            "./The Movie (1999) {imdb-tt0000001}"]}
        assert tmdblookup.duplicate_films(tagged) == []

    def test_a_folder_inside_the_films_own_is_not(self):
        tagged = {"{imdb-tt1}": ["/lib/Film (1999) {imdb-tt1}",
                                 "/lib/Film (1999) {imdb-tt1}/Film (1999) 3D",
                                 "/lib/Film (1999) {imdb-tt1}"]}
        assert tmdblookup.duplicate_films(tagged) == []

    def test_different_films_are_not(self):
        tagged = {"{imdb-tt1}": ["/a/One (1999)"],
                  "{imdb-tt2}": ["/b/Two (1999)"]}
        assert tmdblookup.duplicate_films(tagged) == []


class TestFilmLanguages:
    """What TMDb says a film is spoken in, asked by the tag its folder
    carries or would carry."""

    def _asking(self, monkeypatch, answers):
        monkeypatch.setenv("tmdbApiKey", "k")
        asked = []

        def curl(url, params):
            asked.append((url, dict(params)))
            return json.dumps(answers.get(url.rsplit("/3", 1)[1], {}))
        monkeypatch.setattr(tmdbidentify.tmdbclient, "_curl", curl)
        return asked

    def test_a_tmdb_tag_is_asked_by_its_number(self, monkeypatch):
        self._asking(monkeypatch, {"/movie/4242": {
            "original_language": "ja",
            "spoken_languages": [{"iso_639_1": "ja"}, {"iso_639_1": "en"}]}})
        assert tmdbidentify.film_languages("{tmdb-4242}") \
            == tmdbidentify.FilmLanguages("ja", ("ja", "en"))

    def test_an_imdb_tag_is_found_by_its_external_id_first(self,
                                                          monkeypatch):
        asked = self._asking(monkeypatch, {
            "/find/tt0000042": {"movie_results": [{"id": 4242}]},
            "/movie/4242": {"original_language": "ja",
                           "spoken_languages": [{"iso_639_1": "ja"}]}})
        assert tmdbidentify.film_languages("{imdb-tt0000042}") \
            == tmdbidentify.FilmLanguages("ja", ("ja",))
        assert asked[0][1]["external_source"] == "imdb_id"

    def test_no_language_is_none(self, monkeypatch):
        self._asking(monkeypatch, {"/movie/1": {
            "original_language": "xx",
            "spoken_languages": [{"iso_639_1": "xx"}]}})
        assert tmdbidentify.film_languages("{tmdb-1}") \
            == tmdbidentify.FilmLanguages()

    def test_no_answer_is_none(self, monkeypatch):
        self._asking(monkeypatch, {})
        assert tmdbidentify.film_languages("{imdb-tt0000001}") \
            == tmdbidentify.FilmLanguages()

    def test_without_a_key_nothing_is_asked(self, monkeypatch):
        asked = self._asking(monkeypatch, {})
        monkeypatch.delenv("tmdbApiKey")
        assert tmdbidentify.film_languages("{tmdb-1}") \
            == tmdbidentify.FilmLanguages()
        assert asked == []


class TestATitleThatEndsInItsOwnYear:
    """A catalogue that keeps the release year in the title itself must not
    get the year written twice onto the folder and its files."""

    @pytest.mark.parametrize("title,year,wanted", [
        ("Kestrel Pond 2025", "2025", "Kestrel Pond"),
        ("Kestrel Pond (2025)", "2025", "Kestrel Pond"),
        ("Kestrel Pond", "2025", "Kestrel Pond"),
        # A title that is only a year is the film's name.
        ("2214", "2214", "2214"),
        # A trailing number that is not the release year belongs to the title.
        ("Harbour Run 2088", "2017", "Harbour Run 2088"),
        ("2140", "2009", "2140"),
        ("Kestrel Pond (2025", "2025", "Kestrel Pond (2025"),
    ])
    def test_which_years_are_dropped(self, title, year, wanted):
        assert tmdblookup.without_its_own_year(title, year) == wanted

    def _catalogue(self, monkeypatch, spelled, year, imdb="tt0000001"):
        monkeypatch.setenv("tmdbApiKey", "apikey")

        def fake_curl(url, params):
            if url == _BASE + "/search/movie":
                return json.dumps({"results": [
                    _row(1, spelled, date=year + "-06-23")]})
            if url == _BASE + "/movie/1":
                return json.dumps({"external_ids": {"imdb_id": imdb}})
            return None
        monkeypatch.setattr(tmdbclient, "_curl", fake_curl)

    def _run(self, monkeypatch, tmp_path, folder, files):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, (folder, files))
        logs = []
        tmdblookup.tag_plex_ids(".", logs.append, SkipLog())
        return logs, sorted(str(path.relative_to(tmp_path))
                            for path in tmp_path.rglob("*"))

    def test_the_folder_is_named_with_the_year_once(self, monkeypatch,
                                                     tmp_path):
        self._catalogue(monkeypatch, "Kestrel Pond 2025", "2025")
        logs, listing = self._run(monkeypatch, tmp_path, "Kestrel Pond (2025)",
                                  ["Kestrel Pond (2025).mkv"])
        tagged = "Kestrel Pond (2025) {imdb-tt0000001}"
        assert listing == [tagged, tagged + "/" + tagged + ".mkv"]
        assert not any("TMDb spells it" in line for line in logs)

    def test_a_number_that_is_not_the_year_stays(self, monkeypatch,
                                                  tmp_path):
        self._catalogue(monkeypatch, "Harbour Run 2088", "2017")
        _logs, listing = self._run(monkeypatch, tmp_path,
                                   "Harbour Run 2088 (2017)",
                                   ["Harbour Run 2088 (2017).mkv"])
        tagged = "Harbour Run 2088 (2017) {imdb-tt0000001}"
        assert listing == [tagged, tagged + "/" + tagged + ".mkv"]

    def test_a_title_that_is_only_the_year_stays(self, monkeypatch, tmp_path):
        self._catalogue(monkeypatch, "2014", "2014")
        _logs, listing = self._run(monkeypatch, tmp_path, "2014 (2014)",
                                   ["2014 (2014).mkv"])
        tagged = "2014 (2014) {imdb-tt0000001}"
        assert listing == [tagged, tagged + "/" + tagged + ".mkv"]

    def test_a_folder_already_tagged_twice_over_is_brought_back(
            self, monkeypatch, tmp_path):
        """What an earlier run wrote is corrected, folder and files, without
        asking the catalogue again."""
        monkeypatch.setenv("tmdbApiKey", "apikey")
        monkeypatch.setattr(tmdbclient, "_curl", lambda url, params: None)
        doubled = "Kestrel Pond 2025 (2025) {imdb-tt0000001}"
        logs, listing = self._run(
            monkeypatch, tmp_path, doubled,
            [doubled + ".mkv", doubled + ".en.srt"])
        tagged = "Kestrel Pond (2025) {imdb-tt0000001}"
        assert listing == [tagged, tagged + "/" + tagged + ".en.srt",
                           tagged + "/" + tagged + ".mkv"]
        assert '  already {imdb-tt0000001}: "Kestrel Pond (2025)" - bringing ' \
            "its files into line" in logs


class TestAModelRunSettlesNoEditionByRule:
    """When a model could be asked what an edition of a film is - -A with a
    web-capable one on the roster - the tagging rules read what a name says
    but settle nothing themselves: the model's sanitized answers are what
    get written into these names, and where it names none, the file's own
    leftover words stay under the id tag for whoever shelves the film."""

    def _walk(self, monkeypatch, tmp_path, verdicts):
        monkeypatch.chdir(tmp_path)
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999) colorized.mkv"]))
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        monkeypatch.setattr(aieditions, "models_available", lambda: True)
        monkeypatch.setattr(
            aieditions, "name_editions",
            lambda folder, title, year, tag, files, **kw: dict(verdicts))
        tmdblookup.tag_plex_ids(".", [].append, SkipLog())

    def test_the_models_answer_is_written_into_the_name(self, monkeypatch,
                                                        tmp_path):
        self._walk(monkeypatch, tmp_path,
                   {"The Movie (1999) colorized.mkv": "Colorized"})
        assert (tmp_path / "The Movie (1999) {imdb-tt0120737}"
                / "The Movie (1999) {imdb-tt0120737} "
                  "{edition-Colorized}.mkv").is_file()

    def test_where_it_names_none_the_words_stay_under_the_tag(self,
                                                               monkeypatch,
                                                               tmp_path):
        self._walk(monkeypatch, tmp_path, {})
        assert (tmp_path / "The Movie (1999) {imdb-tt0120737}"
                / "The Movie (1999) {imdb-tt0120737} colorized.mkv").is_file()

    def test_pure_fragments_and_kept_backups_are_never_put_to_the_model(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        fragments = tmp_path / "fragments.txt"
        fragments.write_text("Tigole\nAMZN\n", encoding="utf-8")
        _tree(tmp_path, ("The Movie (1999)",
                         ["The Movie (1999) AMZN Tigole.mkv",
                          "The Movie (1999) (old).mkv",
                          "the movie (1999) colorized.mkv"]))
        _stub_network(monkeypatch, {"The Movie": "tt0120737"})
        monkeypatch.setattr(aieditions, "models_available", lambda: True)
        asked: list[list[str]] = []
        def fake_name(folder, title, year, tag, files, **kw):
            asked.append(list(files))
            return {"the movie (1999) colorized.mkv": "Colorized"}
        monkeypatch.setattr(aieditions, "name_editions", fake_name)
        tmdblookup.tag_plex_ids(".", [].append, SkipLog(),
                                fragments_file=str(fragments))
        assert asked == [["the movie (1999) colorized.mkv"]]
        tagged = tmp_path / "The Movie (1999) {imdb-tt0120737}"
        assert (tagged / "The Movie (1999) {imdb-tt0120737}.mkv").is_file()
        assert (tagged / "The Movie (1999) {imdb-tt0120737} "
                "{edition-Colorized}.mkv").is_file()
