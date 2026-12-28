"""medialib/lib/seriesidentify.py: the ladder that names a show, against a
catalogue written for each case (TMDb's and TheTVDB's answers stood in for
at their one way out to the network). Every show here is invented."""

import json

import pytest

from medialib.lib import seriesidentify, tmdbclient, tvdbclient, webqueue

pytestmark = pytest.mark.pure


# The answer of a path TMDb does not answer for.
DOWN = object()


class Catalogue:
    """TMDb and TheTVDB as one dict of {path: answer}; a question nobody
    wrote an answer for is no answer."""

    def __init__(self, monkeypatch, tmdb=None, tvdb=None):
        self.tmdb = tmdb or {}
        self.tvdb = tvdb or {}
        self.asked = []
        self.queries = []
        monkeypatch.setenv("tmdbApiKey", "k")
        monkeypatch.setattr(tmdbclient, "_curl", self._tmdb)
        monkeypatch.setattr(tvdbclient, "_get", self._tvdb)
        seriesidentify.imdb_of.cache_clear()

    def _tmdb(self, url, params):
        """The answer written for the question with its year, where one was
        written for it, else the answer to the question alone."""
        path = url[len(tmdbclient._BASE):]
        self.asked.append(path)
        params = dict(params)
        query = params.get("query")
        key = "%s?%s" % (path, query) if query else path
        if query:
            self.queries.append((query, params.get("first_air_date_year", "")))
        year = params.get("first_air_date_year")
        answer = self.tmdb.get("%s&%s" % (key, year)) if year else None
        if answer is None:
            answer = self.tmdb.get(key)
        if answer is None:
            return ""
        return None if answer is DOWN else json.dumps(answer)

    def _tvdb(self, path, params=()):
        query = dict(params).get("query")
        key = "%s?%s" % (path, query) if query else path
        return self.tvdb.get(key, {})


def _tmdb_show(number, name, year, seasons, episodes=None, imdb="tt1",
               tvdb=9):
    detail = {"id": number, "name": name, "original_name": name,
              "first_air_date": "%s-01-01" % year,
              "original_language": "en",
              "seasons": [{"season_number": s, "episode_count": c}
                          for s, c in seasons.items()],
              "external_ids": {"imdb_id": imdb, "tvdb_id": tvdb}}
    answers = {"/tv/%d" % number: detail}
    for season, rows in (episodes or {}).items():
        answers["/tv/%d/season/%d" % (number, season)] = {"episodes": [
            {"episode_number": n, "name": title, "runtime": runtime,
             "air_date": aired}
            for n, title, runtime, aired in rows]}
    return answers


def _disk(episodes, durations=None):
    return seriesidentify.OnDisk(episodes, durations or {})


class TestTheStructureCheck:
    def test_seasons_have_to_hold_the_episodes(self):
        assert seriesidentify.fits({1: 10, 2: 8}, _disk({1: {1, 10}, 2: {8}}))
        assert not seriesidentify.fits({1: 10}, _disk({1: {1}, 2: {1}}))
        assert not seriesidentify.fits({1: 6}, _disk({1: {7}}))

    def test_specials_are_asked_only_of_a_catalogue_that_keeps_them(self):
        assert seriesidentify.fits({1: 3}, _disk({0: {1}, 1: {1}}))
        assert not seriesidentify.fits({0: 1, 1: 3}, _disk({0: {2}, 1: {1}}))


class TestTheLadder:
    def test_one_show_that_fits_is_named(self, monkeypatch):
        answers = {"/search/tv?Moss Harbour": {"results": [
            {"id": 11, "name": "Moss Harbour"}]}}
        answers.update(_tmdb_show(11, "Moss Harbour", 2005, {1: 10}))
        Catalogue(monkeypatch, tmdb=answers)
        result = seriesidentify.identify("Moss Harbour", "2005",
                                         _disk({1: {1, 2}}))
        assert result.show.tag_provider() == ("tmdb", "11")
        assert result.show.imdb == "tt1"
        assert result.show.tvdb == "9"

    def test_a_show_that_did_not_answer_leaves_the_question_open(
            self, monkeypatch):
        """The namesake left over is not the show for want of the other."""
        answers = {"/search/tv?Moss Harbour": {"results": [
            {"id": 11, "name": "Moss Harbour"},
            {"id": 12, "name": "Moss Harbour"}]}}
        answers.update(_tmdb_show(11, "Moss Harbour", 1990, {1: 10}))
        answers["/tv/12"] = DOWN
        Catalogue(monkeypatch, tmdb=answers)
        with pytest.raises(webqueue.NoAnswer):
            seriesidentify.identify("Moss Harbour", "", _disk({1: {1}}))

    def test_a_season_that_did_not_answer_is_not_a_season_without_titles(
            self, monkeypatch):
        answers = _tmdb_show(11, "Moss Harbour", 2005, {1: 10})
        answers["/tv/11/season/1"] = DOWN
        Catalogue(monkeypatch, tmdb=answers)
        show = seriesidentify.by_tag("tmdb", "11")
        with pytest.raises(webqueue.NoAnswer):
            seriesidentify.with_episodes(show, [1])

    def test_a_namesake_whose_seasons_do_not_fit_is_passed_over(self, monkeypatch):
        answers = {"/search/tv?Moss Harbour": {"results": [
            {"id": 11, "name": "Moss Harbour"},
            {"id": 12, "name": "Moss Harbour"}]}}
        answers.update(_tmdb_show(11, "Moss Harbour", 1990, {1: 6}))
        answers.update(_tmdb_show(12, "Moss Harbour", 2005, {1: 10, 2: 10}))
        Catalogue(monkeypatch, tmdb=answers)
        result = seriesidentify.identify("Moss Harbour", "",
                                         _disk({1: {1}, 2: {9}}))
        assert result.show.id == "12"

    def test_two_that_fit_are_told_apart_by_the_runtimes(self, monkeypatch):
        answers = {"/search/tv?Moss Harbour": {"results": [
            {"id": 11, "name": "Moss Harbour"},
            {"id": 12, "name": "Moss Harbour"}]}}
        answers.update(_tmdb_show(11, "Moss Harbour", 1990, {1: 6},
                                  {1: [(1, "A", 25, "")]}))
        answers.update(_tmdb_show(12, "Moss Harbour", 2005, {1: 6},
                                  {1: [(1, "B", 55, "")]}))
        Catalogue(monkeypatch, tmdb=answers)
        result = seriesidentify.identify("Moss Harbour", "",
                                         _disk({1: {1}}, {(1, 1): 54 * 60}))
        assert result.show.id == "12"

    def test_two_nothing_tells_apart_are_ambiguous(self, monkeypatch):
        answers = {"/search/tv?Moss Harbour": {"results": [
            {"id": 11, "name": "Moss Harbour"},
            {"id": 12, "name": "Moss Harbour"}]}}
        answers.update(_tmdb_show(11, "Moss Harbour", 1990, {1: 6}))
        answers.update(_tmdb_show(12, "Moss Harbour", 2005, {1: 6}))
        Catalogue(monkeypatch, tmdb=answers)
        result = seriesidentify.identify("Moss Harbour", "", _disk({1: {1}}))
        assert result.show is None
        assert len(result.ambiguous) == 2

    def test_a_number_no_show_can_be_dated_is_asked_as_part_of_the_title(
            self, monkeypatch):
        answers = {"/search/tv?Moss Harbour 2099": {"results": [
            {"id": 11, "name": "Moss Harbour 2099"}]}}
        answers.update(_tmdb_show(11, "Moss Harbour 2099", 2024, {1: 8}))
        catalogue = Catalogue(monkeypatch, tmdb=answers)
        result = seriesidentify.identify("Moss Harbour", "2099",
                                         _disk({1: {1, 8}}))
        assert result.show.id == "11"
        assert catalogue.queries == [("Moss Harbour 2099", "")]

    def test_a_year_that_names_no_show_is_tried_as_the_end_of_the_title(
            self, monkeypatch):
        # Asked under the year, the catalogue offers only shows of another
        # name; the number is the title's, and that is asked before the year
        # is given up on - where a namesake would be waiting.
        answers = {
            "/search/tv?Moss Harbour&2019": {"results": [
                {"id": 5, "name": "Moss Harbour: Black Tide"},
                {"id": 6, "name": "Moss Harbourside"}]},
            "/search/tv?Moss Harbour 2019": {"results": [
                {"id": 11, "name": "Moss Harbour 2019"}]},
            "/search/tv?Moss Harbour": {"results": [
                {"id": 12, "name": "Moss Harbour"}]}}
        answers.update(_tmdb_show(11, "Moss Harbour 2019", 2021, {1: 8}))
        answers.update(_tmdb_show(12, "Moss Harbour", 2003, {1: 8}))
        Catalogue(monkeypatch, tmdb=answers)
        result = seriesidentify.identify("Moss Harbour", "2019",
                                         _disk({1: {1, 8}}))
        assert result.show.id == "11"

    def test_a_wrong_year_is_given_up_on_though_its_search_found_others(
            self, monkeypatch):
        answers = {
            "/search/tv?Moss Harbour&2004": {"results": [
                {"id": 5, "name": "Moss Harbour: Black Tide"}]},
            "/search/tv?Moss Harbour": {"results": [
                {"id": 11, "name": "Moss Harbour"}]}}
        answers.update(_tmdb_show(11, "Moss Harbour", 2005, {1: 10}))
        catalogue = Catalogue(monkeypatch, tmdb=answers)
        result = seriesidentify.identify("Moss Harbour", "2004",
                                         _disk({1: {1, 2}}))
        assert result.show.id == "11"
        assert catalogue.queries[-1] == ("Moss Harbour", "")

    def test_tvdb_is_asked_when_tmdb_names_none_and_its_order_is_said(
            self, monkeypatch):
        monkeypatch.setenv("tvdbApiKey", "t")
        episodes = [{"seasonNumber": 1, "number": n, "name": "E%d" % n}
                    for n in range(1, 13)]
        tvdb = {"/search?Moss Harbour": {"data": [
                    {"tvdb_id": "77", "name": "Moss Harbour"}]},
                "/series/77/extended": {"data": {
                    "id": 77, "name": "Moss Harbour", "year": "2005",
                    "originalLanguage": "eng"}},
                "/series/77/episodes/default": {"data": {"episodes": episodes[:6]}},
                "/series/77/episodes/dvd": {"data": {"episodes": episodes}}}
        Catalogue(monkeypatch, tvdb=tvdb)
        result = seriesidentify.identify("Moss Harbour", "",
                                         _disk({1: {12}}))
        assert result.show.tag_provider() == ("tvdb", "77")
        assert result.show.order == "dvd"

    def test_a_show_released_in_parts_fits_its_episode_group(
            self, monkeypatch):
        # TMDb folds parts 1 and 2 into one season; the disk keeps the parts
        # as seasons 1, 3 and 4 - part 2 not there.
        answers = {"/search/tv?Moss Harbour": {"results": [
            {"id": 11, "name": "Moss Harbour"}]}}
        answers.update(_tmdb_show(11, "Moss Harbour", 2021, {1: 4, 2: 3, 3: 2}, {
            1: [(1, "A1", 40, ""), (2, "A2", 40, ""), (3, "B1", 40, ""),
                (4, "B2", 40, "")],
            2: [(1, "C1", 50, ""), (2, "C2", 50, ""), (3, "C3", 50, "")],
            3: [(1, "D1", 30, ""), (2, "D2", 30, "")]}))
        part = {"A": [(1, 1), (1, 2)], "B": [(1, 3), (1, 4)],
                "C": [(2, 1), (2, 2), (2, 3)], "D": [(3, 1), (3, 2)]}
        answers["/tv/11/episode_groups"] = {"results": [{"id": "g"}]}
        answers["/tv/episode_group/g"] = {"name": "Parts", "groups": [
            {"order": order, "name": "Part " + name, "episodes": [
                {"season_number": season, "episode_number": number,
                 "order": index} for index, (season, number) in enumerate(rows)]}
            for order, (name, rows) in enumerate(sorted(part.items()), 1)]}
        Catalogue(monkeypatch, tmdb=answers)
        disk = _disk({1: {1, 2}, 3: {1, 2, 3}, 4: {1, 2}},
                     {(3, 1): 50 * 60, (4, 2): 30 * 60})
        show = seriesidentify.identify("Moss Harbour", "", disk).show
        assert show.group == "Parts"
        assert show.episode(1, 2).title == "A2"
        assert show.episode(3, 1).title == "C1"
        assert show.episode(4, 2).title == "D2"
        assert seriesidentify.by_tag("tmdb", "11", disk).group == "Parts"

    def test_parts_that_fit_inside_the_seasons_go_by_the_runtimes(
            self, monkeypatch):
        # Seasons 1 and 2 on disk are parts A and B: they fit TMDb's season
        # 1 and 2 by count too, but run as the parts do.
        answers = {"/search/tv?Moss Harbour": {"results": [
            {"id": 11, "name": "Moss Harbour"}]}}
        answers.update(_tmdb_show(11, "Moss Harbour", 2021, {1: 4, 2: 2}, {
            1: [(1, "A1", 30, ""), (2, "A2", 30, ""), (3, "B1", 60, ""),
                (4, "B2", 60, "")],
            2: [(1, "C1", 45, ""), (2, "C2", 45, "")]}))
        answers["/tv/11/episode_groups"] = {"results": [{"id": "g"}]}
        answers["/tv/episode_group/g"] = {"name": "Parts", "groups": [
            {"order": order, "name": "Part", "episodes": [
                {"season_number": season, "episode_number": number,
                 "order": index} for index, (season, number) in enumerate(rows)]}
            for order, rows in ((1, ((1, 1), (1, 2))), (2, ((1, 3), (1, 4))),
                                (3, ((2, 1), (2, 2))))]}
        Catalogue(monkeypatch, tmdb=answers)
        lengths = {(1, 1): 30 * 60, (2, 1): 60 * 60, (2, 2): 60 * 60}
        disk = _disk({1: {1}, 2: {1, 2}})._replace(
            measure=lambda: _disk({1: {1}, 2: {1, 2}}, lengths))
        show = seriesidentify.identify("Moss Harbour", "", disk).show
        assert show.group == "Parts"
        assert show.episode(2, 1).title == "B1"
        unmeasured = _disk({1: {1}, 2: {1, 2}})
        assert seriesidentify.identify("Moss Harbour", "",
                                       unmeasured).show.group == ""

    def test_a_group_the_runtimes_disagree_with_is_not_taken(
            self, monkeypatch):
        answers = {"/search/tv?Moss Harbour": {"results": [
            {"id": 11, "name": "Moss Harbour"}]}}
        answers.update(_tmdb_show(11, "Moss Harbour", 2021, {1: 4},
                                  {1: [(n, "E", 40, "") for n in range(1, 5)]}))
        answers["/tv/11/episode_groups"] = {"results": [{"id": "g"}]}
        answers["/tv/episode_group/g"] = {"name": "Parts", "groups": [
            {"order": order, "name": "Part", "episodes": [
                {"season_number": 1, "episode_number": number, "order": index}
                for index, number in enumerate(numbers)]}
            for order, numbers in ((1, (1, 2)), (2, (3, 4)))]}
        Catalogue(monkeypatch, tmdb=answers)
        result = seriesidentify.identify(
            "Moss Harbour", "", _disk({2: {1}}, {(2, 1): 90 * 60}))
        assert result.show is None

    def test_without_a_tvdb_key_tvdb_is_not_asked(self, monkeypatch):
        monkeypatch.delenv("tvdbApiKey", raising=False)
        Catalogue(monkeypatch)
        result = seriesidentify.identify("Moss Harbour", "", _disk({1: {1}}))
        assert result.show is None


class TestTheShow:
    def test_an_episode_is_found_by_its_air_date(self):
        show = seriesidentify.Show(
            "tmdb", "1", "Moss Harbour",
            episodes={1: [seriesidentify.Episode(1, "A", 0, "2011-11-15"),
                          seriesidentify.Episode(2, "B", 0, "2011-11-16")]})
        assert show.by_date("2011-11-16") == (1, 2)
        assert show.by_date("2011-11-17") is None

    def test_its_languages_are_what_the_remux_keeps(self):
        show = seriesidentify.Show("tmdb", "1", "Moss Harbour",
                                   original_language="de", spoken=("de", "en"))
        languages = seriesidentify.languages_of(show)
        assert (languages.original, languages.spoken) == ("de", ("de", "en"))


class TestNothingHoldsItAll:
    """A folder no catalogue holds every episode of."""

    def _identify(self, monkeypatch, disk, *shows, year=""):
        answers = {"/search/tv?Moss Harbour": {"results": [
            {"id": number, "name": "Moss Harbour"} for number, *_rest in shows]}}
        for number, aired, seasons in shows:
            answers.update(_tmdb_show(number, "Moss Harbour", aired, seasons))
        Catalogue(monkeypatch, tmdb=answers)
        return seriesidentify.identify("Moss Harbour", year, _disk(disk),
                                       tvdb=False).show

    def test_one_episode_too_many_is_still_the_show(self, monkeypatch):
        disk = {1: set(range(1, 11)), 2: set(range(1, 12))}
        show = self._identify(monkeypatch, disk, (1, "2005", {1: 10, 2: 10}))
        assert show.id == "1"
        assert seriesidentify.beyond(show.seasons, _disk(disk)) == {2: 1}

    @pytest.mark.parametrize("disk, seasons", [
        ({1: {4}}, {1: 3}),
        ({1: set(range(1, 11))}, {1: 6}),
        ({1: {1, 2}, 3: {1, 2}}, {1: 9, 2: 9}),
    ])
    def test_more_than_a_few_is_another_show(self, monkeypatch, disk, seasons):
        assert self._identify(monkeypatch, disk, (1, "2005", seasons)) is None

    def test_the_folder_s_year_tells_two_apart(self, monkeypatch):
        disk = {1: set(range(1, 12))}
        shows = [(1, "2005", {1: 10}), (2, "1978", {1: 10})]
        assert self._identify(monkeypatch, disk, *shows) is None
        assert self._identify(monkeypatch, disk, *shows, year="1978").id == "2"

    def test_the_one_the_disk_holds_all_of(self, monkeypatch):
        disk = {1: set(range(1, 11))}
        shows = [(1, "2005", {1: 10}), (2, "1978", {1: 24})]
        assert self._identify(monkeypatch, disk, *shows).id == "1"

    def test_counted_straight_through_its_seasons(self, monkeypatch):
        show = self._identify(monkeypatch, {1: set(range(1, 21))},
                              (1, "2005", {1: 7, 2: 7, 3: 7}))
        assert show.catalogue_numbers(1, 15) == (3, 1)
