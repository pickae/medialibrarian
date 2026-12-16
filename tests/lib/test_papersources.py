"""The catalogues a paper is looked up in - medialib.lib.papersources, with the
network stood in for."""

from __future__ import annotations

import json

import pytest

from medialib.lib import papersources, webqueue
from medialib.lib.papers import Creator, Paper
from medialib.lib.papersources import Answer

pytestmark = pytest.mark.fs


def _entry(number, version=2, extra=""):
    return ("<entry><id>http://arxiv.org/abs/%sv%d</id><title>Slow\n  Tides"
            "</title><updated>2021-07-05T00:00:00Z</updated><summary>We study."
            "</summary><author><name>Ilse van der Voss</name></author>"
            '<arxiv:primary_category term="cs.LG"/>%s</entry>'
            % (number, version, extra))


def _feed(*entries):
    return ('<feed xmlns="http://www.w3.org/2005/Atom" '
            'xmlns:arxiv="http://arxiv.org/schemas/atom">%s</feed>'
            % "".join(entries))


WORK = {"DOI": "10.1234/TIDE", "type": "journal-article",
        "title": ["Slow <i>Tides</i> &amp; Moons"],
        "author": [{"given": "Ilse", "family": "Voss"},
                   {"name": "Tide Group"}],
        "issued": {"date-parts": [[2021, 9]]},
        "container-title": ["Journal of Tides"], "volume": "3",
        "abstract": "<jats:title>Abstract</jats:title><jats:p>We study."
                    "</jats:p>"}


class Net:
    """The network: what each site answers, and what it was asked."""

    def __init__(self, **sites):
        self.sites = sites
        self.asked = []

    def __call__(self, url, headers):
        self.asked.append((url, headers))
        for name, answer in self.sites.items():
            if name in webqueue.host_of(url):
                if isinstance(answer, list):
                    answer = answer.pop(0)
                return answer if isinstance(answer, Answer) else Answer(
                    200, answer if isinstance(answer, str)
                    else json.dumps(answer))
        return Answer(404)

    def hosts(self):
        return [webqueue.host_of(url) for url, _headers in self.asked]


@pytest.fixture
def ask(tmp_path):
    def make(net, **more):
        waits = more.setdefault("waits", [])
        said = more.setdefault("said", [])
        return papersources.Sources(
            str(tmp_path / "kept"), said.append, net,
            webqueue.Pacer(0, sleep=waits.append))
    return make


class TestReading:
    def test_arxiv(self):
        paper, = papersources.parse_arxiv(_feed(_entry(
            "2101.00001", extra="<arxiv:doi>10.1234/Tide</arxiv:doi>")))
        assert paper.title == "Slow Tides"
        assert paper.creators == [Creator("Ilse", "van der Voss")]
        assert (paper.date, paper.version) == ("2021-07-05", 2)
        assert paper.doi == "10.48550/arXiv.2101.00001"
        assert paper.published_doi == "10.1234/tide"
        assert paper.fields["extra"] == "arXiv:2101.00001 [cs.LG]"

    def test_crossref(self):
        paper = papersources.parse_crossref(WORK)
        assert paper.title == "Slow Tides & Moons"
        assert paper.creators == [Creator("Ilse", "Voss"),
                                  Creator("", "Tide Group")]
        assert (paper.date, paper.doi) == ("2021-09", "10.1234/tide")
        assert paper.abstract == "We study."
        assert paper.fields["publicationTitle"] == "Journal of Tides"
        assert not paper.retracted

    def test_a_retraction_is_seen(self):
        assert papersources.parse_crossref(
            {**WORK, "updated-by": [{"type": "retraction"}]}).retracted

    def test_a_day_nobody_knew_is_left_out(self):
        assert papersources.parse_crossref(
            {**WORK, "issued": {"date-parts": [[1995, 1, 1]]}}).date == "1995"

    def test_old_proceedings_are_dated_by_their_name(self):
        assert papersources.parse_crossref({
            **WORK, "type": "proceedings-article", "issued": {
                "date-parts": [[None]]},
            "container-title": ["1995 Conference on Tides"]}).date == "1995"

    def test_names_in_capitals(self):
        paper = papersources.parse_crossref({**WORK, "author": [
            {"given": "I. J.", "family": "VOSS-TAM"}, {"name": "TIDE GROUP"}]})
        assert paper.creators == [Creator("I. J.", "Voss-Tam"),
                                  Creator("", "TIDE GROUP")]

    def test_the_repository_a_copy_is_in_is_not_the_venue(self):
        work = {"title": "Slow Tides", "type": "conference-paper",
                "primary_location": {"source": {
                    "display_name": "Tide Repository", "type": "repository"}}}
        assert "proceedingsTitle" not in papersources.parse_openalex(
            work).fields

    def test_openalex_calls_an_arxiv_doi_a_preprint(self):
        paper = papersources.parse_openalex({
            "title": "Slow Tides", "type": "conference-paper",
            "doi": "https://doi.org/10.48550/arxiv.2101.00001",
            "publication_date": "2021-07-05",
            "abstract_inverted_index": {"tides": [2], "We": [0], "like": [1]}})
        assert (paper.item_type, paper.arxiv) == ("preprint", "2101.00001")
        assert paper.abstract == "We like tides"

    def test_nonsense_is_no_paper(self):
        assert papersources.parse_arxiv("<html>busy</html") == []
        assert papersources.parse_crossref(None) is None
        assert papersources.parse_datacite({"attributes": {}}) is None
        assert papersources.parse_openalex({}) is None
        assert papersources.parse_scholar([]) is None


class TestAsking:
    def test_arxiv_is_asked_for_many_at_once(self, ask):
        net = Net(arxiv=_feed(_entry("2101.00001"), _entry("2101.00002")))
        sources = ask(net)
        sources.warm(["2101.00001", "2101.00002", "", "2101.00001"])
        assert sources.arxiv("2101.00001").arxiv == "2101.00001"
        assert sources.arxiv("2101.00002").arxiv == "2101.00002"
        assert len(net.asked) == 1

    def test_an_answer_is_kept_on_disk(self, ask):
        net = Net(crossref={"message": WORK})
        assert ask(net).doi("10.1234/tide").title == "Slow Tides & Moons"
        assert ask(net).doi("10.1234/tide").title == "Slow Tides & Moons"
        assert len(net.asked) == 1

    def test_a_doi_crossref_never_heard_of_is_datacites(self, ask):
        net = Net(datacite={"data": {"attributes": {
            "doi": "10.5555/tide", "titles": [{"title": "Slow Tides"}],
            "creators": [{"name": "Voss, Ilse"}], "publicationYear": 2021}}})
        paper = ask(net).doi("10.5555/tide")
        assert (paper.source, paper.creators) == ("DataCite",
                                                  [Creator("Ilse", "Voss")])

    def test_a_title_goes_first_to_whoever_is_free(self, ask):
        net = Net()
        sources = ask(net)
        waiting = {"crossref": 9.0, "openalex": 0.0, "arxiv": 5.0}
        sources.pacer.ready_in = lambda url: next(
            wait for name, wait in waiting.items() if name in url)
        assert sources.search("Slow Tides", [], lambda _one: True) is None
        assert net.hosts() == ["api.openalex.org", "export.arxiv.org",
                               "api.crossref.org"]

    def test_only_a_record_that_fits_is_taken(self, ask):
        net = Net(crossref={"message": {"items": [
            {**WORK, "title": ["Other"]}, WORK]}})
        found = ask(net).search("Slow Tides", [],
                                lambda one: one.title.startswith("Slow"))
        assert found.doi == "10.1234/tide"

    def test_of_two_that_fit_the_closer_title_is_taken(self, ask):
        net = Net(crossref={"message": {"items": [
            {**WORK, "DOI": "10.1234/a", "title": ["Moons: The Slow Tides"]},
            {**WORK, "DOI": "10.1234/b", "title": ["The Slow Tides: Moons"]}]}})
        found = ask(net).search("The slow tides: moons", [], lambda _one: True)
        assert found.doi == "10.1234/b"

    def test_a_site_asked_too_often_is_waited_for_once(self, ask):
        waits, said = [], []
        net = Net(crossref=[Answer(429, "", 7.0), {"message": WORK}])
        assert ask(net, waits=waits, said=said).doi("10.1234/tide")
        assert waits == [pytest.approx(7.0, abs=1)] and not said

    def test_nor_by_another_run_before_its_time(self, ask):
        said = []
        assert not ask(Net(crossref=Answer(429, "", 300.0))).doi("10.1234/a")
        net = Net(crossref={"message": WORK})
        assert not ask(net, said=said).doi("10.1234/b")
        assert "api.crossref.org" not in net.hosts()
        assert "fewer requests" in said[0]

    def test_and_then_left_alone(self, ask):
        said = []
        net = Net(crossref=Answer(429))
        sources = ask(net, said=said)
        assert sources.doi("10.1234/a") is None
        assert sources.doi("10.1234/b") is None
        assert net.hosts().count("api.crossref.org") == 2
        assert len(said) == 1 and "fewer requests" in said[0]

    def test_a_failure_is_not_kept_as_an_answer(self, ask):
        assert ask(Net(crossref=Answer(503))).doi("10.1234/tide") is None
        assert ask(Net(crossref={"message": WORK})).doi("10.1234/tide")

    def test_no_address_is_sent_unless_one_is_set(self, ask, monkeypatch):
        net = Net()
        ask(net).doi("10.1234/a")
        assert "mailto" not in net.asked[0][1]["User-Agent"]
        monkeypatch.setenv("paperContactEmail", "library@example.org")
        ask(net).doi("10.1234/b")
        assert "mailto:library@example.org" in net.asked[-1][1]["User-Agent"]

    def test_a_key_is_not_part_of_what_is_kept(self, ask, monkeypatch,
                                               tmp_path):
        monkeypatch.setenv("openAlexApiKey", "sesame")
        net = Net(openalex={"results": []})
        ask(net).search("Slow Tides", [], lambda _one: True)
        assert any("api_key=sesame" in url for url, _ in net.asked)
        for kept in (tmp_path / "kept").iterdir():
            assert "sesame" not in kept.name + kept.read_text()


class TestPublished:
    PREPRINT = Paper("Slow Tides & Moons", [Creator("Ilse", "Voss")], "2021",
                     "preprint", arxiv="2101.00001")

    def test_the_one_the_preprint_names(self, ask):
        preprint = Paper(**{**vars(self.PREPRINT),
                            "published_doi": "10.1234/tide"})
        found = ask(Net(crossref={"message": WORK})).published(preprint)
        assert found.item_type == "journalArticle"

    def test_one_of_the_same_title_and_author(self, ask):
        net = Net(crossref={"message": {"items": [WORK]}})
        assert ask(net).published(self.PREPRINT).doi == "10.1234/tide"

    def test_somebody_elses_of_that_title_is_not_it(self, ask):
        other = {**WORK, "author": [{"given": "Rui", "family": "Tam"}]}
        net = Net(crossref={"message": {"items": [other]}})
        assert ask(net).published(self.PREPRINT) is None
