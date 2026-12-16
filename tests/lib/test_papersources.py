"""The catalogues a paper is looked up in - medialib.lib.papersources, with the
network stood in for."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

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
        assert papersources.parse_epmc({}) is None
        assert papersources.parse_openalex({}) is None
        assert papersources.parse_scholar([]) is None

    def test_crossref_and_openalex_tags(self):
        cr = papersources.parse_crossref({
            **WORK,
            "subject": ["Oceanography", "Geophysics", "Oceanography",
                        "Physics", "Fluid Dynamics", "Climate", "Extra"],
        })
        assert cr.tags == ["Oceanography", "Geophysics", "Physics",
                           "Fluid Dynamics", "Climate"]

        oa_topics = papersources.parse_openalex({
            "title": "Slow Tides",
            "topics": [
                {"display_name": "Tides"},
                {"display_name": ""},
                {},
                {"display_name": "Oceanography"},
                {"display_name": "Tides"},
                {"display_name": "Geophysics"},
                {"display_name": "Waves"},
                {"display_name": "Climate"},
                {"display_name": "Ignored"},
            ],
        })
        assert oa_topics.tags == ["Tides", "Oceanography", "Geophysics",
                                  "Waves", "Climate"]

        oa_concepts = papersources.parse_openalex({
            "title": "Slow Tides",
            "concepts": [{"display_name": "Physics"},
                         {"display_name": "Astronomy"}],
        })
        assert oa_concepts.tags == ["Physics", "Astronomy"]

    def test_epmc(self):
        paper = papersources.parse_epmc({
            "title": "Slow <i>Tides</i>",
            "authorList": {"author": [
                {"firstName": "Ilse", "lastName": "Voss"},
                {"collectiveName": "Tide Consortium"},
                {"fullName": "Rui Tam"},
            ]},
            "firstPublicationDate": "2022-03-14",
            "doi": "10.1234/TIDE",
            "journalTitle": "Journal of Tides",
            "pubType": "journal article",
            "abstractText": "<p>We study tides.</p>",
            "pageInfo": "10-20",
            "journalVolume": "4",
            "issue": "2",
            "pmid": "34567890",
            "pmcid": "PMC123456",
        })
        assert paper.title == "Slow Tides"
        assert paper.creators == [Creator("Ilse", "Voss"),
                                  Creator("", "Tide Consortium"),
                                  Creator("Rui", "Tam")]
        assert (paper.date, paper.doi, paper.source) == (
            "2022-03-14", "10.1234/tide", "Europe PMC")
        assert paper.abstract == "We study tides."
        assert paper.fields["publicationTitle"] == "Journal of Tides"
        assert paper.fields["volume"] == "4"
        assert paper.fields["issue"] == "2"
        assert paper.fields["pages"] == "10-20"
        assert paper.fields["extra"] == "PMID: 34567890\nPMCID: PMC123456"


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


class TestHttpHelpers:
    def test_http_get_ok_http_error_and_url_error(self, monkeypatch):
        class FakeResp:
            status = 200
            headers = {"Retry-After": "12"}

            def read(self):
                return b"hello world"

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        monkeypatch.setattr(urllib.request, "urlopen",
                            lambda req, timeout=None: FakeResp())
        ans = papersources._http_get("https://example.org", {"User-Agent": "x"})
        assert ans == Answer(200, "hello world", 12.0)

        def raise_http(req, timeout=None):
            raise urllib.error.HTTPError(
                req.full_url, 429, "Too Many Requests",
                {"Retry-After": "30"}, io.BytesIO(b"slow down"))

        monkeypatch.setattr(urllib.request, "urlopen", raise_http)
        ans = papersources._http_get("https://example.org", {})
        assert ans == Answer(429, "slow down", 30.0)

        def raise_url(req, timeout=None):
            raise urllib.error.URLError("offline")

        monkeypatch.setattr(urllib.request, "urlopen", raise_url)
        assert papersources._http_get("https://example.org", {}) == Answer(0)

    def test_http_download_streams_chunks_and_handles_errors(
            self, monkeypatch, tmp_path):
        class FakeStream:
            status = 200
            headers = {}

            def __init__(self):
                self._chunks = [b"%PDF-1.7\n", b"body bytes", b""]

            def read(self, _size=-1):
                return self._chunks.pop(0)

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        dest = tmp_path / "out.pdf"
        monkeypatch.setattr(urllib.request, "urlopen",
                            lambda req, timeout=None: FakeStream())
        ans = papersources._http_download(
            "https://example.org/a.pdf", {}, str(dest))
        assert ans == Answer(200, "", 0.0)
        assert dest.read_bytes() == b"%PDF-1.7\nbody bytes"

        def raise_http(req, timeout=None):
            raise urllib.error.HTTPError(
                req.full_url, 404, "Not Found", {}, io.BytesIO(b""))

        monkeypatch.setattr(urllib.request, "urlopen", raise_http)
        assert papersources._http_download(
            "https://example.org/missing.pdf", {}, str(dest)) == Answer(404)


class TestUnpaywallAndEpmc:
    def test_unpaywall_requires_contact_email(self, ask, monkeypatch):
        net = Net(unpaywall={
            "best_oa_location": {"url_for_pdf": "https://oa.org/best.pdf"},
            "oa_locations": [
                {"url_for_pdf": "https://oa.org/best.pdf"},
                {"url_for_pdf": "https://oa.org/alt.pdf"},
                {"url_for_pdf": None},
            ],
        })
        assert ask(net).unpaywall_pdf_urls("10.1234/tide") == ()
        assert net.asked == []

        monkeypatch.setenv("paperContactEmail", "reader@example.org")
        urls = ask(net).unpaywall_pdf_urls("10.1234/tide")
        assert urls == ("https://oa.org/best.pdf", "https://oa.org/alt.pdf")
        assert "email=reader%40example.org" in net.asked[0][0]

    def test_pmid_lookup_via_epmc(self, ask):
        epmc_body = {"resultList": {"result": [{
            "title": "Slow Tides",
            "authorList": {"author": [{"firstName": "Ilse", "lastName": "Voss"}]},
            "pubYear": "2021",
            "pmid": "12345678",
            "journalTitle": "Journal of Tides",
        }]}}
        net = Net(ebi=epmc_body)
        sources = ask(net)
        paper = sources.pmid("PMID: 12345678")
        assert paper is not None
        assert paper.title == "Slow Tides"
        assert paper.source == "Europe PMC"
        assert "EXT_ID%3A12345678+AND+SRC%3AMED" in net.asked[0][0]
        assert sources.pmid("not-a-pmid") is None

    def test_oa_pdf_urls_orders_arxiv_openalex_unpaywall(self, ask,
                                                         monkeypatch):
        monkeypatch.setenv("paperContactEmail", "reader@example.org")
        net = Net(
            openalex={"results": [{
                "best_oa_location": {"pdf_url": "https://oa.org/from-oa.pdf"},
                "locations": [
                    {"pdf_url": "https://arxiv.org/pdf/2101.00001.pdf"},
                    {"pdf_url": "https://oa.org/alt-oa.pdf"},
                ],
            }]},
            unpaywall={
                "best_oa_location": {"url_for_pdf": "https://oa.org/from-oa.pdf"},
                "oa_locations": [
                    {"url_for_pdf": "https://upw.org/paper.pdf"},
                ],
            },
        )
        paper = Paper("Slow Tides", [Creator("Ilse", "Voss")], "2021",
                      doi="10.1234/tide", arxiv="2101.00001")
        urls = ask(net).oa_pdf_urls(paper)
        assert urls == (
            "https://arxiv.org/pdf/2101.00001.pdf",
            "https://oa.org/from-oa.pdf",
            "https://oa.org/alt-oa.pdf",
            "https://upw.org/paper.pdf",
        )
