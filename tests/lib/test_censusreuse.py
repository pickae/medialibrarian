"""Which rows of an earlier census still hold."""

from __future__ import annotations

import pytest

from medialib.lib import census, censusreuse

pytestmark = pytest.mark.fs


@pytest.fixture
def song(tmp_path):
    path = tmp_path / 'a "b", c.mp3'
    path.write_text("12345")
    return str(path)


def _row(path, size="5", adequacy="", duration="1.000"):
    return [path, size, duration, "128000", adequacy, "2", "mp3", "1"]


def _report(tmp_path, content, *rows, separator=",", header=None):
    report = tmp_path / ("%sLib.csv" % content)
    lines = [header or census.columns(content, separator)]
    lines += [census.join(row, separator) for row in rows]
    report.write_text("".join(line + "\n" for line in lines))
    return str(report)


def _reuse(path, reports, separator=",", adequacy=False):
    rows = censusreuse.earlier_rows(reports, separator)
    return censusreuse.reusable_row(path, rows, separator, adequacy)


@pytest.mark.parametrize("separator", [",", "\t"])
def test_an_unchanged_file_gets_the_very_row_it_had(tmp_path, song, separator):
    report = _report(tmp_path, "audio", _row(song), separator=separator)
    assert _reuse(song, {"audio": report}, separator) == (
        "audio", census.join(_row(song), separator))


@pytest.mark.parametrize("row", [{"size": "6"}, {"duration": ""}])
def test_another_size_or_a_gap_is_read_again(tmp_path, song, row):
    report = _report(tmp_path, "audio", _row(song, **row))
    assert _reuse(song, {"audio": report}) is None


def test_the_verdict_is_kept_only_by_a_run_that_asks_for_one(tmp_path, song):
    judged = {"audio": _report(tmp_path, "audio", _row(song, adequacy="starved"))}
    assert _reuse(song, judged, adequacy=True)[1] == census.join(
        _row(song, adequacy="starved"))
    assert _reuse(song, judged)[1] == census.join(_row(song))
    unjudged = {"audio": _report(tmp_path, "audio", _row(song))}
    assert _reuse(song, unjudged, adequacy=True) is None


def test_a_report_with_other_columns_is_not_used(tmp_path, song, capsys):
    report = _report(tmp_path, "audio", _row(song), header="path,sizeBytes")
    assert _reuse(song, {"audio": report}) is None
    assert "does not have the columns" in capsys.readouterr().err


def test_a_file_that_belongs_in_another_report_is_read_again(tmp_path, song):
    row = [song, "5", "", "10x10", "jpeg"]
    assert _reuse(song, {"images": _report(tmp_path, "images", row)}) is None


class TestPdf:
    """Which report a PDF is in is the earlier census's answer, unless two
    reports both claim it."""

    @pytest.fixture
    def pdf(self, tmp_path):
        path = tmp_path / "a.pdf"
        path.write_text("12345")
        return str(path)

    def test_its_type_comes_from_the_report(self, tmp_path, pdf):
        row = [pdf, "5", "3", "10x10", "pdf", "jpeg", "300"]
        found = _reuse(pdf, {"comics": _report(tmp_path, "comics", row)})
        assert found == ("comics", census.join(row))

    def test_a_book_without_its_page_count_is_read_again(self, tmp_path, pdf):
        report = _report(tmp_path, "books", [pdf, "5", "", "10", "50"])
        assert _reuse(pdf, {"books": report}) is None

    def test_two_reports_claiming_it_settle_nothing(self, tmp_path, pdf):
        reports = {
            "books": _report(tmp_path, "books", [pdf, "5", "3", "10", "50"]),
            "comics": _report(tmp_path, "comics",
                              [pdf, "5", "3", "10x10", "pdf", "jpeg", "300"])}
        assert _reuse(pdf, reports) is None
