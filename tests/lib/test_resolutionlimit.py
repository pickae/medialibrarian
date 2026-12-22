"""What -m limits to, in pixels or in dpi - medialib.lib.resolutionlimit."""

from __future__ import annotations

import pytest

from medialib.lib import settings
from medialib.lib.resolutionlimit import (
    NONE,
    PATTERN,
    Limit,
    asked,
    believed_dpi,
    parse,
)

pytestmark = pytest.mark.pure


@pytest.mark.parametrize("value,limit", [
    ("2960", Limit(2960)), ("2960h", Limit(2960)), ("2000w", Limit(width=2000)),
    ("300dpi", Limit(dpi=300)), ("300DPI", Limit(dpi=300)), ("none", NONE),
    ("", NONE), ("0", NONE), ("300 dpi", NONE), ("-5", NONE), ("w", NONE)])
def test_what_a_value_names(value, limit):
    assert parse(value) == limit
    assert parse(str(limit)) == limit
    assert bool(limit) == (limit != NONE)


def test_the_resolution_a_page_may_have():
    assert Limit(2960).dpi_on(500, 720) == 296
    assert Limit(width=2000).dpi_on(500, 720) == 288
    assert Limit(dpi=300).dpi_on(500, 720) == 300


def test_a_scan_that_is_all_but_at_the_resolution_is_within_it():
    assert Limit(dpi=300).share(300.2, 595, 842) == 1
    assert Limit(dpi=300).share(600, 595, 842) == 0.5
    # A height is one that nothing exceeds.
    assert Limit(720).share(72.1, 720, 720) < 1


class TestAsked:
    """The option first, then the setting, then the shipped setting."""

    @pytest.mark.parametrize("option,setting,limit", [
        ("", "", Limit(2960)), ("", "2000w", Limit(width=2000)),
        ("", "200dpi", Limit(dpi=200)), ("", "none", NONE),
        ("300dpi", "2000w", Limit(dpi=300)), ("none", "2000w", NONE)])
    def test_whichever_side_it_names(self, monkeypatch, option, setting, limit):
        monkeypatch.setenv("comicMaxResolution", setting)
        assert asked(option, "comicMaxResolution") == limit

    def test_a_setting_that_names_none_is_said(self, monkeypatch, capsys):
        monkeypatch.setenv("comicMaxResolution", "tall")
        assert asked("", "comicMaxResolution") == Limit(2960)
        assert "comicMaxResolution" in capsys.readouterr().err

    def test_what_is_shipped(self):
        shipped = settings.shipped()
        assert shipped["comicMaxResolution"] == "2960h"
        assert shipped["documentMaxResolution"] == "300dpi"
        assert "imageMaxResolution" not in shipped
        assert PATTERN.fullmatch(shipped["comicMaxResolution"])


@pytest.mark.parametrize("stated", ["72", "96", "96.012"])
def test_a_screen_s_resolution_is_not_the_paper_s(stated):
    assert believed_dpi(1654, 2339, stated, stated, "PixelsPerInch") \
        == pytest.approx(2339 / 11.69)
