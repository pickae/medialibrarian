"""Whether a four-digit number in a name can be the year a work came out.

A release writes its year bare - "Show.2005.S01" - and a title may end on a
number that only looks like one - "Show.2099.S01". The name alone cannot tell
the two apart. The calendar rules out the years that cannot be a release
year, and a catalogue settles the rest: :func:`readings` lists what to ask it,
in the order to ask.
"""

from __future__ import annotations

import datetime

__all__ = ["EARLIEST", "plausible", "as_read", "readings"]

# The oldest surviving film. Nothing a catalogue dates is older.
EARLIEST = 1888

# How far ahead of this year a work can be dated: next year's announced
# releases are already catalogued.
AHEAD = 1


def plausible(year: str, today: datetime.date | None = None) -> bool:
    """Whether ``year`` can be the year a work came out: four digits, no
    earlier than the first film and no later than next year."""
    if len(year) != 4 or not year.isdigit():
        return False
    latest = (today or datetime.date.today()).year + AHEAD
    return EARLIEST <= int(year) <= latest


def _joined(title: str, number: str) -> str:
    return ("%s %s" % (title, number)).strip()


def as_read(title: str, year: str,
            today: datetime.date | None = None) -> tuple[str, str]:
    """``(title, year)`` with a year that cannot be one put back at the end of
    the title it was cut from: "Show" of 2099 is the show "Show 2099"."""
    if year and not plausible(year, today):
        return _joined(title, year), ""
    return title, year


def readings(title: str, year: str,
             today: datetime.date | None = None) -> list[tuple[str, str]]:
    """Every ``(title, year)`` a name read as ``title`` and ``year`` may mean,
    the likeliest first.

    With a plausible year: the year as read; then the number as the end of the
    title ("Show 2019", undated); then the title with the year given up on,
    for a release that wrote the wrong one. With an implausible year, only the
    number as part of the title. With no year, the title alone.
    """
    title, year = as_read(title, year, today)
    if not year:
        return [(title, "")]
    return [(title, year), (_joined(title, year), ""), (title, "")]
