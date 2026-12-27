"""The shared Opus target bitrates, one row per channel configuration.

It is a mapping.

Channel counts are strings, not numbers, and matched as text: a track reported
as "01" channels finds no row, and neither does one reported as "2.0". Reading
them as numbers would answer where a string lookup declines.
"""

__all__ = ["COLUMNS", "audio_bitrate"]

# A column with "-" in it means "leave this alone", not "zero".
_NOT_SET = "-"

COLUMNS = ("normal", "comment")

# channels -> (normal, comment), in kbit/s. 8 channels is the practical ceiling:
# ffmpeg's libopus wrapper rejects layouts above 7.1, so a row beyond 8 could
# never encode.
_TABLE = {
    "1": ("100", "55"),
    "2": ("120", "65"),
    "3": ("150", "85"),
    "4": ("185", "110"),
    "5": ("220", "130"),
    "6": ("250", "150"),
    "7": ("285", "175"),
    "8": ("320", "200"),
}

def audio_bitrate(channels: str, column: str) -> str | None:
    """The target bitrate for ``channels``, or None where there is none.

    None covers all three ways of having no answer - a channel count with no row,
    a column that is not one of :data:`COLUMNS`, and a row whose column is unset -
    because the callers read all three alike: as no answer, not as an error.
    """
    row = _TABLE.get(channels)
    if row is None or column not in COLUMNS:
        return None
    value = row[COLUMNS.index(column)]
    return None if value == _NOT_SET else value
