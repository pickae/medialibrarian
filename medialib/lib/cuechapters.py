"""cue-to-chapters's library half: a cue sheet read as chapters.

The two time formats are what this is about. A cue sheet counts in CD FRAMES -
75 to the second, because the format inherits the disc's sector clock - and a
chapter file counts in H:MM:SS.mmm. Flat milliseconds are what the two are
carried between, and every constant here is one of the factors that gets them
there and back.
"""

from medialib.lib import aicuetitles
from medialib.lib.cleannamesindividually import clean_names_individually

MS_PER_SECOND = 1000
SECONDS_PER_MINUTE = 60
MS_PER_MINUTE = 60000
MS_PER_HOUR = 3600000

# A cue sheet's third INDEX field is FRAMES rather than hundredths: 75 per
# second, one frame = 1/75 s = 13.33 ms, and the field runs 00..74.
CUE_FRAMES_PER_SECOND = 75

# One chapter is a CHAPTERnn= line plus its CHAPTERnnNAME= line.
LINES_PER_CHAPTER = 2


def time_row(number: int, length: int) -> str:
    """The "CHAPTER01=00:00:00.000" row for a chapter at <length> ms."""
    hours = length // MS_PER_HOUR
    minutes = length % MS_PER_HOUR // MS_PER_MINUTE
    seconds = length % MS_PER_HOUR % MS_PER_MINUTE // MS_PER_SECOND
    milliseconds = length % MS_PER_HOUR % MS_PER_MINUTE % MS_PER_SECOND
    return "CHAPTER%02d=%02d:%02d:%02d.%03d" % (number, hours, minutes, seconds,
                                                milliseconds)


def name_row(number: int, name: str) -> str:
    """The "CHAPTER01NAME=Intro" row."""
    return "CHAPTER%02dNAME=%s" % (number, name)


def time_from_cue_string(text: str) -> int:
    """A cue "MM:SS:FF" time as flat milliseconds.

    The input is the tail of an INDEX line, so it arrives with whatever came
    along in front of the time; whitespace is collapsed and everything up to the
    first space is dropped, which is what leaves the time field alone.
    """
    formatted = text.replace("\r", "")
    formatted = " ".join(formatted.split())
    # Everything up to the FIRST space, when there is one. A tail that is all
    # time and no prefix - which is what a >99-minute field leaves once the ten
    # characters are taken - has none, and such a string is left alone rather
    # than emptied.
    head, space, tail = formatted.partition(" ")
    formatted = tail if space else head

    if formatted in ("00:00:00", "0:00:00", "0:0:00"):
        return 0

    minutes = formatted.rpartition(":")[0].rpartition(":")[0]
    seconds = formatted.partition(":")[2].rpartition(":")[0]
    frames = formatted.partition(":")[2].partition(":")[2]

    # The frames are worth frames * 1000 / 75, rounded to the nearest
    # millisecond. Integer arithmetic rounds by adding half a divisor to the
    # numerator first, which is what the 37 is: 75/2 truncated. Exact rather than
    # approximate here, because (f * 1000) mod 75 is always 0, 25 or 50 for f in
    # 0..74, so it can never land in the gap where a truncated half and a real
    # 37.5 would disagree.
    half_frame = CUE_FRAMES_PER_SECOND // 2
    return (int(minutes, 10) * SECONDS_PER_MINUTE * MS_PER_SECOND
            + int(seconds, 10) * MS_PER_SECOND
            + (int(frames, 10) * MS_PER_SECOND + half_frame)
            // CUE_FRAMES_PER_SECOND)


def _index_time(line: str) -> int:
    """An "INDEX 01 MM:SS:FF" line's time as flat milliseconds. The minutes are
    as many digits as the file is long: 15965 for one of 266 hours."""
    return time_from_cue_string(line.split()[-1])


def decode_cue(raw: bytes) -> str:
    """A cue sheet's text, whichever encoding the ripper wrote it in.

    UTF-8 (with or without a BOM) when the bytes are valid UTF-8, and
    Windows-1252 otherwise - what EAC and most Windows rippers write - so a
    curly quote, an en dash or an umlaut in a title arrives as that character
    and not as an undecodable byte that no chapter file can hold. The few bytes
    Windows-1252 leaves undefined fall back to Latin-1, which defines them all.
    """
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def _lines(cue_file: str) -> list[str]:
    """The cue's lines, carriage returns dropped and leading space stripped."""
    with open(cue_file, "rb") as handle:
        text = decode_cue(handle.read())
    return [line.replace("\r", "").lstrip() for line in text.split("\n")]


def _describes_one_file(lines: list[str]) -> bool:
    """Whether this cue's audio tracks all start in ONE audio file.

    An INDEX counts from the start of the FILE it follows, and a sheet does not
    say how long its files are. One that lists several - a FILE per track, or a
    FILE per disc or record side with several tracks each - therefore carries no
    positions in a joined file, and no chapters are better than wrong ones.

    A file counts where an audio track's INDEX 01 is in it, so a data track's
    file does not, and a FILE line between a track's two indexes does. The same
    name given again is the same file.
    """
    audio_files = set()
    current_file = ""
    in_audio_track = False

    for line in lines:
        if line.startswith("FILE "):
            current_file = line.rstrip()
        elif line.startswith("TRACK "):
            in_audio_track = "AUDIO" in line
        elif line.startswith("INDEX 01") and in_audio_track:
            audio_files.add(current_file)

    return len(audio_files) <= 1


def chapters_from_cue(cue_file: str) -> list[str]:
    """The OGM chapter lines a cue sheet describes.

    Empty for a cue that describes no chapters of one joined file. Everything is
    gated on being inside an AUDIO track, so a data track's title - and the
    album header TITLE that precedes the first TRACK - never becomes a chapter.

    The first audio track's chapter starts at 0 even where its INDEX 01 is
    later, so that the chapters cover the file from its start: what comes before
    that index is the track's own lead-in.
    """
    lines = _lines(cue_file)
    if not _describes_one_file(lines):
        return []

    entries: list[tuple[int, str]] = []
    audio_tracks = 0
    start_time: int | None = None
    title: str | None = None
    album_title = ""
    in_audio_track = False

    for line in lines:
        if line.startswith("TRACK "):
            in_audio_track = "AUDIO" in line
            audio_tracks += in_audio_track
            # A title and a time belong to the track they are listed under.
            title = None
            start_time = 0 if audio_tracks == 1 else None
            continue
        if not in_audio_track:
            if not album_title and audio_tracks == 0 and line.startswith("TITLE "):
                album_title = line[len("TITLE "):].strip().strip('"')
            continue

        if line.startswith("TITLE "):
            title = line[len("TITLE "):]
        elif "INDEX 01" in line and audio_tracks > 1:
            # Only the first track can start at 0; a later one there has no
            # position of its own.
            start_time = _index_time(line) or None

        if title is not None and start_time is not None:
            entries.append((start_time, clean_names_individually(title)[1]))
            title = start_time = None

    if not entries:
        return []
    titles = aicuetitles.tidy_titles([t for _ms, t in entries],
                                     album=album_title)
    chapters: list[str] = []
    for counter, ((ms, _orig), clean_title) in enumerate(
            zip(entries, titles, strict=True), 1):
        chapters.append(time_row(counter, ms))
        chapters.append(name_row(counter, clean_title))

    return chapters


def write_chapters_from_cue(cue_file: str, chapter_file: str) -> None:
    """The chapter list, in the OGM layout mkvmerge is given. A cue that
    describes no chapters leaves the file empty rather than absent, because the
    caller's next step is to read it."""
    chapters = chapters_from_cue(cue_file)
    with open(chapter_file, "w", encoding="utf-8",
              errors="surrogateescape") as handle:
        if chapters:
            handle.write("\n".join(chapters) + "\n")
