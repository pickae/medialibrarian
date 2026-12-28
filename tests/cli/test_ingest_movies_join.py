"""The join of a split film's parts: which files are the parts of one cut,
when they can be appended cleanly, what the joined film is checked against,
and what is kept and never overwritten.

mkvmerge and ffprobe are stubbed: each part is given a track layout, a length
and chapter starts, and the stubbed append writes the joined film the way
mkvmerge's append does - part 1's tracks, the lengths together, and each
part's chapters run on from the parts before it.
"""

import json
import os

import pytest

from medialib.cli import ingest_movies as im
from medialib.cli import ingest_movies_convert as convertphase
from medialib.cli import ingest_movies_join as joinphase
from medialib.lib import filmrecord

FILM = "The Lantern Keepers (2001)"

VIDEO = {"type": "video", "codec": "AVC/H.264/MPEG-4p10",
         "properties": {"codec_id": "V_MPEG4/ISO/AVC", "language": "und",
                        "pixel_dimensions": "1920x1080",
                        "default_duration": 41708332}}
AUDIO = {"type": "audio", "codec": "AC-3",
         "properties": {"codec_id": "A_AC3", "language": "eng",
                        "audio_channels": 6,
                        "audio_sampling_frequency": 48000}}
SUBTITLE = {"type": "subtitles", "codec": "HDMV PGS",
            "properties": {"codec_id": "S_HDMV/PGS", "language": "eng"}}


def _tracks(**video):
    picture = json.loads(json.dumps(VIDEO))
    picture["properties"].update(video)
    return [picture, AUDIO, SUBTITLE]


class TestJoinedStem:
    pytestmark = pytest.mark.pure

    @pytest.mark.parametrize("stem, expected", [
        (FILM + " Part1", (FILM, "part", 1)),
        (FILM + " cd2", (FILM, "cd", 2)),
        (FILM + " pt3", (FILM, "pt", 3)),
        (FILM + " - Part 2", (FILM, "part", 2)),
        (FILM + " {imdb-tt0000001} {edition-Long Cut} Part2",
         (FILM + " {imdb-tt0000001} {edition-Long Cut}", "part", 2)),
        (FILM + " [imdbid-tt0000001] - Long Cut - Part1",
         (FILM + " [imdbid-tt0000001] - Long Cut", "part", 1)),
        (FILM + " [imdbid-tt0000001] - Long Cut Part1",
         (FILM + " [imdbid-tt0000001] - Long Cut", "part", 1)),
    ])
    def test_a_part_joins_under_its_name_without_the_token(self, stem,
                                                           expected):
        assert joinphase.joined_stem(stem) == expected

    @pytest.mark.parametrize("stem", [FILM, FILM + " {edition-Long Cut}",
                                      "Part1"])
    def test_a_film_that_is_no_part_is_not_read_as_one(self, stem):
        assert joinphase.joined_stem(stem) == ("", "", 0)


class TestTrackDifference:
    pytestmark = pytest.mark.pure

    def test_the_same_layout_differs_in_nothing(self):
        layout = joinphase._layout({"tracks": _tracks()})
        assert joinphase._difference(layout, layout, 2) == ""

    def test_a_missing_track_is_named(self):
        first = joinphase._layout({"tracks": _tracks()})
        other = joinphase._layout({"tracks": _tracks()[:2]})
        assert joinphase._difference(first, other, 2) == \
            "part 2 has 2 tracks where part 1 has 3"

    def test_another_resolution_is_named(self):
        first = joinphase._layout({"tracks": _tracks()})
        other = joinphase._layout({"tracks": _tracks(
            pixel_dimensions="720x576")})
        assert joinphase._difference(first, other, 3) == (
            "track 1 of part 3 differs in its resolution "
            "(720x576, part 1 1920x1080)")

    def test_another_frame_rate_is_named(self):
        first = joinphase._layout({"tracks": _tracks()})
        other = joinphase._layout({"tracks": _tracks(
            default_duration=40000000)})
        assert "frame rate" in joinphase._difference(first, other, 2)

    def test_another_language_is_named(self):
        first = joinphase._layout({"tracks": _tracks()})
        tracks = json.loads(json.dumps(_tracks()))
        tracks[1]["properties"]["language"] = "fre"
        other = joinphase._layout({"tracks": tracks})
        assert joinphase._difference(first, other, 2) == (
            "track 2 of part 2 differs in its language (fre, part 1 eng)")


@pytest.fixture
def library(monkeypatch, tmp_path):
    """A film folder, stubbed probes and a stubbed mkvmerge append."""
    scratch = tmp_path / "scratch"
    root = tmp_path / "movies"
    folder = root / FILM
    folder.mkdir(parents=True)
    probes: dict = {}
    calls: list = []
    lines: list = []
    monkeypatch.delenv(joinphase.JOIN_VARIABLE, raising=False)
    monkeypatch.setattr(joinphase, "log", lines.append)

    def fresh_scratch(size, label, parent=""):
        path = scratch / ("%s%d" % (label, len(calls)))
        path.mkdir(parents=True)
        return str(path), 0, 0

    monkeypatch.setattr(joinphase.ramscratch, "ram_scratch_dir_for",
                        fresh_scratch)
    monkeypatch.setattr(joinphase.ramscratch, "add_exit_cleanup",
                        lambda paths: 0)
    monkeypatch.setattr(joinphase.ramscratch, "release_exit_cleanup",
                        lambda paths: 0)

    def output(argv, path):
        probe = probes.get(os.path.normcase(os.path.abspath(path)))
        if probe is None:
            return filmrecord.Answer(2, b"")
        if argv[0] == "mkvmerge":
            document = {"container": {"type": "Matroska", "properties": {
                "duration": int(probe["length"] * 1e9)}},
                "tracks": probe["tracks"]}
        else:
            document = {"chapters": [{"start_time": "%.6f" % start}
                                     for start in probe["chapters"]]}
        return filmrecord.Answer(0, json.dumps(document).encode())

    monkeypatch.setattr(joinphase.filmrecord, "output", output)
    monkeypatch.setattr(joinphase.filmrecord, "forget", lambda path: None)

    class Library:
        # How the stubbed append writes: "runs on" is mkvmerge's own append;
        # the other ways are what the checks have to catch.
        append = "runs on"

        def __init__(self):
            self.root = str(root)
            self.folder = str(folder)
            self.calls = calls
            self.lines = lines
            self.probes = probes

        def part(self, name, length=3000.0, chapters=(0.0, 600.0),
                 tracks=None):
            path = os.path.join(self.folder, name)
            with open(path, "wb") as handle:
                handle.write(im.MATROSKA_MAGIC + name.encode())
            self.describe(path, length, chapters, tracks)
            return path

        def describe(self, path, length, chapters, tracks=None):
            probes[os.path.normcase(os.path.abspath(path))] = {
                "length": length, "chapters": list(chapters),
                "tracks": tracks if tracks is not None else _tracks()}

        def names(self):
            return sorted(os.listdir(self.folder))

        def run(self):
            return joinphase.join_split_films(self.root)

        def warnings(self):
            return [line for line in lines if line.startswith("WARNING")]

    state = Library()

    def fake_run(argv):
        calls.append(argv)
        output_path = argv[argv.index("-o") + 1]
        parts = [argv[argv.index("-o") + 2]] + [
            argv[index + 1] for index, word in enumerate(argv)
            if word == "+"]
        described = [probes[os.path.normcase(os.path.abspath(path))]
                     for path in parts]
        chapters = []
        offset = 0.0
        for probe in described:
            shift = offset if state.append == "runs on" else 0.0
            chapters.extend(start + shift for start in probe["chapters"])
            offset += probe["length"]
        length = offset + (600.0 if state.append == "too long" else 0.0)
        with open(output_path, "wb") as handle:
            handle.write(im.MATROSKA_MAGIC + b"joined")
        state.describe(output_path, length, chapters, described[0]["tracks"])
        return 0

    monkeypatch.setattr(im, "_run", fake_run)

    def follow(source, destination, log=None):
        # The probes follow the file, the way a film's record would.
        if os.path.lexists(destination):
            return False
        os.rename(source, destination)
        key = os.path.normcase(os.path.abspath(source))
        if key in probes:
            probes[os.path.normcase(os.path.abspath(destination))] = \
                probes.pop(key)
        return True

    monkeypatch.setattr(joinphase.safety, "safe_rename", follow)
    return state


@pytest.mark.stubbed
class TestJoining:
    def test_two_parts_are_joined_into_the_film(self, library):
        first = library.part(FILM + " Part1.mkv")
        second = library.part(FILM + " Part2.mkv")
        assert library.run() == 1
        assert library.calls == [["mkvmerge", "-q", "-o", library.calls[0][3],
                                  first, "+", second]]
        assert library.names() == [FILM + " Part1 - old.mkv",
                                   FILM + " Part2 - old.mkv",
                                   FILM + ".mkv"]
        assert library.warnings() == []

    def test_three_parts_are_joined_in_their_order(self, library):
        third = library.part(FILM + " cd3.mkv", length=1000.0)
        first = library.part(FILM + " cd1.mkv")
        second = library.part(FILM + " cd2.mkv")
        assert library.run() == 1
        argv = library.calls[0]
        assert argv[4:] == [first, "+", second, "+", third]
        assert FILM + ".mkv" in library.names()
        assert sum(name.endswith(" - old.mkv")
                   for name in library.names()) == 3

    def test_the_joined_film_s_chapters_run_on(self, library):
        library.part(FILM + " Part1.mkv", length=3000.0,
                     chapters=(0.0, 1500.0))
        library.part(FILM + " Part2.mkv", length=2000.0,
                     chapters=(0.0, 900.0))
        library.run()
        joined = library.probes[os.path.normcase(os.path.abspath(
            os.path.join(library.folder, FILM + ".mkv")))]
        assert joined["chapters"] == [0.0, 1500.0, 3000.0, 3900.0]
        assert joined["length"] == 5000.0

    def test_an_edition_s_parts_join_under_the_edition(self, library):
        library.part(FILM + ".mkv")
        library.part(FILM + " {edition-Long Cut} Part1.mkv")
        library.part(FILM + " {edition-Long Cut} Part2.mkv")
        assert library.run() == 1
        assert FILM + " {edition-Long Cut}.mkv" in library.names()
        assert FILM + ".mkv" in library.names()

    def test_a_rerun_over_a_joined_film_does_nothing(self, library):
        library.part(FILM + " Part1.mkv")
        library.part(FILM + " Part2.mkv")
        library.run()
        before = library.names()
        library.calls.clear()
        library.lines.clear()
        assert library.run() == 0
        assert library.calls == []
        assert library.names() == before
        assert library.warnings() == []

    def test_the_kept_parts_are_not_the_joined_film_s_original(self, library):
        """Or the improve remux would take the joined film for one it has
        already improved, and never improve it."""
        library.part(FILM + " Part1.mkv")
        library.part(FILM + " Part2.mkv")
        library.run()
        joined = os.path.join(library.folder, FILM + ".mkv")
        assert convertphase.kept_original(joined) == ""

    def test_a_lone_part_is_left_as_it_is(self, library):
        library.part(FILM + " Part1.mkv")
        assert library.run() == 0
        assert library.calls == []
        assert library.warnings() == []

    def test_it_is_off_when_the_setting_says_so(self, library, monkeypatch):
        monkeypatch.setenv(joinphase.JOIN_VARIABLE, "off")
        library.part(FILM + " Part1.mkv")
        library.part(FILM + " Part2.mkv")
        assert library.run() == 0
        assert library.calls == []
        # Turned off is left out, which only -v names.
        assert not any("joining" in line for line in library.lines)

    def test_under_v_the_setting_is_named(self, library, monkeypatch):
        monkeypatch.setenv(joinphase.JOIN_VARIABLE, "off")
        monkeypatch.setenv("LOG_VERBOSITY", "verbose")
        library.part(FILM + " Part1.mkv")
        library.part(FILM + " Part2.mkv")
        assert library.run() == 0
        assert any("joining split films' parts - OMITTED (joinFilmParts=off)"
                   in line for line in library.lines)

    def test_nothing_to_join_is_said_so(self, library):
        library.part(FILM + " Part1.mkv")
        assert library.run() == 0
        assert "Phase: joining split films' parts - nothing to do" \
            in library.lines


@pytest.mark.stubbed
class TestLeftStacked:
    def test_a_mismatched_pair_is_left_stacked_with_a_warning(self, library):
        library.part(FILM + " Part1.mkv")
        library.part(FILM + " Part2.mkv",
                     tracks=_tracks(pixel_dimensions="720x576"))
        before = library.names()
        assert library.run() == 0
        assert library.calls == []
        assert library.names() == before
        assert library.warnings() == [
            "WARNING: track 1 of part 2 differs in its resolution (720x576, "
            "part 1 1920x1080), its 2 parts left stacked: ./%s/%s.mkv"
            % (FILM, FILM)]

    def test_a_missing_part_leaves_the_rest_stacked(self, library):
        library.part(FILM + " Part1.mkv")
        library.part(FILM + " Part3.mkv")
        assert library.run() == 0
        assert library.calls == []
        assert ["part 2 is missing" in line
                for line in library.warnings()] == [True]

    def test_a_film_already_under_the_joined_name_is_not_overwritten(
            self, library):
        library.part(FILM + ".mkv")
        library.part(FILM + " Part1.mkv")
        library.part(FILM + " Part2.mkv")
        before = library.names()
        assert library.run() == 0
        assert library.calls == []
        assert library.names() == before
        assert "is already there" in library.warnings()[0]

    def test_a_part_s_kept_name_taken_is_not_overwritten(self, library):
        library.part(FILM + " Part1.mkv")
        library.part(FILM + " Part1 - old.mkv")
        library.part(FILM + " Part2.mkv")
        assert library.run() == 0
        assert library.calls == []

    def test_chapters_that_do_not_run_on_throw_the_join_away(self, library):
        library.append = "restarts"
        library.part(FILM + " Part1.mkv")
        library.part(FILM + " Part2.mkv")
        before = library.names()
        assert library.run() == 0
        assert library.names() == before
        assert "chapter 3 of the joined film" in library.warnings()[0]

    def test_a_joined_film_of_the_wrong_length_is_thrown_away(self, library):
        library.append = "too long"
        library.part(FILM + " Part1.mkv")
        library.part(FILM + " Part2.mkv")
        before = library.names()
        assert library.run() == 0
        assert library.names() == before
        assert "runs 6600.0 s where the parts run 6000.0 s" in \
            library.warnings()[0]

    def test_a_failed_append_leaves_the_parts(self, library, monkeypatch):
        library.part(FILM + " Part1.mkv")
        library.part(FILM + " Part2.mkv")
        monkeypatch.setattr(im, "_run", lambda argv: 2)
        before = library.names()
        assert library.run() == 0
        assert library.names() == before
        assert "mkvmerge could not append them" in library.warnings()[0]
