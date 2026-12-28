"""What is kept of a half-encoded film, and the folder it is kept in."""

from __future__ import annotations

import json
import os

import pytest

from medialib.lib import encoderesume as er
from medialib.lib.encoderesume import Part, Source, State

pytestmark = pytest.mark.pure

FILM = [at / 25 for at in range(1000)]


def _near(at):
    """The film's frames from three seconds before ``at`` to the second one after it."""
    return [time for time in FILM if at - 3 <= time <= at + 0.09]


def _state(*parts, **more):
    return State(source=Source("film.mkv", 7, 8, 40.0), options={"-p": "av1BluRay"},
                 args="-c:v x", profile="av1BluRay", end="40", parts=list(parts), **more)


class TestWhatAStoppedEncodeHolds:

    def test_the_last_packet_may_be_cut_off(self):
        assert er.kept_packets([0, 1, 2, 3]) == 3

    def test_a_frame_stored_ahead_of_others_ends_it(self):
        # 6 is stored first of the group it closes, and 5 was never written.
        assert er.kept_packets([0, 2, 1, 6, 4]) == 3

    def test_nothing_after_a_hole_counts(self):
        assert er.kept_packets([0, 1, 2, 4, 5, 6], before=3) == 3

    def test_none_and_one(self):
        assert er.kept_packets([]) == er.kept_packets([0]) == 0


class TestThePartCutInTwo:
    PART = Part("9.98", 10.0, 19.96, False, "-args")

    def _split(self, times, part=PART, zero=9.98):
        return er.split(part, zero, times, _near)

    def test_the_rest_begins_at_the_next_frame(self):
        done, rest = self._split([0.02 + at / 25 for at in range(101)])
        assert (done.first, done.last, done.frames) == (10.0, 13.96, 100)
        assert (rest.first, rest.last, rest.args) == (14.0, 19.96, "-args")
        assert 13.96 < float(rest.cut) < 14.0
        assert not done.final and not rest.final and not rest.file

    def test_it_ends_ahead_of_a_frame_the_encoder_left_out(self):
        times = [0.02 + at / 25 for at in range(101) if at not in (97, 99)]
        done, rest = self._split(times)
        assert (done.last, done.frames, rest.first) == (13.84, 97, 13.88)

    def test_a_frame_missing_long_before_is_the_sources_own(self):
        times = [0.02 + at / 25 for at in range(101) if at != 5]
        assert self._split(times)[0].frames == 99

    def test_reordered_frames_end_with_their_group(self):
        times = [0.02 + at / 25 for at in range(100)]
        times += [0.02 + at / 25 for at in (104, 102, 101)]
        done, rest = self._split(times)
        assert (done.frames, rest.first) == (100, 14.0)

    def test_the_whole_part_leaves_no_rest(self):
        # The next part's first frame is there too, for the last packet to be it.
        done, rest = self._split([0.02 + at / 25 for at in range(251)])
        assert rest is None and done.last == 19.96

    def test_the_last_part_goes_on_to_the_end(self):
        done, rest = self._split([0.02 + at / 25 for at in range(101)],
                                 Part("9.98", 10.0, None, True))
        assert rest.final and rest.last is None and not done.final

    @pytest.mark.parametrize("times", [[], [0.02, 0.06, 0.1],
                                       [0.05 + at for at in range(4)]])
    def test_too_little_or_not_the_sources_frames_is_nothing(self, times):
        assert self._split(times) is None

    def test_a_part_with_no_known_end_is_not_cut(self):
        assert self._split([0.02 + at / 25 for at in range(101)],
                           Part("9.98", 10.0, None, False)) is None

    def test_the_kept_and_the_rest_are_all_of_the_film(self):
        """However often it is stopped."""
        parts, left, zero = [], Part("0", 0.0, None, True), 0.0
        for stop in (100, 77, 210):
            done, left = er.split(left, zero, [at / 25 for at in range(stop)], _near)
            parts.append(done)
            zero = left.first
        frames = [time for part in (*parts, left) for time in FILM
                  if part.first <= time <= (part.last if part.last is not None else 99)]
        assert frames == FILM


class TestTheFolder:

    def _write(self, text):
        def write(path):
            with open(path, "w") as handle:
                handle.write(text)
            return True
        return write

    def test_its_name(self):
        folder = er.folder_for("/out/Some Film (2020).mkv")
        assert os.path.split(folder) == ("/out", ".Some Film (2020).resume")
        assert er.is_folder(os.path.basename(folder))
        assert not er.is_folder("Some Film.resume") and not er.is_folder(".resumed")

    def test_what_is_saved_is_read_back(self, tmp_path):
        folder = str(tmp_path / ".film.resume")
        state = _state(Part("0", 0.0, 1.0, False, "", "kept", 25, 10.0),
                       Part("1.02", 1.04, None, True), rest=None)
        assert er.save(folder, state, {0: self._write("one")})
        read = er.load(folder)
        assert read == state and read.parts[0].file == "0000.part"
        assert read.share() == 0.25

    def test_a_piece_saved_before_is_left_as_it_is(self, tmp_path):
        folder = str(tmp_path / ".film.resume")
        state = _state(Part("0", 0.0, 1.0, False, "", "kept"), Part("1", 1.04, None, True))
        er.save(folder, state, {0: self._write("one")})
        state = er.load(folder)
        state.parts[1] = Part("1", 1.04, 2.0, False, "", "kept")
        assert er.save(folder, state, {1: self._write("two")})
        assert [(tmp_path / ".film.resume" / part.file).read_text()
                for part in er.load(folder).parts] == ["one", "two"]

    def test_a_failed_save_leaves_the_earlier_one(self, tmp_path):
        folder = str(tmp_path / ".film.resume")
        state = _state(Part("0", 0.0, None, True, "", "kept"))
        er.save(folder, state, {0: self._write("one")})
        before = er.load(folder)
        assert not er.save(folder, _state(Part("0", 0.0, None, True)),
                           {0: lambda _path: False})
        assert er.load(folder) == before
        assert sorted(os.listdir(folder)) == ["0000.part", er.NAME]

    def test_a_failed_first_save_leaves_nothing(self, tmp_path):
        folder = tmp_path / ".film.resume"
        assert not er.save(str(folder), _state(Part("0", 0.0, None, True)),
                           {0: lambda _path: False})
        assert not folder.exists()

    @pytest.mark.parametrize("spoil", ["cut", "version", "piece", "field"])
    def test_one_that_is_not_whole_is_none(self, tmp_path, spoil):
        folder = tmp_path / ".film.resume"
        er.save(str(folder), _state(Part("0", 0.0, None, True, "", "kept")),
                {0: self._write("one")})
        path = folder / er.NAME
        said = json.loads(path.read_text())
        if spoil == "piece":
            (folder / "0000.part").unlink()
        elif spoil == "cut":
            path.write_text(path.read_text()[:40])
        else:
            said["version" if spoil == "version" else "unknown"] = 99
            path.write_text(json.dumps(said))
        assert er.load(str(folder)) is None

    def test_dropping_takes_only_its_own_files(self, tmp_path):
        folder = tmp_path / ".film.resume"
        er.save(str(folder), _state(Part("0", 0.0, None, True, "", "kept")),
                {0: self._write("one")})
        (folder / "note.txt").write_text("mine")
        er.drop(str(folder))
        assert os.listdir(folder) == ["note.txt"]
        (folder / "note.txt").unlink()
        er.drop(str(folder))
        assert not folder.exists()

    def test_the_room_is_asked_where_the_folder_will_be(self, tmp_path, monkeypatch):
        asked = []
        monkeypatch.setattr(er.shutil, "disk_usage", lambda path: asked.append(path)
                            or type("Usage", (), {"free": 100}))
        assert er.room_missing(str(tmp_path / "not" / "yet"), 130) == 30
        assert er.room_missing(str(tmp_path), 90) == 0
        assert asked == [str(tmp_path)] * 2


def test_the_options_that_differ():
    assert er.differing({"-p": "a", "-Q": "", "-c": True},
                        {"-p": "a", "-Q": "20", "-c": False}) == ["-Q", "-c"]
