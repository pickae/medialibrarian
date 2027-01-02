"""Tests for tools/measure_levels.py: which encodes are held against which, and
what is read off their scores. Nothing is encoded here."""

import importlib.util
import sys

import pytest

from medialib.lib.encodescore import Stretch
from tests import blackbox

_spec = importlib.util.spec_from_file_location(
    "measure_levels", blackbox.REPO / "tools" / "measure_levels.py")
assert _spec and _spec.loader
m = importlib.util.module_from_spec(_spec)
sys.modules["measure_levels"] = m
_spec.loader.exec_module(m)


def _scored(today, better=0.0, worth=1.0, second=0.0, coarse=0.0):
    """A sample at each level around ``today``: half a dB for each level, ``better``
    dB better than a film's 40 at level 24, and files of ``worth`` the size."""
    return [m.Scored(level, int(worth * 1e6 * 2 ** (-(level - 24) / 6)), 10 ** 6,
                     40 + better - (level - 24) / 2,
                     70 + second - (level - 24), 45 + coarse - (level - 24) / 2)
            for level in (today + step for step in m.STEPS)]


@pytest.mark.pure
class TestWhatIsReadOff:
    def test_the_same_encoder_needs_no_move(self):
        found = m.compared(_scored(24), 24, _scored(24), 24)
        assert found.level == pytest.approx(24) and found.second == pytest.approx(24)
        assert found.size == pytest.approx(0, abs=1e-3)

    def test_one_that_scores_better_can_go_up(self):
        found = m.compared(_scored(24), 24, _scored(26, better=2, second=4), 26)
        assert found.level == pytest.approx(28)
        # Two levels up from today, at a sixth of a halving each.
        assert found.size == pytest.approx(2 ** (-2 / 6) - 1, abs=0.01)
        assert found.second == pytest.approx(28)

    def test_a_level_past_those_tried_is_not_made_up(self):
        found = m.compared(_scored(24), 24, _scored(24, better=9), 24)
        assert found.level is None and found.size is None and found.past == 1
        assert m.compared(_scored(24), 24, _scored(24, better=-9), 24).past == -1

    def test_the_worst_frames_have_a_level_of_their_own(self):
        found = m.compared(_scored(24), 24, _scored(24, better=2, coarse=-1), 24)
        assert found.level == pytest.approx(28)
        assert found.blurred == pytest.approx(22)
        assert "blurred  -2.0" in m.table("x", [found])[0]

    def test_samples_kept_without_a_score_have_no_level_by_it(self):
        kept = [m.Scored(*one[:5]) for one in _scored(24)]
        assert m.compared(kept, 24, kept, 24).blurred is None

    def test_without_the_second_scorer_there_is_no_second_level(self):
        plain = [one._replace(ssimulacra2=None) for one in _scored(24)]
        assert m.compared(plain, 24, plain, 24).second is None


@pytest.mark.pure
class TestTheTable:
    def test_the_middle_and_the_ends(self):
        found = [m.Found(26, 27.0, 27.5, -0.1), m.Found(26, 28.0, 28.0, -0.2),
                 m.Found(26, 26.5, 27.0, -0.05), m.Found(26, None, None, None, 1)]
        line, beyond = m.table("2160p", found)
        assert "+1.0  (+0.5 to +2.0, 3 film(s))" in line and "size -10 %" in line
        assert "higher than any tried on 1 film(s)" in beyond

    def test_scores_that_disagree_decide_nothing(self):
        assert "decides nothing" in m.table(
            "x", [m.Found(24, 26.0, 22.0, -0.2)])[-1]
        assert len(m.table("x", [m.Found(24, 24.2, 23.9, 0.0)])) == 1

    def test_no_film_within_the_levels(self):
        (line,) = m.table("x", [m.Found(24, None, None, None, -1)])
        assert "lower than any tried on 1 film(s)" in line and line.startswith("  x")


@pytest.mark.pure
class TestWhatIsCompared:
    @pytest.fixture(autouse=True)
    def arguments(self, monkeypatch):
        monkeypatch.setattr(m, "_facts", lambda _path: m.probes.SvtBuildFacts(
            "mainline", (4, 0, 0)))
        self.colours = ""
        monkeypatch.setattr(m.rules, "build_video_args",
                            lambda base, _path, _settings: base + self.colours)

    def _film(self, width, height):
        return m.Film(1, "film.mkv", width, height, 6000.0, 24.0)

    def test_the_sizes_below_a_film_s_own(self):
        reference, others = m.by_resolution(self._film(3840, 1600))
        assert reference.size == (1920, 800) and reference.today == 24
        assert {one.name: (one.size, one.today) for one in others} == {
            "2160p": ((3840, 1600), 26), "1440p": ((2560, 1066), 25),
            "720p": ((1280, 534), 22), "SD": ((854, 356), 20)}
        whole = others[0]
        assert whole.before == whole.after == "" and "-vf" not in whole.args
        # The source takes the same way down and up again.
        assert reference.before == "scale=1920:800,scale=3840:1600"
        assert reference.after == "scale=3840:1600"
        assert "-crf 30 " in reference.at(30) and "-crf 24 " not in reference.at(30)

    def test_a_film_below_1080p_has_no_reference(self):
        assert m.by_resolution(self._film(1280, 720))[0] is None

    def test_hdr_is_seen_in_sdr_on_both_sides(self):
        self.colours = (":mastering-display=G(1,2)B(3,4):content-light=1000,400"
                        " -color_primaries bt2020 -color_trc smpte2084"
                        " -colorspace bt2020nc")
        reference, (hdr,) = m.by_dynamic_range(self._film(3840, 2160))
        assert "smpte2084" not in reference.args.partition(" -vf ")[0]
        assert "mastering" not in reference.args and "bt709" in reference.args
        assert reference.before == m.TO_SDR and reference.after == ""
        assert hdr.before == hdr.after == m.TO_SDR and "mastering" in hdr.args

    def test_a_film_in_sdr_is_not_compared_with_itself(self):
        assert m.by_dynamic_range(self._film(3840, 2160)) == (None, [])


@pytest.mark.fs
class TestGoingOn:
    def _measuring(self, tmp_path, monkeypatch, fail=()):
        done = []

        def encode(_source, stretch, args, dest, _ffmpeg):
            done.append((stretch.start, args))
            return None if (stretch.start, args) in fail \
                else m.encodescore.Encoded(dest, 1000)
        monkeypatch.setattr(m, "_facts", lambda _path: ("mainline", (4, 0, 0)))
        monkeypatch.setattr(m.encodescore, "encode", encode)
        monkeypatch.setattr(m.encodescore, "score", lambda *_a, **_k: [40.0, 42.0, 41.0])
        monkeypatch.setattr(m.encodescore, "blurred", lambda *_a, **_k: [45.0] * 3)
        monkeypatch.setattr(m.encodescore, "second_opinion", lambda *_a, **_k: 70.0)
        monkeypatch.setattr(m.encodescore, "samples",
                            lambda *_a: [Stretch(1.0, 96), Stretch(9.0, 96)])
        film = tmp_path / "A Film of Mine.mkv"
        if not film.exists():
            film.write_bytes(b"x")
        store = m.Store(str(tmp_path / "measured.jsonl"))
        return done, m.Measuring(store, str(tmp_path), 1, 2), m.Film(
            1, str(film), 640, 360, 60.0, 24.0)

    ONE = m.Variant("one", 24, "-c:v libsvtav1 -crf 24", (640, 360))

    def test_what_was_measured_is_not_measured_again(self, tmp_path, monkeypatch):
        done, measuring, film = self._measuring(tmp_path, monkeypatch)
        first = measuring.film(film, [self.ONE])
        assert len(done) == 2 * len(m.STEPS) == len(first["one"])
        assert first["one"][0].xpsnr == 41.0
        # A line cut off by a kill is measured again, and no name was kept.
        held = tmp_path / "measured.jsonl"
        text = held.read_text(encoding="utf-8")
        assert "Mine" not in text
        held.write_text(text[:-9], encoding="utf-8")
        done, measuring, film = self._measuring(tmp_path, monkeypatch)
        monkeypatch.setattr(measuring, "opinions", True)
        assert len(measuring.film(film, [self.ONE])["one"]) == len(first["one"])
        assert len(done) == 1

    def test_a_sample_that_failed_counts_for_none(self, tmp_path, monkeypatch):
        other = self.ONE._replace(name="other", args="-c:v libx265 -crf 24")
        _done, measuring, film = self._measuring(
            tmp_path, monkeypatch, fail={(9.0, "-c:v libx265 -crf 26")})
        found = measuring.film(film, [self.ONE, other])
        assert {name: len(held) for name, held in found.items()} == {
            "one": len(m.STEPS), "other": len(m.STEPS)}


@pytest.mark.pure
class TestALevelPastThoseTried:
    """The levels are tried on one side until the one looked for lies among them."""

    @staticmethod
    def _asked(better):
        seen = []

        class Measuring:
            def film(self, _film, variants):
                seen.append(variants[1].levels())
                return {one.name: [scored for scored in (
                    m.Scored(level, int(1e6 * 2 ** (-(level - 24) / 6)), 10 ** 6,
                             40 + (better if one.name == "2160p" else 0) - (level - 24) / 2,
                             None) for level in one.levels())] for one in variants}
        reference, other = (m.Variant(name, 24, "-crf 24", (1920, 1080))
                            for name in ("1080p", "2160p"))
        measuring = Measuring()
        found = m.answer(measuring, None, reference, other,
                         measuring.film(None, [reference, other]))
        return found, seen

    def test_one_that_lies_among_them(self):
        found, seen = self._asked(2)
        assert found.level == pytest.approx(28) and len(seen) == 1

    def test_one_that_lies_higher(self):
        found, seen = self._asked(6)
        assert found.level == pytest.approx(36)
        assert seen[1:] == [[17, 20, 23, 26, 29, 32, 35, 38, 41]]

    def test_one_that_is_never_reached(self):
        found, seen = self._asked(-60)
        assert found.level is None and found.past == -1
        # No level is below 1.
        assert seen[-1][0] == 1 and len(seen) <= m.TIMES + 1
