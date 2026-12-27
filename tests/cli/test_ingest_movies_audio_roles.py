"""ingest-movies' audio roles read by a light model where flags and name do
not settle them, and the flags the tag refresh writes for them.

The model is a stand-in returning a scripted answer; mkvpropedit is never
run: what is pinned is which tracks are asked about and what the run
writes for the answer.
"""

import contextlib
import json

import pytest

from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_mux as muxphase
from medialib.cli import ingest_movies_tracks as trackmodel
from medialib.lib import aitrackrole, llmroster

pytestmark = pytest.mark.pure


class _Model:
    """A stand-in light model answering every request with ``role``."""

    name = model = "stand-in"

    def __init__(self, role, confidence="high"):
        self.answer = json.dumps({"role": role, "confidence": confidence,
                                  "why": "the title says so"})
        self.asked = []

    @contextlib.contextmanager
    def serving(self, log):
        yield self

    def ask(self, system, prompt, tally=None, images=()):
        self.asked.append(prompt)
        return self.answer


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setenv(aitrackrole.SWITCH_VARIABLE, "on")

    def answering(role, confidence="high"):
        stand_in = _Model(role, confidence)
        monkeypatch.setattr(llmroster, "optional",
                            lambda task: ([stand_in], ""))
        return stand_in
    return answering


def _audio(id_, name="", language="ger", commentary="false",
           visual_impaired="false"):
    return trackmodel.Track(id=str(id_), type="audio", codec="A_AC3",
                            language=language, name=name,
                            commentary=commentary,
                            visual_impaired=visual_impaired)


def _film(*audio):
    return [trackmodel.Track(id="0", type="video", codec="V_MPEGH/ISO/HEVC"),
            *audio]


class TestTheRolesTheFileSaysWrong:
    def test_a_descriptive_title_the_names_miss_is_asked_about(self, model):
        asked = model("description")
        tracks = _film(_audio(1, "Deutsch 5.1"),
                       _audio(2, "Hörfilmfassung für Blinde"))
        assert rules.audio_role_edits(tracks) == {"2": ("main", "description")}
        # The plain soundtrack is never asked about.
        assert len(asked.asked) == 1

    def test_a_flagged_track_is_never_asked_about(self, model):
        asked = model("score")
        tracks = _film(_audio(1, "Regiekommentar mit Gästen", commentary="true"),
                       _audio(2, "Fassung für Sehbehinderte",
                              visual_impaired="true"))
        assert rules.audio_role_edits(tracks) == {}
        assert asked.asked == []

    def test_an_unsure_answer_changes_nothing(self, model):
        model("commentary", confidence="low")
        tracks = _film(_audio(1, "Der Regisseur erzählt"))
        assert rules.audio_role_edits(tracks) == {}

    def test_without_a_model_nothing_changes(self, monkeypatch):
        monkeypatch.setattr(llmroster, "optional", lambda task: ([], "no -A"))
        tracks = _film(_audio(1, "Der Regisseur erzählt"))
        assert rules.audio_role_edits(tracks) == {}


class TestTheFlagsThatSayIt:
    @pytest.mark.parametrize("measured, sets", [
        ("commentary", ["--set", "flag-commentary=1"]),
        ("description", ["--set", "flag-visual-impaired=1"]),
        ("score", ["--set", "language=zxx"]),
        ("effects", ["--set", "language=zxx"]),
        ("interview", ["--set", "flag-commentary=1"]),
    ])
    def test_each_role(self, measured, sets):
        track = _audio(1, "Der Regisseur erzählt")
        assert rules.role_edit_arguments(track, "main", measured) == sets


class TestTheTagRefresh:
    def test_a_track_read_as_commentary_is_flagged_and_not_the_default(self):
        tracks = _film(_audio(1, "Der Regisseur erzählt"),
                       _audio(2, "Deutsch 5.1"))
        arguments = muxphase._tag_arguments(
            tracks, {"1": ("main", "commentary")})
        first = arguments.index("track:2")
        second = arguments.index("track:3")
        assert "flag-commentary=1" in arguments[first:second]
        assert "flag-default=0" in arguments[first:second]
        assert "flag-default=1" in arguments[second:]

    def test_a_video_track_named_after_its_film_is_no_commentary(self):
        tracks = _film(_audio(1, "Cast Interview"))
        tracks[0].name = "Harbour Interview"
        arguments = muxphase._tag_arguments(tracks)
        second = arguments.index("track:2")
        assert "flag-commentary=1" not in arguments[:second]
        assert "flag-commentary=1" in arguments[second:]

    def test_a_score_has_no_language_whatever_its_name_says(self):
        tracks = _film(_audio(1, "Deutsch 5.1"),
                       _audio(2, "Isolierte Filmmusik Deutsch"))
        arguments = muxphase._tag_arguments(tracks, {"2": ("main", "score")})
        scope = arguments[arguments.index("track:3"):]
        languages = [one for one in scope if one.startswith("language=")]
        assert languages[-1] == "language=zxx"


class TestMeasuringAFilm:
    def test_the_audio_edits_ride_with_the_subtitle_ones(self, model,
                                                         monkeypatch):
        model("commentary")
        monkeypatch.setattr(rules, "_subtitle_texts", lambda movie, tracks: {})
        tracks = _film(_audio(1, "Deutsch 5.1"),
                       _audio(2, "Der Regisseur erzählt"))
        edits = rules._measured_role_edits("/library/Film (2006)/Film.mkv",
                                           tracks)
        assert edits == {"2": ("main", "commentary")}
