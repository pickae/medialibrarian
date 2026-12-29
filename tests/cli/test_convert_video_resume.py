"""convert-video's saved films, without an encoder: what is asked before one is gone on
with."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_resume as resume
from medialib.cli import ingest_movies
from medialib.lib import encoderesume
from medialib.lib.encoderesume import Part, State

pytestmark = pytest.mark.pure

def test_the_free_memory_of_the_moment_is_no_other_setting():
    assert resume._comparable("-svtav1-params low-memory=1:tune=0 -crf 24") \
        == resume._comparable("-svtav1-params tune=0  -crf 24")


@pytest.fixture
def plan(tmp_path):
    source = tmp_path / "film.mkv"
    source.write_bytes(b"film")
    settings = rules.Settings(input_dir=str(tmp_path), video_profile="av1BluRay")
    settings.redo = types.SimpleNamespace(wants=lambda _part: False)
    plan = types.SimpleNamespace(settings=settings, relative="film.mkv",
                                 source=str(source), video_duration=20.0,
                                 output=str(tmp_path / "out" / "film.mkv"),
                                 directory=str(tmp_path / "chunks"))
    state = State(source=encoderesume.source_of(str(source), 20.0),
                  options=resume.options_of(settings), args="", profile="av1BluRay",
                  end="20.000",
                  parts=[Part("0", 0.0, None, True, "kept", 25, 20.0)])
    encoderesume.save(encoderesume.folder_for(plan.output), state,
                      {0: lambda path: bool(open(path, "w").close()) or True})
    return plan


def test_the_same_source_and_options_go_on(plan):
    state, why = resume.look_for(plan)
    assert why == "" and state.share() == 1.0


def test_nothing_saved_is_no_reason_to_pass_it_over(plan):
    plan.output = plan.output.replace("film", "other")
    assert resume.look_for(plan) == (None, "")


def test_what_differs_is_named(plan):
    plan.settings.quality, plan.settings.quality_given = "20", True
    plan.settings.crop_wanted = True
    assert resume.look_for(plan) == (None, "it was started with another -Q and -c")


def test_another_source_is_said(plan):
    plan.video_duration = 21.0
    assert resume.look_for(plan) == (None, "the source has changed since")


def test_starting_over_does_not_look(plan):
    plan.settings.redo.wants = lambda _part: True
    assert resume.look_for(plan) == (None, "")


def test_no_room_is_said_with_how_much(plan, monkeypatch):
    chunks = Path(plan.directory)
    chunks.mkdir()
    (chunks / "0000.mkv").write_bytes(b"x" * 1000)
    monkeypatch.setattr(encoderesume.shutil, "disk_usage",
                        lambda _path: types.SimpleNamespace(free=100))
    assert "not saved" in resume.refusal(plan)
    monkeypatch.setattr(encoderesume.shutil, "disk_usage",
                        lambda _path: types.SimpleNamespace(free=1100))
    assert resume.refusal(plan) == "" == resume.refusal(None)


def test_what_was_encoded_before_counts_in_the_row(tmp_path):
    (tmp_path / "prog.0001").write_text(
        "frame=100\nout_time_us=10000000\ntotal_size=1000000\n")
    now = {"label": "film.mkv", "start": 0, "now": 10, "cols": 160}
    alone = rules.video_status_text(str(tmp_path), 100, **now)
    with open(rules.kept_progress_path(str(tmp_path)), "w") as handle:
        handle.write("frame=500\nout_time_us=50000000\ntotal_size=5000000\n")
    both = rules.video_status_text(str(tmp_path), 100, **now)
    assert ": 10.0%" in alone and ": 60.0%" in both
    # The speed is this run's own, and so is the time that is left.
    assert "1.00x" in alone and "1.00x" in both and "ETA 0:40" in both


def test_ingest_leaves_the_folder_alone(tmp_path):
    (tmp_path / "Some Film (2020)" / ".Some Film (2020).resume").mkdir(parents=True)
    assert ingest_movies._folders_below(str(tmp_path)) \
        == [str(tmp_path / "Some Film (2020)")]


def test_a_profile_that_is_gone_is_said(plan):
    folder = encoderesume.folder_for(plan.output)
    state = encoderesume.load(folder)
    state.profile = "noSuchProfile"
    encoderesume.save(folder, state, {})
    assert resume.look_for(plan) == (
        None, "the profile it was started with, noSuchProfile, is gone")
