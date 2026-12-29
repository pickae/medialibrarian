"""What a full ingest-series run does to an episode, and in which order. Every
name is invented."""

import contextlib
import types

import pytest

from medialib.cli import ingest_series as rules
from medialib.cli import ingest_series_run as run
from medialib.lib import redo, safety

pytestmark = pytest.mark.fs


@pytest.fixture
def ingest(monkeypatch, tmp_path):
    """The run with every phase replaced by its name in the returned list."""
    said: list = []

    def phase(name, answer=None):
        def called(*args, **kwargs):
            said.append((name, args, kwargs))
            return answer
        return called

    monkeypatch.setattr(run, "_lay_out", phase("layout", []))
    monkeypatch.setattr(run, "_split_phase", phase("split"))
    monkeypatch.setattr(run, "start_carry", phase("carry", types.SimpleNamespace(
        settle=phase("settle"), plans={})))
    monkeypatch.setattr(run.muxphase, "update_tags", phase("flags"))
    monkeypatch.setattr(run.muxphase, "retitle", phase("retitle"))
    for name in ("_detect_commentaries", "_films_in_lanes",
                 "mux_what_is_left"):
        monkeypatch.setattr(run.movierun, name, phase(name))
    monkeypatch.setattr(run.startup, "has_tool", lambda _tool: True)
    monkeypatch.setattr(run.layoutphase, "cleanup", phase("cleanup"))
    monkeypatch.setattr(run.subtitlefiles, "download_subs", phase("download"))
    monkeypatch.setattr(run, "_names_in", phase("names"))
    monkeypatch.setattr(run, "_chapter_phase", phase("chapters"))
    monkeypatch.setattr(run, "compare_roots", phase("compare"))
    monkeypatch.setattr(run.safety, "print_run_footer", lambda: None)
    monkeypatch.delenv("tmdbApiKey", raising=False)
    monkeypatch.setattr(run.tvdbclient, "available", lambda: False)

    def go(**settings):
        state = types.SimpleNamespace(**{
            "omit_phases": frozenset(), "ai": True, "script_dir": "",
            "ram_root": str(tmp_path), "ffsubsync_quality": "quality",
            "subtitle_languages": (), "whisper": {}, "convert_remuxes": False,
            "commentary_names_usage": None, "skips": safety.RunSkipLog(),
            "known_original_language": None, "carry_keeps": None,
            "carry_names": None, "shows": run.Shows(),
            "again": redo.NOTHING, **settings})
        run._ingest(state, str(tmp_path), True, "Shows")
        return said
    return go


def _names(said):
    return [name for name, _args, _kwargs in said]


def test_a_multi_episode_file_is_split_before_it_is_improved(ingest):
    """An improved file is passed over by the split, so after the remux there
    would be none left to cut."""
    names = _names(ingest())
    assert names.index("layout") < names.index("split") \
        < names.index("carry") < names.index("_films_in_lanes")


def test_the_titles_are_set_once_the_episodes_have_their_names(
        ingest, monkeypatch):
    monkeypatch.setenv("tmdbApiKey", "stub")
    order = []
    monkeypatch.setattr(run, "tag_shows",
                        lambda *_a, **_k: order.append("tag"))
    monkeypatch.setattr(run, "_write_tag_lists", lambda *_a: None)
    monkeypatch.setattr(run.muxphase, "retitle",
                        lambda _root: order.append("retitle"))
    ingest(tagged={})
    assert order == ["tag", "retitle"]


def test_the_subtitles_that_came_along_are_tested_ahead_of_the_remux(
        ingest, monkeypatch, tmp_path):
    episode = tmp_path / "Moss Harbour" / "Season 01" / "Moss Harbour S01E01.mkv"
    episode.parent.mkdir(parents=True)
    episode.write_bytes(b"x")
    tested = []
    monkeypatch.setattr(
        run.subtitlefiles, "download_subs_for",
        lambda films, providers, *_a, **kw: tested.append(
            (films[0][0], providers, kw["check_existing"])))
    said = ingest()
    lanes = next(kwargs for name, _a, kwargs in said
                 if name == "_films_in_lanes")
    assert lanes["fetching"] is not None
    # No provider is asked for an episode whose show has no name yet.
    assert tested == [(str(episode), (), True)]


def test_nothing_is_tested_where_the_sync_cannot_say_how_sure_it_is(ingest):
    said = ingest(ffsubsync_quality="no")
    lanes = next(kwargs for name, _a, kwargs in said
                 if name == "_films_in_lanes")
    assert lanes["fetching"] is None


def test_the_comparison_is_told_what_the_run_carried_over(ingest):
    said = ingest()
    _name, args, _kwargs = next(call for call in said if call[0] == "compare")
    assert args[2].carry is not None


def test_a_carried_episode_is_said_with_what_it_carried(monkeypatch, tmp_path):
    path = str(tmp_path / "Season 01" / "Moss Harbour S01E01.mkv")
    copy = types.SimpleNamespace(key="1", show_title="Moss Harbour",
                                 section="Shows", files=["/lib/e.mkv"])
    monkeypatch.setattr(run, "_copies_of",
                        lambda *_a, **_k: [(copy, True)])
    monkeypatch.setattr(run.plexcompare, "read_profile", lambda *_a: "new")
    told = []
    monkeypatch.setattr(run.plexphase, "_against",
                        lambda *args: told.append(args) or "same")
    plan = types.SimpleNamespace(library="/lib/e.mkv")
    state = types.SimpleNamespace(
        carry=types.SimpleNamespace(plans={run.episode_key(path): plan}),
        carry_keeps="keeps", keep_parts=frozenset({"audio"}))
    run._compare_episode(path, None, lambda _line: None, None, None, state)
    assert told[0][5:] == ("keeps", plan, frozenset({"audio"}))


def test_a_folder_of_nothing_but_discs_is_ingested(monkeypatch, tmp_path,
                                                   capsys):
    disc = tmp_path / "Moss Harbour (2005)" / "Season 1" / "VIDEO_TS"
    disc.mkdir(parents=True)
    (disc / "VIDEO_TS.IFO").write_bytes(b"x")
    monkeypatch.setattr(run.tooldeps, "require_tools", lambda *_a, **_k: 0)
    monkeypatch.setattr(run.startup, "settle_subtitle_work", lambda: False)
    monkeypatch.setattr(run.startup, "warn_without_seconv", lambda: None)
    monkeypatch.setattr(run.console.Console, "activate", lambda _self: None)
    ingested = []
    monkeypatch.setattr(run, "_ingest",
                        lambda _state, root, *_a: ingested.append(root))
    monkeypatch.setattr(run.safety, "trap_run_abort", contextlib.nullcontext)
    assert run.main([str(tmp_path)]) == 0, capsys.readouterr().err
    assert ingested == [str(tmp_path)]


def test_a_worklist_takes_a_name_that_is_no_utf8(tmp_path):
    listing = tmp_path / "list.txt"
    assert rules.write_lines(str(listing), "Files:", ["/shows/caf\udce9.mkv"])
    assert b"caf\xe9.mkv" in listing.read_bytes()
