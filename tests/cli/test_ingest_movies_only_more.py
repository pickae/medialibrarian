"""-O layout, roles, ocr and extras-chapters: the phases of a full ingest that
can be run on their own."""

from __future__ import annotations

import os

import pytest

from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_mux as muxphase
from medialib.cli import ingest_movies_phases as phasemodes
from medialib.cli import ingest_movies_run as run
from medialib.lib import tooldeps


@pytest.fixture
def phases(monkeypatch):
    seen = []
    for module, name in ((run, "_layout_only"), (phasemodes, "_roles_only"),
                         (run, "_ocr_only"), (run, "_extras_chapters_only")):
        monkeypatch.setattr(module, name,
                            lambda *a, _n=name: seen.append(_n) or 0)
    return seen


@pytest.mark.parametrize("phase, handler", [
    ("layout", "_layout_only"), ("roles", "_roles_only"),
    ("ocr", "_ocr_only"), ("extras-chapters", "_extras_chapters_only")])
def test_each_phase_reaches_its_own_handler(phases, tmp_path, phase, handler):
    assert run.main(["-A", "-O", phase, str(tmp_path)]) == 0
    assert phases == [handler]


def test_they_chain_in_the_order_typed(phases, tmp_path):
    assert run.main(["-O", "ocr,roles,layout", str(tmp_path)]) == 0
    assert phases == ["_ocr_only", "_roles_only", "_layout_only"]


def test_the_phases_are_named_in_only_phases():
    assert {"layout", "roles", "ocr", "extras-chapters"} <= set(
        rules.ONLY_PHASES)
    assert "layout" in rules.ONLY_WRITES
    assert not {"roles", "ocr", "extras-chapters"} & set(rules.ONLY_WRITES)


def test_write_alone_with_them_is_refused(phases, tmp_path, capsys):
    assert run.main(["-wO", "roles,ocr", str(tmp_path)]) == 1
    assert "Drop the -w" in capsys.readouterr().err
    assert phases == []


def test_instructions_go_with_extras_chapters(phases, tmp_path):
    assert run.main(["-A", "-O", "extras-chapters", "-P", "a chapter per scene",
                     str(tmp_path)]) == 0
    assert phases == ["_extras_chapters_only"]


def test_extras_chapters_without_a_is_refused(phases, tmp_path, capsys):
    assert run.main(["-O", "extras-chapters", str(tmp_path)]) == 1
    assert "only under -A" in capsys.readouterr().err
    assert phases == []


@pytest.mark.parametrize("line", [
    ["-A", "-O", "roles"], ["-O", "chapters"]])
def test_instructions_are_refused_where_nothing_uses_them(
        phases, tmp_path, capsys, line):
    assert run.main([*line, "-P", "x", str(tmp_path)]) == 1
    assert "needs -A, and layout, commentary, names" in capsys.readouterr().err
    assert phases == []


def test_instructions_go_with_chapters(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("chapterDbLlm", "on")
    monkeypatch.setattr(tooldeps, "require_tools", lambda *_a: 0)
    assert run.main(["-A", "-O", "chapters", "-P", "keep song names",
                     str(tmp_path)]) == 0
    assert "Instructions (-P) are used for: which ChapterDB chapter set" in (
        "".join(capsys.readouterr()))


@pytest.mark.parametrize("phase,setting,said", [
    ("layout", "discExtrasLlm", "the names of extras"),
    ("names", "commentaryNamesLlm", "a numbered commentary track"),
    ("commentary", "speakerNamesLlm", "the voices of a transcript")])
def test_a_phase_that_names_things_says_what_they_are_for(
        phases, tmp_path, monkeypatch, capsys, phase, setting, said):
    monkeypatch.setenv("huggingFaceToken", "a token")
    monkeypatch.setenv(setting, "off")
    line = ["-A", "-O", phase, "-P", "in German", str(tmp_path)]
    run.main(line)
    assert "Instructions (-P)" not in "".join(capsys.readouterr())
    monkeypatch.setenv(setting, "on")
    run.main(line)
    assert said in "".join(capsys.readouterr())


def test_layout_deletes_junk_and_gives_a_loose_film_a_folder(
        monkeypatch, tmp_path):
    monkeypatch.setattr(tooldeps, "require_tools", lambda *_a: 0)
    library = tmp_path / "library"
    library.mkdir()
    (library / "Some Film (2001).mkv").write_bytes(
        b"\x1a\x45\xdf\xa3" + b"\0" * (1100 * 1024))
    (library / "release.nfo").write_text("junk")
    assert run.main(["-wO", "layout", str(library)]) == 0
    assert not (library / "release.nfo").exists()
    assert not (library / "Some Film (2001).mkv").exists()
    folders = [entry for entry in library.iterdir() if entry.is_dir()]
    assert len(folders) == 1
    assert [f.name for f in folders[0].iterdir()] == ["Some Film (2001).mkv"]


class _Track:
    def __init__(self, id_, subtitle):
        self.id = id_
        self.is_subtitle = subtitle
        self.is_audio = False
        self.name = "null"


def test_roles_touches_only_the_films_with_a_wrong_subtitle_flag(
        monkeypatch, tmp_path):
    for name in ("a", "b"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / (name + ".mkv")).write_bytes(b"x")
    calls = []
    monkeypatch.setattr(rules, "_is_matroska", lambda _m: True)
    monkeypatch.setattr(rules, "_identify", lambda _m: [
        _Track("0", False), _Track("1", True)])
    monkeypatch.setattr(
        rules, "_measured_role_edits",
        lambda movie, _t: {"1": ("full", "forced")}
        if movie.endswith("a.mkv") else {})
    monkeypatch.setattr(rules, "_run_capture",
                        lambda argv: calls.append(argv) or "")
    assert muxphase.update_roles(str(tmp_path)) == 1
    assert len(calls) == 1
    assert calls[0][0] == "mkvpropedit"
    # Only the subtitle's own scope and flag: nothing else is rewritten.
    assert calls[0][2:] == ["--edit", "track:2", "--set", "flag-forced=1"]
    assert os.path.basename(calls[0][1]) == "a.mkv"


@pytest.mark.pure
def test_names_only_whisper_provider_initializes_without_name_error(
        monkeypatch, tmp_path):
    """-O names previously crashed with NameError on ram_root when invoking
    its lazy whisper_provider because ram_root was only bound in the full-run
    branch of _run_phases."""
    from medialib.cli import ingest_movies_commentary as commentarynaming
    from medialib.lib import whisper as whisper_lib

    monkeypatch.setattr(tooldeps, "require_tools", lambda *_a: 0)
    monkeypatch.setattr(phasemodes, "_may_overwrite", lambda *_a, **_kw: True)
    probed = []

    def fake_init(cores, ram_root, log_fn):
        probed.append(ram_root)
        assert os.path.isdir(ram_root)
        return {"device": "cpu"}

    monkeypatch.setattr(whisper_lib, "init_whisper_model", fake_init)

    def fake_names(*_a, whisper_provider=None, **_kw):
        assert whisper_provider is not None
        assert whisper_provider() == {"device": "cpu"}
        # Second call reuses the memoized result.
        assert whisper_provider() == {"device": "cpu"}
        return 0

    monkeypatch.setattr(commentarynaming, "_commentary_names", fake_names)
    library = tmp_path / "library"
    library.mkdir()
    assert run.main(["-O", "names", str(library)]) == 0
    assert len(probed) == 1
    assert not os.path.exists(probed[0])

