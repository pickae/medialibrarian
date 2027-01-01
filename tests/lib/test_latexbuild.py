"""The TeX that is there, found by trying - medialib.lib.latexbuild."""

from __future__ import annotations

import shutil

import pytest

from medialib.lib import latexbuild, latexsource, tooldeps

_LOG = r"""This is LuaHBTeX
! Undefined control sequence.
l.12 slow \mudd
               tides
! Missing $ inserted.
<inserted text>
l.14 a_b
"""


@pytest.mark.pure
def test_what_latex_stops_at():
    assert latexbuild._faults(_LOG) == [
        latexbuild.Fault("Undefined control sequence.", 12, r"slow \mudd"),
        latexbuild.Fault("Missing $ inserted.", 14, "a_b")]


@pytest.mark.pure
def test_what_is_wrong_within_an_argument():
    log = ("! Undefined control sequence.\n<argument> \\mudd \n"
           "                  \\vec e\nl.3 \\frac{\\mudd \\vec e}{\\theta}\n")
    assert latexbuild._faults(log) == [
        latexbuild.Fault("Undefined control sequence.", 3, r"\mudd")]


@pytest.mark.pure
@pytest.mark.parametrize("program", latexbuild.ENGINES)
def test_no_engine_may_start_a_program(program):
    argv = latexbuild._command(program, "page", True, True)
    assert argv[0] == program and argv[-1] == "page.tex"
    assert ("--untrusted" if program == "tectonic" else "-no-shell-escape") in argv


@pytest.mark.fs
class TestLadder:
    """Which is taken, for which of them is installed and which works."""

    @pytest.fixture
    def there(self, monkeypatch):
        """What each engine can set, by its fonts; the rest is not there."""
        works = {}
        tried = []

        def typeset(found, preamble, body, *_args):
            tried.append(tuple(found))
            return None if found.fonts in works[found.program] \
                else latexbuild.Fault("File `x.sty' not found.", 3, "")

        monkeypatch.setattr(tooldeps, "tool_present", lambda name: name in works)
        monkeypatch.setattr(latexbuild, "typeset", typeset)
        monkeypatch.setattr(latexbuild, "_tried", {})
        self.tried = tried
        return works

    def test_the_first_that_works(self, there):
        there.update(lualatex=("newcm", "opentype"), pdflatex=("type1",))
        found = latexbuild.engine(environ={})[0]
        assert (found.program, found.fonts) == ("lualatex", "newcm")

    def test_other_fonts_before_another_engine(self, there):
        there.update(lualatex=("opentype",), xelatex=("newcm",))
        found = latexbuild.engine(environ={})[0]
        assert (found.program, found.fonts) == ("lualatex", "opentype")

    def test_one_without_its_packages_gives_way(self, there):
        there.update(lualatex=(), tectonic=("newcm",), pdflatex=("type1",))
        found = latexbuild.engine(environ={})[0]
        assert (found.program, found.fonts) == ("tectonic", "newcm")

    def test_pdflatex_is_last_and_has_its_own_fonts(self, there):
        there.update(lualatex=(), pdflatex=("type1",))
        found = latexbuild.engine(environ={})[0]
        assert (found.program, found.fonts) == ("pdflatex", "type1")

    def test_the_setting_s_order(self, there):
        there.update(lualatex=("newcm",), xelatex=("newcm",), pdflatex=("type1",))
        told = {"latexEngines": "pdflatex, XeLaTeX, tex"}
        found = latexbuild.engine(environ=told)[0]
        assert (found.program, found.fonts) == ("pdflatex", "type1")

    def test_none_says_why(self, there):
        assert latexbuild.engine(environ={})[0] is None
        there.update(xelatex=())
        found, why = latexbuild.engine(environ={})
        assert found is None and "xelatex: File `x.sty' not found." in why

    def test_each_is_tried_once_a_run(self, there):
        there.update(lualatex=("newcm",))
        for _again in range(3):
            latexbuild.engine(environ={})
        assert len(self.tried) == 1

    def test_fuller_local_installation_outranks_minimal(self, monkeypatch,
                                                        tmp_path):
        minimal = tmp_path / "minimal" / "lualatex"
        full = tmp_path / "texlive2025" / "lualatex"
        for path in (minimal, full):
            path.parent.mkdir(parents=True)
            path.write_text("#!/bin/sh\n", encoding="utf-8")

        monkeypatch.setattr(latexbuild.toolladder, "candidates",
                            lambda name, _path, _rungs: [str(minimal), str(full)]
                            if name == "lualatex" else [])
        monkeypatch.setattr(latexbuild, "_completeness",
                            lambda path: (1, 12) if "texlive2025" in path else (0, 1))
        monkeypatch.setattr(latexbuild, "typeset",
                            lambda found, *_args: None)
        monkeypatch.setattr(latexbuild, "_tried", {})
        found, _why = latexbuild.engine(environ={})
        assert found is not None
        assert found.binary == str(full)
        assert found.program == "lualatex"

    def test_override_pins_binary_or_refuses(self, monkeypatch, tmp_path):
        monkeypatch.setattr(latexbuild, "_tried", {})
        found, why = latexbuild.engine(
            environ={"latexOverride": str(tmp_path / "missing-lualatex")})
        assert found is None and "latexOverride" in why

        pinned = tmp_path / "xelatex"
        pinned.write_text("#!/bin/sh\n", encoding="utf-8")
        monkeypatch.setattr(latexbuild.toolladder, "executable",
                            lambda path: path == str(pinned))
        monkeypatch.setattr(latexbuild, "typeset",
                            lambda found, *_args: None)
        monkeypatch.setattr(latexbuild, "_tried", {})
        found, _why = latexbuild.engine(environ={"latexOverride": str(pinned)})
        assert found is not None
        assert found.program == "xelatex"
        assert found.binary == str(pinned)


_HERE = [name for name in latexbuild.ENGINES if shutil.which(name)]


@pytest.mark.media
@pytest.mark.skipif(not _HERE, reason="needs a TeX")
@pytest.mark.parametrize("program", _HERE)
def test_a_project_is_typeset(program, tmp_path):
    found, why = latexbuild.engine(True, {"latexEngines": program})
    if found is None:
        pytest.skip(why)
    head = latexsource.preamble(book=False, drawings=True, fonts=found.fonts)
    fault = latexbuild.typeset(found, head, "Slow.\n\n\\mudd tides", str(tmp_path))
    assert fault is not None and fault.line == 3
    assert "Undefined control sequence" in fault.message
    (tmp_path / "main.tex").write_text(
        head + "\\begin{document}\n\\section{Mud}\\label{a}\nSee \\ref{a}.\n"
        "\\end{document}\n", encoding="utf-8")
    assert latexbuild.build(found, str(tmp_path), "main") == (True, [])
    assert not (tmp_path / "main.aux").exists()
    (tmp_path / "wide.tex").write_text(
        "\\begin{tikzpicture}\\draw (0,0) rectangle (40,50);\\end{tikzpicture}",
        encoding="utf-8")
    assert latexbuild.typeset(found, head + "\\newsavebox{\\held}", (
        "\\makeatletter\\sbox{\\held}{\\drawing{%s/wide}}"
        "\\ifdim\\wd\\held>\\linewidth\\@latex@error{wide}{}\\fi"
        "\\ifdim\\ht\\held>\\textheight\\@latex@error{high}{}\\fi" % tmp_path),
        str(tmp_path)) is None
    drawn = str(tmp_path / "drawn.png")
    assert latexbuild.picture_of(found, head, "\\begin{tikzpicture}\\draw[->] "
                                 "(0,0) -- (2,1);\\end{tikzpicture}",
                                 str(tmp_path), drawn) is None
    assert (tmp_path / "drawn.png").stat().st_size > 100
