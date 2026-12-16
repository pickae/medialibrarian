r"""Drawings redrawn in TikZ - medialib.lib.aitikz."""

from __future__ import annotations

import contextlib
import threading

import pytest

from medialib.lib import (
    aitikz,
    imagemagick,
    latexbuild,
    llmclient,
    llmroster,
    pdfocr,
    tooldeps,
)

_DRAWING = "\\begin{tikzpicture}\\draw (0,0) -- (%d,1);\\end{tikzpicture}"


@pytest.mark.pure
class TestCleaned:
    def test_the_drawing_out_of_an_answer(self):
        assert aitikz._cleaned("Here:\n```\n%s\n```" % (_DRAWING % 1)) == _DRAWING % 1
        assert aitikz._cleaned("I cannot.") == ""

    @pytest.mark.parametrize("command", [
        r"\pgfimage{/etc/a}", r"\pgfplotstableread{/etc/passwd}\x"])
    def test_one_that_reads_files_is_refused(self, command):
        assert aitikz._cleaned(
            "\\begin{tikzpicture}%s\\end{tikzpicture}" % command) == ""


class _Model(llmclient.Llm):
    def __init__(self, *answers):
        super().__init__(api="openai", url="http://127.0.0.1:1/v1", model="m")
        object.__setattr__(self, "answers", list(answers))
        object.__setattr__(self, "asked", [])

    def ask(self, system, prompt, tally=None, images=(), **kwargs):
        self.asked.append(prompt)
        return self.answers.pop(0)

    def serving(self, *_args, **_kwargs):
        return contextlib.nullcontext(self)


@pytest.mark.fs
class TestRedraw:
    @pytest.fixture(autouse=True)
    def tools(self, monkeypatch):
        self.like = 0.95
        self.faults = []
        monkeypatch.setattr(aitikz, "_prepared", lambda *_a: ("original", 5.0, 4.0))
        monkeypatch.setattr(aitikz, "likeness", lambda *_a: self.like)
        monkeypatch.setattr(latexbuild, "picture_of", lambda *_a: (
            self.faults.pop(0) if self.faults else None))

    def _run(self, tmp_path, monkeypatch, *answers):
        self.model = _Model(*answers)
        monkeypatch.setattr(llmroster, "optional", lambda *_a: ([self.model], ""))
        return aitikz.redraw([("fig-1", "fig-1.png", "A line")], str(tmp_path),
                             str(tmp_path), threading.BoundedSemaphore(1),
                             latexbuild.Engine("lualatex", "newcm"))

    def test_one_that_matches_is_kept_at_once(self, tmp_path, monkeypatch):
        assert self._run(tmp_path, monkeypatch, _DRAWING % 1, "MARK 9") == {"fig-1"}
        assert (tmp_path / "fig-1.tex").read_text(encoding="utf-8").strip() == \
            _DRAWING % 1
        assert "A line" in self.model.asked[0]

    def test_a_fault_goes_back_with_the_source(self, tmp_path, monkeypatch):
        self.faults = [latexbuild.Fault("Undefined control sequence.", 1, "x")]
        assert self._run(tmp_path, monkeypatch, _DRAWING % 1, _DRAWING % 2,
                         "MARK 9") == {"fig-1"}
        assert "Undefined control" in self.model.asked[1]
        assert _DRAWING % 1 in self.model.asked[1]

    def test_the_best_attempt_is_the_one_kept(self, tmp_path, monkeypatch):
        assert self._run(tmp_path, monkeypatch, _DRAWING % 1, "MARK 7\nan arrow",
                         _DRAWING % 2, "MARK 4\nall", _DRAWING % 3,
                         "MARK 5\nall") == {"fig-1"}
        assert _DRAWING % 1 in (tmp_path / "fig-1.tex").read_text(encoding="utf-8")

    @pytest.mark.parametrize("like,mark", [(0.95, 6), (0.5, 10)])
    def test_one_that_does_not_stays_a_picture(
            self, tmp_path, monkeypatch, like, mark):
        self.like = like
        said = [_DRAWING % 1, "MARK %d\nwrong" % mark] * 3
        assert self._run(tmp_path, monkeypatch, *said) == set()
        assert not (tmp_path / "fig-1.tex").exists()


@pytest.mark.media
@pytest.mark.skipif(not tooldeps.tool_present(imagemagick.CONVERT_SPEC), reason="needs ImageMagick")
def test_how_alike_two_drawings_are(tmp_path):
    def drawn(name, *ink):
        wide = 200
        pixels = bytearray(b"\xff" * wide * wide)
        for left, top, right, bottom in ink:
            for y in range(top, bottom):
                pixels[y * wide + left:y * wide + right] = bytes(right - left)
        path = str(tmp_path / name)
        pdfocr.write_png(path, pdfocr.Greys(wide, wide, bytes(pixels)))
        return path

    frame = [(20, 20, 180, 24), (20, 176, 180, 180), (20, 20, 24, 180),
             (176, 20, 180, 180)]
    one = drawn("one.png", *frame)
    assert aitikz.likeness(one, drawn("two.png", *frame)) == pytest.approx(1)
    cross = drawn("three.png", (98, 20, 102, 180), (20, 98, 180, 102))
    assert aitikz.likeness(one, cross) < 0.7
    assert aitikz.likeness(one, drawn("none.png")) < 0.7
