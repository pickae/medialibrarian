"""The white box for medialib/lib/thumbnails.py.

Which image next to a release becomes the cover, what the extraction and the
embedding reach for, and what a sidecar does to the cover a transcode already
pulled from the source. What is pinned here: the ladder over the tree, the
extraction and the embedding's dispatch and file dance through the shared tool
stub, the exact argv each tool call hands its tool, the branches the tuning
values fall into, and the exit status the last command of each function leaves
behind. """

import contextlib
import os
import pathlib
import sys

import pytest

from medialib.lib import aicover, llmclient, modelmeter, onlinecover, statusline, thumbnails

pytestmark = pytest.mark.stubbed


class _Proc:
    def __init__(self, returncode=0):
        self.returncode = returncode


class _Run:
    """The command runner stand-in: per-tool canned results and per-tool write
    lists, consumed in call order, the argv of every call recorded."""

    def __init__(self, results=None, writes=None):
        self.results = results or {}
        self.writes = writes or {}
        self.calls = []
        self._rc_index = {}
        self._write_index = {}

    def __call__(self, argv, may_fail=False):
        name = os.path.basename(str(argv[0]))
        self.calls.append(list(argv))
        rcs = self.results.get(name, [0])
        i = self._rc_index.get(name, 0)
        self._rc_index[name] = i + 1
        rc = rcs[min(i, len(rcs) - 1)]
        writes = self.writes.get(name, [])
        j = self._write_index.get(name, 0)
        if j < len(writes):
            with open(writes[j], "wb") as handle:
                handle.write(b"")
            self._write_index[name] = j + 1
        return _Proc(rc)

    def called(self, name):
        return [c for c in self.calls if os.path.basename(str(c[0])) == name]


class _Covers:
    """The cover writer stand-in: every (audio, cover) pair recorded, and a
    canned status per call.

    Embedding is a function call rather than a subprocess, so the assertion is
    on the call.
    """

    def __init__(self, statuses=None):
        self.statuses = list(statuses or [])
        self.calls = []

    def __call__(self, audio, cover):
        self.calls.append((audio, cover))
        return self.statuses.pop(0) if self.statuses else 0


@pytest.fixture
def covers(monkeypatch):
    recorder = _Covers()
    monkeypatch.setattr(thumbnails.mutagentags, "embed_cover", recorder)
    return recorder


JPEG = b"\xff\xd8\xff"


def _folder(base, names):
    """Empty files (a name may hold '/' to nest), but for a .jpg, which holds
    the first bytes of one."""
    for name in names:
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(JPEG if name.endswith(".jpg") else b"")


def _file_with_size(base, name, size):
    path = base / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(JPEG.ljust(size, b"\0")[:size])


def _stub_bin(base, tools):
    """A PATH holding executable stand-ins for just the named tools."""
    binstub = base / "stubbin"
    binstub.mkdir(exist_ok=True)
    for tool in tools:
        (binstub / tool).write_text("#!/bin/sh\nexit 0\n")
        (binstub / tool).chmod(0o755)
    return str(binstub)


@pytest.fixture
def isolated_env(monkeypatch, tmp_path):
    """A PYTHON_BIN that is never run; the PATH is set per test."""
    monkeypatch.setenv("PYTHON_BIN", str(tmp_path / "python3"))
    monkeypatch.delenv("LOG_TIMESTAMPS", raising=False)
    return tmp_path


################################################################################
# chooseThumbnail: the ladder
################################################################################
def test_the_only_image_is_the_cover(tmp_path, isolated_env):
    _folder(tmp_path, ["artwork.jpg"])
    assert thumbnails.choose_thumbnail(str(tmp_path)) == str(tmp_path / "artwork.jpg")


def test_a_non_image_is_never_the_cover(tmp_path, isolated_env):
    _folder(tmp_path, ["artwork.png", "notes.txt"])
    assert thumbnails.choose_thumbnail(str(tmp_path)) == str(tmp_path / "artwork.png")


def test_a_folder_with_no_image_at_all(tmp_path, isolated_env):
    _folder(tmp_path, ["notes.txt", "booklet.pdf"])
    assert thumbnails.choose_thumbnail(str(tmp_path)) == ""


def test_the_ladder_rung_by_rung(tmp_path, isolated_env):
    cases = [
        (["artwork.jpg", "back.jpg"], "back.jpg"),
        (["back.jpg", "folder.jpg"], "folder.jpg"),
        (["folder.jpg", "inlay.jpg"], "inlay.jpg"),
        (["inlay.jpg", "cover.jpg"], "cover.jpg"),
        (["cover.jpg", "front.jpg"], "front.jpg"),
        (["front.jpg", "cover front.jpg"], "cover front.jpg"),
    ]
    for names, winner in cases:
        sub = tmp_path / "-".join(names)
        _folder(sub, names)
        assert thumbnails.choose_thumbnail(str(sub)) == str(sub / winner), names


def test_a_back_cover_does_not_win_the_cover_rung(tmp_path, isolated_env):
    _folder(tmp_path, ["back cover.jpg", "front.jpg"])
    assert thumbnails.choose_thumbnail(str(tmp_path)) == str(tmp_path / "front.jpg")


def test_every_image_extension_reaches_the_top(tmp_path, isolated_env):
    for ext in ("jpg", "png", "webp", "avif"):
        sub = tmp_path / ext
        _folder(sub, ["artwork.jpg", f"cover.{ext}"])
        assert thumbnails.choose_thumbnail(str(sub)) == str(sub / f"cover.{ext}")


def test_a_directory_named_like_an_image_is_not_a_cover(tmp_path, isolated_env):
    for ext in ("png", "webp", "avif"):
        (tmp_path / f"art.{ext}").mkdir()
    _folder(tmp_path, ["notes.txt"])
    assert thumbnails.choose_thumbnail(str(tmp_path)) == ""
    _folder(tmp_path, ["real.jpg"])
    assert thumbnails.choose_thumbnail(str(tmp_path)) == str(tmp_path / "real.jpg")


def test_a_link_wearing_an_image_name_is_not_a_cover(tmp_path, isolated_env):
    _folder(tmp_path, ["real.jpg"])
    (tmp_path / "link.jpg").symlink_to(tmp_path / "real.jpg")
    assert thumbnails.choose_thumbnail(str(tmp_path)) == str(tmp_path / "real.jpg")


def test_names_match_case_insensitively_the_way_find_does(tmp_path, isolated_env):
    _folder(tmp_path, ["BACK.jpg"])
    assert thumbnails.choose_thumbnail(str(tmp_path)) == str(tmp_path / "BACK.jpg")
    # the fold is the C library's: U+0130 lower-cases to a bare "i", not to
    # "i" plus a combining dot the way str.lower would
    assert thumbnails._iname("İstanbul.jpg", "*istanbul*")
    assert not thumbnails._iname("İstanbul.jpg", "*i̇stanbul*")


################################################################################
# extractThumbnail: which source the cover comes from
################################################################################
def test_a_scan_pdf_beats_a_booklet_pdf(tmp_path, isolated_env, monkeypatch):
    _folder(tmp_path, ["scan.pdf", "booklet.pdf"])
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["pdftoppm"]))
    assert thumbnails.extract_thumbnail(str(tmp_path), "ram/track01", 100, False, run) == 0
    assert run.called("pdftoppm") == [
        ["pdftoppm", str(tmp_path / "scan.pdf"), "ram/track01", "-jpeg", "-rx", "100",
         "-ry", "100", "-f", "1", "-singlefile"]]


def test_a_booklet_pdf_without_a_scan(tmp_path, isolated_env, monkeypatch):
    _folder(tmp_path, ["booklet.pdf"])
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["pdftoppm"]))
    thumbnails.extract_thumbnail(str(tmp_path), "ram/track01", 100, False, run)
    assert run.called("pdftoppm")[0][1] == str(tmp_path / "booklet.pdf")


def test_a_host_without_poppler_forgets_the_pdf_and_warns(tmp_path, isolated_env,
                                                          monkeypatch, capsys):
    _folder(tmp_path, ["booklet.pdf", "a.opus"])
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["ffmpeg"]))
    status = thumbnails.extract_thumbnail(str(tmp_path), "ram/track01", 100, False, run)
    assert status == 0
    assert "pdftoppm not installed" in capsys.readouterr().err
    assert run.called("ffmpeg") == [
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info",
         "-i", str(tmp_path / "a.opus"), "-an", "-vcodec", "copy",
         "ram/track01.jpg"]]


def test_an_opus_cover_detours_over_mka_when_mkvtoolnix_is_there(tmp_path,
                                                                  isolated_env,
                                                                  monkeypatch):
    monkeypatch.chdir(tmp_path)
    _folder(tmp_path, ["a.opus"])
    (tmp_path / "ram").mkdir()
    run = _Run(writes={"mkvmerge": ["ram/track01.extract.mka"],
                       "mkvextract": ["ram/track01.jpg"]})
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["pdftoppm", "mkvmerge", "mkvextract"]))
    assert thumbnails.extract_thumbnail(str(tmp_path), "ram/track01", 100, True, run) == 0
    assert run.called("mkvmerge") == [
        ["mkvmerge", "--quiet", "-o", "ram/track01.extract.mka",
         "--no-chapters", str(tmp_path / "a.opus")]]
    assert run.called("mkvextract") == [
        ["mkvextract", "--quiet", "ram/track01.extract.mka", "attachments",
         "1:ram/track01.jpg"]]
    assert not (tmp_path / "ram" / "track01.extract.mka").exists()
    assert (tmp_path / "ram" / "track01.jpg").exists()


def test_an_opus_cover_without_mkvtoolnix_goes_through_ffmpeg(tmp_path, isolated_env,
                                                              monkeypatch):
    _folder(tmp_path, ["a.opus"])
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["pdftoppm", "ffmpeg"]))
    thumbnails.extract_thumbnail(str(tmp_path), "ram/track01", 100, False, run)
    assert run.called("ffmpeg")[0][-3:] == ["-vcodec", "copy", "ram/track01.jpg"]


def test_the_audio_sources_are_tried_in_order(tmp_path, isolated_env,
                                                             monkeypatch):
    for names, tool_input in ((["a.opus", "b.mp3", "c.flac", "d.m4a"], "a.opus"),
                              (["b.mp3", "c.flac"], "b.mp3"),
                              (["c.flac", "d.m4a"], "c.flac"),
                              (["d.M4A"], "d.M4A")):
        sub = tmp_path / names[0]
        _folder(sub, names)
        run = _Run()
        monkeypatch.setenv("PATH", _stub_bin(sub, ["pdftoppm", "ffmpeg"]))
        thumbnails.extract_thumbnail(str(sub), "ram/track01", 100, False, run)
        assert run.called("ffmpeg")[0][6] == str(sub / tool_input)


def test_neither_pdf_nor_audio_is_a_status_zero_and_no_call(tmp_path, isolated_env,
                                                            monkeypatch):
    _folder(tmp_path, ["notes.txt"])
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    assert thumbnails.extract_thumbnail(str(tmp_path), "ram/track01", 100, False, run) == 0
    assert run.calls == []


def test_pdftoppm_s_own_status_is_the_functions(tmp_path, isolated_env, monkeypatch):
    _folder(tmp_path, ["booklet.pdf"])
    run = _Run(results={"pdftoppm": [3]})
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["pdftoppm"]))
    assert thumbnails.extract_thumbnail(str(tmp_path), "ram/track01", 100, False, run) == 3


################################################################################
# embedThumbnail: get it to a sane size, then write it in
#
# The audio files are looked up next to the CURRENT directory, so each case
# runs from inside its own folder.
################################################################################
def test_no_image_and_no_extraction_is_a_status_zero(tmp_path, isolated_env,
                                                     monkeypatch):
    d = tmp_path / "case"
    _folder(d, ["notes.txt"])
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    assert thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script",
        run) == 0
    assert run.calls == []


def test_a_small_jpg_is_copied_not_converted(tmp_path, isolated_env, monkeypatch):
    d = tmp_path / "case"
    _file_with_size(d, "art.jpg", 10)
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    assert thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script",
        run) == 0
    assert (d / "ram" / "track01.output.jpg").is_file()
    assert run.calls == []


def test_a_large_file_is_converted_with_the_tuning(tmp_path, isolated_env,
                                                   monkeypatch):
    d = tmp_path / "case"
    _file_with_size(d, "art.jpg", 100)
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    run = _Run(writes={"convert": ["ram/track01.output.jpg"]})
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["convert"]))
    thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script", run)
    assert run.called("convert") == [
        ["convert", "-quiet", "jpeg:%s" % (d / "art.jpg"), "-quality", "90",
         "-resize", "1024x1024>", "ram/track01.output.jpg"]]


def test_a_non_jpg_is_converted_however_small(tmp_path, isolated_env, monkeypatch):
    d = tmp_path / "case"
    _file_with_size(d, "art.png", 2)
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    run = _Run(writes={"convert": ["ram/track01.output.jpg"]})
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["convert"]))
    thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script", run)
    assert run.called("convert")[0][2] == "png:%s" % (d / "art.png")


def test_the_jpg_check_is_case_sensitively_exact(tmp_path, isolated_env, monkeypatch):
    d = tmp_path / "case"
    _file_with_size(d, "art.JPG", 2)
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    run = _Run(writes={"convert": ["ram/track01.output.jpg"]})
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["convert"]))
    thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script", run)
    assert run.called("convert")


@pytest.fixture
def source_tree(tmp_path):
    """convert-and-concat's layout: an intermediate tree holding the audio
    alone, and the source folder beside it holding the rest."""
    from medialib.lib import runcontext
    tree, source = tmp_path / "tree", tmp_path / "source"
    (tree / "case" / "ram").mkdir(parents=True)
    (source / "case").mkdir(parents=True)
    runcontext.settle(onlinecover.SOURCE_TREE_VARIABLE,
                      "%s\t%s" % (tree, source))
    yield tree / "case", source / "case"
    runcontext.forget(onlinecover.SOURCE_TREE_VARIABLE)


def test_a_cover_image_beside_the_source_is_the_cover(source_tree, isolated_env,
                                                      monkeypatch, tmp_path):
    d, source = source_tree
    _folder(d, ["a.opus"])
    _file_with_size(source, "folder.jpg", 10)
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["ffmpeg"]))
    thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script", run)
    assert (d / "ram" / "track01.output.jpg").is_file()
    assert run.called("ffmpeg") == []


def test_a_booklet_beside_the_source_is_read_before_the_embedded_art(
        source_tree, isolated_env, monkeypatch, tmp_path):
    d, source = source_tree
    _folder(d, ["a.opus"])
    _folder(source, ["Booklet.pdf"])
    monkeypatch.chdir(d)
    run = _Run(writes={"pdftoppm": ["ram/track01.jpg"]})
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["pdftoppm", "ffmpeg"]))
    thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script", run)
    assert run.called("pdftoppm")[0][1] == str(source / "Booklet.pdf")
    assert run.called("ffmpeg") == []


def test_the_extraction_falls_through_when_no_image_was_chosen(tmp_path,
                                                                isolated_env,
                                                                monkeypatch):
    d = tmp_path / "case"
    _folder(d, ["a.opus"])
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    run = _Run(writes={"ffmpeg": ["ram/track01.jpg"]})
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["pdftoppm", "ffmpeg"]))
    thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script", run)
    assert run.called("ffmpeg")[0][-1] == "ram/track01.jpg"


def test_an_opus_output_is_embedded_through_mutagen(tmp_path, isolated_env,
                                                    monkeypatch, covers):
    d = tmp_path / "case"
    _folder(d, ["art.jpg", "track01.opus"])
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    assert thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script",
        run) == 0
    assert covers.calls == [("track01.opus", "ram/track01.output.jpg")]
    assert not (d / "ram" / "track01.output.jpg").exists()


def test_two_outputs_in_one_run_never_share_a_temp_thumbnail(tmp_path,
                                                             isolated_env,
                                                             monkeypatch,
                                                             covers):
    """The path is derived from the OUTPUT name, so two workers of one parallel
    run cannot delete each other's in-flight cover.
    """
    d = tmp_path / "case"
    _folder(d, ["art.jpg", "Album One.opus", "Album Two.opus"])
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    for base in ("Album One", "Album Two"):
        thumbnails.embed_thumbnail(str(d), base, 100, 90, "1024x1024", 100,
                                   False, "ram", "script", _Run())
    temps = [cover for _audio, cover in covers.calls]
    assert len(temps) == 2
    assert len(set(temps)) == 2, temps


def test_a_flac_output_beats_an_mp3_in_the_dispatch(tmp_path, isolated_env,
                                                    monkeypatch, covers):
    d = tmp_path / "case"
    _folder(d, ["art.jpg", "track01.mp3", "track01.flac"])
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script", run)
    assert covers.calls[0][0] == "track01.flac"
    assert not run.called("ffmpeg")


@pytest.mark.parametrize("ext", ["mp3", "m4b", "opus", "flac"])
def test_every_format_has_its_cover_written_into_the_book_itself(
        tmp_path, isolated_env, monkeypatch, ext):
    d = tmp_path / "case"
    _folder(d, ["art.jpg", "track01." + ext])
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    covers = _Covers()
    monkeypatch.setattr(thumbnails.mutagentags, "embed_cover", covers)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["ffmpeg"]))
    assert thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script",
        run) == 0
    assert covers.calls == [("track01." + ext, "ram/track01.output.jpg")]
    assert not run.called("ffmpeg")
    assert not (d / "ram" / "track01.output.jpg").exists()


@pytest.mark.parametrize("ext", ["mp3", "m4b"])
def test_a_cover_that_cannot_be_written_leaves_the_book(
        tmp_path, isolated_env, monkeypatch, capsys, ext):
    d = tmp_path / "case"
    _folder(d, ["art.jpg"])
    (d / ("track01." + ext)).write_bytes(b"the audio")
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    monkeypatch.setattr(thumbnails.mutagentags, "embed_cover", _Covers([1]))
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    assert thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script",
        _Run()) == 0
    assert (d / ("track01." + ext)).read_bytes() == b"the audio"
    assert "keeps what it had" in "".join(capsys.readouterr())


def test_a_jpg_that_holds_no_jpeg_goes_through_the_converter(
        tmp_path, isolated_env, monkeypatch):
    d = tmp_path / "case"
    _folder(d, ["track01.mp3"])
    (d / "cover.jpg").write_bytes(b"not a picture")
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    covers = _Covers()
    monkeypatch.setattr(thumbnails.mutagentags, "embed_cover", covers)
    run = _Run(results={"convert": [1]})
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["convert"]))
    assert thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script",
        run) == 0
    assert run.called("convert")
    assert covers.calls == []


def test_a_macos_resource_fork_is_no_cover(tmp_path):
    _folder(tmp_path, ["._cover.jpg", "art.jpg"])
    assert thumbnails.choose_thumbnail(str(tmp_path)) == str(tmp_path / "art.jpg")


def test_no_audio_file_is_a_status_zero(tmp_path, isolated_env, monkeypatch):
    d = tmp_path / "case"
    _folder(d, ["art.jpg"])
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    assert thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script",
        run) == 0


################################################################################
# applyCover: the sidecar overrides, then the embed decides
################################################################################
def test_the_webp_sidecar_beats_the_jpg_sidecar(tmp_path, isolated_env,
                                                monkeypatch):
    d = tmp_path / "case"
    _folder(d, ["in/track 01.webp", "in/track 01.jpg"])
    for sub in ("out", "tmp"):
        (d / sub).mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    thumbnails.apply_cover(
        "track 01.mp3", "out/track 01.opus", 100, 90, "512x512",
        "in", "out", "tmp", "out/track 01.opus", "script", run)
    assert (d / "tmp" / "tempCover.jpg").is_file()


def test_no_sidecar_and_no_pulled_cover_does_nothing(tmp_path, isolated_env,
                                                     monkeypatch):
    d = tmp_path / "case"
    _folder(d, ["in/track 01.mp3"])
    for sub in ("out", "tmp"):
        (d / sub).mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    assert thumbnails.apply_cover(
        "track 01.mp3", "out/track 01.opus", 100, 90, "512x512",
        "in", "out", "tmp", "out/track 01.opus", "script", run) == 0
    assert run.calls == []


def test_a_pulled_cover_is_embedded_even_without_a_sidecar(tmp_path,
                                                            isolated_env,
                                                            monkeypatch,
                                                            covers):
    d = tmp_path / "case"
    _file_with_size(d, "tmp/tempCover.jpg", 10)
    (d / "out").mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    assert thumbnails.apply_cover(
        "track 01.mp3", "out/track 01.opus", 100, 90, "512x512",
        "in", "out", "tmp", "out/track 01.opus", "script", run) == 0
    assert covers.calls == [("out/track 01.opus", "tmp/cover.jpg")]


def test_a_large_sidecar_is_scaled_the_big_cover_way(tmp_path, isolated_env,
                                                     monkeypatch):
    d = tmp_path / "case"
    _file_with_size(d, "in/track 01.jpg", 100)
    for sub in ("out", "tmp"):
        (d / sub).mkdir()
    monkeypatch.chdir(d)
    run = _Run(writes={"convert": ["tmp/cover.jpg"]})
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["convert"]))
    thumbnails.apply_cover(
        "track 01.mp3", "out/track 01.opus", 100, 90, "512x512",
        "in", "out", "tmp", "out/track 01.opus", "script", run)
    assert run.called("convert") == [
        ["convert", "jpeg:tmp/tempCover.jpg", "-quality", "90",
         "-resize", "512x512>", "tmp/cover.jpg"]]


def test_a_webp_sidecar_is_read_as_the_webp_it_is(tmp_path, isolated_env,
                                                  monkeypatch):
    """It is copied under the .jpg name, so the name cannot pick its coder;
    its bytes do, and anything that is not a picture is never let pick one."""
    d = tmp_path / "case"
    (d / "in").mkdir(parents=True)
    (d / "in" / "track 01.webp").write_bytes(
        b"RIFF\x10\0\0\0WEBPVP8 " + b"\0" * 100)
    for sub in ("out", "tmp"):
        (d / sub).mkdir()
    monkeypatch.chdir(d)
    run = _Run(writes={"convert": ["tmp/cover.jpg"]})
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["convert"]))
    thumbnails.apply_cover(
        "track 01.mp3", "out/track 01.opus", 100, 90, "512x512",
        "in", "out", "tmp", "out/track 01.opus", "script", run)
    assert run.called("convert")[0][1] == "webp:tmp/tempCover.jpg"


def test_a_sidecar_below_the_threshold_is_copied(tmp_path, isolated_env,
                                                 monkeypatch):
    d = tmp_path / "case"
    _file_with_size(d, "in/track 01.jpg", 10)
    for sub in ("out", "tmp"):
        (d / sub).mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    thumbnails.apply_cover(
        "track 01.mp3", "out/track 01.opus", 100, 90, "512x512",
        "in", "out", "tmp", "out/track 01.opus", "script", run)
    assert (d / "tmp" / "cover.jpg").is_file()
    assert not run.called("convert")


def test_the_sidecar_copies_in_the_output_are_dropped_only_on_success(
        tmp_path, isolated_env, monkeypatch):
    for embeds, rc in (("yes", 0), ("no", 1)):
        d = tmp_path / embeds
        _folder(d, ["in/track 01.jpg", "out/track 01.jpg", "out/track 01.webp"])
        (d / "tmp").mkdir()
        monkeypatch.chdir(d)
        run = _Run()
        covers = _Covers([rc])
        monkeypatch.setattr(thumbnails.mutagentags, "embed_cover", covers)
        monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
        status = thumbnails.apply_cover(
            "track 01.mp3", "out/track 01.opus", 100, 90, "512x512",
            "in", "out", "tmp", "out/track 01.opus", "script", run)
        # the function's last command is an if without an else, so the
        # status is zero even when the embed refused
        assert status == 0
        if embeds == "yes":
            assert not (d / "out" / "track 01.jpg").exists()
            assert not (d / "out" / "track 01.webp").exists()
        else:
            assert (d / "out" / "track 01.jpg").is_file()
            assert (d / "out" / "track 01.webp").is_file()


def test_the_target_defaults_to_the_opus(tmp_path, isolated_env, monkeypatch,
                                         covers):
    d = tmp_path / "case"
    _file_with_size(d, "in/track 01.jpg", 10)
    for sub in ("out", "tmp"):
        (d / sub).mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    thumbnails.apply_cover(
        "track 01.mp3", None, 100, 90, "512x512",
        "in", "out", "tmp", "out/track 01.opus", "script", run)
    assert covers.calls[0][0] == "out/track 01.opus"


################################################################################
# where a cover came from: the sidecar, the source, or a search - said under -v
################################################################################
def test_a_sidecar_cover_says_it_is_a_sidecar(tmp_path, isolated_env,
                                              monkeypatch, covers):
    """The sidecar wins whatever <origin> was: it is the cover, and the line
    says so, not the source a non-sidecar cover would have come from."""
    said = []
    monkeypatch.setattr(thumbnails, "_detail", said.append)
    d = tmp_path / "case"
    _file_with_size(d, "in/track 01.jpg", 10)
    for sub in ("out", "tmp"):
        (d / sub).mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    thumbnails.apply_cover(
        "track 01.mp3", "out/track 01.opus", 100, 90, "512x512",
        "in", "out", "tmp", "out/track 01.opus", "script", run,
        origin="an online search")
    assert said == ["    track 01.mp3: cover from a sidecar image, 10 B, "
                    "kept at its own size"]


def test_a_pulled_cover_says_the_source_it_came_from(tmp_path, isolated_env,
                                                     monkeypatch, covers):
    said = []
    monkeypatch.setattr(thumbnails, "_detail", said.append)
    d = tmp_path / "case"
    _file_with_size(d, "tmp/tempCover.jpg", 10)
    (d / "out").mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    thumbnails.apply_cover(
        "track 01.mp3", "out/track 01.opus", 100, 90, "512x512",
        "in", "out", "tmp", "out/track 01.opus", "script", run,
        origin="the source's own art")
    assert said == ["    track 01.mp3: cover from the source's own art, 10 B, "
                    "kept at its own size"]


def test_a_cover_taken_online_says_so(tmp_path, isolated_env, monkeypatch,
                                      covers):
    said = []
    monkeypatch.setattr(thumbnails, "_detail", said.append)
    d = tmp_path / "case"
    _file_with_size(d, "tmp/tempCover.jpg", 10)
    (d / "out").mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    thumbnails.apply_cover(
        "track 01.mp3", "out/track 01.opus", 100, 90, "512x512",
        "in", "out", "tmp", "out/track 01.opus", "script", run,
        origin="an online search")
    assert said == ["    track 01.mp3: cover from an online search, 10 B, "
                    "kept at its own size"]


################################################################################
# extractSourceCover: the cover already inside the file
################################################################################
def test_a_matroska_source_is_asked_for_its_attachment_first(tmp_path,
                                                              isolated_env,
                                                              monkeypatch):
    monkeypatch.chdir(tmp_path)
    _folder(tmp_path, ["src.mka"])
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["mkvextract", "ffmpeg"]))
    assert thumbnails.extract_source_cover("src.mka", "tmp", run) == 0
    assert run.called("mkvextract") == [
        ["mkvextract", "src.mka", "attachments", "1:tmp/tempCover.jpg"]]
    assert not run.called("ffmpeg")


def test_a_matroska_source_whose_attachment_fails_falls_back_to_ffmpeg(
        tmp_path, isolated_env, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _folder(tmp_path, ["src.mkv"])
    run = _Run(results={"mkvextract": [1]})
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["mkvextract", "ffmpeg"]))
    assert thumbnails.extract_source_cover("src.mkv", "tmp", run) == 0
    assert run.called("ffmpeg") == [
        ["ffmpeg", "-nostdin", "-i", "src.mkv", "-an", "-c:v", "copy",
         "tmp/tempCover.jpg"]]


def test_the_matroska_test_is_case_insensitive_the_shells_way(tmp_path,
                                                               isolated_env,
                                                               monkeypatch):
    monkeypatch.chdir(tmp_path)
    _folder(tmp_path, ["SRC.MKV"])
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["mkvextract", "ffmpeg"]))
    thumbnails.extract_source_cover("SRC.MKV", "tmp", run)
    assert run.called("mkvextract")


def test_a_non_matroska_source_goes_straight_to_ffmpeg(tmp_path, isolated_env,
                                                       monkeypatch):
    monkeypatch.chdir(tmp_path)
    _folder(tmp_path, ["src.mp3"])
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["mkvextract", "ffmpeg"]))
    assert thumbnails.extract_source_cover("src.mp3", "tmp", run) == 0
    assert run.called("ffmpeg")[0][3] == "src.mp3"
    assert not run.called("mkvextract")


def test_a_failed_extraction_is_still_a_status_zero(tmp_path, isolated_env,
                                                    monkeypatch):
    monkeypatch.chdir(tmp_path)
    _folder(tmp_path, ["src.mp3"])
    run = _Run(results={"ffmpeg": [1]})
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["ffmpeg"]))
    assert thumbnails.extract_source_cover("src.mp3", "tmp", run) == 0

class TestTheRealRunner:
    """A cover step's tool is heard from only when it failed, and not even
    then when failing was an answer."""

    @pytest.fixture(autouse=True)
    def plain(self, monkeypatch):
        monkeypatch.delenv("LOG_TIMESTAMPS", raising=False)
        monkeypatch.setattr(statusline.state, "row", "")

    def _tool(self, script):
        return [sys.executable, "-c", script]

    def test_a_failed_step_is_a_warning_in_the_tools_words(self, capfd):
        thumbnails._run(self._tool("print('no such stream'); exit(1)"))
        err = capfd.readouterr().err
        assert err.startswith("==> WARNING: cover not written, so the book "
                              "keeps what it had")
        assert "    | no such stream\n" in err

    def test_one_that_may_fail_says_nothing(self, capfd):
        done = thumbnails._run(self._tool("print('no cover'); exit(1)"),
                               may_fail=True)
        assert done.returncode == 1
        assert capfd.readouterr() == ("", "")

    def test_one_that_worked_says_nothing(self, capfd):
        thumbnails._run(self._tool("print('chatter')"))
        assert capfd.readouterr() == ("", "")


################################################################################
# where the cover came from: the rung and the file, said under -v
################################################################################
def test_the_image_rung_says_the_file_it_came_from(tmp_path, isolated_env,
                                                   monkeypatch):
    said = []
    monkeypatch.setattr(thumbnails, "_detail", said.append)
    d = tmp_path / "case"
    _file_with_size(d, "folder.jpg", 10)
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
    thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script",
        run)
    assert said == ["    Cover from the image file folder.jpg in the input"]


def test_the_pdf_rung_says_the_booklet_it_came_from(tmp_path, isolated_env,
                                                    monkeypatch):
    said = []
    monkeypatch.setattr(thumbnails, "_detail", said.append)
    d = tmp_path / "case"
    _folder(d, ["booklet.pdf", "track01.opus"])
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    run = _Run(writes={"pdftoppm": ["ram/track01.jpg"]})
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["pdftoppm"]))
    thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script",
        run)
    assert said == ["    Cover from the first page of the PDF booklet "
                    "booklet.pdf"]


def test_the_embedded_rung_says_the_file_it_came_from(tmp_path, isolated_env,
                                                      monkeypatch):
    said = []
    monkeypatch.setattr(thumbnails, "_detail", said.append)
    d = tmp_path / "case"
    _folder(d, ["track01.mp3"])
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    run = _Run(writes={"ffmpeg": ["ram/track01.jpg"]})
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["pdftoppm", "ffmpeg"]))
    thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script",
        run)
    assert said == ["    Cover from the art embedded in track01.mp3"]


def test_a_file_that_carries_no_art_says_nothing(tmp_path, isolated_env,
                                                 monkeypatch):
    """An extraction that leaves no picture behind is not a cover: the line
    is the rung's, and a rung that came up empty says no rung - the online
    rung's answer is a normal-verbosity line, not this rung's."""
    said = []
    monkeypatch.setattr(thumbnails, "_detail", said.append)
    # The autouse environment keeps the search off; this one is about a rung
    # that was reached, so it is turned back on, with the network stood in
    # for.
    monkeypatch.setenv("coverSearch", "on")
    monkeypatch.setattr(onlinecover, "curl_text", lambda url: None)
    monkeypatch.setattr(onlinecover, "ytdlp_search", lambda search: None)
    d = tmp_path / "case"
    _folder(d, ["track01.mp3"])
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["pdftoppm", "ffmpeg"]))
    thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script",
        run)
    assert said == []


def test_a_disabled_online_search_says_so(tmp_path, isolated_env, monkeypatch):
    said = []
    monkeypatch.setattr(thumbnails, "_detail", said.append)
    monkeypatch.setattr(thumbnails.onlinecover, "enabled", lambda: False)
    d = tmp_path / "case"
    _folder(d, ["track01.mp3"])
    (d / "ram").mkdir()
    monkeypatch.chdir(d)
    run = _Run()
    monkeypatch.setenv("PATH", _stub_bin(tmp_path, ["pdftoppm", "ffmpeg"]))
    thumbnails.embed_thumbnail(
        str(d), "track01", 100, 90, "1024x1024", 100, False, "ram", "script",
        run)
    assert said == ["    No cover looked for online: the coverSearch "
                    "setting is off"]


class TestTheModelRung:
    """Below the catalogue search, the model; and a cover found online by
    either is kept in the input folder."""

    def _folder(self, tmp_path):
        d = tmp_path / "The Quiet Orchard"
        d.mkdir()
        (d / "01.mp3").write_bytes(b"x")
        return d

    def _found(self, data=b"\xff\xd8\xffimage"):
        def find(*args, **kwargs):
            dest = (args[4] if len(args) > 4 else args[3]) + ".jpg"
            with open(dest, "wb") as handle:
                handle.write(data)
            return dest
        return find

    def test_the_model_is_asked_where_the_catalogues_found_nothing(
            self, tmp_path, monkeypatch):
        d = self._folder(tmp_path)
        asked = []
        monkeypatch.setattr(onlinecover, "book_cover", lambda *a, **k: "")
        find = self._found()

        def model(*args, **kwargs):
            asked.append((args[1], kwargs.get("meter_file")))
            return find(*args, **kwargs)
        monkeypatch.setattr(thumbnails.aicover, "book_cover", model)
        image = thumbnails._online_thumbnail(
            str(d), (), str(tmp_path / "The Quiet Orchard"), "meter")
        assert image and asked == [("The Quiet Orchard", "meter")]
        assert (d / "cover.jpg").read_bytes() == b"\xff\xd8\xffimage"

    def test_a_catalogue_cover_is_kept_and_the_model_not_asked(
            self, tmp_path, monkeypatch):
        d = self._folder(tmp_path)
        monkeypatch.setattr(onlinecover, "book_cover", self._found())
        monkeypatch.setattr(thumbnails.aicover, "book_cover",
                            lambda *a, **k: pytest.fail("the model was asked"))
        assert thumbnails._online_thumbnail(str(d), (), str(tmp_path / "book"))
        assert (d / "cover.jpg").is_file()

    def test_a_kept_cover_never_replaces_a_file(self, tmp_path):
        d = self._folder(tmp_path)
        (d / "cover.jpg").write_bytes(b"theirs")
        found = tmp_path / "found.png"
        found.write_bytes(b"ours")
        (d / "cover.png").write_bytes(b"theirs too")
        kept = thumbnails._keep_in_input(str(found), str(d))
        assert kept == str(d / "cover (2).png")
        assert (d / "cover.png").read_bytes() == b"theirs too"
        assert (d / "cover (2).png").read_bytes() == b"ours"

    def test_a_folder_that_takes_no_file_still_gives_the_cover(self, tmp_path):
        found = tmp_path / "found.jpg"
        found.write_bytes(b"ours")
        assert thumbnails._keep_in_input(str(found), str(tmp_path / "gone")) == ""


class _VisionModel:
    """Stand-in vision model for folder cover look tests."""

    def __init__(self, answer, *, sees=True, name="vision-stand-in"):
        self.answer = answer
        self.sees = sees
        self.name = name
        self.model = name
        self.shown = []

    @contextlib.contextmanager
    def serving(self, log):
        yield self

    def sees_images(self):
        return self.sees

    def ask(self, system, prompt, tally=None, images=()):
        self.shown.append((system, prompt, list(images)))
        if isinstance(self.answer, Exception):
            raise self.answer
        if tally is not None:
            tally.add(0.5, 12, 300)
        return self.answer


class TestFolderCoverLook:
    """When no cover-name rung matches and two or more images sit in the
    folder, a vision model picks the front cover; otherwise today's rules
    stand unchanged."""

    @pytest.fixture(autouse=True)
    def _enable_look(self, monkeypatch):
        monkeypatch.setenv(aicover.LOOK_SWITCH_VARIABLE, "on")

    @staticmethod
    def _as_is(path, dest):
        return path

    @staticmethod
    def _walk_images(folder):
        return [p for p in thumbnails._regular_files(str(folder))
                if thumbnails._is_image_name(os.path.basename(p))]

    def test_ladder_match_skips_model(self, tmp_path):
        _folder(tmp_path, ["scan01.jpg", "cover.jpg", "cd.jpg"])
        model = _VisionModel('{"choice": 1, "why": "first"}')
        picked = thumbnails.choose_thumbnail(
            str(tmp_path), lookers=[model], prepare=self._as_is)
        assert picked == str(tmp_path / "cover.jpg")
        assert model.shown == []

    def test_a_back_cover_alone_does_not_skip_the_model(self, tmp_path):
        _folder(tmp_path, ["Scans/Back.jpg", "Scans/Label.jpg",
                           "Scans/Page 01.jpg"])
        ordered = self._walk_images(tmp_path)
        front = next(p for p in ordered if p.endswith("Page 01.jpg"))
        model = _VisionModel('{"choice": %d, "why": "title and artwork"}'
                             % (ordered.index(front) + 1))
        picked = thumbnails.choose_thumbnail(
            str(tmp_path), lookers=[model], prepare=self._as_is)
        assert picked == front
        assert len(model.shown) == 1

    def test_the_back_cover_is_kept_when_the_model_sees_no_front(self, tmp_path):
        _folder(tmp_path, ["Scans/Label.jpg", "Scans/Back.jpg"])
        model = _VisionModel('{"choice": null, "why": "a disc and a back"}')
        picked = thumbnails.choose_thumbnail(
            str(tmp_path), lookers=[model], prepare=self._as_is)
        assert picked == str(tmp_path / "Scans" / "Back.jpg")

    def test_single_unnamed_image_skips_model(self, tmp_path):
        _folder(tmp_path, ["scan01.jpg", "notes.txt"])
        model = _VisionModel('{"choice": 1, "why": "only"}')
        picked = thumbnails.choose_thumbnail(
            str(tmp_path), lookers=[model], prepare=self._as_is)
        assert picked == str(tmp_path / "scan01.jpg")
        assert model.shown == []

    def test_two_or_more_unnamed_images_asks_model_and_picks_index(
            self, tmp_path, monkeypatch):
        book = tmp_path / "The Quiet Orchard"
        _folder(book, ["scan01.jpg", "cd.jpg", "booklet3.jpg"])
        ordered = self._walk_images(book)
        meter = tmp_path / "meter"
        logged = []
        monkeypatch.setattr(aicover, "_log", logged.append)
        model = _VisionModel('{"choice": 2, "why": "title and author on front"}')
        picked = thumbnails.choose_thumbnail(
            str(book), model_meter=str(meter), scratch_dir=str(tmp_path),
            lookers=[model], prepare=self._as_is)
        assert picked == ordered[1]
        assert len(model.shown) == 1
        _system, prompt, images = model.shown[0]
        assert images == ordered
        assert "The Quiet Orchard" in prompt
        assert any("Cover picked on sight of 3 folder images" in line
                   and os.path.basename(ordered[1]) in line
                   and "title and author on front" in line
                   for line in logged)
        _spans, tally = modelmeter.gathered(str(meter))
        assert (tally.requests, tally.tokens, tally.read) == (1, 12, 300)

    @pytest.mark.parametrize("answer", [
        '{"choice": null, "why": "all disc scans"}',
        '{"choice": 0, "why": "none is a cover"}',
        '{"choice": "none", "why": "only booklet pages"}',
    ])
    def test_model_none_falls_back_to_first_image(self, tmp_path, answer):
        _folder(tmp_path, ["scan01.jpg", "cd.jpg", "booklet3.jpg"])
        ordered = self._walk_images(tmp_path)
        model = _VisionModel(answer)
        picked = thumbnails.choose_thumbnail(
            str(tmp_path), lookers=[model], prepare=self._as_is)
        assert picked == ordered[0]
        assert len(model.shown) == 1

    @pytest.mark.parametrize("answer", [
        '{"choice": 9, "why": "out of range"}',
        '{"choice": -1, "why": "negative"}',
        '{"choice": true, "why": "bool is not an index"}',
        "I cannot decide",
    ])
    def test_out_of_range_or_bad_answer_falls_back_to_first_image(
            self, tmp_path, answer):
        _folder(tmp_path, ["scan01.jpg", "cd.jpg"])
        ordered = self._walk_images(tmp_path)
        model = _VisionModel(answer)
        picked = thumbnails.choose_thumbnail(
            str(tmp_path), lookers=[model], prepare=self._as_is)
        assert picked == ordered[0]
        assert len(model.shown) == 1

    def test_switch_off_falls_back_quietly(self, tmp_path, monkeypatch):
        monkeypatch.setenv(aicover.LOOK_SWITCH_VARIABLE, "off")
        logged = []
        monkeypatch.setattr(aicover, "_log", logged.append)
        _folder(tmp_path, ["scan01.jpg", "cd.jpg"])
        ordered = self._walk_images(tmp_path)
        model = _VisionModel('{"choice": 2, "why": "should not run"}')
        picked = thumbnails.choose_thumbnail(
            str(tmp_path), lookers=[model], prepare=self._as_is)
        assert picked == ordered[0]
        assert model.shown == []
        assert logged == []

    def test_no_vision_model_falls_back_quietly(self, tmp_path, monkeypatch):
        for name in (llmclient.API_VARIABLE, llmclient.URL_VARIABLE,
                     llmclient.HARNESS_VARIABLE):
            monkeypatch.delenv(name, raising=False)
        logged = []
        monkeypatch.setattr(aicover, "_log", logged.append)
        _folder(tmp_path, ["scan01.jpg", "cd.jpg"])
        ordered = self._walk_images(tmp_path)
        picked = thumbnails.choose_thumbnail(str(tmp_path), prepare=self._as_is)
        assert picked == ordered[0]
        assert logged == []

    def test_embed_thumbnail_meters_and_embeds_vision_pick(
            self, tmp_path, isolated_env, monkeypatch):
        d = tmp_path / "case"
        d.mkdir()
        (d / "scan01.jpg").write_bytes(JPEG + b"first-img")
        (d / "scan02.jpg").write_bytes(JPEG + b"second-img-cover")
        (d / "track01.opus").touch()
        ordered = self._walk_images(d)
        expected_bytes = pathlib.Path(ordered[1]).read_bytes()
        (d / "ram").mkdir()
        meter = tmp_path / "meter"
        embedded = []

        def record_embed(audio, cover):
            embedded.append((audio, cover, pathlib.Path(cover).read_bytes()))
            return 0

        monkeypatch.setattr(thumbnails.mutagentags, "embed_cover", record_embed)
        model = _VisionModel('{"choice": 2, "why": "front artwork"}')
        monkeypatch.setattr(aicover.llmroster, "optional",
                            lambda task: ([model], ""))
        monkeypatch.setattr(aicover, "_for_looking", self._as_is)
        monkeypatch.chdir(d)
        run = _Run()
        monkeypatch.setenv("PATH", _stub_bin(tmp_path, []))
        assert thumbnails.embed_thumbnail(
            str(d), "track01", 100, 90, "1024x1024", 100, False, "ram",
            "script", run, model_meter=str(meter)) == 0
        assert embedded == [
            ("track01.opus", "ram/track01.output.jpg", expected_bytes)]
        assert len(model.shown) == 1
        assert model.shown[0][2] == ordered
        assert modelmeter.gathered(str(meter))[1].requests == 1

