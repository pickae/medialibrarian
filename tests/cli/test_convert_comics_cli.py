"""`convert-comics` as a process: a tree of comic archives, one .cbz out of each.

The whole pipeline runs for real - pretreat, extract, `convert-images`,
`clean-folder-structure -n`, package - with only the two genuinely heavy
externals stood in for: ImageMagick, so no codecs are needed, and `fdupes`, whose
real self would delete one book's identical stub pages as duplicates of another's
and change the very counts under test. `zip` and `unzip` are the real ones,
because the archives are the thing being made.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import zipfile

import pytest

from medialib.cli import convert_comics
from tests import blackbox

pytestmark = pytest.mark.stubbed

# Fixed dimensions for every image, original and trimmed alike, so the trim finds
# nothing worth taking and the plain convert path is the one exercised.
_IDENTIFY_FLAT = 'echo "1000 1500"'

# Write the output - the last argument, minus a trailing ">" - starting with a
# line naming the page it came from, then padded past the 10k below which a
# page reads as an empty page. The page arrives after the coder that reads it,
# "jpeg:", which is taken off. Asked to measure the trim ("info:"), it answers
# the whole page with white corners: nothing worth taking. The speck mask
# ("pgm:-") it cannot make.
_CONVERT_STAMPING = '''
[[ "${!#}" == "pgm:-" ]] && exit 1
for a in "$@"; do [[ "$a" == "info:" ]] && {
    echo "1000x1500+0+0"
    printf "srgb(255,255,255) 100\\n%.0s" 1 2 3 4; exit 0; }; done
src=""
for a in "$@"; do [[ -f "${a#*:}" ]] && { src="${a#*:}"; break; }; done
out="${!#}"; out="${out%\\>}"
{ printf "AVIF from %s\\n" "${src##*/}"; head -c 12288 /dev/zero | tr "\\0" "a"; } > "$out"
exit 0
'''


def _cbz(directory, name, pages):
    """A real .cbz, built the way a user's is."""
    build = directory / ("build_" + name.replace("/", "_"))
    for page, text in pages.items():
        full = build / page
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(text)
    target = directory / name
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["zip", "-q", "-r", str(target.resolve()), "."],
                   cwd=build, check=True)
    shutil.rmtree(build)
    return target


def _entries(archive):
    with zipfile.ZipFile(archive) as opened:
        return sorted(opened.namelist())


def _first_line(archive, entry):
    with zipfile.ZipFile(archive) as opened:
        return opened.read(entry).split(b"\n", 1)[0].decode()


@pytest.fixture
def comics(sandbox, tmp_path):
    """The real `zip` and `unzip`, and an input and output folder.

    `fdupes` is deliberately NOT installed here: a case that wants it neutral
    stubs it, and the case that is about its absence needs a PATH without it.
    """
    for tool in ("zip", "unzip"):
        if not shutil.which(tool):
            pytest.fail("%s is missing: the archives are what is under test"
                        % tool)
    sandbox.inputs = tmp_path / "in"
    sandbox.outputs = tmp_path / "out"
    sandbox.inputs.mkdir()
    return sandbox


class TestThePackaging:
    """The AVIF pages are intermediate: nothing but a .cbz reaches the disk, and
    the output tree has one folder level LESS than a folder-of-pages layout."""

    @pytest.fixture
    def run(self, comics):
        comics.with_tool("identify", _IDENTIFY_FLAT)
        comics.with_tool("convert", _CONVERT_STAMPING)
        comics.with_tool("fdupes", "exit 0")
        _cbz(comics.inputs, "Alpha.cbz",
             {"01.jpg": "alpha 1", "02.jpg": "alpha 2", "03.jpg": "alpha 3"})
        # One folder deeper, with a nested page and a non-image, so the
        # flattening and the pruning run for real on the way to packaging.
        _cbz(comics.inputs, "Series/Charlie.cbz",
             {"a.jpg": "charlie a", "b.jpg": "charlie b",
              "nested/c.jpg": "charlie c", "notes.txt": "not an image"})
        before = blackbox.tree_of(comics.inputs)
        done = comics.run("convert-comics", comics.inputs, comics.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        return comics, done.stdout + done.stderr, before

    def test_the_output_mirrors_the_input_one_cbz_per_archive(self, run):
        comics, _, _ = run
        assert blackbox.tree_of(comics.outputs) == [
            "Alpha.cbz", "Series", "Series/Charlie.cbz"]

    def test_a_book_becomes_a_file_and_not_a_folder(self, run):
        comics, _, _ = run
        assert not (comics.outputs / "Alpha").exists()
        assert not (comics.outputs / "Series" / "Charlie").exists()

    def test_the_input_is_left_exactly_as_it_was(self, run):
        comics, _, before = run
        assert blackbox.tree_of(comics.inputs) == before

    def test_each_book_announces_itself_once_by_its_full_path(self, run):
        """Before it is unpacked rather than after, and by path: a library has
        many same-named files in different series folders, so a bare filename
        would not say which book a worker picked up."""
        comics, log, _ = run
        assert len(re.findall(r"Unpacking: ", log)) == 2
        assert "Unpacking: %s" % (comics.inputs / "Series" / "Charlie.cbz") in log

    def test_each_book_says_where_it_goes_and_the_naming_says_no_more(
            self, run):
        """The output path under the input path, and none of what the name
        cleaning says about its tree of markers - only a count."""
        comics, log, _ = run
        assert "    into: %s" % (comics.outputs / "Series" / "Charlie.cbz") \
            in log
        assert "Cleaning folder structure" not in log
        assert "2 book(s) named" in log

    def test_each_step_counts_the_books_up_to_the_total_once(self, run):
        """One count per step: a single count taken as books are unpacked is
        through before the pages are encoded. The lines said between the steps
        are notes, not counted lines."""
        _, log, _ = run
        for step in ("Unpacking", "Encoded", "Packaged"):
            assert re.findall(r"\[(\d/\d)\] %s: " % step, log) == \
                ["1/2", "2/2"], log
        assert log.count("[2/2] ") == 3

    def test_the_conversion_opens_with_its_steps(self, run):
        _, log, _ = run
        assert ("2 book(s), each unpacked, encoded on the CPU and packaged."
                in log)

    def test_each_archive_holds_that_books_numbered_pages(self, run):
        comics, _, _ = run
        assert _entries(comics.outputs / "Alpha.cbz") == [
            "1.avif", "2.avif", "3.avif"]
        assert _entries(comics.outputs / "Series" / "Charlie.cbz") == [
            "1.avif", "2.avif", "3.avif"]

    def test_the_pages_are_stored_rather_than_deflated(self, run):
        """AVIF does not compress further, and some readers page through an
        archive as stored."""
        comics, _, _ = run
        with zipfile.ZipFile(comics.outputs / "Alpha.cbz") as opened:
            assert [info.filename for info in opened.infolist()] == [
                "1.avif", "2.avif", "3.avif"]
            assert {info.compress_type for info in opened.infolist()} == {
                zipfile.ZIP_STORED}

    def test_the_nested_page_was_flattened_into_the_last_slot(self, run):
        comics, _, _ = run
        charlie = comics.outputs / "Series" / "Charlie.cbz"
        assert _first_line(charlie, "1.avif") == "AVIF from a.jpg"
        assert _first_line(charlie, "3.avif") == "AVIF from c.jpg"

    def test_a_second_run_recognises_the_finished_archives(self, run):
        """No rewrite, and above all no " (2)" duplicate of every book."""
        comics, _, _ = run
        before = blackbox.tree_of(comics.outputs)
        again = comics.run("convert-comics", comics.inputs, comics.outputs)
        assert again.returncode == 0, again.stderr
        assert blackbox.tree_of(comics.outputs) == before
        assert "Skip (exists)" in again.stdout + again.stderr

    def test_a_rerun_counts_the_finished_books_apart(self, run):
        """A book already on disk took no time and was not converted by this
        run, so it is neither in the converted count nor in the time per book,
        and the output folder is not said to have been written."""
        comics, first, _ = run
        assert "Converted and packaged 2 of 2 book(s) in " in first
        assert "Wrote 2 cbz file(s) to %s" % comics.outputs in first
        assert "already packaged" not in first
        again = comics.run("convert-comics", comics.inputs, comics.outputs)
        log = again.stdout + again.stderr
        assert "Converted and packaged 0 of 2 book(s) in " in log
        assert "2 already packaged by an earlier run, skipped" in log
        assert "seconds per book" not in log
        assert "%s now holds 2 cbz file(s)" % comics.outputs in log

    def test_no_ram_work_directory_is_left_behind(self, run):
        """Including the per-book folders a worker frees as soon as its book is
        zipped. The base is this test's own, so anything in it is this run's."""
        import os
        base = os.environ["comicsRamBase"]
        assert blackbox.tree_of(base) == []


class TestALongName:
    """The run's own files about a book must fit beside one whose name is
    nearly as long as a name can be."""

    @pytest.mark.parametrize("name", ["L" * 239 + ".cbz",
                                      "\u00e9" * 119 + "x.cbz"])
    def test_the_book_is_converted_under_v_too(self, comics, name):
        assert len(name.encode()) == 243
        comics.with_tool("identify", _IDENTIFY_FLAT)
        comics.with_tool("convert", _CONVERT_STAMPING)
        comics.with_tool("fdupes", "exit 0")
        _cbz(comics.inputs, "short.cbz", {"01.jpg": "one", "02.jpg": "two"})
        (comics.inputs / "short.cbz").rename(comics.inputs / name)
        done = comics.run("convert-comics", "-v", comics.inputs, comics.outputs)
        log = done.stdout + done.stderr
        assert done.returncode == 0, log
        assert len(blackbox.tree_of(comics.outputs)) == 1
        assert log.count("(it could not be measured)") == 2


class TestAnArchiveThatCannotBeTrusted:
    """A book whose archive asks to write outside its folder, or cannot even be
    read, is not unpacked at all - and the good book beside it is still made."""

    @pytest.fixture
    def run(self, comics, tmp_path):
        comics.with_tool("identify", _IDENTIFY_FLAT)
        comics.with_tool("convert", _CONVERT_STAMPING)
        comics.with_tool("fdupes", "exit 0")
        _cbz(comics.inputs, "Alpha.cbz", {"01.jpg": "alpha 1"})
        # zip(1) will not store a "../" name, so this one is written directly.
        with zipfile.ZipFile(comics.inputs / "Escaping.cbz", "w") as packed:
            packed.writestr("01.jpg", "a page")
            packed.writestr("../x.jpg", "a page beside the book's folder")
        (comics.inputs / "Corrupt.cbz").write_bytes(b"PK\x03\x04 not a zip")
        done = comics.run("convert-comics", comics.inputs, comics.outputs)
        # Two books not made is a run that did not do what it was asked.
        assert done.returncode == 1, done.stdout + done.stderr
        return comics, done.stdout + done.stderr, tmp_path

    def test_the_warning_names_the_escaping_member(self, run):
        _, log, _ = run
        assert re.search(r'ERROR: not unpacking "Escaping\.cbz": '
                         r'.*\(\.\./x\.jpg\)', log), log

    def test_the_corrupt_archive_is_refused_by_name(self, run):
        _, log, _ = run
        assert 'ERROR: not unpacking "Corrupt.cbz"' in log, log

    def test_nothing_is_written_outside_the_work_folder(self, run):
        _, _, root = run
        assert list(root.rglob("x.jpg")) == []

    def test_only_the_good_book_is_packaged(self, run):
        comics, _, _ = run
        assert blackbox.tree_of(comics.outputs) == ["Alpha.cbz"]
        assert len(_entries(comics.outputs / "Alpha.cbz")) == 1


class TestAQuietRun:
    """-q leaves out the headings, the per-book lines and the closing report,
    and still names the book that could not be converted."""

    @pytest.fixture
    def run(self, comics):
        comics.with_tool("identify", _IDENTIFY_FLAT)
        comics.with_tool("convert", _CONVERT_STAMPING)
        comics.with_tool("fdupes", "exit 0")
        _cbz(comics.inputs, "Alpha.cbz", {"01.jpg": "alpha 1"})
        (comics.inputs / "Corrupt.cbz").write_bytes(b"PK\x03\x04 not a zip")
        done = comics.run("convert-comics", "-q", comics.inputs, comics.outputs)
        assert done.returncode == 1, done.stdout + done.stderr
        return comics, done

    def test_the_book_is_still_made(self, run):
        comics, _ = run
        assert blackbox.tree_of(comics.outputs) == ["Alpha.cbz"]

    def test_the_failed_book_is_still_named(self, run):
        _, done = run
        assert re.search(r"^    Skip \(.*\): Corrupt\.cbz$", done.stderr,
                         re.MULTILINE), done.stdout

    def test_and_counted(self, run):
        _, done = run
        assert "1 book(s) failed and were not packaged" in done.stderr

    @pytest.mark.parametrize("line", [
        "Naming\n", "Converting\n", "Unpacking: ", "Encoded: ",
        "Packaged: ", "[1/2] ", "[2/2] ",
        "Converted and packaged", "seconds per book", "Wrote 1 cbz file(s)"])
    def test_the_progress_and_the_report_are_left_out(self, run, line):
        _, done = run
        assert line not in done.stdout + done.stderr

    def test_a_rerun_does_not_announce_its_skips(self, run):
        comics, _ = run
        again = comics.run("convert-comics", "-q", comics.inputs,
                           comics.outputs)
        # The corrupt book is tried again, and fails again.
        assert again.returncode == 1, again.stdout + again.stderr
        assert "Skip (exists)" not in again.stdout + again.stderr
        assert "already packaged" not in again.stdout + again.stderr


class TestThePageStatistics:
    """The closing report's page total, its seconds per page, and the share each
    kind of page ended in.

    Those numbers cross a process boundary, which is why they need a whole run:
    one book is converted per child, each child appends its counters to a shared
    file, and both RAM work trees are gone by the time the report is printed - so
    nothing can be recounted from the files afterwards.

    The stubs are rigged so ONE run produces every category, the page's name
    deciding what `identify` reports for its trim:

      *-plain.jpg   trims to nothing         -> converted
      *-trim.jpg    trims 4% off each edge   -> trimmed
      *-blank.jpg   trims away past 99%      -> blank, dropped by convert-images
      *-empty.jpg   converts to a 1k page    -> converted, then dropped here
    """

    # The page's original size is always 1000x1500.
    _IDENTIFY = 'echo "1000 1500"'

    # Three jobs in one, as ImageMagick's own is: asked for "info:" it answers
    # the trim's box, which depends on the page's name, and the four corners'
    # colour and lightness - a white margin, so a trimmable page really is
    # trimmed. Against convert-images' thresholds (1% minimum, 20% maximum,
    # 99% blank) 960x1460 is a margin worth taking and 5x5 is a blank page.
    # The speck mask ("pgm:-") it cannot make, which keeps the plain box.
    # Otherwise it writes the output stamped with the page it came from. A
    # *-empty.jpg is written far below the minimum page size, which is how an
    # empty page comes out.
    _CONVERT = '''
src=""
for a in "$@"; do p="${a#*:}"; [[ -f "$p" ]] && { src="$p"; break; }; done
name="${src##*/}"
[[ "${!#}" == "pgm:-" ]] && exit 1
for a in "$@"; do [[ "$a" == "info:" ]] && {
    case "$name" in
        *-trim.jpg)  echo "960x1460+20+20" ;;
        *-blank.jpg) echo "5x5+0+0" ;;
        *)           echo "1000x1500+0+0" ;;
    esac
    printf "srgb(255,255,255) 100\\n%.0s" 1 2 3 4; exit 0; }; done
out="${!#}"; out="${out%\\>}"
size=12288
[[ "$name" == *-empty.jpg ]] && size=1024
{ printf "%s\\n" "$name"; head -c "$size" /dev/zero | tr "\\0" a; } > "$out"
'''

    @pytest.fixture
    def run(self, comics):
        comics.with_tool("identify", self._IDENTIFY)
        comics.with_tool("convert", self._CONVERT)
        comics.with_tool("fdupes", "exit 0")
        # The two names share no affix on purpose: the naming pass strips what
        # siblings have in common, so "Mixed Pages"/"Clean Pages" would package
        # as "Mixed.cbz"/"Clean.cbz" and these assertions would be about naming.
        _cbz(comics.inputs, "Mixture.cbz",
             {"01-plain.jpg": "a", "02-trim.jpg": "b",
              "03-blank.jpg": "c", "04-empty.jpg": "d"})
        _cbz(comics.inputs, "Uniform.cbz",
             {"01-plain.jpg": "e", "02-plain.jpg": "f"})
        done = comics.run("convert-comics", comics.inputs, comics.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        return comics, done.stdout + done.stderr

    def test_the_page_total_the_books_and_a_per_page_time(self, run):
        """The time itself is a measurement; that a per-page figure is given at
        all is the claim."""
        _, log = run
        assert re.search(
            r"^6 page\(s\) in 2 converted book\(s\), \d+\.\d+ seconds per page$",
            log, re.M), log

    def test_one_share_line_per_category_that_occurred(self, run):
        """4 converted (two plain in one book, two in the other, the empty one
        among them), 1 trimmed, 1 blank - and the empty page reported again as
        the subset of "converted" that did not survive, since the encoder that
        wrote it counted it as converted."""
        _, log = run
        shares = [re.sub(r"\s+", " ", line).strip() for line in log.splitlines()
                  if re.match(r"^    .*: *\d+/\d+ \(\d+\.?\d*%\)$", line)]
        assert shares == [
            "converted: 4/6 (66.7%)",
            "trimmed: 1/6 (16.7%)",
            "blank, dropped: 1/6 (16.7%)",
            "of those empty, dropped: 1/6 (16.7%)"]

    def test_a_category_nothing_landed_in_is_left_out(self, run):
        """A run of ordinary comics must not carry lines of zeroes."""
        _, log = run
        assert "already done, skipped" not in log
        assert "not found, failed" not in log

    def test_the_partitioning_categories_add_up_to_the_total(self, run):
        """The empty line is deliberately not in this sum."""
        _, log = run
        counted = sum(int(n) for n in re.findall(
            r"^    (?:converted|trimmed|blank, dropped|already done, skipped"
            r"|not found, failed): *(\d+)/", log, re.M))
        assert counted == 6

    def test_the_archives_hold_exactly_the_pages_the_report_kept(self, run):
        """The blank page was dropped by the encoder and the empty one here,
        and both books are packaged either way."""
        comics, _ = run
        assert _entries(comics.outputs / "Mixture.cbz") == ["1.avif", "2.avif"]
        assert _entries(comics.outputs / "Uniform.cbz") == ["1.avif", "2.avif"]

    def test_and_they_are_the_two_that_should_have_survived(self, run):
        comics, _ = run
        mixture = comics.outputs / "Mixture.cbz"
        assert _first_line(mixture, "1.avif") == "01-plain.jpg"
        assert _first_line(mixture, "2.avif") == "02-trim.jpg"

    def test_a_rerun_that_converts_nothing_prints_no_page_section(self, run):
        """"0 page(s)" with a share of nothing would be worse than none."""
        comics, _ = run
        again = comics.run("convert-comics", comics.inputs, comics.outputs)
        assert again.returncode == 0, again.stderr
        log = again.stdout + again.stderr
        assert "Unpacking:" not in log
        assert "pages in" not in log
        assert not [line for line in log.splitlines()
                    if re.match(r"^    .*: *\d+/\d+ \(\d+\.?\d*%\)$", line)]


class TestStreamingBookByBook:
    """The RAM ceiling, which is invisible in the output.

    The run unpacks the next book while the workers convert, and a worker zips
    its book to disk and frees that book's two RAM folders before it is handed
    another - with one unpacked book waiting per worker, peak RAM is
    (2 x workers x one book) rather than (the whole collection). That is what
    makes a thousand-archive run survivable, and the packaging assertions above
    cannot see it at all.

    The fixture is sized from the host's pool: the queue has to be LONGER than the
    pool for any of this to be observable, because with fewer books than workers
    every book is in flight at once and no second batch ever waits for a first to
    free its RAM.
    """

    @staticmethod
    def _pool():
        """The same arithmetic the command does: slots are the thread count
        oversubscribed by two over the four threads a page conversion takes, then
        divided by the four pages a book converts at once."""
        import os as _os
        threads = _os.cpu_count() or 1
        slots = max(1, threads * 2 // 4)
        return max(2, slots // 4)

    @pytest.fixture
    def run(self, comics, tmp_path):
        import os as _os
        import threading
        import time

        comics.with_tool("identify", _IDENTIFY_FLAT)
        comics.with_tool("convert", _CONVERT_STAMPING)
        comics.with_tool("fdupes", "exit 0")
        workers = self._pool()
        books = workers * 3 + 2
        for number in range(1, books + 1):
            _cbz(comics.inputs, "Weekly Comic - Issue %d.cbz" % number,
                 {"0%d.jpg" % page: "book %d page %d" % (number, page)
                  for page in (1, 2, 3)})

        base = _os.environ["comicsRamBase"]
        samples = []
        stop = threading.Event()

        def watch():
            """How many book folders exist across both work trees, and how many
            archives are already on disk. A book folder is a directory directly
            inside a `convertComics.*` tree - matched by shape rather than by
            depth, the run having a directory of its own in the base."""
            from pathlib import Path
            while not stop.is_set():
                # Every one of these walks a tree the RUN is building and
                # tearing down as we look at it, so a directory can go between
                # being listed and being descended into. That is not a sample
                # worth half of - it is a moment to skip, and the next one
                # comes 20ms later.
                try:
                    resident = [path
                                for tree in Path(base).glob("**/convertComics.*")
                                for path in tree.iterdir()
                                if path.is_dir()
                                and not path.name.startswith(".pack.")]
                    on_disk = list(comics.outputs.rglob("*.cbz")) \
                        if comics.outputs.exists() else []
                except OSError:
                    time.sleep(0.02)
                    continue
                samples.append((len(resident), len(on_disk)))
                time.sleep(0.02)

        sampler = threading.Thread(target=watch, daemon=True)
        sampler.start()
        try:
            done = comics.run("convert-comics", comics.inputs, comics.outputs)
        finally:
            stop.set()
            sampler.join(timeout=5)
        assert done.returncode == 0, done.stdout + done.stderr
        return comics, samples, workers, books, done.stdout + done.stderr

    def test_every_book_in_one_archive_each_out(self, run):
        comics, _, _, books, _ = run
        assert len(list(comics.outputs.rglob("*.cbz"))) == books

    def test_the_books_resident_at_once_stay_within_the_pool(self, run):
        """Two folders per book a worker holds - its pages and its AVIFs - and
        one per prepared book waiting for a worker, one of those per worker,
        and the books still being prepared behind those: the peak is bounded by
        three times the pool and PREPARE_BOOKS - 1. The fixture holds more than
        that in books, so unpacking every book up front would blow straight
        through it."""
        _, samples, workers, _, _ = run
        peak = max((resident for resident, _ in samples), default=0)
        bound = 3 * workers + convert_comics.PREPARE_BOOKS - 1
        assert peak <= bound, "peak %d, pool %d" % (peak, workers)

    def test_the_books_went_through_the_prep_queue(self, run):
        """The queue's own line: the books were prepared ahead of the workers
        rather than each unpacked by the worker that converts it."""
        _, _, _, _, log = run
        assert "Queue: starting on the first" in log

    def test_and_the_sampler_did_see_something(self, run):
        """A sampler that observed nothing would make the bound above pass for
        the wrong reason."""
        _, samples, _, _, _ = run
        assert max((resident for resident, _ in samples), default=0) >= 1

    def test_an_archive_is_on_disk_while_another_book_is_still_in_ram(self, run):
        """If packaging only began once every book was converted, no sample could
        show both at once."""
        _, samples, _, _, _ = run
        assert [1 for resident, on_disk in samples if resident and on_disk]

    def test_nothing_is_left_in_the_ram_base(self, run):
        import os as _os
        assert blackbox.tree_of(_os.environ["comicsRamBase"]) == []

    def test_the_collective_naming_pass_still_ran(self, run):
        """Every book was alone in RAM, so the shared prefix can only have been
        stripped by the second pass over the finished archives on disk."""
        comics, _, _, books, _ = run
        names = sorted(p.name for p in comics.outputs.glob("*.cbz"))
        assert len(names) == books
        assert not [n for n in names if n.startswith("Weekly Comic - ")]
        assert len(set(names)) == books

    def test_the_pages_inside_are_still_numbered_per_book(self, run):
        """The numbering happens in the worker; the second pass must not have
        disturbed it."""
        comics, _, _, _, _ = run
        first = sorted(comics.outputs.glob("*.cbz"))[0]
        assert _entries(first) == ["1.avif", "2.avif", "3.avif"]

    def test_a_rerun_skips_every_book_by_the_input_it_recorded(self, run):
        """A book's NAME depends on which other books were in the run, so a
        resume check on names alone is not enough - each archive records the
        input it came from in its zip comment, and that is what is matched."""
        comics, _, _, books, _ = run
        before = blackbox.tree_of(comics.outputs)
        again = comics.run("convert-comics", comics.inputs, comics.outputs)
        assert again.returncode == 0, again.stderr
        log = again.stdout + again.stderr
        assert blackbox.tree_of(comics.outputs) == before
        assert log.count("Skip (exists)") == books
        assert "Unpacking:" not in log

        first = sorted(comics.outputs.glob("*.cbz"))[0]
        with zipfile.ZipFile(first) as opened:
            assert opened.comment.decode().strip().endswith(".cbz")

    def test_a_library_that_has_grown_keeps_the_names_it_already_had(self, run):
        """Adding a book that shares nothing with the others changes what the
        collective rules strip, so this run would call the converted books
        something else than they are called on disk. The alternative to
        recognising them is a second copy of every book in the library."""
        comics, _, _, books, _ = run
        existing = sorted(p.name for p in comics.outputs.glob("*.cbz"))
        _cbz(comics.inputs, "Special Annual 2024.cbz",
             {"0%d.jpg" % page: "annual %d" % page for page in (1, 2, 3)})

        grown = comics.run("convert-comics", comics.inputs, comics.outputs)
        assert grown.returncode == 0, grown.stderr
        log = grown.stdout + grown.stderr
        assert log.count("Unpacking:") == 1
        assert log.count("Skip (exists)") == books
        # Counted against the one book left to do, not the whole library.
        assert "[1/1] Unpacking:" in log
        assert "[1/1] Packaged:" in log
        assert "[1/%d]" % (books + 1) not in log
        assert len(list(comics.outputs.rglob("*.cbz"))) == books + 1
        assert [name for name in existing
                if not (comics.outputs / name).exists()] == []


class TestWithoutFdupes:
    """`fdupes` de-duplicates the input before a run - identical files converted
    once and stored as hard links rather than as separate copies - so its absence
    is a startup warning and not a refusal.

    The state is settled once and exported, and the per-book `convert-images`
    children inherit it, so the fact is said once per run rather than once per
    book. Both halves work on any host: the first FORCES the state and puts a
    bomb on PATH, so a broken guard would be a failed run; the second builds a
    PATH that cannot find fdupes at all, even where it is installed, and asserts
    the settlement itself.
    """

    # What a run reaches for beyond its own package. Symlinked rather than
    # inherited, because the point is a PATH that holds these and no fdupes.
    _ORDINARY = ("bash", "head", "tr", "mktemp", "rmdir", "rm", "find", "cp",
                 "mv", "zip", "unzip", "sort", "flock")

    def test_a_forced_absent_state_skips_the_call_without_warning(
            self, comics, tmp_path):
        """The bomb exits non-zero, so a guard that called it anyway would fail
        the run - "exits 0" IS the assertion that the call was skipped. And a
        state handed down is not re-settled, so nothing warns."""
        comics.with_tool("identify", _IDENTIFY_FLAT)
        comics.with_tool("convert", _CONVERT_STAMPING)
        comics.with_tool("fdupes", "exit 1")
        _cbz(comics.inputs, "Alpha.cbz",
             {"0%d.jpg" % page: "alpha %d" % page for page in (1, 2, 3)})

        import os as _os
        env = dict(_os.environ, HAVE_FDUDES="")
        done = comics.run("convert-comics", comics.inputs, comics.outputs,
                          env=env)
        assert done.returncode == 0, done.stdout + done.stderr
        assert _entries(comics.outputs / "Alpha.cbz") == [
            "1.avif", "2.avif", "3.avif"]
        assert "fdupes not found" not in done.stdout + done.stderr

    def test_a_run_that_cannot_find_it_warns_once_for_the_whole_run(
            self, comics, tmp_path):
        """Once, parent and every per-book child together: the parent settles it
        and exports the answer, and a child has nothing to add to something the
        run has already said."""
        comics.with_tool("identify", _IDENTIFY_FLAT)
        comics.with_tool("convert", _CONVERT_STAMPING)
        comics.linking(*self._ORDINARY).narrow()
        assert shutil.which("fdupes", path=comics.path) is None

        _cbz(comics.inputs, "Alpha.cbz",
             {"0%d.jpg" % page: "alpha %d" % page for page in (1, 2, 3)})
        _cbz(comics.inputs, "Series/Beta.cbz",
             {"0%d.jpg" % page: "beta %d" % page for page in (1, 2)})

        import os as _os
        env = {key: value for key, value in _os.environ.items()
               # The suite-wide off switch would skip the very settlement under
               # test.
               if key != "SKIP_TOOL_PREFLIGHT"}
        done = comics.run("convert-comics", comics.inputs, comics.outputs,
                          env=env)
        log = done.stdout + done.stderr
        assert done.returncode == 0, log
        assert (comics.outputs / "Alpha.cbz").is_file()
        assert (comics.outputs / "Series" / "Beta.cbz").is_file()
        assert log.count("fdupes not found") == 1
        assert log.count("conversion itself is unaffected") == 1


# What each PDF "contains" is dictated by two files named after it in $pdfMeta:
# <name>.info is what pdfinfo prints, <name>.images what `pdfimages -list` does.
# They live OUTSIDE the input tree, so the input holds nothing but the books.
_PDFINFO = '''
pdf="${!#}"
meta="$pdfMeta/${pdf##*/}.info"
[[ -f "$meta" ]] || { echo "pdfinfo: cannot read" >&2; exit 1; }
cat "$meta"
'''
_PDFIMAGES = '''
pdf="${!#}"
meta="$pdfMeta/${pdf##*/}.images"
[[ -f "$meta" ]] || { echo "pdfimages: cannot read" >&2; exit 1; }
cat "$meta"
'''
# One file per page, and a log of the arguments, so the resolution the pipeline
# chose can be asserted.
_PDFTOPPM = '''
printf "%s\\n" "$*" >> "$PDFTOPPM_LOG"
root="${!#}"; pdf="${@:$#-1:1}"
pages=$(awk "/^Pages:/ { print \\$2; exit }" "$pdfMeta/${pdf##*/}.info")
for ((p = 1; p <= pages; p++)); do printf "page %s\\n" "$p" > "$root-$p.jpg"; done
'''

_IMAGES_HEADER = (
    "page   num  type   width height color comp bpc  enc interp  object ID"
    " x-ppi y-ppi size ratio\n"
    + "-" * 91 + "\n")


def _pdf(meta_dir, path, pages, images_per_page):
    """A PDF the poppler stubs will describe. One image covering the page at 300
    ppi is a scanned comic; four small ones strewn over it is a layout."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    info = ["Pages:          %d\n" % pages]
    listing = [_IMAGES_HEADER]
    for page in range(1, pages + 1):
        info.append("Page %5d size: 612 x 792 pts (letter)\nPage %5d rot:  0\n"
                    % (page, page))
        width, height = (2550, 3300) if images_per_page == 1 else (600, 450)
        size = "400K" if images_per_page == 1 else "120K"
        for _ in range(images_per_page):
            listing.append(
                "%5d %5d image   %5d %5d  rgb     3   8  jpeg   no        12"
                "  0   300   300  %s 3.6%%\n" % (page, 0, width, height, size))
    (meta_dir / (path.name + ".info")).write_text("".join(info))
    (meta_dir / (path.name + ".images")).write_text("".join(listing))
    return path


def _source_of(archive):
    """The book an archive came from, out of its zip comment. The reliable way
    to say WHICH book an archive is: the names are decided collectively and may
    have been cleaned."""
    with zipfile.ZipFile(archive) as opened:
        return opened.comment.decode().strip()


class TestComicsThatArriveAsPdfs:
    """The container, and the judgement that comes with it. The archive path is
    covered above; what a PDF adds is that it might not be a comic at all."""

    @pytest.fixture
    def run(self, comics, tmp_path):
        import os as _os

        comics.with_tool("identify", _IDENTIFY_FLAT)
        comics.with_tool("convert", _CONVERT_STAMPING)
        comics.with_tool("fdupes", "exit 0")
        comics.with_tool("pdfinfo", _PDFINFO)
        comics.with_tool("pdfimages", _PDFIMAGES)
        comics.with_tool("pdftoppm", _PDFTOPPM)

        meta = tmp_path / "pdfMeta"
        meta.mkdir()
        rendered = tmp_path / "pdftoppm.log"
        rendered.write_text("")

        (comics.inputs / "Series").mkdir(parents=True)
        (comics.inputs / "Both").mkdir(parents=True)
        _cbz(comics.inputs, "Alpha.cbz",
             {"0%d.jpg" % p: "page %d" % p for p in (1, 2, 3)})
        _pdf(meta, comics.inputs / "Series" / "Scanned Comic.pdf", 3, 1)
        _pdf(meta, comics.inputs / "Series" / "Weekly Magazine.pdf", 6, 4)
        # The same book in both containers, in one folder.
        _cbz(comics.inputs, "Both/Nighthawk.cbz",
             {"0%d.jpg" % p: "page %d" % p for p in (1, 2)})
        _pdf(meta, comics.inputs / "Both" / "Nighthawk.pdf", 2, 1)

        comics.meta = meta
        comics.rendered = rendered
        comics.env = dict(_os.environ, pdfMeta=str(meta),
                          PDFTOPPM_LOG=str(rendered))
        before = blackbox.tree_of(comics.inputs)
        done = comics.run("convert-comics", comics.inputs, comics.outputs,
                          env=comics.env)
        assert done.returncode == 0, done.stdout + done.stderr
        return comics, done.stdout + done.stderr, before

    def test_the_magazine_is_recognised_and_refused(self, run):
        _, log, _ = run
        assert "Not a comic, skipped: Series/Weekly Magazine.pdf" in log
        assert "Comic: Series/Scanned Comic.pdf" in log
        assert "2 of 3 PDF(s) taken as comic book(s)" in log

    def test_one_archive_per_book_and_none_for_the_magazine(self, run):
        comics, _, _ = run
        files = [p for p in comics.outputs.rglob("*") if p.is_file()]
        assert len(files) == 4
        assert all(p.suffix == ".cbz" for p in files)
        assert len(list(comics.outputs.glob("Series/*.cbz"))) == 1

    def test_each_archive_records_the_book_it_came_from(self, run):
        comics, _, _ = run
        assert sorted(_source_of(p) for p in comics.outputs.rglob("*.cbz")) == [
            "Alpha.cbz", "Both/Nighthawk.cbz", "Both/Nighthawk.pdf",
            "Series/Scanned Comic.pdf"]

    def test_one_book_in_two_containers_gives_two_archives(self, run):
        """They would otherwise both want the same output name and one book
        would be silently dropped. The second keeps the " (N)" suffix this repo
        gives any collision - not the mangled name the collective rules would
        produce if they had been shown two siblings sharing a prefix."""
        comics, _, _ = run
        both = comics.outputs / "Both"
        assert sorted(p.name for p in both.glob("*.cbz")) == [
            "Nighthawk (2).cbz", "Nighthawk.cbz"]
        assert _source_of(both / "Nighthawk.cbz") == "Both/Nighthawk.cbz"
        assert _source_of(both / "Nighthawk (2).cbz") == "Both/Nighthawk.pdf"
        assert len(_entries(both / "Nighthawk (2).cbz")) == 2

    def test_the_pdfs_pages_are_the_rendered_ones(self, run):
        comics, _, _ = run
        archive = next(iter(comics.outputs.glob("Series/*.cbz")))
        assert _entries(archive) == ["1.avif", "2.avif", "3.avif"]
        assert _first_line(archive, "1.avif") == "AVIF from page-1.jpg"
        assert _first_line(archive, "3.avif") == "AVIF from page-3.jpg"
        with zipfile.ZipFile(archive) as opened:
            assert {info.compress_type for info in opened.infolist()} == {
                zipfile.ZIP_STORED}

    def test_rendered_at_the_capped_native_resolution(self, run):
        """The fixture's pages are drawn at 300 ppi, and the default 2960 px cap
        over an 11 inch page is 270 dpi - so the cap decides here, and no page is
        rendered larger than the pipeline keeps."""
        comics, _, _ = run
        log = comics.rendered.read_text()
        assert len([line for line in log.splitlines() if "-r 270" in line]) == 2
        assert "Weekly Magazine" not in log

    def test_the_input_is_left_exactly_as_it_was(self, run):
        comics, _, before = run
        assert blackbox.tree_of(comics.inputs) == before

    def test_a_second_run_converts_nothing_and_refuses_the_magazine_again(
            self, run):
        comics, _, _ = run
        before = blackbox.tree_of(comics.outputs)
        again = comics.run("convert-comics", comics.inputs, comics.outputs,
                           env=comics.env)
        assert again.returncode == 0, again.stderr
        log = again.stdout + again.stderr
        assert blackbox.tree_of(comics.outputs) == before
        assert log.count("Skip (exists)") == 4
        assert "Unpacking:" not in log
        assert log.count(
            "Not a comic, skipped: Series/Weekly Magazine.pdf") == 1

    def test_nothing_is_left_in_the_ram_base(self, run):
        import os as _os
        assert blackbox.tree_of(_os.environ["comicsRamBase"]) == []

    def test_a_folder_of_magazines_is_refused_rather_than_emptied(self, run,
                                                                  tmp_path):
        """The case where the extension promised a book and the content did not:
        it must say so instead of writing an empty output tree."""
        comics, _, _ = run
        magazines = tmp_path / "mags"
        magazines.mkdir()
        _pdf(comics.meta, magazines / "Vogue.pdf", 4, 4)
        _pdf(comics.meta, magazines / "Time.pdf", 4, 4)

        done = comics.run("convert-comics", magazines, tmp_path / "magsOut",
                          env=comics.env)
        assert done.returncode == 1
        assert "none of the 2 PDF(s)" in done.stdout + done.stderr
        assert not (tmp_path / "magsOut" / "Vogue.cbz").exists()

    def test_an_output_inside_the_input_is_refused(self, run):
        """A .cbz written into the source tree is exactly what the next run would
        pick up as a book, and the de-duplication pass over the input would reach
        into the finished library first."""
        comics, _, before = run
        inside = comics.run("convert-comics", comics.inputs,
                            comics.inputs / "out", env=comics.env)
        assert inside.returncode == 1
        assert "Refusing to write the output inside the input" in (
            inside.stdout + inside.stderr)
        assert not (comics.inputs / "out").exists()

        same = comics.run("convert-comics", comics.inputs, comics.inputs,
                          env=comics.env)
        assert same.returncode == 1
        assert blackbox.tree_of(comics.inputs) == before


# The convert stand-in's answer to the trim's measurement ("info:"): a page
# whose content says "blank" measures 0x0, which is what makes the trim's
# verdict "blank" and the page a drop; every other page is the whole page,
# with white corners. The speck mask ("pgm:-") it cannot make, which keeps
# the plain box.
_MEASURE_WITH_BLANKS = '''
[[ "${!#}" == "pgm:-" ]] && exit 1
for a in "$@"; do [[ "$a" == "info:" ]] && {
    src=""
    for b in "$@"; do [[ -f "${b#*:}" ]] && { src="${b#*:}"; break; }; done
    if grep -q "blank" -- "$src"; then echo "0x0+0+0"
    else echo "1000x1500+0+0"; fi
    printf "srgb(255,255,255) 100\\n%.0s" 1 2 3 4; exit 0; }; done
'''


def _CONVERT_CALLS(log_file: str) -> str:
    """The convert stand-in, with every call it gets recorded, argument by
    argument, ahead of what it does: which calls measure a trim (%@) is
    what -k is asserted by. Each call is one write: pages are converted at
    once, and the arguments and the line's end written apart could have
    another call's in between."""
    return ("line=$(printf '%s ' \"$@\" | tr '\\n' ' ')\n"
            "printf '%s\\n' \"$line\" >> " + log_file + "\n"
            + _MEASURE_WITH_BLANKS + _CONVERT_STAMPING)


# The convert stand-in that pads every page it writes past the 10k below which
# a page reads as an empty one - except one, which it writes at that size: the
# page a run drops on its way into the book, whether or not it trims.
_CONVERT_SMALL_PAGE = _MEASURE_WITH_BLANKS + '''
src=""
for a in "$@"; do [[ -f "${a#*:}" ]] && { src="${a#*:}"; break; }; done
out="${!#}"; out="${out%\\>}"
pad=12288
if [[ "$src" == *02.jpg ]]; then pad=4096; fi
{ printf "AVIF from %s\\n" "${src##*/}"; head -c $pad /dev/zero | tr "\\0" "a"; } > "$out"
exit 0
'''


class TestKeepPages:
    """-k pages: the trim and the blank-page drop it ends with are both kept
    in. What a kept page still gets is the -m cap and the numbering, and the
    default run is the one that trims, so the cases are defined against it."""

    @pytest.fixture
    def run(self, comics, tmp_path):
        calls = tmp_path / "convert-calls"
        comics.with_tool("identify", _IDENTIFY_FLAT)
        comics.with_tool("convert", _CONVERT_CALLS(str(calls)))
        comics.with_tool("fdupes", "exit 0")
        _cbz(comics.inputs, "Alpha.cbz",
             {"01.jpg": "alpha 1", "02.jpg": "alpha 2",
              "blank.jpg": "alpha blank"})

        def ingest(*flags):
            done = comics.run("convert-comics", *flags, comics.inputs,
                              comics.outputs)
            assert done.returncode == 0, done.stdout + done.stderr
            return done.stdout + done.stderr

        comics.calls = calls
        comics.ingest = ingest
        return comics

    @staticmethod
    def _argvs(run) -> list[list[str]]:
        if not run.calls.exists():
            return []
        return [line.split(" ") for line in run.calls.read_text().splitlines()
                if line.strip()]

    @classmethod
    def _trims(cls, run) -> list[list[str]]:
        return [argv for argv in cls._argvs(run) if "%@" in argv]

    @staticmethod
    def _pages(run) -> list[str]:
        return [entry for entry in _entries(run.outputs / "Alpha.cbz")
                if entry.endswith(".avif")]

    def test_the_default_run_trims_every_page_and_drops_the_blank(self, run):
        log = run.ingest()
        assert len(self._trims(run)) == 3, self._argvs(run)
        assert self._pages(run) == ["1.avif", "2.avif"], log
        assert re.search(r"blank, dropped:\s+1/3", log), log

    def test_the_kept_run_trims_no_page_and_drops_none(self, run):
        log = run.ingest("-k", "pages")
        assert not self._trims(run), self._argvs(run)
        assert self._pages(run) == ["1.avif", "2.avif", "3.avif"], log
        # The page the trim would have dropped is the last one in, numbered
        # like its siblings.
        assert _first_line(run.outputs / "Alpha.cbz", "3.avif") \
            == "AVIF from blank.jpg"

    def test_a_bare_k_keeps_every_part(self, run):
        """A bare -k keeps every part: the trim here, and the archive name in
        TestKeepInput's case."""
        run.ingest("-k")
        assert not self._trims(run), self._argvs(run)
        assert self._pages(run) == ["1.avif", "2.avif", "3.avif"]

    def test_the_cap_is_unchanged_by_the_part(self, run):
        """What the part takes away is the trim: the encode of a kept page is
        the encode of any other page, -m and all."""
        run.ingest("-k", "pages")
        encodes = [argv for argv in self._argvs(run)
                   if "-resize" in argv and "-fuzz" not in argv]
        assert encodes, self._argvs(run)
        for argv in encodes:
            assert argv[argv.index("-resize") + 1] == "10000x2960>", argv

    def test_a_part_that_is_not_the_one_is_refused_with_the_page(self, run):
        """The = form names the value outright, so a word that is not the part
        is refused there rather than read as the first folder."""
        done = run.run("convert-comics", "--keep=margins", run.inputs,
                       run.outputs)
        assert done.returncode == 1, done.stdout + done.stderr
        assert 'Option --keep does not take "margins"' in done.stderr
        assert not (run.outputs / "Alpha.cbz").exists()

    def test_the_fuzz_is_refused_with_the_part(self, run):
        """-f tunes the trim, and the part keeps the trim in: the same switch
        told two ways is refused before the run touches the input."""
        done = run.run("convert-comics", "-k", "pages", "-f", "10",
                       run.inputs, run.outputs)
        assert done.returncode == 1, done.stdout + done.stderr
        assert "-k pages keeps the trim in, and -f is the fuzz it trims " \
            "with: give one or the other." in done.stderr
        assert not (run.outputs / "Alpha.cbz").exists()

    def test_a_bare_k_refuses_the_fuzz_with_it(self, run):
        done = run.run("convert-comics", "-k", "-f", "10", run.inputs,
                       run.outputs)
        assert done.returncode == 1, done.stdout + done.stderr
        assert "-k pages keeps the trim in, and -f is the fuzz it trims " \
            "with: give one or the other." in done.stderr
        assert not (run.outputs / "Alpha.cbz").exists()

    @pytest.fixture
    def small_run(self, comics):
        """The same book, with one page the encoder writes at the size an empty
        page reads as: what the part is is what a run does with that page on
        its way into the book."""
        comics.with_tool("identify", _IDENTIFY_FLAT)
        comics.with_tool("convert", _CONVERT_SMALL_PAGE)
        comics.with_tool("fdupes", "exit 0")
        _cbz(comics.inputs, "Alpha.cbz",
             {"01.jpg": "alpha 1", "02.jpg": "alpha 2",
              "blank.jpg": "alpha blank"})
        return comics

    def test_the_run_without_the_part_drops_the_small_page(self, small_run):
        done = small_run.run("convert-comics", small_run.inputs,
                             small_run.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        log = done.stdout + done.stderr
        # A page on its own is not a series, so it keeps the name its source
        # had and the numbering does not reach it.
        assert _entries(small_run.outputs / "Alpha.cbz") == ["01.avif"], log
        assert re.search(r"of those empty, dropped:\s+1/3", log), log

    def test_the_kept_run_keeps_the_small_page(self, small_run):
        done = small_run.run("convert-comics", "-k", "pages",
                             small_run.inputs, small_run.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        log = done.stdout + done.stderr
        assert _entries(small_run.outputs / "Alpha.cbz") == \
            ["1.avif", "2.avif", "3.avif"], log
        assert "of those empty, dropped" not in log, log


class TestKeepInput:
    """-k input: an archive under the wrong extension keeps the name it was
    given. The unpack goes by content either way, so the book comes out the
    same; what the part changes is the name the input tree is left with."""

    @pytest.fixture
    def run(self, comics):
        comics.with_tool("identify", _IDENTIFY_FLAT)
        comics.with_tool("convert", _CONVERT_STAMPING)
        comics.with_tool("fdupes", "exit 0")
        _cbz(comics.inputs, "Book.cbr", {"01.jpg": "book 1",
                                         "02.jpg": "book 2"})

        def ingest(*flags):
            done = comics.run("convert-comics", *flags, comics.inputs,
                              comics.outputs)
            assert done.returncode == 0, done.stdout + done.stderr
            return done.stdout + done.stderr

        comics.ingest = ingest
        return comics

    def test_the_default_run_renames_the_wrongly_suffixed_archive(self, run):
        log = run.ingest()
        assert blackbox.tree_of(run.inputs) == ["Book.cbz"]
        assert 'renamed "Book.cbr" to "Book.cbz"' in log, log
        assert blackbox.tree_of(run.outputs) == ["Book.cbz"]

    def test_the_kept_input_keeps_the_name(self, run):
        run.ingest("-k", "input")
        assert blackbox.tree_of(run.inputs) == ["Book.cbr"]
        assert blackbox.tree_of(run.outputs) == ["Book.cbz"]

    def test_a_bare_k_keeps_the_name_with_the_rest(self, run):
        """The bare flag keeps every part, and the name is one of them."""
        run.ingest("-k")
        assert blackbox.tree_of(run.inputs) == ["Book.cbr"]


class TestPlainArchives:
    """A comic still called .zip is converted like a .cbz; a .zip of anything
    else is named and left."""

    def test_the_comic_is_converted_and_the_rest_is_named(self, comics):
        comics.with_tool("identify", _IDENTIFY_FLAT)
        comics.with_tool("convert", _CONVERT_STAMPING)
        comics.with_tool("fdupes", "exit 0")
        _cbz(comics.inputs, "Series/Book.ZIP",
             {"%d.jpg" % page: "page %d" % page for page in range(1, 6)})
        _cbz(comics.inputs, "Tool.zip", {"setup.exe": "x", "logo.png": "y"})
        done = comics.run("convert-comics", comics.inputs, comics.outputs)
        log = done.stdout + done.stderr
        assert done.returncode == 0, log
        assert blackbox.tree_of(comics.outputs) == ["Series",
                                                    "Series/Book.cbz"]
        assert len(_entries(comics.outputs / "Series" / "Book.cbz")) == 5
        assert log.count("Not a comic, skipped: Tool.zip "
                         "(1 of 2 file(s) are images)") == 1, log
        assert blackbox.tree_of(comics.inputs) == [
            "Series", "Series/Book.zip", "Tool.zip"]

    def test_nothing_but_other_archives_is_refused(self, comics):
        comics.with_tool("identify", _IDENTIFY_FLAT)
        comics.with_tool("convert", _CONVERT_STAMPING)
        comics.with_tool("fdupes", "exit 0")
        _cbz(comics.inputs, "Tool.ZIP", {"setup.exe": "x"})
        done = comics.run("convert-comics", comics.inputs, comics.outputs)
        assert done.returncode != 0
        assert blackbox.tree_of(comics.inputs) == ["Tool.ZIP"]


class TestTheGpuLaneSaysEachPage_s_road:
    """With a card, the encodes are the run's own lane's, in the run's own
    process - and the per-page lines a -v run says are said there: each page
    named by the book it is in, the card's ask said from the calibration, and
    a run without the card without either."""

    # The card, stood in for: its batch writes every page it is listed, past
    # the size under which a page reads as empty.
    _AV1GPU = '''
    while [ $# -gt 0 ]; do
        case "$1" in --batch) list=$2 ;; --outdir) out=$2 ;; esac; shift
    done
    while IFS= read -r line; do
        input=${line%%$'\\t'*}
        { printf "AVIF\\n"; head -c 12288 /dev/zero | tr "\\0" "a"; } > \
            "$out/${input##*/}.avif"
    done < "$list"
    exit 0
    '''

    # The same flat page a page-stats run answers, and the card's own probe:
    # no alpha, 8 bits, upright - a page the card takes.
    _IDENTIFY = '''
    case "$*" in
        *"%A %z %w %h %[orientation]"*) echo "False 8 1000 1500 Undefined" ;;
        *) echo "1000 1500" ;;
    esac
    exit 0
    '''

    @pytest.fixture
    def lane(self, comics):
        comics.with_tool("identify", self._IDENTIFY)
        comics.with_tool("convert", _CONVERT_STAMPING)
        comics.with_tool("av1gpu", self._AV1GPU)
        comics.with_tool("fdupes", "exit 0")
        _cbz(comics.inputs, "Alpha.cbz",
             {"01.jpg": "alpha 1", "02.jpg": "alpha 2", "03.jpg": "alpha 3"})

        def convert(*flags, **environment):
            # The host's own card would otherwise stand in for the stub on the
            # sandbox PATH: name it, the way a machine with one would be told.
            environment.setdefault(
                "env", dict(os.environ, imageGpuEncoder="av1gpu"))
            done = comics.run("convert-comics", *flags, comics.inputs,
                              comics.outputs, **environment)
            assert done.returncode == 0, done.stdout + done.stderr
            return done.stdout + done.stderr

        return convert

    def test_each_page_is_said_by_the_book_it_is_in(self, lane, comics):
        log = lane("-v")
        for page in ("01.jpg", "02.jpg", "03.jpg"):
            assert "Alpha.cbz: %s - to the card - 1.5 MP" % page in log
        assert _entries(comics.outputs / "Alpha.cbz") == \
            ["1.avif", "2.avif", "3.avif"]

    def test_the_steps_are_counted_as_on_the_cpu(self, lane, comics):
        log = lane()
        assert "each unpacked, encoded on the GPU and packaged." in log
        for step in ("Unpacking", "Encoded", "Packaged"):
            assert log.count("[1/1] %s: " % step) == 1, log

    def test_the_card_s_ask_is_said_from_the_calibration(self, lane, comics):
        log = lane("-v")
        assert re.search(r"the card is asked for quality \d+, preset \S+ - "
                         r"what the calibration measured for -Q 45 -s 4",
                         log)

    def test_a_run_without_the_card_says_neither(self, lane, comics):
        log = lane("-v", env=dict(os.environ, imageGpuEncoder=""))
        assert "to the card" not in log
        assert "the card is asked" not in log


class TestABookConvertedAgain:
    """-R output: the .cbz a book is in is made anew under the name it has,
    and goes only for a whole one."""

    @pytest.fixture
    def run(self, comics):
        comics.with_tool("identify", _IDENTIFY_FLAT)
        comics.with_tool("convert", _CONVERT_STAMPING)
        comics.with_tool("fdupes", "exit 0")
        _cbz(comics.inputs, "Alpha.cbz", {"01.jpg": "alpha 1"})
        _cbz(comics.inputs, "Beta.cbz", {"01.jpg": "beta 1"})

        def convert(*options, expect=0):
            done = comics.run("convert-comics", *options, comics.inputs,
                              comics.outputs)
            assert done.returncode == expect, done.stdout + done.stderr
            return done.stdout + done.stderr

        convert()
        # Renamed since: what it was made of is what it is known by.
        (comics.outputs / "Alpha.cbz").rename(comics.outputs / "First.cbz")
        with zipfile.ZipFile(comics.outputs / "First.cbz", "a") as packed:
            packed.writestr("ComicInfo.xml", '<ComicInfo><Pages>'
                            '<Page Image="0" Bookmark="One"/>'
                            '<Page Image="0" Bookmark="Two"/>'
                            '</Pages></ComicInfo>')
            packed.writestr("old.avif", "a page of the old one")
        return comics, convert

    def test_it_takes_the_place_of_the_one_there(self, run):
        comics, convert = run
        assert "old.avif" in _entries(comics.outputs / "First.cbz")
        log = convert("-R", "output")
        assert "Doing the output of 2 file(s) again (-R)." in log
        assert "Output made again (-R): 2." in log
        assert blackbox.tree_of(comics.outputs) == ["Beta.cbz", "First.cbz"]
        assert _entries(comics.outputs / "First.cbz") == _entries(
            comics.outputs / "Beta.cbz")
        assert "Skip (exists)" in convert()

    def test_one_that_cannot_be_read_any_more_keeps_it(self, run):
        comics, convert = run
        before = (comics.outputs / "First.cbz").read_bytes()
        (comics.inputs / "Alpha.cbz").write_bytes(b"PK\x03\x04 not a zip")
        convert("-R", "output", expect=1)
        assert (comics.outputs / "First.cbz").read_bytes() == before

    def test_o_does_not_convert(self, run):
        _comics, convert = run
        assert "-R output converts the books anew" in convert(
            "-O", "names", "-R", "output", expect=1)
