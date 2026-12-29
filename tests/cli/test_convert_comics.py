"""The white box for medialib/cli/convert_comics.py.

What is pinned here is the archive FLATTENING: whatever container a book arrives
in, its pages end up in one folder, a cross-folder name collision keeps both
pages, and everything that is not a page is pruned. The extractors are stubbed on
PATH, because the container is the only thing that differs between the cases and
what is being tested is everything after it.
"""

import errno
import io
import os
import stat
import tarfile
import time
import zipfile

import pytest

from medialib.cli import convert_comics as cc
from medialib.cli import convert_comics_archive as cca
from tests.lib.test_acearchive import ace_archive

pytestmark = pytest.mark.fs


def _stub(directory, name, body):
    path = os.path.join(directory, name)
    with open(path, "w") as handle:
        handle.write("#!/usr/bin/env bash\n" + body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
    return path


@pytest.fixture
def stub_bin(tmp_path, monkeypatch):
    """A PATH holding stub extractors, and nothing else that matters."""
    directory = tmp_path / "bin"
    directory.mkdir()
    monkeypatch.setenv("PATH", str(directory) + os.pathsep
                       + os.environ.get("PATH", ""))
    return directory


class TestFlattening:
    """A nested archive laid out by the stub, then flattened by extract()."""

    @pytest.fixture
    def book(self, tmp_path, stub_bin):
        _stub(str(stub_bin), "unzip", '''
dest=""; prev=""
for a in "$@"; do [[ "$prev" == "-d" ]] && dest="$a"; prev="$a"; done
mkdir -p "$dest/sub1" "$dest/sub2"
printf a > "$dest/sub1/01.jpg"
printf b > "$dest/sub1/02.jpg"
printf c > "$dest/sub2/01.jpg"
printf x > "$dest/sub2/notes.txt"
printf d > "$dest/00.jpg"
exit 0
''')
        # A real container, holding the names the stub above lays out: the
        # unpacking is stubbed, but what the archive ASKS for is read from the
        # archive itself before any unpacker runs.
        archive = tmp_path / "book.cbz"
        with zipfile.ZipFile(str(archive), "w") as packed:
            for name in ("00.jpg", "sub1/01.jpg", "sub1/02.jpg",
                         "sub2/01.jpg", "sub2/notes.txt"):
                packed.writestr(name, name)
        # The work folder is named after the whole FILE, extension included:
        # "book.cbz" and "book.pdf" side by side are two different books that
        # would otherwise be unpacked into one folder.
        destination = tmp_path / "work" / "book.cbz"
        cca.extract(str(archive), str(destination), 2960,
                    threads=cc.PREPARE_THREADS)
        return destination

    def test_the_tree_is_fully_flattened(self, book):
        below = [name for parent, _dirs, names in os.walk(str(book))
                 for name in names
                 if os.path.abspath(parent) != os.path.abspath(str(book))]
        assert below == []

    def test_colliding_pages_are_all_kept_in_reading_order(self, book):
        """Folder by folder, though both folders number their pages from 1."""
        pages = sorted(os.listdir(str(book)), key=cca.page_key)
        assert [(book / page).read_text() for page in pages] == [
            "00.jpg", "sub1/01.jpg", "sub1/02.jpg", "sub2/01.jpg"]
        assert pages[1] == "2 01.jpg"

    def test_exactly_four_pages_survive(self, book):
        """Nothing lost, nothing duplicated."""
        pages = [name for name in os.listdir(str(book))
                 if name.lower().endswith(".jpg")]
        assert len(pages) == 4

    def test_a_non_image_is_pruned(self, book):
        assert not (book / "notes.txt").exists()

    @pytest.mark.parametrize("folder", ["sub1", "sub2"])
    def test_the_emptied_subfolders_are_removed(self, book, folder):
        assert not (book / folder).exists()


class TestSevenZip:
    """The .cb7 path: a different tool fills the folder and everything after it
    is the code above. What is checked is that the archive really is dispatched
    to 7-Zip, with the arguments that KEEP its folders."""

    @pytest.fixture
    def book(self, tmp_path, stub_bin):
        log = tmp_path / "7z.args"
        # Two commands, because the real tool is asked two things: what is in
        # the archive, and then - only if the answer is a tree that stays inside
        # its own folder - unpack it.
        _stub(str(stub_bin), "7z", '''
printf "%%s\\n" "$*" >> "%s"
if [[ "$1" == "l" ]]; then
    printf -- "----------\\n"
    printf "Path = chapter one\\nAttributes = D drwxr-xr-x\\n\\n"
    printf "Path = chapter one/01.jpg\\nAttributes = A -rw-r--r--\\n\\n"
    printf "Path = chapter one/02.jpg\\nAttributes = A -rw-r--r--\\n\\n"
    printf "Path = ComicInfo.xml\\nAttributes = A -rw-r--r--\\n\\n"
    exit 0
fi
dest=""
for a in "$@"; do [[ "$a" == -o* ]] && dest="${a#-o}"; done
mkdir -p "$dest/chapter one"
printf a > "$dest/chapter one/01.jpg"
printf b > "$dest/chapter one/02.jpg"
printf x > "$dest/ComicInfo.xml"
exit 0
''' % log)
        archive = tmp_path / "omnibus.cb7"
        archive.write_text("")
        destination = tmp_path / "work" / "omnibus.cb7"
        cca.extract(str(archive), str(destination), 2960,
                    threads=cc.PREPARE_THREADS)
        return destination, log

    def test_its_pages_are_flattened_into_the_book_folder(self, book):
        destination, _log = book
        pages = sorted(name for name in os.listdir(str(destination))
                       if name.lower().endswith(".jpg"))
        assert pages == ["01.jpg", "02.jpg"]

    def test_its_metadata_file_is_pruned(self, book):
        destination, _log = book
        assert not (destination / "ComicInfo.xml").exists()

    def test_and_its_emptied_subfolder_removed(self, book):
        destination, _log = book
        assert not (destination / "chapter one").exists()

    def test_seven_zip_extracts_WITH_the_archive_s_paths(self, book):
        """x, not e: the archive's own folders are kept, and the flattening above
        is what deals with them - together with the collisions it can produce."""
        destination, log = book
        assert "x -y -p -o%s" % destination in log.read_text()


class TestRar:
    """The .cbr path, with two chapters whose pages share names - a mislabelled
    chapter does this in the wild. Unpacked flat, the second page met the first
    and unrar stopped to ask, aborting the book; the stub does the same with
    e. Unpacked WITH its folders, the flattening keeps both."""

    @pytest.fixture
    def book(self, tmp_path, stub_bin):
        log = tmp_path / "unrar.args"
        _stub(str(stub_bin), "unrar", '''
printf "%%s\\n" "$*" >> "%s"
if [[ "$1" == "vt" ]]; then
    for m in "ch 1" "ch 1/01.jpg" "ch 2" "ch 2/01.jpg"; do
        t=File; [[ "$m" == *.jpg ]] || t=Directory
        printf "        Name: %%s\\n        Type: %%s\\n" "$m" "$t"
    done
    exit 0
fi
[[ "$1" == "x" ]] || { echo "Read error in the file stdin"; exit 12; }
dest="${@: -1}"
mkdir -p "$dest/ch 1" "$dest/ch 2"
printf a > "$dest/ch 1/01.jpg"
printf b > "$dest/ch 2/01.jpg"
exit 0
''' % log)
        archive = tmp_path / "volume.cbr"
        archive.write_bytes(b"Rar!\x1a\x07\x00 rest")
        destination = tmp_path / "work" / "volume.cbr"
        unpacked = cca.extract(str(archive), str(destination), 2960,
                               threads=cc.PREPARE_THREADS)
        return destination, log, unpacked

    def test_it_unpacks_cleanly(self, book):
        _destination, _log, unpacked = book
        assert unpacked.ok

    def test_both_same_named_pages_are_kept(self, book):
        destination, _log, _unpacked = book
        pages = sorted(os.listdir(str(destination)))
        assert pages == ["1 01.jpg", "2 01.jpg"]
        assert {(destination / p).read_text() for p in pages} == {"a", "b"}

    def test_unrar_extracts_WITH_the_archive_s_paths(self, book):
        destination, log, _unpacked = book
        assert "x -o+ -p- -- " in log.read_text()
        assert log.read_text().rstrip().endswith(str(destination) + "/")


class TestBookWorkers:
    """Books, not pages, is what scales with the host - that is the axis costing
    RAM, since one more book worker is one more book resident."""

    @pytest.mark.parametrize("threads,expected", [
        (32, 4), (64, 8), (16, 2),
    ])
    def test_the_pool_is_a_whole_number_of_books(self, threads, expected):
        assert cc.book_workers(threads) == expected

    @pytest.mark.parametrize("threads", [1, 2, 4, 8])
    def test_two_is_the_floor(self, threads):
        """With a single worker there is no second book to convert through the
        first one's unpacking and zipping, which is half the point."""
        assert cc.book_workers(threads) == 2


class TestPagesPerBook:
    """The run keeps the same number of pages converting whatever the number of
    books: fewer books than workers each take a wider share of it."""

    @pytest.mark.parametrize("books,expected", [
        (1, 16), (2, 8), (3, 5), (4, 4), (100, 4),
    ])
    def test_the_slots_are_shared_by_the_books_there_are(self, books,
                                                          expected):
        assert cc.pages_per_book(32, 4, books) == expected

    def test_never_fewer_than_a_full_pool_s_share(self):
        assert cc.pages_per_book(4, 4, 1) == 4

    def test_a_faster_speed_holds_fewer_cores_so_more_books_run(self):
        """At -s 9 a page keeps 2.5 cores busy, not 4."""
        assert cc.book_workers(32, 9) == 6
        assert cc.book_workers(32, 9) > cc.book_workers(32, 4)


# identify answers a page's first line as its size; compare calls two pages the
# same picture when their second lines match. Either fails outright on a page
# whose first line is "fail". Both take the page after its "jpeg:"-style coder.
_IDENTIFY = """
page="${@: -1}"; page="${page%\\[0\\]}"; page="${page#*:}"
size="$(head -n1 "$page")"
[[ "$size" == fail ]] && exit 1
printf "%s" "$size"
"""
_COMPARE = """
printf "%s\n" "$*" >> "$(dirname "$0")/compare.log"
a="${3%\\[0\\]}"; b="${4%\\[0\\]}"; a="${a#*:}"; b="${b#*:}"
if [[ "$(sed -n 2p "$a")" == "$(sed -n 2p "$b")" ]]; then
    printf "655 (0.01)" >&2
else
    printf "28277 (0.43)" >&2
fi
exit 1
"""


class TestDropAlternateFormats:
    """A page the book holds twice, in two formats, is kept once - but only on
    evidence that the two files are the same picture."""

    @pytest.fixture
    def pages(self, tmp_path, stub_bin):
        _stub(str(stub_bin), "identify", _IDENTIFY)
        _stub(str(stub_bin), "compare", _COMPARE)
        book = tmp_path / "book"
        book.mkdir()

        def write(name, size="2560 3473", picture=None):
            (book / name).write_text("%s\n%s\n" % (size, picture or name))

        return book, write

    def test_the_psd_beside_its_export_is_dropped(self, pages):
        book, write = pages
        write("014.jpg")
        write("015.jpg", picture="p15")
        write("015.psd", picture="p15")
        write("016.jpg")
        assert cca.drop_alternate_formats(str(book)) == ["015.psd"]
        assert sorted(os.listdir(str(book))) == ["014.jpg", "015.jpg",
                                                 "016.jpg"]

    def test_the_copy_kept_is_in_the_book_s_own_format(self, pages):
        book, write = pages
        write("01.png")
        write("02.png", picture="p2")
        write("02.jpg", picture="p2")
        assert cca.drop_alternate_formats(str(book)) == ["02.jpg"]

    def test_two_different_pictures_under_one_name_are_both_kept(self, pages):
        book, write = pages
        write("015.jpg", picture="p15")
        write("015.psd", picture="a different page")
        assert cca.drop_alternate_formats(str(book)) == []
        assert len(os.listdir(str(book))) == 2

    def test_a_different_size_is_a_different_page_uncompared(self, pages,
                                                             stub_bin):
        book, write = pages
        write("015.jpg", picture="p15")
        write("015.psd", size="1280 1736", picture="p15")
        assert cca.drop_alternate_formats(str(book)) == []
        assert not (stub_bin / "compare.log").exists()

    def test_a_page_that_cannot_be_measured_is_kept(self, pages):
        book, write = pages
        write("015.jpg", picture="p15")
        write("015.psd", size="fail", picture="p15")
        assert cca.drop_alternate_formats(str(book)) == []

    @pytest.mark.parametrize("answer", [
        # compare's own "failed" status, with the metric it would print had
        # it worked, so only the status can be what keeps the page
        'printf "655 (0.01)" >&2; exit 2',
        # a status that says "compared", and nothing on stderr to read
        "exit 0",
        # a status that says "compared", and an error instead of the metric
        'printf "compare: unable to open image" >&2; exit 1',
    ], ids=["failed", "silent", "unparseable"])
    def test_a_compare_that_says_nothing_usable_keeps_both_pages(
            self, pages, stub_bin, answer):
        book, write = pages
        write("015.jpg", picture="p15")
        write("015.psd", picture="p15")
        _stub(str(stub_bin), "compare", answer + "\n")
        assert cca.drop_alternate_formats(str(book)) == []
        assert sorted(os.listdir(str(book))) == ["015.jpg", "015.psd"]

    def test_each_page_is_read_by_the_coder_its_name_implies(self, pages,
                                                             stub_bin):
        """A page.jpg holding SVG is read as a JPEG, and fails as one, rather
        than drawn."""
        book, write = pages
        write("015.jpg", picture="p15")
        write("015.psd", picture="p15")
        cca.drop_alternate_formats(str(book))
        [line] = (stub_bin / "compare.log").read_text().splitlines()
        assert "jpeg:%s[0]" % (book / "015.jpg") in line.split()
        assert "psd:%s[0]" % (book / "015.psd") in line.split()

    def test_a_book_without_shared_names_is_not_compared(self, pages,
                                                         stub_bin):
        book, write = pages
        write("01.jpg")
        write("02.jpg")
        assert cca.drop_alternate_formats(str(book)) == []
        assert not (stub_bin / "compare.log").exists()


class TestTheStarvedShare:
    """Whether a book is converted at all, which is decided once for the WHOLE
    book: a .cbz whose pages are half AVIF and half JPEG is worse than either."""

    def test_a_book_past_the_share_is_left_as_it_is(self):
        # 9 of 10 measured pages starved, against a threshold of 80%
        assert cc.book_is_starved(9, 10)

    def test_one_exactly_at_it_is_not(self):
        """Strictly more, so a book that is exactly four fifths starved is
        converted - the boundary belongs to the side that does the work."""
        assert not cc.book_is_starved(8, 10)

    @pytest.mark.parametrize("starved,measured", [(0, 24), (5, 24), (19, 24)])
    def test_nor_is_one_below_it_however_many_thin_pages_it_holds(
            self, starved, measured):
        """The odd thin page is converted with the rest. Partial conversion is
        not on the table."""
        assert not cc.book_is_starved(starved, measured)

    def test_a_book_nothing_could_measure_is_converted(self):
        """The share is undefined, and the answer that converts it is the one
        every other unmeasurable thing in this repo gets."""
        assert not cc.book_is_starved(0, 0)

    def test_the_threshold_is_a_percentage_of_the_pages_that_were_measured(self):
        """Pages nothing could read are left out of both counts rather than
        counted as sound: an unreadable page is evidence about neither side."""
        assert cc.book_is_starved(9, 10)          # 90% of ten
        assert cc.book_is_starved(9, 10) == cc.book_is_starved(90, 100)


class TestCountingTheStarvedPages:
    def test_only_the_pages_are_counted(self, tmp_path, monkeypatch):
        """A folder of pages is what this is handed, but the pruning that made it
        one is a separate step and a caller may not have run it."""
        for name in ("a.jpg", "b.png", "notes.txt", "cover.webp"):
            (tmp_path / name).write_bytes(b"x")
        seen = []
        monkeypatch.setattr(cc.imagebitrate, "image_adequacy",
                            lambda path: seen.append(path) or "adequate")
        starved, measured = cc.starved_pages(str(tmp_path))
        assert (starved, measured) == (0, 3)
        assert not any(name.endswith(".txt") for name in seen)

    def test_a_page_that_could_not_be_judged_counts_for_neither_side(
            self, tmp_path, monkeypatch):
        for name in ("a.jpg", "b.jpg", "c.jpg"):
            (tmp_path / name).write_bytes(b"x")
        answers = {"a.jpg": "starved", "b.jpg": "unknown", "c.jpg": "generous"}
        monkeypatch.setattr(
            cc.imagebitrate, "image_adequacy",
            lambda path: answers[os.path.basename(path)])
        assert cc.starved_pages(str(tmp_path)) == (1, 2)



class TestTheChromaReachesTheConversion:
    """-u is convert-images' to act on; this command settles the default -
    4:4:4, which convert-images does not have - and hands the value on to every
    book."""

    @staticmethod
    def _argv(tmp_path, monkeypatch, chroma, keep_pages: bool = False):
        calls = []
        real = cc.commands.command_line
        monkeypatch.setattr(
            cc.commands, "command_line",
            lambda name, argv, **kwargs: calls.append((name, argv, kwargs))
            or real(name, argv, **kwargs))
        monkeypatch.setattr(
            cc.toolcapture, "run",
            lambda argv, *a, **k: cc.toolcapture.ToolRun(
                argv=argv, returncode=0, output=cc.toolcapture.ToolOutput()))
        state = cc.Run(counters=cc.Counters(str(tmp_path)), script_dir="",
                       quality="45", chroma=chroma, speed_preset="4",
                       pages_per_book=4,
                       max_res=2960, fuzz="10", keep_pages=keep_pages,
                       keep_input=False,
                       stats_file=str(tmp_path / "pageStats"))
        state._convert_pages(str(tmp_path / "pages"), str(tmp_path / "avif"),
                             "book.cbz")
        [(name, argv, kwargs)] = calls
        assert name == "convert-images"
        # Handed to the child by name: a worker started by a forkserver has
        # the environment of the forkserver's start, before the run set it.
        assert kwargs["env"]["imageStatsFile"] == str(tmp_path / "pageStats")
        return argv

    @pytest.mark.parametrize("chroma", ["420", "444"])
    def test_the_chroma_is_passed_on(self, tmp_path, monkeypatch, chroma):
        argv = self._argv(tmp_path, monkeypatch, chroma)
        assert argv[argv.index("-u") + 1] == chroma

    def test_the_value_is_checked_before_any_book(self):
        """convert-images would refuse it too, but once per book and deep
        into the run."""
        with pytest.raises(cc.clioptions.UsageError):
            cc.clioptions.parse(cc.spec("convert-comics"),
                                ["-u", "422", "in", "out"])


class TestTheTrimIsWhatKeepNames:
    """-k pages is the trim and the blank-page drop it ends with: a kept run
    hands the pages to convert-images without -c, and what a kept page still
    gets - the -m cap - is on this side of that flag."""

    def test_the_default_run_hands_the_trim_over(self, tmp_path, monkeypatch):
        argv = TestTheChromaReachesTheConversion._argv(tmp_path, monkeypatch,
                                                       "444")
        assert "-c" in argv

    def test_a_kept_run_hands_it_over_without(self, tmp_path, monkeypatch):
        argv = TestTheChromaReachesTheConversion._argv(
            tmp_path, monkeypatch, "444", keep_pages=True)
        assert "-c" not in argv
        assert argv[argv.index("-m") + 1] == "2960h", argv


@pytest.mark.parametrize("max_res,book,limit", [
    (2960, "a.cbz", "2960h"), ("2000w", "a.pdf", "2000w"),
    ("none", "a.cbz", "none"), ("300dpi", "a.cbz", "3507h"),
    # It was rendered at that resolution already, however long its pages are.
    ("300dpi", "a.PDF", str(cc.ANY_HEIGHT))])
def test_what_a_book_s_pages_are_held_to(max_res, book, limit):
    assert cc._page_limit(max_res, book) == limit


class TestTheClosingReport:
    """What the footer says follows what the run did: books an earlier run
    packaged are counted apart, and a single repackaged book is one book."""

    def _footer(self, tmp_path, capsys, monkeypatch, crop_meter="",
                stats="", **counts):
        monkeypatch.setattr(cc.safety, "report_safety_skips", lambda: None)
        counters = tmp_path / "counters"
        counters.mkdir()
        for name, count in counts.items():
            (counters / name).write_text(str(count))
        stats_file = counters / "pageStats"
        stats_file.write_text(stats)
        state = cc.Run(counters=cc.Counters(str(counters)),
                       out_path=str(tmp_path / "absent"), total=4,
                       stats_file=str(stats_file), phase_start=0.0,
                       phase_end=8.0, crop_meter=crop_meter)
        cc.footer(state)
        return capsys.readouterr().err

    def test_the_books_an_earlier_run_packaged_are_counted_apart(
            self, tmp_path, capsys, monkeypatch):
        out = self._footer(tmp_path, capsys, monkeypatch, packaged=4,
                           existing=2, repackaged=1)
        assert "Converted and packaged 2 of 4 book(s) in 8.00 seconds" in out
        assert "4.00 seconds per book" in out
        assert "1 of those were repackaged with their own pages: more than " \
            "80% of each was" in out
        assert out.rstrip().endswith(
            "2 already packaged by an earlier run, skipped")

    def test_what_the_crop_review_changed_is_added_up(
            self, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr(
            cc.modelmeter, "gathered",
            lambda _path: (cc.modelmeter.Spans(), cc.modelmeter.Tally(6)))
        out = self._footer(tmp_path, capsys, monkeypatch, crop_meter="meter",
                           cropsLookedAt=14, cropsTighter=9)
        assert ("Crops: 14 page(s) looked at again, 9 tighter, 0 looser, 5 as "
                "they were; 6 model request(s)\n") in out

    def test_a_run_whose_crops_were_not_looked_at_does_not_mention_them(
            self, tmp_path, capsys, monkeypatch):
        assert "Crops:" not in self._footer(tmp_path, capsys, monkeypatch,
                                            packaged=4)

    def test_the_pages_in_greys_and_in_colour_are_added_up(
            self, tmp_path, capsys, monkeypatch):
        out = self._footer(tmp_path, capsys, monkeypatch,
                           stats="200 200 0 0 0 0 0 0\n",
                           pagesInGreys=182, pagesInColour=6)
        assert "of those written in greys: 182/200 (91.0%)" in out
        assert "of those written in colour: 6/200 (3.0%)" in out

    def test_a_run_with_nothing_found_done_does_not_mention_it(
            self, tmp_path, capsys, monkeypatch):
        out = self._footer(tmp_path, capsys, monkeypatch, packaged=4)
        assert "Converted and packaged 4 of 4 book(s)" in out
        assert "already packaged" not in out
        assert "repackaged" not in out


class TestThePagesInGreys:
    def _run(self, tmp_path):
        (tmp_path / "counters").mkdir()
        return cc.Run(counters=cc.Counters(str(tmp_path / "counters")), total=1)

    def test_they_are_counted_from_what_was_written(self, tmp_path, capsys):
        """A page whose header cannot be read is in neither count."""
        book = tmp_path / "book"
        book.mkdir()
        for name, head in (("01", b"av1C\x81\x08\x5c"),
                           ("02", b"av1C\x81\x08\x5c"),
                           ("03", b"av1C\x81\x28\x40"), ("04", b"")):
            (book / (name + ".avif")).write_bytes(head)
        state = self._run(tmp_path)
        state._count_greys(str(book), "Some Comic 01.cbz")
        assert ("    Some Comic 01.cbz: 2 page(s) in greys, 1 in colour\n"
                in capsys.readouterr().err)
        assert state.counters.read("pagesInGreys") == 2
        assert state.counters.read("pagesInColour") == 1

    def test_what_convert_images_judged_is_said_by_the_book(
            self, tmp_path, monkeypatch):
        said = []
        monkeypatch.setattr(cc.runlog, "detail", said.append)
        reasons = tmp_path / "book.gray-reasons"
        reasons.write_text('["004.jpg", "greys (stored so)"]\n')
        cc._say_gray_reasons(str(reasons), "Some Comic 01.cbz")
        assert said == ["Some Comic 01.cbz: 004.jpg - greys (stored so)"]
        assert not reasons.exists()
        cc._say_gray_reasons(str(reasons), "Some Comic 01.cbz")
        cc._say_gray_reasons("", "Some Comic 01.cbz")
        assert len(said) == 1

    def test_the_reasons_are_asked_for_only_when_they_are_said(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(cc.runlog, "verbosity", lambda: cc.runlog.NORMAL)
        assert cc._gray_reasons_file(str(tmp_path)) == ""
        monkeypatch.setattr(cc.runlog, "verbosity", lambda: cc.runlog.VERBOSE)
        assert os.path.dirname(cc._gray_reasons_file(str(tmp_path))) \
            == str(tmp_path)
        assert cc._gray_reasons_file(str(tmp_path / "full")) == ""

    def test_the_reasons_are_asked_for_when_only_the_info_log_keeps_them(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(cc.runlog, "verbosity", lambda: cc.runlog.NORMAL)
        monkeypatch.setattr(cc.runlog, "info_level", lambda: cc.runlog.VERBOSE)
        assert cc._gray_reasons_file(str(tmp_path))

    def test_a_count_that_cannot_be_kept_costs_no_book(self, tmp_path,
                                                       monkeypatch):
        (tmp_path / "01.avif").write_bytes(b"av1C\x81\x08\x5c")
        state = self._run(tmp_path)

        def full(*_a):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(state.counters, "bump", full)
        state._count_greys(str(tmp_path), "Some Comic 01.cbz")


class TestTheQueueIsFedOnlyUnfinishedBooks:
    """The finished books are sorted out by their final names before the
    queue starts, so it never hands one to a worker."""

    def _split(self, tmp_path, converted=()):
        out = tmp_path / "out"
        (out / "Series").mkdir(parents=True)
        (out / "Series" / "Old.cbz").write_bytes(b"")
        state = cc.Run(out_path=str(out), converted=dict(converted))
        records = [source + cc.UNIT + name for source, name in (
            ("Series/old name.cbr", "Series/Old.cbz"),
            ("Renamed.cbz", "Clean.cbz"),
            ("New.cbz", "New.cbz"))]
        return cc.split_packaged(state, records)

    def test_a_book_whose_final_name_is_on_disk_is_set_apart(self, tmp_path):
        pending, packaged = self._split(tmp_path)
        assert [r.partition(cc.UNIT)[2] for r in packaged] == ["Series/Old.cbz"]
        assert [r.partition(cc.UNIT)[2] for r in pending] == [
            "Clean.cbz", "New.cbz"]

    def test_a_book_recorded_as_a_cbzs_source_is_set_apart(self, tmp_path):
        """Whatever it would be called this time."""
        pending, packaged = self._split(tmp_path, converted={"Renamed.cbz": "Other.cbz"})
        assert [r.partition(cc.UNIT)[0] for r in packaged] == [
            "Series/old name.cbr", "Renamed.cbz"]
        assert [r.partition(cc.UNIT)[0] for r in pending] == ["New.cbz"]


class TestThePdfVerdictLine:
    """The numbers a verdict was reached on, and none where there were none."""

    @pytest.fixture
    def vet(self, tmp_path, capsys, monkeypatch):
        def run(verdict):
            monkeypatch.setattr(cc.comicpdf, "comic_pdf_verdict",
                                lambda *_: verdict)
            counters = tmp_path / "counters"
            counters.mkdir(exist_ok=True)
            state = cc.Run(in_path=str(tmp_path), max_res=2960,
                           counters=cc.Counters(str(counters)),
                           input_list=str(counters / "inputs"))
            state.vet_pdf("Book.pdf")
            return capsys.readouterr().err
        return run

    def test_a_comic_gives_its_share_and_its_dpi(self, vet):
        assert vet((True, 24, 23, 300)) == (
            "Comic: Book.pdf (23 of 24 page(s) hold one full-page image, "
            "rendering at 300 dpi)\n")

    def test_one_page_holding_an_image_holds_it(self, vet):
        assert vet((False, 80, 1, 0)) == (
            "Not a comic, skipped: Book.pdf (1 of 80 page(s) hold one "
            "full-page image)\n")

    def test_a_pdf_whose_pages_could_not_be_read_says_so(self, vet):
        assert vet((False, 0, 0, 0)) == (
            "Not a comic, skipped: Book.pdf (its pages could not be read)\n")


class TestTheDroppedDuplicatesAreSaidOncePerBook:
    """One line per page dropped would be one line per page of a book whose
    scanner left its working files beside every export."""

    @pytest.fixture
    def extract(self, tmp_path, monkeypatch):
        archive = tmp_path / "book.cbz"
        with zipfile.ZipFile(str(archive), "w") as packed:
            packed.writestr("01.jpg", "x")
        logged = []
        monkeypatch.setattr(cca, "log", logged.append)

        def run(dropped):
            monkeypatch.setattr(cca, "drop_alternate_formats",
                                lambda _folder: dropped)
            cca.extract(str(archive), str(tmp_path / "work" / "book.cbz"), 2960,
                        threads=cc.PREPARE_THREADS)
            return logged
        return run

    def test_several_are_one_line_naming_them_all(self, extract):
        assert extract(["01.psd", "02.psd"]) == [
            '  "book.cbz": dropped 2 page(s), the same picture(s) also there '
            "in another format: 01.psd, 02.psd"]

    def test_none_is_silence(self, extract):
        assert extract([]) == []


class TestACbzIsUnpackedInThreads:
    """A sound .cbz is unpacked by the run's own threads; anything zipfile
    will not read whole goes to unzip, whose words report a damaged book."""

    def test_every_page_comes_out_without_unzip(self, tmp_path, stub_bin):
        _stub(str(stub_bin), "unzip", "exit 99\n")
        archive = tmp_path / "book.cbz"
        with zipfile.ZipFile(str(archive), "w") as packed:
            for n in range(20):
                packed.writestr("Book/%02d.jpg" % n, "page %d" % n)
        destination = tmp_path / "pages"
        assert cca.extract(str(archive), str(destination), 2960,
                           threads=cc.PREPARE_THREADS) is None
        assert sorted(os.listdir(destination)) == [
            "%02d.jpg" % n for n in range(20)]

    def test_threads_racing_to_make_one_folder_still_unpack_it(
            self, tmp_path, stub_bin, monkeypatch):
        """zipfile before 3.13 checks for a member's folder and then makes it
        without exist_ok; slowed down, every thread but one loses that race."""
        _stub(str(stub_bin), "unzip", "exit 99\n")
        real = os.makedirs

        def slow(path, *args, **kwargs):
            time.sleep(0.01)
            return real(path, *args, **kwargs)

        monkeypatch.setattr(os, "makedirs", slow)
        archive = tmp_path / "book.cbz"
        with zipfile.ZipFile(str(archive), "w") as packed:
            for n in range(20):
                packed.writestr("Book/%02d.jpg" % n, "page %d" % n)
        destination = tmp_path / "pages"
        assert cca.extract(str(archive), str(destination), 2960,
                           threads=cc.PREPARE_THREADS) is None
        assert sorted(os.listdir(destination)) == [
            "%02d.jpg" % n for n in range(20)]

    def test_a_link_member_is_not_a_page(self, tmp_path):
        archive = tmp_path / "book.cbz"
        with zipfile.ZipFile(str(archive), "w") as packed:
            packed.writestr("01.jpg", "page")
            link = zipfile.ZipInfo("02.jpg")
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            packed.writestr(link, "/etc/passwd")
        destination = tmp_path / "pages"
        assert cca._unzip_in_threads(str(archive), str(destination),
                                     threads=cc.PREPARE_THREADS)
        assert os.listdir(destination) == ["01.jpg"]

    def test_a_damaged_member_goes_to_unzip_from_an_empty_folder(
            self, tmp_path):
        archive = tmp_path / "book.cbz"
        with zipfile.ZipFile(str(archive), "w") as packed:
            packed.writestr("01.jpg", "first page")
            packed.writestr("02.jpg", "second page")
        data = archive.read_bytes()
        archive.write_bytes(data.replace(b"second page", b"second PAGE"))
        destination = tmp_path / "pages"
        assert not cca._unzip_in_threads(str(archive), str(destination),
                                         threads=cc.PREPARE_THREADS)
        assert os.listdir(destination) == []


class TestAnArchiveThatWouldNotUnpack:
    def test_the_unpackers_run_is_handed_back_for_the_replay(self, tmp_path,
                                                            monkeypatch):
        from medialib.lib import toolcapture
        failed = toolcapture.ToolRun(["unzip"], 9, toolcapture.ToolOutput(),
                                     failure="exited with status 9")
        monkeypatch.setattr(cc.archives, "unsafe_members", lambda *a: [])
        monkeypatch.setattr(cc.toolcapture, "run", lambda *a, **k: failed)
        book = tmp_path / "book.cbz"
        book.write_bytes(b"not a zip")
        assert cca.extract(str(book), str(tmp_path / "pages"), 2960,
                           threads=cc.PREPARE_THREADS) is failed


class TestAnArchiveThatUnpackedOnlyInPart:
    """Pages came out but the unpacker did not finish: the book goes on, and
    what the unpacker said is reported under the book's name rather than
    dropped."""

    @pytest.fixture
    def prepare(self, tmp_path, monkeypatch):
        from medialib.lib import toolcapture
        said = []
        monkeypatch.setattr(cc.toolcapture, "report_failure",
                            lambda run, **_k: said.append(("error", run.label)))
        monkeypatch.setattr(cc.toolcapture, "report_warnings",
                            lambda run, **_k: said.append(("warning",
                                                           run.label)))
        monkeypatch.setattr(cc, "starved_pages", lambda _folder: ([], 0))
        monkeypatch.setattr(cc, "book_is_starved", lambda *_a: False)
        counters = tmp_path / "counters"
        counters.mkdir()

        def run(status, tool="unrar", line="", goes_on=True):
            def extract(_source, destination, _max_res, source="",
                        threads=0, record=""):
                output = toolcapture.ToolOutput()
                output.feed(line)
                os.makedirs(destination)
                with open(os.path.join(destination, "01.jpg"), "wb") as page:
                    page.write(b"x")
                return toolcapture.ToolRun(
                    [tool], status, output,
                    failure="exited with status %d" % status if status else "")
            monkeypatch.setattr(cc, "extract", extract)
            state = cc.Run(in_path=str(tmp_path / "in"),
                           temp_path=str(tmp_path / "temp"),
                           avif_path=str(tmp_path / "avif"), max_res=2960,
                           out_path=str(tmp_path / "out"),
                           counters=cc.Counters(str(counters)))
            prepared = state.prepare_book("Series/Book.cbr" + cc.UNIT
                                          + "Book.cbz")
            assert (prepared is not None) == goes_on
            assert os.path.isdir(tmp_path / "temp/Series/Book.cbr") == goes_on
            assert state.counters.read("failedBooks") == (0 if goes_on else 1)
            return said
        return run

    def test_an_unpacker_that_gave_up_is_an_error(self, prepare):
        assert prepare(3) == [("error", "Book.cbr")]

    def test_status_1_is_the_unpackers_own_warning(self, prepare):
        assert prepare(1) == [("warning", "Book.cbr")]

    @pytest.mark.parametrize("status,tool,line", [
        (50, "unzip", ""),
        (5, "unrar", ""),
        (2, "7z", "ERROR: 01.jpg : Disk quota exceeded\n"),
        (2, "tar", "[Errno 28] No space left on device\n"),
    ])
    def test_a_book_there_was_no_room_for_is_not_gone_on_with(
            self, prepare, status, tool, line):
        """Packaged without the pages that did not fit, it would be skipped
        as finished by every later run."""
        assert prepare(status, tool, line, goes_on=False) \
            == [("error", "Book.cbr")]

    def test_a_clean_unpack_says_nothing(self, prepare):
        assert prepare(0) == []



class TestThroughputInTheClosingReport:
    def test_megapixels_over_the_time_the_side_worked(self):
        assert cc._megapixels_per_second(170_400_000, 2.0) == ", 85.2 MP/s"

    def test_a_side_never_timed_says_nothing(self):
        assert cc._megapixels_per_second(1_000_000, 0.0) == ""


def _zip_named(path, names=("01.jpg",)):
    with zipfile.ZipFile(str(path), "w") as packed:
        for name in names:
            packed.writestr(name, "x")
    return path


class TestTheContainerIsWhatItsBytesSay:
    """A .cbr that is a zip, and a .cbz that is a RAR: common in the wild,
    since every reader opens either."""

    def test_a_zip_called_cbr_is_a_zip(self, tmp_path):
        assert cca.comic_container(str(_zip_named(tmp_path / "b.cbr"))) == "zip"

    def test_a_rar_called_cbz_is_a_rar(self, tmp_path):
        book = tmp_path / "b.cbz"
        book.write_bytes(b"Rar!\x1a\x07\x00 rest")
        assert cca.comic_container(str(book)) == "rar"

    def test_unrecognised_bytes_fall_back_to_the_extension(self, tmp_path):
        book = tmp_path / "b.cb7"
        book.write_bytes(b"garbage")
        assert cca.comic_container(str(book)) == "7z"

    def test_a_pdf_is_no_container(self, tmp_path):
        book = tmp_path / "b.pdf"
        book.write_bytes(b"PK\x03\x04")
        assert cca.comic_container(str(book)) == ""

    def test_the_extractors_needed_follow_the_contents(self, tmp_path):
        _zip_named(tmp_path / "b.cbr")
        assert cc.containers_held(str(tmp_path)) == {"zip"}

    def test_a_zip_called_cbr_is_unpacked_by_unzip(self, tmp_path, stub_bin):
        _stub(str(stub_bin), "unzip", '''
dest=""; prev=""
for a in "$@"; do [[ "$prev" == "-d" ]] && dest="$a"; prev="$a"; done
printf a > "$dest/01.jpg"
''')
        _stub(str(stub_bin), "unrar", "exit 9\n")
        destination = tmp_path / "work" / "b.cbr"
        cca.extract(str(_zip_named(tmp_path / "b.cbr")), str(destination), 2960,
                    threads=cc.PREPARE_THREADS)
        assert (destination / "01.jpg").exists()


class TestABookIsPublishedWhole:
    def test_a_disk_that_fills_up_leaves_nothing_under_the_name(
            self, tmp_path, monkeypatch, capsys):
        pages = tmp_path / "pages"
        pages.mkdir()
        (pages / "01.avif").write_bytes(b"page")
        stage, out = tmp_path / "stage", tmp_path / "out"
        stage.mkdir()
        out.mkdir()

        def other_disk(*_args):
            raise OSError(errno.EXDEV, "Invalid cross-device link")

        def full(_source, target):
            with open(target, "wb") as handle:
                handle.write(b"PK")
            raise OSError(errno.ENOSPC, "No space left on device")
        monkeypatch.setattr(cca.safety.os, "rename", other_disk)
        monkeypatch.setattr(cca.safety.shutil, "copy2", full)
        assert not cca.package_book(str(pages), str(out), "Book.cbz", "Book.cbr",
                                    str(stage), cc.Counters(str(tmp_path)))
        assert os.listdir(out) == []
        assert "No space left" in capsys.readouterr().err


_PAGES = tuple("Book/%02d.jpg" % page for page in range(1, 9))


class TestAPlainArchiveIsAComicByWhatItHolds:
    @pytest.mark.parametrize("names, comic", [
        (_PAGES, True),
        (_PAGES + ("Book/ComicInfo.xml", "Book/Thumbs.db"), True),
        (_PAGES + tuple("__MACOSX/Book/._%02d.jpg" % page
                        for page in range(1, 9)), True),
        (_PAGES[:4], False),
        (_PAGES + ("a.txt", "b.txt", "c.txt"), False),
        (("setup.exe", "readme.txt"), False),
    ])
    def test_by_its_share_of_images(self, tmp_path, names, comic):
        book = _zip_named(tmp_path / "Book.zip", names)
        assert cca.plain_archive_verdict(str(book))[0] is comic

    def test_a_mislabelled_one_is_listed_as_what_it_is(self, tmp_path):
        book = _zip_named(tmp_path / "Book.rar", _PAGES)
        assert cca.plain_archive_verdict(str(book))[0]

    @pytest.mark.parametrize("name, beside", [
        ("Book.part1.rar", "Book.part2.rar"), ("Book.part02.rar", ""),
        ("Book.rar", "Book.r00"), ("Book.zip", "Book.z01")])
    def test_a_volume_of_a_split_archive_is_not_taken(self, tmp_path, name,
                                                      beside):
        book = _zip_named(tmp_path / name, _PAGES)
        if beside:
            (tmp_path / beside).write_bytes(b"more")
        comic, why = cca.plain_archive_verdict(str(book))
        assert not comic and "split" in why

    def test_a_protected_zip_is_not_taken(self, tmp_path):
        book = _zip_named(tmp_path / "Book.zip", _PAGES)
        data = bytearray(book.read_bytes())
        data[data.index(b"PK\x01\x02") + 8] |= 1
        book.write_bytes(bytes(data))
        comic, why = cca.plain_archive_verdict(str(book))
        assert not comic and "password" in why

    def test_an_unreadable_one_is_not_taken(self, tmp_path):
        book = tmp_path / "Book.zip"
        book.write_bytes(b"garbage")
        comic, why = cca.plain_archive_verdict(str(book))
        assert not comic and "listed" in why

    def test_only_a_comic_asks_for_its_extractor(self, tmp_path):
        _zip_named(tmp_path / "Tool.zip", ("setup.exe",))
        assert cc.containers_held(str(tmp_path)) == set()
        _zip_named(tmp_path / "Book.zip", _PAGES)
        assert cc.containers_held(str(tmp_path)) == {"zip"}


def _tar_named(path, names, mode="w"):
    with tarfile.open(str(path), mode) as packed:
        for name in names:
            member = tarfile.TarInfo(name)
            member.size = 1
            packed.addfile(member, io.BytesIO(b"x"))
    return path


class TestTarAndAce:
    def _extract(self, book, tmp_path):
        destination = tmp_path / "work" / book.name
        return destination, cca.extract(str(book), str(destination), 2960,
                                        threads=cc.PREPARE_THREADS)

    @pytest.mark.parametrize("mode", ["w", "w:gz", "w:xz"])
    def test_a_cbt_is_unpacked_compressed_or_not(self, tmp_path, mode):
        book = _tar_named(tmp_path / "b.cbt", _PAGES, mode)
        destination, unpacked = self._extract(book, tmp_path)
        assert unpacked.ok and len(os.listdir(str(destination))) == 8

    def test_a_cbt_reaching_out_of_its_folder_writes_nothing_there(
            self, tmp_path):
        book = _tar_named(tmp_path / "b.cbt", ("../../out.jpg",))
        destination, unpacked = self._extract(book, tmp_path)
        assert not unpacked.ok
        assert not destination.exists()
        assert not (tmp_path / "out.jpg").exists()

    def test_a_damaged_cbt_is_a_failed_run(self, tmp_path):
        book = tmp_path / "b.cbt"
        book.write_bytes(b"garbage")
        assert not self._extract(book, tmp_path)[1].ok

    def test_a_plain_tar_of_pages_is_a_comic(self, tmp_path):
        assert cca.plain_archive_verdict(
            str(_tar_named(tmp_path / "Book.tar", _PAGES)))[0]

    def test_a_cba_is_unpacked_by_unace_inside_its_folder(self, tmp_path,
                                                          stub_bin):
        _stub(str(stub_bin), "unace",
              '[[ "$1 $2" == "x -y" && "$3" == /*.cba ]] && printf a > 1.jpg\n')
        book = tmp_path / "b.cba"
        book.write_bytes(ace_archive(["Book\\1.jpg"]))
        destination, unpacked = self._extract(book, tmp_path)
        assert unpacked.ok
        assert os.listdir(str(destination)) == ["1.jpg"]

    @pytest.mark.parametrize("content", [
        ace_archive(["..\\..\\out.jpg"]), ace_archive(["/tmp/out.jpg"]),
        ace_archive(["1.jpg"], flags=0x4001), ace_archive(["1.jpg"])[:-1]])
    def test_unace_is_not_started_on_an_unsafe_one(self, tmp_path, stub_bin,
                                                   monkeypatch, content):
        monkeypatch.setattr(cca.runlog, "error", lambda *a, **k: None)
        _stub(str(stub_bin), "unace", 'touch "%s"\n' % (tmp_path / "ran"))
        book = tmp_path / "b.cba"
        book.write_bytes(content)
        destination, unpacked = self._extract(book, tmp_path)
        assert unpacked is None and not destination.exists()
        assert not (tmp_path / "ran").exists()

    def test_a_cba_is_named_by_its_contents(self, tmp_path):
        _zip_named(tmp_path / "b.cba", _PAGES)
        (tmp_path / "real.cbr").write_bytes(ace_archive(["1.jpg"]))
        cc.name_by_content(str(tmp_path), cc.safety.SkipLog())
        assert sorted(os.listdir(str(tmp_path))) == ["b.cbz", "real.cba"]
        assert cc.containers_held(str(tmp_path)) == {"zip", "ace"}

    def test_a_plain_ace_of_pages_is_a_comic(self, tmp_path):
        book = tmp_path / "b.ace"
        book.write_bytes(ace_archive(_PAGES))
        assert cca.plain_archive_verdict(str(book))[0]


class TestTheInputIsRenamedToWhatItIs:
    @pytest.fixture
    def renamed(self, tmp_path):
        library = tmp_path / "in"
        library.mkdir()
        _zip_named(library / "Zip.cbr")
        (library / "Rar.cbz").write_bytes(b"Rar!\x1a\x07\x00 rest")
        _zip_named(library / "Right.cbz")
        (library / "Unknown.cbr").write_bytes(b"garbage")
        _zip_named(library / "Taken.cbr")
        _zip_named(library / "Taken.cbz")
        skips = cc.safety.SkipLog()
        cc.name_by_content(str(library), skips)
        return sorted(os.listdir(str(library)))

    @pytest.mark.parametrize("name", ["Zip.cbz", "Rar.cbr", "Right.cbz",
                                      "Unknown.cbr"])
    def test_each_ends_in_what_it_is_or_what_it_said(self, renamed, name):
        assert name in renamed

    def test_a_name_already_taken_is_left_alone(self, renamed):
        assert "Taken.cbr" in renamed and "Taken.cbz" in renamed


class TestTheKeptInputKeepsItsName:
    """-k input keeps the one rename that changes a name the user chose: the
    unpack goes by content either way, and the pretreatment the part does not
    cover - the cleaning and the lower-casing - still happens."""

    def _library(self, tmp_path, name):
        library = tmp_path / "in"
        library.mkdir()
        _zip_named(library / name)
        return library

    def test_the_kept_input_is_not_renamed(self, tmp_path):
        library = self._library(tmp_path, "Zip.cbr")
        skips = cc.safety.SkipLog()
        cc.pretreat_input(str(library), skips, keep_input=True)
        assert sorted(os.listdir(str(library))) == ["Zip.cbr"]

    def test_the_default_is_the_renaming_one(self, tmp_path):
        library = self._library(tmp_path, "Zip.cbr")
        skips = cc.safety.SkipLog()
        cc.pretreat_input(str(library), skips)
        assert sorted(os.listdir(str(library))) == ["Zip.cbz"]

    def test_the_pretreatment_the_part_does_not_cover_still_happens(self,
                                                                     tmp_path):
        library = self._library(tmp_path, "Zip.CBR")
        skips = cc.safety.SkipLog()
        cc.pretreat_input(str(library), skips, keep_input=True)
        assert sorted(os.listdir(str(library))) == ["Zip.cbr"]


class TestMacResourceForksAreNotPages:
    @pytest.fixture
    def book(self, tmp_path):
        destination = tmp_path / "work" / "book.cbz"
        archive = _zip_named(tmp_path / "book.cbz", (
            "sub/01.jpg", "__MACOSX/sub/._01.jpg", "._02.jpg", "02.jpg"))
        cca.extract(str(archive), str(destination), 2960,
                    threads=cc.PREPARE_THREADS)
        return destination

    def test_only_the_pages_are_left(self, book):
        assert sorted(os.listdir(str(book))) == ["01.jpg", "02.jpg"]


class TestARefusedBookStopsAtTheUnpack:
    """Refused before an unpacker runs, it gets no work folder - so it is a
    book with no pages, not an empty folder sent on to be converted."""

    def test_no_folder_is_made(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cc.archives, "unsafe_members",
                            lambda *a: [("b.cbr", "damaged")])
        monkeypatch.setattr(cc.runlog, "error", lambda *a, **k: None)
        destination = tmp_path / "work" / "b.cbr"
        assert cca.extract(str(_zip_named(tmp_path / "b.cbr")),
                          str(destination), 2960,
                          threads=cc.PREPARE_THREADS) is None
        assert not destination.exists()

    def test_the_book_is_not_prepared(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cc.archives, "unsafe_members",
                            lambda *a: [("Book.cbr", "damaged")])
        monkeypatch.setattr(cc.runlog, "error", lambda *a, **k: None)
        library = tmp_path / "in" / "Series"
        library.mkdir(parents=True)
        _zip_named(library / "Book.cbr")
        counters = tmp_path / "counters"
        counters.mkdir()
        state = cc.Run(in_path=str(tmp_path / "in"),
                       temp_path=str(tmp_path / "temp"),
                       avif_path=str(tmp_path / "avif"), max_res=2960,
                       keep_pages=False,
                       out_path=str(tmp_path / "out"),
                       counters=cc.Counters(str(counters)))
        assert state.prepare_book("Series/Book.cbr" + cc.UNIT
                                  + "Book.cbz") is None


class TestTheInputReader:
    """One thread reads the archives whole into RAM, in order, and runs no
    further ahead of the unpacking than comicsReadAheadBytes."""

    def _archives(self, tmp_path, count):
        sources = []
        for number in range(count):
            path = tmp_path / ("book %d.cbz" % number)
            path.write_bytes(bytes([number]) * 100)
            sources.append(str(path))
        read = tmp_path / "read"
        read.mkdir()
        return sources, read

    def test_each_copy_is_the_archive_under_its_own_name(self, tmp_path):
        sources, read = self._archives(tmp_path, 3)
        reader = cc._Reader(sources, str(read))
        for index, source in enumerate(sources):
            staged, size = reader.take(index)
            assert os.path.basename(staged) == os.path.basename(source)
            assert staged.startswith(str(read))
            with open(staged, "rb") as copy, open(source, "rb") as original:
                assert copy.read() == original.read()
            assert size == 100
            reader.release(size)
        reader.stop()

    def test_it_waits_for_room_past_the_budget(self, tmp_path, monkeypatch):
        monkeypatch.setenv("comicsReadAheadBytes", "250")
        sources, read = self._archives(tmp_path, 5)
        reader = cc._Reader(sources, str(read))
        reader.take(2)
        time.sleep(0.3)
        assert not reader.copies[3].done()
        reader.release(100)
        assert reader.take(3)[1] == 100
        reader.stop()

    def test_with_nowhere_to_read_to_the_input_is_handed_over(self, tmp_path):
        sources, _ = self._archives(tmp_path, 2)
        reader = cc._Reader(sources, "")
        assert reader.take(1) == (sources[1], 0)
        reader.stop()


class TestABookMissingPagesIsNotPackaged:
    """A book some of whose pages could not be encoded is a failed book: it
    is not packaged, since a .cbz on disk is what a later run takes for a
    finished one, and the run that left it short ends non-zero."""

    @staticmethod
    def _finish(tmp_path, monkeypatch, converted_ok):
        real = cc.toolcapture.run

        def run(argv, *args, **kwargs):
            if kwargs.get("tool") != "convert-images":
                return real(argv, *args, **kwargs)
            # One page written whole, a second under the empty size, the
            # third never written at all: what a convert-images that failed
            # on a page leaves behind, exiting 1 to say so.
            book_avif = argv[-1]
            os.makedirs(book_avif, exist_ok=True)
            with open(os.path.join(book_avif, "01.avif"), "wb") as handle:
                handle.write(b"\0" * (cc.MIN_PAGE_SIZE + 1))
            with open(os.path.join(book_avif, "02.avif"), "wb") as handle:
                handle.write(b"\0" * 100)
            return cc.toolcapture.ToolRun(
                argv=argv, returncode=0 if converted_ok else 1,
                output=cc.toolcapture.ToolOutput(),
                failure="" if converted_ok else "exited with status 1")

        monkeypatch.setattr(cc.toolcapture, "run", run)
        counters = tmp_path / "counters"
        counters.mkdir()
        pages = tmp_path / "temp" / "Book.cbz"
        pages.mkdir(parents=True)
        for name in ("01.jpg", "02.jpg"):
            (pages / name).write_bytes(b"page")
        state = cc.Run(counters=cc.Counters(str(counters)), script_dir="",
                       in_path=str(tmp_path / "in"),
                       out_path=str(tmp_path / "out"),
                       temp_path=str(tmp_path / "temp"),
                       avif_path=str(tmp_path / "avif"),
                       quality="45", chroma="444", speed_preset="4",
                       pages_per_book=4, max_res=2960, fuzz="10",
                       keep_pages=False,
                       stats_file=str(tmp_path / "pageStats"))
        state._finish_book(("Book.cbz" + cc.UNIT + "Book.cbz", 0, 0, ""))
        return state

    def test_a_short_book_is_not_written(self, tmp_path, monkeypatch):
        state = self._finish(tmp_path, monkeypatch, converted_ok=False)
        assert not (tmp_path / "out" / "Book.cbz").exists()
        assert state.counters.read("failedBooks") == 1
        assert not os.listdir(tmp_path / "avif")

    def test_a_whole_book_is(self, tmp_path, monkeypatch):
        state = self._finish(tmp_path, monkeypatch, converted_ok=True)
        assert (tmp_path / "out" / "Book.cbz").exists()
        assert state.counters.read("failedBooks") == 0

    def test_a_dropped_empty_page_is_said_on_its_size_under_verbose(
            self, tmp_path, monkeypatch, capfd):
        """The page the drop found empty, and the size it dropped it on:
        the encode it held, and the size under which a page holds nothing."""
        monkeypatch.setenv("LOG_VERBOSITY", "verbose")
        state = self._finish(tmp_path, monkeypatch, converted_ok=True)
        assert state.counters.read("pagesEmpty") == 1
        assert ("Book.cbz: 02.avif - dropped empty - its encode is 100 B, "
                "under 10.2 kB") in capfd.readouterr().err


class TestThePagesAreNumberedInReadingOrder:
    def test_covers_named_unlike_the_scans_stay_at_the_ends(self, tmp_path):
        """The front cover's name goes on with a space where the scans' goes
        on with a letter, and the back cover's has a letter too many."""
        names = ["Ember Coast - Salt 001.avif",
                 "Ember Coast - SaltScan-0001.avif",
                 "Ember Coast - SaltScan-0002.avif",
                 "Ember Coaste - Salt 003.avif"]
        for name in names:
            (tmp_path / name).write_text(name)
        cc._number_pages(str(tmp_path))
        assert [(tmp_path / ("%d.avif" % at)).read_text()
                for at in range(1, 5)] == names
