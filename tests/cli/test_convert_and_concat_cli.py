"""`convert-and-concat`: an archive standing in for the folder it is named after,
and the book-shape probe that decides whether a run is worth starting.

The heavy media tools are the usual stubs, but the ARCHIVE tools are real - `zip`
and `tar` pack empty files here - so what is asserted is the real unpacking, the
real depth rules and the real collision rules rather than a stand-in for them.

The probe exists because one output file of this command is a CONCATENATION, and a
concatenation is only possible for audio that is all one type. The conversion makes
it so, and under `-c` it has to be so already. So before a run spends itself
converting a tree it looks for at least one book at the depth this run makes one
output - a subfolder normally, a subfolder of a subfolder under `-s`. A tree with no book there is
refused up front, because converting it would only produce tracks that can then
never be concatenated.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

from tests import blackbox

pytestmark = pytest.mark.stubbed

_TOOLS = ("zip", "unzip", "tar", "jq", "rsync")


def _book(folder, extension, count=2):
    """A folder of empty "tracks", all one type - which is what makes it a book."""
    folder.mkdir(parents=True, exist_ok=True)
    for number in range(1, count + 1):
        (folder / ("0%d - part.%s" % (number, extension))).touch()
    return folder


def _pack_entries(archive, parent, *names):
    """Pack the named entries of <parent> as the archive's own top level."""
    subprocess.run(["zip", "-qr", str(archive), *names], cwd=str(parent),
                   check=True)
    return archive


def _pack_with_folder(archive, folder):
    """Pack the way packing a folder does: the folder itself as the archive's
    single top-level entry, which is the shape a real download arrives in."""
    return _pack_entries(archive, folder.parent, folder.name)


def _pack_flat(archive, folder):
    """The other shape: the tracks at the archive's own top level."""
    subprocess.run(["tar", "-czf", str(archive), "-C", str(folder), "."],
                   check=True)
    return archive


def _names(directory):
    return sorted(p.name for p in directory.iterdir() if p.is_file())


@pytest.fixture
def wrapper(sandbox, tmp_path, private_workspace):
    """The command, real archive tools, and the scratch base to read back.

    `private_workspace` is the directory `conftest` points every scratch knob at,
    so "did the run hand its unpacking scratch back" is just "is that directory
    empty" - with no list of scratch names to keep in step with the code.
    """
    for tool in _TOOLS:
        if shutil.which(tool) is None:
            pytest.fail("the host has no %s: the unpacking here is real, not "
                        "stubbed" % tool)
    sandbox.with_media_stubs()
    packs = tmp_path / "pack"
    packs.mkdir()

    def run(*args, expect=0):
        done = sandbox.run("convert-and-concat", *args, timeout=600)
        assert done.returncode == expect, done.stdout + done.stderr
        return done.stdout + done.stderr

    sandbox.packs = packs
    sandbox.scratch = private_workspace
    sandbox.wrapper = run
    return sandbox


def _assert_no_leak(wrapper):
    assert list(wrapper.scratch.iterdir()) == [], \
        "scratch left in the RAM base"


def _counted(log: str, book: str) -> int:
    """How many of the transcode's counted per-file lines name a track of
    <book>, whatever each says it does with the file. The total is left out
    while an archive is still to be unpacked."""
    return len(re.findall(r"^\[\d+(?:/\d+)?\] [^:\n]*: %s/" % re.escape(book), log,
                          re.MULTILINE))

class TestAnArchiveIsOneOfTheInputsOwnSubfolders:
    """The input holds, side by side: a plain folder, an archive packed with its
    own top folder, one packed flat, one shadowed by a folder of its name, and two
    claiming one name."""

    @pytest.fixture
    def run(self, wrapper, tmp_path):
        source = tmp_path / "in"
        outputs = tmp_path / "out"
        packs = wrapper.packs

        _book(source / "Great Expectations", "mp3")
        _pack_with_folder(source / "Bleak House.zip",
                          _book(packs / "Bleak House", "mp3"))
        _pack_flat(source / "Moby Dick.tar.gz", _book(packs / "flat", "mp3"))
        # Shadowed: the folder holds ONE track and the archive two, so which
        # reached the output is visible in what was converted - and the folder's
        # own track is the one that must be there.
        _book(source / "Hard Times", "mp3", count=1)
        _pack_with_folder(source / "Hard Times.zip",
                          _book(packs / "Hard Times", "mp3", count=2))
        _pack_with_folder(source / "Little Dorrit.zip",
                          _book(packs / "Little Dorrit", "mp3"))
        _pack_flat(source / "Little Dorrit.tar.gz", packs / "Little Dorrit")
        (source / "notes.txt").touch()

        log = wrapper.wrapper(source, outputs)
        return wrapper, source, outputs, log

    def test_one_output_file_per_book(self, run):
        """Five books, five files - nothing extra for the shadowed archive or for
        the second of the two claiming one name."""
        _, _, outputs, _ = run
        assert _names(outputs) == ["Bleak House.mp3", "Great Expectations.mp3",
                                   "Hard Times.mp3", "Little Dorrit.mp3",
                                   "Moby Dick.mp3"]

    def test_a_folder_beside_an_archive_of_its_name_wins(self, run):
        """Reported rather than silently preferred, the archive left where it is,
        and its two tracks never reach the transcode."""
        _, source, _, log = run
        assert '"Hard Times" is already a folder here' in log, log
        assert (source / "Hard Times.zip").is_file()
        assert _counted(log, "Hard Times") == 1, log

    def test_two_archives_claiming_one_name_are_never_mixed(self, run):
        """The second is reported and skipped, so one folder never ends up
        holding half of each."""
        _, _, _, log = run
        assert 'already stands in for "Little Dorrit"' in log, log
        assert _counted(log, "Little Dorrit") == 2, log

    def test_the_input_keeps_its_archives(self, run):
        """Nothing here consumes them."""
        _, source, _, _ = run
        assert (source / "Bleak House.zip").is_file()

    def test_the_unpacking_scratch_is_handed_back(self, run):
        wrapper, _, _, _ = run
        _assert_no_leak(wrapper)


class TestTheNameAnArchiveIsUnpackedUnder:
    """One folder at an archive's root is the folder it was packed from, and its
    name is the book's - the FILE may have been renamed on the way here, and
    `dl-4471.zip` is no title. A root that is anything else has no name to give
    and the archive's own stands."""

    @pytest.fixture
    def run(self, wrapper, tmp_path):
        source = tmp_path / "nin"
        outputs = tmp_path / "nout"
        packs = wrapper.packs
        source.mkdir(parents=True)

        _pack_with_folder(source / "dl-4471.zip",
                          _book(packs / "Our Mutual Friend", "mp3"))
        # No folder at the root: the tracks lie in the archive itself.
        _pack_flat(source / "Moby Dick.tar.gz", _book(packs / "flat", "mp3"))
        # Two folders at the root, which name nothing between them.
        _book(packs / "sampler" / "Disc 1", "mp3")
        _book(packs / "sampler" / "Disc 2", "mp3")
        _pack_entries(source / "Sampler.zip", packs / "sampler",
                      "Disc 1", "Disc 2")
        # Shadowed by the name from INSIDE it: the folder holds one track and
        # the archive two, so which of them reached the output is visible.
        _book(source / "Hard Times", "mp3", count=1)
        _pack_with_folder(source / "dl-9999.zip",
                          _book(packs / "Hard Times", "mp3", count=2))
        # Two files claiming one name, and neither is the name of a file.
        _pack_with_folder(source / "dl-1111.zip",
                          _book(packs / "Little Dorrit", "mp3"))
        _pack_with_folder(source / "dl-2222.zip", packs / "Little Dorrit")

        log = wrapper.wrapper(source, outputs)
        return wrapper, source, outputs, log

    def test_the_book_is_named_for_the_folder_inside_the_archive(self, run):
        _, _, outputs, log = run
        assert (outputs / "Our Mutual Friend.mp3").is_file()
        assert not (outputs / "dl-4471.mp3").exists()
        assert "Unpacked: dl-4471.zip -> Our Mutual Friend" in log, log

    def test_a_root_that_is_not_one_folder_keeps_the_archives_own_name(self,
                                                                       run):
        """Files at the root, or two folders there: neither says what the book
        is called, so the file name stands."""
        _, _, outputs, _ = run
        assert _names(outputs) == ["Hard Times.mp3", "Little Dorrit.mp3",
                                   "Moby Dick.mp3", "Our Mutual Friend.mp3",
                                   "Sampler.mp3"]

    def test_a_folder_of_the_inside_name_beside_it_still_wins(self, run):
        """The rule is about the name the book would be unpacked under, so it
        follows that name inside - and the one track of the folder is the one
        that reached the output."""
        _, source, _, log = run
        assert '"Hard Times" is already a folder here' in log, log
        assert (source / "dl-9999.zip").is_file()
        assert _counted(log, "Hard Times") == 1, log

    def test_two_archives_holding_one_name_are_never_mixed(self, run):
        """Their file names differ, so only the name from inside catches this
        pair before they unpack into a single folder."""
        _, _, _, log = run
        assert 'already stands in for "Little Dorrit"' in log, log
        assert _counted(log, "Little Dorrit") == 2, log

    def test_the_unpacking_scratch_is_handed_back(self, run):
        wrapper, _, _, _ = run
        _assert_no_leak(wrapper)


class TestTheArchivesThatCountUnderTheGroupedMode:
    """`-s` makes one output per book under a group folder, so the archives that
    stand in for a book lie one level deeper."""

    @pytest.fixture
    def run(self, wrapper, tmp_path):
        source = tmp_path / "sin"
        outputs = tmp_path / "sout"
        packs = wrapper.packs

        _book(source / "Dickens" / "Great Expectations", "mp3")
        _pack_with_folder(source / "Dickens" / "Bleak House 2.zip",
                          _book(packs / "Bleak House 2", "mp3"))
        # A group folder that exists ONLY as an archive's parent.
        (source / "Melville").mkdir(parents=True)
        _pack_with_folder(source / "Melville" / "Moby Dick 2.zip",
                          _book(packs / "Moby Dick 2", "mp3"))
        # One level too high to mean anything under -s.
        _pack_with_folder(source / "Ignored.zip", packs / "Moby Dick 2")
        # A group with nothing to concatenate: passed over, not fatal.
        (source / "Covers").mkdir(parents=True)
        (source / "Covers" / "cover.jpg").touch()

        log = wrapper.wrapper("-s", source, outputs)
        return wrapper, outputs, log

    def test_one_output_folder_per_group(self, run):
        _, outputs, _ = run
        assert sorted(p.name for p in outputs.iterdir() if p.is_dir()) \
            == ["Dickens", "Melville"]

    def test_a_groups_books_include_the_one_that_was_an_archive(self, run):
        _, outputs, _ = run
        assert _names(outputs / "Dickens") == ["Bleak House 2.mp3",
                                                "Great Expectations.mp3"]

    def test_a_group_can_be_made_of_an_archive_alone(self, run):
        _, outputs, _ = run
        assert _names(outputs / "Melville") == ["Moby Dick 2.mp3"]

    def test_an_archive_directly_in_the_input_is_ignored_and_said_to_be(
            self, run):
        _, outputs, log = run
        assert not (outputs / "Ignored.mp3").exists()
        assert "Ignoring the archives lying directly in the input" in log, log

    def test_a_group_with_no_book_is_passed_over_rather_than_fatal(self, run):
        _, _, log = run
        assert 'Passing over "Covers"' in log, log

    def test_the_unpacking_scratch_is_handed_back(self, run):
        wrapper, _, _ = run
        _assert_no_leak(wrapper)


class TestAGroupWithAFailedBook:
    """Under `-s` every group is its own concatenation, so one book that fails
    costs its own group's line in the closing report, not every group sorted
    after it - and the run still ends non-zero, having not made everything."""

    @pytest.fixture
    def run(self, wrapper, tmp_path):
        source = tmp_path / "fin"
        outputs = tmp_path / "fout"
        _book(source / "Alpha" / "Broken", "mp3")
        _book(source / "Bravo" / "Fine", "mp3")
        # The join of the book called Broken writes nothing; every other call
        # does what the usual stand-in does.
        wrapper.with_tool(
            "ffmpeg",
            'if [[ "$*" == *"-f concat"* && "${!#}" == *Broken* ]]; then\n'
            '    exit 1\n'
            'fi\n'
            'if [[ "${!#}" == -* ]]; then\n'
            '    [[ "${!#}" == "-version" ]] && echo "ffmpeg version 7.1"\n'
            '    exit 0\n'
            'fi\n'
            ': > "${!#}"')
        log = wrapper.wrapper("-s", source, outputs, expect=1)
        return wrapper, outputs, log

    def test_the_groups_after_it_are_still_made(self, run):
        _, outputs, _ = run
        assert _names(outputs / "Bravo") == ["Fine.mp3"]

    def test_the_failed_group_is_named_at_the_end(self, run):
        _, _, log = run
        assert "1 subfolder(s) produced no file:\n  Alpha/Broken" in log, log

    def test_the_unpacking_scratch_is_handed_back(self, run):
        wrapper, _, _ = run
        _assert_no_leak(wrapper)


class TestARerunOverAFinishedOutput:
    """The books an earlier run wrote are passed over as done, so running the
    same command again succeeds and leaves them exactly as they were."""

    def test_it_succeeds_and_changes_nothing(self, wrapper, tmp_path):
        source = tmp_path / "rrin"
        outputs = tmp_path / "rrout"
        _book(source / "Alpha" / "One", "mp3")
        _book(source / "Bravo" / "Two", "mp3")
        wrapper.wrapper("-s", source, outputs)
        before = blackbox.tree_of(outputs)
        log = wrapper.wrapper("-s", source, outputs)
        assert "Already in the output" in log, log
        assert blackbox.tree_of(outputs) == before


class TestOnlyConcatenating:
    """`-c` transcodes nothing at all, so an unpacked archive's content IS the
    finished audio - and the input tree is left exactly as it was."""

    @pytest.fixture
    def run(self, wrapper, tmp_path):
        source = tmp_path / "cin"
        outputs = tmp_path / "cout"
        _book(source / "Great Expectations", "opus")
        _pack_with_folder(source / "Bleak House 3.zip",
                          _book(wrapper.packs / "Bleak House 3", "opus"))
        before = blackbox.tree_of(source)
        log = wrapper.wrapper("-c", source, outputs)
        return wrapper, source, outputs, before, log

    def test_it_transcodes_nothing(self, run):
        _, _, _, _, log = run
        assert "Converting:" not in log, log

    def test_it_concatenates_both_the_folder_and_the_archive(self, run):
        _, _, outputs, _, _ = run
        assert _names(outputs) == ["Bleak House 3.opus",
                                    "Great Expectations.opus"]

    def test_it_leaves_the_input_tree_exactly_as_it_was(self, run):
        _, source, _, before, _ = run
        assert blackbox.tree_of(source) == before

    def test_the_unpacking_scratch_is_handed_back(self, run):
        """`-c` creates one even though it builds no opus tree, so it needs
        handing back in this mode too."""
        wrapper, _, _, _, _ = run
        _assert_no_leak(wrapper)


# Each case is a tree and the options it is handed, at or away from the depth the
# run makes one output.
_REFUSED = [
    # Under -c nothing makes the files of a folder alike.
    ("a mixed folder", ("-c",), [("Alpha", "mp3", 2), ("Alpha", "flac", 1)]),
    # Audio loose at the root is in no subfolder, so it is not a book.
    ("loose root audio", (), [("", "mp3", 2)]),
    # Under -s the book lies one level deeper, and a mixed one is still not one.
    ("a mixed sub-subfolder", ("-c", "-s"),
     [("Author/Alpha", "mp3", 2), ("Author/Alpha", "opus", 1)]),
    # Under -s a folder of audio at the group's own level is not a book either -
    # the very same tree that IS one when run normally.
    ("a book one level too shallow", ("-s",), [("Book", "mp3", 2)]),
]

_ACCEPTED = [
    ("a one-type folder", (), "Alpha.mp3", False),
    ("a one-type sub-subfolder", ("-s",), "Author/Alpha.mp3", False),
    ("an archive standing in for the folder", (), "Alpha.mp3", True),
    ("an archive at the book depth", ("-s",), "Author/Alpha.mp3", True),
]


class TestTheBookShapeProbe:
    """Refused up front, or carried all the way to a finished output. The two
    together pin the probe to exactly the shape a finished book has, at exactly
    the depth the run works at."""

    @pytest.mark.parametrize("label,options,tracks", _REFUSED,
                             ids=[case[0] for case in _REFUSED])
    def test_a_tree_with_no_book_at_the_runs_depth_is_refused(
            self, wrapper, tmp_path, label, options, tracks):
        """It only reads, so the input is left exactly as it was found - and the
        output path, which does not exist yet, must not be created."""
        source = tmp_path / "rin"
        source.mkdir()
        for relative, extension, count in tracks:
            folder = source / relative if relative else source
            _book(folder, extension, count)
        before = blackbox.tree_of(source)
        outputs = tmp_path / "rout" / "out"
        log = wrapper.wrapper(*options, source, outputs, expect=1)
        assert "Nothing to concatenate" in log, log
        assert not outputs.exists()
        assert blackbox.tree_of(source) == before

    @pytest.mark.parametrize("label,options,expected,archived", _ACCEPTED,
                             ids=[case[0] for case in _ACCEPTED])
    def test_a_book_at_the_runs_depth_carries_it_to_an_output(
            self, wrapper, tmp_path, label, options, expected, archived):
        source = tmp_path / "ain"
        source.mkdir()
        parent = source / "Author" if "-s" in options else source
        parent.mkdir(parents=True, exist_ok=True)
        if archived:
            _pack_with_folder(parent / "Alpha.zip",
                              _book(wrapper.packs / "Alpha", "mp3"))
        else:
            _book(parent / "Alpha", "mp3")
        outputs = tmp_path / "aout"
        wrapper.wrapper(*options, source, outputs)
        assert (outputs / expected).is_file()

    def test_a_book_may_hold_its_audio_one_level_deeper(self, wrapper,
                                                        tmp_path):
        """The concatenation gathers a folder's tracks recursively, so the tree
        `-s` is for, handed over WITHOUT it - what a user who meant `-s` and
        forgot it hands over - is not a refusal but a coarser run: one output per
        top-level subfolder, made of everything below it.

        The whole output tree is asserted, because one file per top-level
        subfolder is what a per-file check could not tell from one per disc.
        """
        source = tmp_path / "a5in"
        _book(source / "Alpha" / "Disc 1", "mp3")
        _book(source / "Alpha" / "Disc 2", "mp3")
        _book(source / "Beta" / "Disc 1", "mp3")
        outputs = tmp_path / "a5out"
        wrapper.wrapper(source, outputs)
        assert blackbox.tree_of(outputs) == ["Alpha.mp3", "Beta.mp3"]


class TestAQuietRun:
    """-q leaves out the phases, the counted lines and the closing figures of the
    wrapper and of every phase it runs - but not an archive it passed over."""

    @pytest.fixture
    def run(self, wrapper, tmp_path):
        source = tmp_path / "qin"
        outputs = tmp_path / "qout"
        packs = wrapper.packs
        _book(source / "Alpha", "mp3")
        _pack_with_folder(source / "Bravo.zip",
                          _book(packs / "Bravo", "mp3"))
        _pack_flat(source / "Bravo.tar.gz", packs / "Bravo")
        log = wrapper.wrapper("-q", source, outputs)
        return outputs, log

    def test_it_still_makes_every_book(self, run):
        outputs, _ = run
        assert _names(outputs) == ["Alpha.mp3", "Bravo.mp3"]

    def test_the_skipped_archive_is_still_reported(self, run):
        _, log = run
        assert 'already stands in for "Bravo"' in log, log

    def test_no_progress_is_printed(self, run):
        _, log = run
        for progress in ("PHASE ", "Input:", "Unpacked:", "Done.", "Stats"):
            assert progress not in log, log
        assert _counted(log, "Alpha") == 0, log


class TestABookMadeAgain:
    """-R output makes the books anew, by either road, and only then."""

    @pytest.mark.parametrize("road", [(), ("-c",)])
    def test_the_book_there_is_replaced(self, wrapper, tmp_path, road):
        source, outputs = tmp_path / "in", tmp_path / "out"
        _book(source / "Harbour House", "mp3")
        _pack_with_folder(source / "Lamp Row.zip",
                          _book(wrapper.packs / "Lamp Row", "mp3"))
        wrapper.wrapper(*road, source, outputs)
        made = _names(outputs)
        assert len(made) == 2
        for name in made:
            (outputs / name).write_text("an earlier run's book")
        wrapper.wrapper(*road, source, outputs)
        assert {(outputs / name).read_text() for name in made} == {
            "an earlier run's book"}
        log = wrapper.wrapper(*road, "-R", "output", source, outputs)
        assert _names(outputs) == made
        assert "an earlier run's book" not in {
            (outputs / name).read_text() for name in made}
        # -c joins the folders and the archives apart, each with its count.
        assert sum(map(int, re.findall(r"Output made again \(-R\): (\d+)\.",
                                       log))) == 2, log
        _assert_no_leak(wrapper)
