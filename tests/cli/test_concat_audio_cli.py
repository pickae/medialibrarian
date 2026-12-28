"""`concat-audio` as a process: one audiobook file per input sub-folder.

The heavy tools are stand-ins that succeed and create their output, so the real
pipeline runs end to end with no codecs - which is the only way to reach the
parallel dispatch, the per-format strategy choice and the progress counter.

The input tree is on a tmpfs where one is available; nothing here depends on it,
the assertions being about names and outputs rather than about where the bytes
live.
"""

from __future__ import annotations

import os
import re

import pytest

pytestmark = pytest.mark.stubbed


def _tree(root, *paths):
    for path in paths:
        full = root / path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text("")
    return root


def _names(directory, suffix):
    return sorted(p.name for p in directory.iterdir()
                  if p.is_file() and p.name.endswith(suffix))


def _starts(log):
    """The ordered "[n/total] Processing" lines, as (n, total) pairs."""
    return [(int(n), int(total)) for n, total in
            re.findall(r"\[(\d+)/(\d+)\] Processing", log)]


@pytest.fixture
def concat(sandbox, tmp_path):
    sandbox.with_media_stubs()
    sandbox.inputs = tmp_path / "in"
    sandbox.outputs = tmp_path / "out"
    sandbox.inputs.mkdir()
    sandbox.outputs.mkdir()
    return sandbox


class TestParallelConcatenation:
    """Five sub-folders spanning both merge strategies: the ffmpeg concat
    demuxer for mp3 and opus, and the raw-cat-then-remux path for aac."""

    @pytest.fixture
    def run(self, concat):
        _tree(concat.inputs,
              *["%s/%s - part.%s" % (folder, number, extension)
                for folder, extension in (("Book mp3 A", "mp3"),
                                          ("Book mp3 B", "mp3"),
                                          ("Book opus A", "opus"),
                                          ("Book opus B", "opus"),
                                          ("Book aac A", "aac"))
                for number in ("01", "02")])
        done = concat.run("concat-audio", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        return concat, done.stdout + done.stderr

    def test_one_output_per_subfolder_in_its_own_container(self, run):
        concat, _ = run
        assert len(_names(concat.outputs, ".mp3")) == 2
        assert len(_names(concat.outputs, ".opus")) == 2
        assert len(_names(concat.outputs, ".m4b")) == 1
        assert len([p for p in concat.outputs.iterdir() if p.is_file()]) == 5

    def test_the_progress_counter_is_a_gapless_set_of_one_to_five(self, run):
        """Atomic across the workers: no lost, duplicated or interleaved
        counter, which is the whole risk of dispatching in parallel."""
        _, log = run
        seen = _starts(log)
        assert sorted(n for n, _ in seen) == [1, 2, 3, 4, 5]
        assert {total for _, total in seen} == {5}

    def test_every_strategy_leaves_its_sources_where_it_found_them(self, run):
        """Reading an input is all any of them do to it. Nothing in this
        pipeline writes a .aac either, so one in an input tree is the user's
        own file and not an intermediate to tidy away."""
        concat, _ = run
        remaining = [p.name for p in concat.inputs.rglob("*") if p.is_file()]
        assert len([n for n in remaining if n.endswith(".mp3")]) == 4
        assert len([n for n in remaining if n.endswith(".opus")]) == 4
        assert len([n for n in remaining if n.endswith(".aac")]) == 2

    def test_no_output_container_is_written_into_the_input_tree(self, run):
        concat, _ = run
        assert list(concat.inputs.rglob("*.m4b")) == []


class TestAMixedSubfolder:
    """A sub-folder must hold exactly one audio format - mp3, opus and aac
    streams can never be concatenated together - and mixing them fails that
    folder without stopping the run."""

    @pytest.fixture
    def run(self, concat):
        _tree(concat.inputs,
              "Alpha/01 - part.mp3", "Alpha/02 - part.opus",
              "Bravo/01 - part.mp3", "Bravo/02 - part.mp3")
        done = concat.run("concat-audio", concat.inputs, concat.outputs)
        assert done.returncode == 1, done.stdout + done.stderr
        return concat, done.stdout + done.stderr

    def test_only_the_clean_subfolder_produces_output(self, run):
        concat, _ = run
        produced = [p.name for p in concat.outputs.iterdir() if p.is_file()]
        assert len(produced) == 1
        assert produced[0].endswith(".mp3")

    def test_it_is_said_and_listed_at_the_end(self, run):
        _, log = run
        assert '!!! "Alpha": mixed audio formats' in log
        assert "1 subfolder(s) produced no file:\n  Alpha" in log

    def test_the_mixed_sources_are_left_exactly_as_they_were(self, run):
        concat, _ = run
        assert (concat.inputs / "Alpha" / "01 - part.mp3").exists()
        assert (concat.inputs / "Alpha" / "02 - part.opus").exists()

    def test_both_subfolders_were_still_visited(self, run):
        """The refusal did not abort the run before its clean sibling."""
        _, log = run
        assert len(_starts(log)) == 2


class TestFlac:
    """FLAC takes the same concat-demuxer strategy as mp3 and opus. What the tag
    and picture blocks then hold is `tests/lib/test_mutagentags_media.py`'s."""

    @pytest.fixture
    def run(self, concat):
        _tree(concat.inputs,
              "Album/01 - first.flac", "Album/02 - second.flac",
              "Mixed/01 - part.flac", "Mixed/02 - part.mp3")
        done = concat.run("concat-audio", "-v", concat.inputs, concat.outputs)
        assert done.returncode == 1, done.stdout + done.stderr
        return concat, done.stdout + done.stderr

    def test_a_pure_flac_subfolder_produces_one_flac(self, run):
        concat, _ = run
        assert len(_names(concat.outputs, ".flac")) == 1

    def test_the_concatenation_is_announced_rather_than_skipped(self, run):
        _, log = run
        assert re.search(r"Concatenating .*FLAC file\(s\)", log), log

    def test_a_flac_and_mp3_mix_names_flac_in_the_refusal(self, run):
        """So a mix involving flac is visible rather than silently mishandled.

        The per-format counts on that line itself, not merely somewhere in
        the log - which is what the claim would decay into if the line were
        looked for loosely."""
        _, log = run
        skips = [line for line in log.splitlines()
                 if "mixed audio formats" in line]
        assert len(skips) == 1, log
        assert "flac:1" in skips[0] and "mp3:1" in skips[0]

    def test_the_mixed_sources_are_left_in_place(self, run):
        concat, _ = run
        assert (concat.inputs / "Mixed" / "01 - part.flac").exists()
        assert (concat.inputs / "Mixed" / "02 - part.mp3").exists()


class TestTwoWorkersSharingACoverName:
    """Cover art is almost always `folder.jpg`, so two sub-folders running at
    once once computed the same temp thumbnail path and one worker deleted the
    file the other was embedding.

    That the paths differ is pinned in `tests/lib/test_thumbnails.py`, the
    embed being a function call rather than a process to record. What belongs
    here is the run: two workers, in parallel, both finishing.
    """

    def test_both_subfolders_finish(self, concat):
        for name in ("Album One", "Album Two"):
            _tree(concat.inputs, "%s/track.opus" % name, "%s/folder.jpg" % name)
        done = concat.run("concat-audio", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        assert len(_names(concat.outputs, ".opus")) == 2


class TestTheOutputFolderIsNotSweptByExtension:
    """What a run removes is what the run made.

    This command writes nothing temporary into the output tree - the join and
    the thumbnail work in the scratch, and the chapter "file" is a stem handed
    to the embedder rather than a file - so there is nothing under the output it
    owns, and a sweep by suffix would be removing somebody else's files.
    """

    def test_a_refused_input_changes_nothing_in_the_output(self, concat):
        # Loose audio files and no sub-folder: the shape this command refuses.
        _tree(concat.inputs, "01 - part.mp3", "02 - part.mp3")
        kept = concat.outputs / "Some Book.ch"
        kept.write_text("CHAPTER01=00:00:00.000\n")
        (concat.outputs / "cover.jpg").write_text("a picture of a book")

        done = concat.run("concat-audio", concat.inputs, concat.outputs)

        assert done.returncode == 1
        assert "Nothing was changed" in done.stdout + done.stderr
        assert kept.read_text() == "CHAPTER01=00:00:00.000\n"
        assert (concat.outputs / "cover.jpg").exists()

    def test_a_run_that_works_leaves_the_same_files_alone(self, concat):
        _tree(concat.inputs, "Book opus A/01 - part.opus")
        chapters = concat.outputs / "Another Book.ch"
        chapters.write_text("CHAPTER01=00:00:00.000\n")
        (concat.outputs / "cover.jpg").write_text("a picture of a book")

        done = concat.run("concat-audio", concat.inputs, concat.outputs)

        assert done.returncode == 0, done.stdout + done.stderr
        assert _names(concat.outputs, ".opus") == ["Book opus A.opus"]
        assert chapters.read_text() == "CHAPTER01=00:00:00.000\n"
        assert (concat.outputs / "cover.jpg").exists()


class TestASubfolderThatProducesNothing:
    """A folder the run can make no file out of says so on its own progress
    line, in a plain run.

    Without it the heading promises "Processing" and nothing contradicts it, so
    an input in a format the table has no row for reads exactly like a run that
    worked.
    """

    @pytest.fixture
    def run(self, concat):
        _tree(concat.inputs,
              "Nothing Here/cover.jpg", "Nothing Here/liner notes.txt",
              "Mixed/01 - part.mp3", "Mixed/02 - part.opus",
              "Fine/01 - part.mp3", "Fine/02 - part.mp3")
        # No -v: that a plain run says it is the whole point.
        done = concat.run("concat-audio", concat.inputs, concat.outputs)
        assert done.returncode == 1, done.stdout + done.stderr
        return concat, done.stdout + done.stderr

    def _note(self, log, folder):
        """The line printed directly under that folder's heading."""
        lines = log.splitlines()
        for index, line in enumerate(lines):
            if 'Processing "%s"' % folder in line:
                return lines[index + 1] if index + 1 < len(lines) else ""
        raise AssertionError("no heading for %r in %s" % (folder, log))

    def test_a_folder_holding_no_joinable_audio_says_so(self, run):
        _, log = run
        assert "Nothing to concatenate" in self._note(log, "Nothing Here")

    def test_the_reason_names_the_extensions_that_would_have_worked(self, run):
        """Naming them is the point: the usual cause is audio in a format the
        table has no row for, and "nothing found" alone would not say that."""
        _, log = run
        note = self._note(log, "Nothing Here")
        for extension in (".mp3", ".opus", ".aac", ".m4a", ".flac"):
            assert extension in note, note

    def test_a_mixed_folder_says_so_without_v_as_well(self, run):
        _, log = run
        assert '!!! "Mixed": mixed audio formats' in log

    def test_the_folder_that_works_carries_no_such_note(self, run):
        concat, log = run
        assert "Nothing to concatenate" not in self._note(log, "Fine")
        assert _names(concat.outputs, ".mp3") == ["Fine.mp3"]

    def test_the_note_is_never_orphaned_from_its_own_heading(self, run):
        """Written inside the progress lock, so a parallel worker's heading
        cannot land between a folder and its reason."""
        _, log = run
        headings = [line for line in log.splitlines() if "Processing" in line]
        assert len(headings) == 3


class TestOutputNamesFromCleanedFolderNames:
    """The name a folder's book is written under, as the user finds it."""

    def _run(self, concat, *folders):
        _tree(concat.inputs, *["%s/01 - part.mp3" % f for f in folders])
        done = concat.run("concat-audio", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        return concat

    def test_a_numbered_chapter_folder_names_its_book_by_the_number(
            self, concat):
        concat = self._run(concat, "Track01", "Track02")
        assert _names(concat.outputs, ".mp3") == ["01.mp3", "02.mp3"]

    def test_no_book_is_written_beside_the_output_folder(self, concat):
        """An emptied name once made the book "<output>.mp3" in its parent."""
        concat = self._run(concat, "Trackers Guide", "Back Track")
        assert _names(concat.outputs, ".mp3") == [
            "Back Track.mp3", "Trackers Guide.mp3"]
        assert sorted(p.name for p in concat.outputs.parent.iterdir()
                      if p.is_file()) == []


class TestM4aIsConcatenated:
    """MP4-framed AAC joins like mp3 and opus rather than through raw ADTS -
    which xHE-AAC cannot pass through at all."""

    @pytest.fixture
    def run(self, concat):
        _tree(concat.inputs,
              "Hoerspiel/01 - Kapitel.m4a", "Hoerspiel/02 - Kapitel.m4a",
              "Hoerspiel/Cover.jpg")
        done = concat.run("concat-audio", "-v", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        return concat, done.stdout + done.stderr

    def test_it_comes_out_as_one_m4b(self, run):
        concat, _ = run
        assert _names(concat.outputs, ".m4b") == ["Hoerspiel.m4b"]

    def test_the_join_is_announced_rather_than_skipped(self, run):
        _, log = run
        assert re.search(r"Concatenating .*M4A file\(s\)", log), log

    def test_the_sources_are_left_where_they_were(self, run):
        concat, _ = run
        assert (concat.inputs / "Hoerspiel" / "01 - Kapitel.m4a").exists()
        assert (concat.inputs / "Hoerspiel" / "02 - Kapitel.m4a").exists()


class TestAJoinThatFails:
    """A sub-folder whose ffmpeg cannot produce the file.

    Everything downstream of the join - chapters, cover, the closing line and
    the exit status - reads the output file, so a join that produced none has
    to stop the folder rather than let the run report work it did not do.
    """

    @pytest.fixture
    def run(self, concat):
        _tree(concat.inputs,
              "Breaks/01 - part.mp3", "Breaks/02 - part.mp3",
              "Works/01 - part.opus", "Works/02 - part.opus")
        # An ffmpeg that refuses the mp3 output and behaves for everything
        # else, which is the shape of a real per-format failure.
        concat.with_tool(
            "ffmpeg",
            'out="${!#}"; [[ "$out" == *.mp3 ]] && { echo "boom" >&2; exit 1; };'
            ' [[ "$out" == "-" ]] || : > "$out"')
        done = concat.run("concat-audio", concat.inputs, concat.outputs)
        return concat, done

    def test_the_failure_is_announced_by_name(self, run):
        _, done = run
        assert '!!! "Breaks"' in done.stdout + done.stderr

    def test_ffmpegs_own_words_come_before_it(self, run):
        _, done = run
        log = done.stdout + done.stderr
        assert "ERROR: Breaks: ffmpeg exited with status 1\n    | boom\n" \
            in log, log
        assert log.index("    | boom") < log.index('!!! "Breaks"')

    def test_the_run_ends_non_zero(self, run):
        """It was asked for two books and made one."""
        _, done = run
        assert done.returncode == 1

    def test_the_closing_line_does_not_claim_to_be_done(self, run):
        _, done = run
        log = done.stdout + done.stderr
        assert "Finished with 1 of 2 subfolder(s) unjoined" in log
        assert "==> Done." not in log

    def test_the_recap_names_the_subfolder_that_produced_nothing(self, run):
        _, done = run
        log = done.stdout + done.stderr
        assert "1 subfolder(s) produced no file:" in log
        assert re.search(r"produced no file:\n  Breaks\n", log), log

    def test_the_healthy_subfolder_still_produced_its_file(self, run):
        """One folder's failure costs that folder and nothing else."""
        concat, _ = run
        assert _names(concat.outputs, ".opus") == ["Works.opus"]

    def test_no_half_written_output_is_left_behind(self, run):
        concat, _ = run
        assert _names(concat.outputs, ".mp3") == []


class TestABookAlreadyInTheOutput:
    """A file already at a book's output name before the run started is that
    book, made by an earlier run: it is passed over as done, so a rerun over a
    half-finished output carries on where the last one stopped. It is never
    built again, nor touched."""

    @pytest.fixture
    def run(self, concat, tmp_path):
        _tree(concat.inputs, "Book/01 - part.mp3", "Book/02 - part.mp3",
              "Other/01 - part.mp3")
        (concat.outputs / "Book.mp3").write_text("an earlier run's book")
        written = tmp_path / "ffmpegOutputs"
        concat.with_tool(
            "ffmpeg",
            'out="${!#}"; echo "$out" >> "%s";'
            ' [[ "$out" != "-" && -e "$out" ]] &&'
            ' { echo "File exists" >&2; exit 1; };'
            ' [[ "$out" == "-" ]] || : > "$out"' % written)
        done = concat.run("concat-audio", concat.inputs, concat.outputs)
        return concat, done, written.read_text()

    def test_the_book_that_was_there_is_untouched(self, run):
        concat, _, _ = run
        assert (concat.outputs / "Book.mp3").read_text() == (
            "an earlier run's book")

    def test_it_is_not_built_again(self, run):
        _, _, written = run
        assert "/Book." not in written, written

    def test_it_is_said_to_be_there_and_the_run_succeeds(self, run):
        _, done, _ = run
        log = done.stdout + done.stderr
        assert "Already in the output" in log, log
        assert "!!!" not in log, log
        assert done.returncode == 0, log

    def test_the_other_books_are_still_made(self, run):
        concat, _, _ = run
        assert _names(concat.outputs, ".mp3") == ["Book.mp3", "Other.mp3"]


class TestTwoFoldersThatCleanToTheSameName:
    """The collision is between two folders of one run rather than a file left
    from an earlier one: one book lands under the name they share, and the other
    is reported rather than overwriting it or vanishing."""

    @pytest.fixture
    def run(self, concat):
        _tree(concat.inputs, "Alpha/01 - part.mp3", "Alpha./01 - part.mp3")
        done = concat.run("concat-audio", concat.inputs, concat.outputs)
        return concat, done

    def test_only_one_book_lands_under_the_shared_name(self, run):
        concat, _ = run
        assert _names(concat.outputs, ".mp3") == ["Alpha.mp3"]

    def test_the_other_folder_is_reported_and_the_run_says_so(self, run):
        _, done = run
        assert '!!! "Alpha"' in done.stdout + done.stderr
        assert done.returncode == 1


class TestTheBookIsBuiltAwayFromTheOutput:
    """Every step that writes the book - the join, the chapters, the cover -
    writes it in the scratch, so the output disk sees only the finished file,
    copied there once."""

    @pytest.fixture
    def run(self, concat, tmp_path):
        _tree(concat.inputs,
              "Book mp3/01 - part.mp3", "Book mp3/02 - part.mp3",
              "Book aac/01 - part.aac", "Book aac/02 - part.aac")
        written = tmp_path / "ffmpegOutputs"
        concat.with_tool(
            "ffmpeg",
            'out="${!#}"; echo "$out" >> "%s";'
            ' [[ "$out" == "-" ]] || : > "$out"' % written)
        done = concat.run("concat-audio", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        return concat, written.read_text().split("\n")

    def test_ffmpeg_writes_nothing_into_the_output(self, run):
        concat, written = run
        assert [path for path in written if path and path != "-"]
        assert [path for path in written
                if path.startswith(str(concat.outputs))] == []

    def test_the_finished_books_still_arrive(self, run):
        """And nothing beside them: no staging copy is left over. The shared
        "Book " is cropped off both names by the collective clean-up."""
        concat, _ = run
        assert sorted(p.name for p in concat.outputs.iterdir()) == [
            "aac.m4b", "mp3.mp3"]


class TestAnInputOfNothingButAac:
    """`.aac` is a format this command joins, so a folder of it is work rather
    than an input to refuse - which means it belongs in the extension list the
    door is answered from, raw ADTS though it is rather than a container."""

    def test_it_is_not_turned_away_as_holding_no_audio(self, concat):
        _tree(concat.inputs, "Book/01 - part.aac", "Book/02 - part.aac")
        done = concat.run("concat-audio", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        assert "Nothing to do" not in done.stdout + done.stderr
        assert _names(concat.outputs, ".m4b") == ["Book.m4b"]


class TestTheRawRemuxOnAFailedJoin:
    """The aac path makes a joined copy in RAM before it remuxes, and that copy
    is the only thing it may take back - a failure leaves the input to retry
    from and says what went wrong."""

    @pytest.fixture
    def run(self, concat):
        _tree(concat.inputs, "Book/01 - part.aac", "Book/02 - part.aac")
        concat.with_tool(
            "ffmpeg",
            'out="${!#}"; [[ "$out" == *.m4b ]] && { echo "boom" >&2; exit 1; };'
            ' [[ "$out" == "-" ]] || : > "$out"')
        done = concat.run("concat-audio", concat.inputs, concat.outputs)
        return concat, done

    def test_the_sources_are_still_there(self, run):
        concat, _ = run
        assert (concat.inputs / "Book" / "01 - part.aac").exists()
        assert (concat.inputs / "Book" / "02 - part.aac").exists()

    def test_the_failure_is_not_passed_over(self, run):
        _, done = run
        assert '!!! "Book"' in done.stdout + done.stderr
        assert done.returncode == 1


class TestPretreatment:
    """`-p` renames the user's input in place before anything is joined: only
    the known problems, every level of the tree, and never onto a name that
    is taken."""

    @pytest.fixture
    def run(self, concat):
        for path, text in (("Book_One/01_Part.m4b", "one"),
                           ("Book_One/02_Part.m4b", "two"),
                           ("Book_One/Cover.jpeg", "cover"),
                           ("Loud/01.MP3", ""), ("Loud/02.MP3", ""),
                           ("Outer_Dir/Inner_Dir/01_part.mp3", ""),
                           ("Clash/01_part.mp3", "underscored"),
                           ("Clash/01 part.mp3", "spaced")):
            full = concat.inputs / path
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(text)
        done = concat.run("concat-audio", "-p", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        return concat, done.stdout + done.stderr

    def test_an_m4b_is_counted_as_m4a_and_joins_back_to_an_m4b(self, run):
        concat, _ = run
        book = concat.inputs / "Book One"
        assert sorted(p.name for p in book.glob("*.m4*")) == [
            "01 Part.m4a", "02 Part.m4a"]
        assert (book / "01 Part.m4a").read_text() == "one"
        assert _names(concat.outputs, ".m4b") == ["Book One.m4b"]

    def test_an_upper_case_extension_is_lowered(self, run):
        concat, _ = run
        assert _names(concat.inputs / "Loud", "") == ["01.mp3", "02.mp3"]
        assert "Loud.mp3" in _names(concat.outputs, ".mp3")

    def test_a_jpeg_becomes_a_jpg(self, run):
        concat, _ = run
        book = concat.inputs / "Book One"
        assert (book / "Cover.jpg").read_text() == "cover"
        assert not (book / "Cover.jpeg").exists()

    def test_every_level_of_a_nested_tree_is_cleaned(self, run):
        """Top-down: the inner folder is still found at the path its cleaned
        parent gives it."""
        concat, _ = run
        assert (concat.inputs / "Outer Dir" / "Inner Dir" / "01 part.mp3"
                ).is_file()
        assert "Outer Dir.mp3" in _names(concat.outputs, ".mp3")

    def test_a_rename_onto_a_taken_name_is_skipped(self, run):
        concat, _ = run
        clash = concat.inputs / "Clash"
        assert (clash / "01_part.mp3").read_text() == "underscored"
        assert (clash / "01 part.mp3").read_text() == "spaced"

    def test_the_recap_names_the_skipped_rename(self, run):
        concat, log = run
        assert "Safety: skipped 1 rename(s) to avoid overwrite" in log
        assert "%s -> %s" % (concat.inputs / "Clash" / "01_part.mp3",
                             concat.inputs / "Clash" / "01 part.mp3") in log


class TestAShortJoinIsNotPublished:
    """A join that exits 0 with tracks missing looks finished, so its length is
    checked against the tracks that went in, and a short one never reaches the
    output."""

    @pytest.fixture
    def run(self, concat, monkeypatch):
        from medialib.lib import durationcheck
        monkeypatch.delenv(durationcheck.SKIP_VARIABLE, raising=False)
        _tree(concat.inputs, "Short/01 - part.mp3", "Short/02 - part.mp3",
              "Whole/01 - part.mp3", "Whole/02 - part.mp3")
        # Every track is a minute; the join of "Short" comes out at ten seconds
        # and every other join at the two minutes it should be.
        concat.with_tool(
            "ffprobe",
            'path="${!#}"; case "$path" in "%s"/*) echo 60 ;;'
            ' *Short*) echo 10 ;; *) echo 120 ;; esac' % concat.inputs)
        done = concat.run("concat-audio", concat.inputs, concat.outputs)
        return concat, done

    def test_the_short_book_is_not_written_out(self, run):
        concat, _ = run
        assert _names(concat.outputs, ".mp3") == ["Whole.mp3"]

    def test_the_folder_is_named_in_a_failure_line(self, run):
        _, done = run
        assert '!!! "Short"' in done.stdout + done.stderr

    def test_the_run_ends_non_zero(self, run):
        _, done = run
        assert done.returncode == 1


class TestTheCueSheetAndCoverItSays:
    """The -v lines that name the sources a book's chapters and cover came
    from, and the figures they were taken on: which cue sheet and why, and
    which rung of the cover ladder gave the picture.

    The search for a cover nothing local supplied is off in the suite's
    environment, which the off-line is about; the one case that looks is
    pointed at a table that answers nothing, through a curl that does not.
    """

    def test_the_single_cue_is_named_and_why_it_was_the_one(self, concat):
        _tree(concat.inputs, "Book/01 - part.mp3", "Book/Book.cue")
        done = concat.run("concat-audio", "-v", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        assert ("Reading chapters from Book.cue: the only cue sheet in the "
                "input" in done.stdout + done.stderr)

    def test_without_v_the_cue_is_not_named(self, concat):
        _tree(concat.inputs, "Book/01 - part.mp3", "Book/Book.cue")
        done = concat.run("concat-audio", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        assert "Reading chapters from" not in done.stdout + done.stderr

    def test_split_audio_says_why_the_cue_was_not_taken(self, concat):
        _tree(concat.inputs, "Book/01 - part.mp3", "Book/02 - part.mp3",
              "Book/Book.cue")
        done = concat.run("concat-audio", "-v", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        assert ("Building chapters from individual files: a cue sheet "
                "describes one file, and the input holds 2 MP3 files"
                in done.stdout + done.stderr)

    def test_the_image_is_named(self, concat):
        _tree(concat.inputs, "Book/01 - part.mp3", "Book/02 - part.mp3",
              "Book/folder.jpg")
        done = concat.run("concat-audio", "-v", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        assert ("Cover from the image file folder.jpg in the input"
                in done.stdout + done.stderr)

    def test_without_v_the_image_is_not_named(self, concat):
        _tree(concat.inputs, "Book/01 - part.mp3", "Book/02 - part.mp3",
              "Book/folder.jpg")
        done = concat.run("concat-audio", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        assert "Cover from the image file" not in done.stdout + done.stderr

    def test_the_booklet_page_is_named(self, concat):
        # $2 is the output stem: $1 is the booklet, and the script's own
        # name does not count.
        concat.with_tool("pdftoppm", ': > "$2.jpg"')
        _tree(concat.inputs, "Book/01 - part.mp3", "Book/02 - part.mp3",
              "Book/booklet.pdf")
        done = concat.run("concat-audio", "-v", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        assert ("Cover from the first page of the PDF booklet booklet.pdf"
                in done.stdout + done.stderr)

    def test_the_embedded_art_is_named(self, concat):
        _tree(concat.inputs, "Book/01 - part.mp3")
        done = concat.run("concat-audio", "-v", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        assert ("Cover from the art embedded in 01 - part.mp3"
                in done.stdout + done.stderr)

    def test_a_disabled_search_says_so(self, concat):
        _tree(concat.inputs, "Book/01 - part.aac")
        done = concat.run("concat-audio", "-v", concat.inputs, concat.outputs)
        assert done.returncode == 0, done.stdout + done.stderr
        assert ("No cover looked for online: the coverSearch setting is off"
                in done.stdout + done.stderr)

    def test_a_search_that_finds_nothing_says_what_it_read_as(
            self, concat, tmp_path):
        """The content and the figure it was taken on sit in the line, not
        just the content: the length the book read as is what chose the
        rows it was asked."""
        table = tmp_path / "table.tsv"
        table.write_text(
            "other\taudible\tstrict\t2\t"
            "https://api.audible.com/1.0/catalog/products?"
            "title={title}&num_results=10\n")
        concat.with_tool("curl", "exit 1")
        _tree(concat.inputs, "Some Book/01 - part.aac")
        done = concat.run("concat-audio", concat.inputs, concat.outputs,
                          env=dict(os.environ, coverSearch="on",
                                   coverSearchTable=str(table)))
        assert done.returncode == 0, done.stdout + done.stderr
        assert ('No cover found online either (other - a length of 2:03, '
                'looked for "Some Book")' in done.stdout + done.stderr)


class TestABookJoinedAgain:
    """-R output: the book there is replaced by a whole one, and kept when
    joining fails."""

    @pytest.mark.parametrize("works", [True, False])
    def test_it_is_replaced_by_a_whole_one_only(self, concat, works):
        _tree(concat.inputs, "Book/01 - part.mp3", "Book/02 - part.mp3")
        (concat.outputs / "Book.mp3").write_text("an earlier run's book")
        if not works:
            concat.with_tool("ffmpeg", "exit 1")
        done = concat.run("concat-audio", "-R", "output", concat.inputs,
                          concat.outputs)
        log = done.stdout + done.stderr
        assert (done.returncode == 0) == works, log
        assert "Doing the output of 1 file(s) again (-R)." in log
        assert "Output made again (-R): %d." % works in log
        assert _names(concat.outputs, ".mp3") == ["Book.mp3"]
        assert ((concat.outputs / "Book.mp3").read_text()
                == "an earlier run's book") != works
