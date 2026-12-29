"""The white box for medialib/cli/concat_audio.py.

The integration files drive the whole pipeline with stubbed tools; what is
pinned here is the cue-sheet choice and the two rules the join is built on.
"""

import contextlib
import os
import time

import pytest

from medialib.cli import concat_audio as ca

pytestmark = pytest.mark.fs


class TestSelectCueSheet:
    """Which cue a folder's chapters are read from, when it holds one audio
    file and more than one cue sheet."""

    def test_a_single_cue_is_always_the_one_used(self, tmp_path):
        """Even buried in a sub-folder, and even though it matches nothing."""
        (tmp_path / "sub").mkdir()
        (tmp_path / "album.flac").write_text("")
        cue = tmp_path / "sub" / "only.cue"
        cue.write_text("only\n")
        assert ca.select_cue_sheet([str(cue)], str(tmp_path / "album.flac")) \
            == (str(cue), "the only cue sheet in the input")

    def test_the_sibling_cue_sharing_the_stem_beats_a_larger_foreign_one(
            self, tmp_path):
        (tmp_path / "sub").mkdir()
        (tmp_path / "My Album.flac").write_text("")
        big = tmp_path / "sub" / "big.cue"
        big.write_text("a" * 28 + "\n")          # larger, wrong place
        match = tmp_path / "My Album.cue"
        match.write_text("match\n")              # same stem and same folder
        assert ca.select_cue_sheet(
            [str(big), str(match)], str(tmp_path / "My Album.flac")) \
            == (str(match), "beside the audio, sharing its name")

    def test_the_largest_cue_wins_when_none_matches(self, tmp_path):
        for name in ("sub1", "sub2"):
            (tmp_path / name).mkdir()
        (tmp_path / "track.flac").write_text("")
        small = tmp_path / "sub1" / "one.cue"
        small.write_text("small\n")
        large = tmp_path / "sub2" / "two.cue"
        large.write_text("this cue is considerably larger than the other one\n")
        assert ca.select_cue_sheet(
            [str(small), str(large)], str(tmp_path / "track.flac")) \
            == (str(large), "the largest of the 2 in the input")

    def test_a_zero_byte_cue_is_still_a_choice(self, tmp_path):
        """-1 is the "nothing seen yet" mark rather than 0, because a cue file
        can legitimately be empty."""
        (tmp_path / "a.flac").write_text("")
        empty = tmp_path / "empty.cue"
        empty.write_text("")
        other = tmp_path / "other.cue"
        other.write_text("")
        assert ca.select_cue_sheet(
            [str(empty), str(other)], str(tmp_path / "a.flac")) \
            == (str(empty), "the largest of the 2 in the input")

    def test_no_cue_at_all_is_no_choice(self, tmp_path):
        assert ca.select_cue_sheet([], str(tmp_path / "a.flac")) == ("", "")


class TestScan:
    """One directory walk, not four."""

    @pytest.fixture
    def folder(self, tmp_path):
        for name in ("a.mp3", "b.mp3", "c.opus", "d.flac", "f.m4a",
                     "notes.txt", "sheet.CUE", "other.cue"):
            (tmp_path / name).write_text("")
        (tmp_path / "deep").mkdir()
        (tmp_path / "deep" / "e.mp3").write_text("")
        return ca.Scan(str(tmp_path))

    def test_it_counts_each_format_at_every_depth(self, folder):
        assert folder.counts == {"mp3": 3, "opus": 1, "aac": 0, "m4a": 1,
                                 "flac": 1, "wav": 0}

    def test_a_cue_matches_in_either_case(self, folder):
        """Deliberately unlike the audio extensions, which match exactly."""
        assert sorted(os.path.basename(cue) for cue in folder.cues) == [
            "other.cue", "sheet.CUE"]

    def test_the_audio_total_is_what_decides_the_chapter_source(self, folder):
        assert folder.audio_files == 6


class TestFormats:
    def test_flac_is_re_encoded_and_the_others_are_copied(self):
        """Copying FLAC frames leaves the FIRST file's STREAMINFO in place, so
        the result reports only the first segment's length and players hide
        every chapter past it."""
        assert ca.FORMATS["flac"][3] == "flac"
        assert ca.FORMATS["mp3"][3] == "copy"
        assert ca.FORMATS["opus"][3] == "copy"

    def test_wav_becomes_a_flac_which_holds_chapters_and_a_cover(self):
        assert ca.FORMATS["wav"] == ("wav", "flac", "demuxer", "flac")

    def test_aac_comes_out_as_an_m4b_through_the_raw_remux(self):
        """Raw ADTS has no container to demux."""
        _source, output, strategy, _codec = ca.FORMATS["aac"]
        assert (output, strategy) == ("m4b", "rawRemux")

    def test_m4a_demuxes_into_an_m4b_rather_than_going_through_adts(self):
        """ADTS has no spelling for xHE-AAC, so unwrapping an .m4a to .aac
        fails outright - the MP4 frames are demuxed where they are."""
        _source, output, strategy, codec = ca.FORMATS["m4a"]
        assert (output, strategy, codec) == ("m4b", "mp4Demuxer", "copy")

    def test_every_counted_format_has_a_row_in_the_table(self):
        """The tally on the skip line is built from FORMAT_ORDER, so a name
        there that the table does not carry would be an unjoinable count."""
        assert sorted(fmt for fmt, _label in ca.FORMAT_ORDER) == sorted(
            ca.FORMATS)


class TestTheRawRemuxLeavesItsSources:
    """It joins a copy in RAM and remuxes that, so the input is only ever read.

    No step in this pipeline writes a .aac, so one reaching here is the user's
    own file rather than an intermediate to tidy away - and the chapter builder
    probes each of them for its duration after the join, which a source taken
    away at the join would leave starting at 0:00.
    """

    def _folder(self, tmp_path):
        folder = tmp_path / "book"
        folder.mkdir()
        for name in ("01 - part.aac", "02 - part.aac"):
            (folder / name).write_bytes(b"\xff\xf1")
        return folder

    def _run(self, argv, **kwargs):
        open(argv[-1], "w").close()
        return None

    def test_the_sources_are_still_there_when_the_join_returns(self, tmp_path):
        folder = self._folder(tmp_path)
        ca.concat_format(str(folder), str(tmp_path / "out"), "aac",
                         str(tmp_path), "ffmpeg", run=self._run)
        assert sorted(p.name for p in folder.iterdir()) == [
            "01 - part.aac", "02 - part.aac"]

    def test_the_joined_copy_it_made_in_ram_is_not(self, tmp_path):
        """The one file it does own, and the one it takes back."""
        folder = self._folder(tmp_path)
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        ca.concat_format(str(folder), str(tmp_path / "out"), "aac",
                         str(scratch), "ffmpeg", run=self._run)
        assert list(scratch.iterdir()) == []

    def test_the_entries_are_the_sources_in_order(self, tmp_path):
        folder = self._folder(tmp_path)
        entries = ca.concat_format(str(folder), str(tmp_path / "out"), "aac",
                                   str(tmp_path), "ffmpeg", run=self._run)
        assert [e.rsplit("/", 1)[-1] for e in entries] == [
            "01 - part.aac'", "02 - part.aac'"]


class TestConcatViaDemuxer:
    """How the concat list gets to ffmpeg."""

    class _Run:
        """A stand-in ffmpeg that reads the list it was handed and creates the
        output it was asked for, the way the real one does - the second half
        being what tells a caller the join worked. It resolves the list's
        entries at the same moment, because the real demuxer reads them while
        it is there and they may be gone by the time the join returns."""

        def __init__(self):
            self.argv = []
            self.listing = ""
            self.text = ""
            self.resolved = []
            self.is_links = []

        def __call__(self, argv, **kwargs):
            self.argv = list(argv)
            self.listing = argv[argv.index("-i") + 1]
            with open(self.listing) as handle:
                self.text = handle.read()
            self.resolved = [os.path.realpath(line[6:-1])
                             for line in self.text.splitlines() if line]
            self.is_links = [os.path.islink(line[6:-1])
                             for line in self.text.splitlines() if line]
            open(argv[-1], "w").close()
            return None

    def _folder(self, tmp_path, count):
        for index in range(count):
            (tmp_path / ("track %04d - a chapter of the book.mp3"
                         % index)).write_text("")
        return str(tmp_path)

    def _concat(self, folder, run):
        return ca.concat_via_demuxer(folder, "mp3", folder + "/out.mp3",
                                     "copy", "ffmpeg", run=run)

    def test_ffmpeg_is_handed_a_file_holding_the_whole_list(self, tmp_path):
        run = self._Run()
        entries = self._concat(self._folder(tmp_path, 3), run)
        assert run.text == "\n".join(entries) + "\n"
        assert run.argv[:10] == [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info",
            "-safe", "0", "-f", "concat", "-i"]
        assert run.argv[11:] == ["-codec", "copy", str(tmp_path) + "/out.mp3"]

    def test_a_list_past_a_pipes_capacity_still_finishes(self, tmp_path):
        """A pipe holds 64 KiB, and a folder this size writes past that
        before ffmpeg would be there to drain it."""
        run = self._Run()
        entries = self._concat(self._folder(tmp_path, 900), run)
        assert len(run.text.encode()) > 64 * 1024
        assert run.text == "\n".join(entries) + "\n"

    def test_the_list_file_does_not_outlive_the_join(self, tmp_path):
        run = self._Run()
        self._concat(self._folder(tmp_path, 3), run)
        assert not os.path.exists(run.listing)

    def test_an_empty_folder_starts_nothing(self, tmp_path):
        run = self._Run()
        assert self._concat(str(tmp_path), run) == []
        assert run.argv == []

    def test_audio_only_maps_the_audio_stream_and_nothing_else(self, tmp_path):
        """An .m4a usually carries its cover as a second stream, and the m4b
        muxer refuses to write one - so the join asks for the audio alone."""
        run = self._Run()
        (tmp_path / "01 - part.m4a").write_text("")
        ca.concat_via_demuxer(str(tmp_path), "m4a", str(tmp_path) + "/out.m4b",
                              "copy", "ffmpeg", run=run, audio_only=True)
        assert run.argv[11:] == ["-map", "0:a", "-codec", "copy",
                                 str(tmp_path) + "/out.m4b"]

    def test_the_map_is_absent_when_it_was_not_asked_for(self, tmp_path):
        run = self._Run()
        self._concat(self._folder(tmp_path, 2), run)
        assert "-map" not in run.argv

    def test_a_name_the_list_cannot_spell_is_joined_through_a_stand_in(
            self, tmp_path):
        """The demuxer ends a name at the next quote, so a source holding one
        cannot be spelled in the list at all: the list is handed stand-in links
        instead, and the entries that come back are still the real names, so
        the chapters a book gets are the ones its tracks actually carry."""
        run = self._Run()
        plain = tmp_path / "01 - fine.mp3"
        quoted = tmp_path / "12 - It's a Chapter.mp3"
        plain.write_text("")
        quoted.write_text("")
        entries = self._concat(str(tmp_path), run)
        assert "It's" not in run.text
        assert run.is_links == [True, True]
        assert run.resolved == [os.path.realpath(str(plain)),
                                os.path.realpath(str(quoted))]
        assert entries == ["file '%s'" % str(plain),
                           "file '%s'" % str(quoted)]

    def test_the_stand_ins_do_not_outlive_the_join(self, tmp_path):
        run = self._Run()
        (tmp_path / "01 - fine.mp3").write_text("")
        (tmp_path / "02 - it's.mp3").write_text("")
        self._concat(str(tmp_path), run)
        links = [line[6:-1] for line in run.text.splitlines() if line]
        assert links
        assert all(not os.path.exists(link) for link in links)
        assert not os.path.exists(os.path.dirname(links[0]))

    def test_the_dts_complaint_is_left_out_of_a_replay(self):
        """The mp3 muxer says it once per seam of a stream-copied join and
        says nothing wrong, so a failed join's replay leaves it out; a real
        error beside it stays."""
        spam = ("[mp3 @ 0x1] Application provided invalid, non monotonically "
                "increasing dts to muxer in stream 0: 6 >= 5")
        real = "[in#0/concat @ 0x3] Impossible to open 'x'"
        assert not ca._worth_showing(spam)
        assert ca._worth_showing(real)


class TestBooksAtOnce:
    """How wide the pool is, from where the input is read."""

    def test_an_input_in_ram_takes_every_thread(self, monkeypatch, tmp_path):
        monkeypatch.setattr(ca.ramscratch, "filesystem_type",
                            lambda _directory: "tmpfs")
        monkeypatch.setattr(ca.runlog, "cpu_count", lambda: 32)
        assert ca.books_at_once(str(tmp_path)) == 32

    def test_an_input_on_disk_is_read_by_two(self, monkeypatch, tmp_path):
        """Whatever the thread count: it is the drive that is being spared."""
        monkeypatch.setattr(ca.ramscratch, "filesystem_type",
                            lambda _directory: "ext4")
        monkeypatch.setattr(ca.runlog, "cpu_count", lambda: 32)
        assert ca.books_at_once(str(tmp_path)) == 2

    def test_a_host_that_cannot_name_the_filesystem_counts_as_disk(
            self, monkeypatch, tmp_path):
        monkeypatch.setattr(ca.ramscratch, "filesystem_type",
                            lambda _directory: "")
        assert ca.books_at_once(str(tmp_path)) == 2


class TestPublishBook:
    """A finished book onto the output disk, never over what is there."""

    def _built(self, tmp_path):
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        built = scratch / "Book.mp3"
        built.write_text("the whole book")
        out = tmp_path / "out"
        out.mkdir()
        return built, out

    def test_the_book_lands_under_its_name(self, tmp_path):
        built, out = self._built(tmp_path)
        assert ca.publish_book(str(built), str(out / "Book.mp3")) == ""
        assert (out / "Book.mp3").read_text() == "the whole book"

    def test_nothing_but_the_book_is_left_beside_it(self, tmp_path):
        """The staging copy is gone once the book is in place."""
        built, out = self._built(tmp_path)
        ca.publish_book(str(built), str(out / "Book.mp3"))
        assert [p.name for p in out.iterdir()] == ["Book.mp3"]

    def test_a_taken_name_is_refused_and_left_alone(self, tmp_path):
        built, out = self._built(tmp_path)
        (out / "Book.mp3").write_text("somebody else's")
        reason = ca.publish_book(str(built), str(out / "Book.mp3"))
        assert "never overwritten" in reason
        assert (out / "Book.mp3").read_text() == "somebody else's"
        assert [p.name for p in out.iterdir()] == ["Book.mp3"]

    def test_a_filesystem_without_hard_links_still_gets_the_book(
            self, monkeypatch, tmp_path):
        built, out = self._built(tmp_path)

        def no_links(_source, _target):
            raise PermissionError("operation not permitted")

        monkeypatch.setattr(ca.os, "link", no_links)
        assert ca.publish_book(str(built), str(out / "Book.mp3")) == ""
        assert [p.name for p in out.iterdir()] == ["Book.mp3"]

    def test_without_hard_links_a_taken_name_is_still_refused(
            self, monkeypatch, tmp_path):
        built, out = self._built(tmp_path)
        (out / "Book.mp3").write_text("somebody else's")

        def no_links(_source, _target):
            raise PermissionError("operation not permitted")

        monkeypatch.setattr(ca.os, "link", no_links)
        assert "never overwritten" in ca.publish_book(
            str(built), str(out / "Book.mp3"))
        assert (out / "Book.mp3").read_text() == "somebody else's"


class TestBookScratch:
    """Where a book is built: RAM while the claims fit, disk after that."""

    def _state(self, monkeypatch, tmp_path, free):
        ram = tmp_path / "ram"
        ram.mkdir()
        disk = tmp_path / "disk"
        disk.mkdir()
        monkeypatch.setattr(ca.ramscratch, "ram_dir_free_bytes",
                            lambda _directory: free)
        monkeypatch.setattr(ca.ramscratch, "ram_disk_base", lambda: str(disk))
        state = ca.Run(ram_dir=str(ram),
                       reservation_file=str(ram / "ramReserved"))
        return state, ram, disk

    def test_a_book_that_fits_is_built_in_ram(self, monkeypatch, tmp_path):
        state, ram, _disk = self._state(monkeypatch, tmp_path, 1000)
        scratch, claimed = state._book_scratch(600)
        assert os.path.dirname(scratch) == str(ram)
        assert claimed == 600

    def test_the_next_book_is_counted_against_the_first(
            self, monkeypatch, tmp_path):
        """Both asked before either wrote anything, so the free space alone
        would have let both in."""
        state, _ram, disk = self._state(monkeypatch, tmp_path, 1000)
        state._book_scratch(600)
        scratch, claimed = state._book_scratch(600)
        assert os.path.dirname(scratch) == str(disk)
        assert claimed == 0

    def test_a_released_claim_makes_room_again(self, monkeypatch, tmp_path):
        state, ram, _disk = self._state(monkeypatch, tmp_path, 1000)
        _scratch, claimed = state._book_scratch(600)
        state._release(claimed)
        scratch, _claimed = state._book_scratch(600)
        assert os.path.dirname(scratch) == str(ram)

    def test_ram_that_cannot_be_measured_is_not_claimed(
            self, monkeypatch, tmp_path):
        state, _ram, disk = self._state(monkeypatch, tmp_path, None)
        scratch, claimed = state._book_scratch(1)
        assert os.path.dirname(scratch) == str(disk)
        assert claimed == 0


class TestTheChapterWordIsSpacedFromItsNumber:
    """"Track01" is read as "Track 01", and a word that merely starts with
    "Track" or "Piste" is a word, not a chapter number to split off."""

    def _named(self, tmp_path, folder):
        (tmp_path / "in" / folder).mkdir(parents=True)
        _inputs, outputs = ca.name_output_files(str(tmp_path / "in"), "/out")
        return [os.path.basename(path) for path in outputs]

    def test_a_number_glued_to_the_word_is_spaced_off(self, tmp_path):
        assert self._named(tmp_path, "Piste01") == ["Piste 01"]

    @pytest.mark.parametrize("folder", ["Tracker Notes", "Pistes en bois"])
    def test_a_longer_word_is_left_whole(self, tmp_path, folder):
        assert self._named(tmp_path, folder) == [folder]


class TestTheBookIsNamedForAPhone:
    def _named(self, tmp_path, mobile):
        (tmp_path / "in" / "Part: Finale? <Live>").mkdir(parents=True)
        _inputs, outputs = ca.name_output_files(str(tmp_path / "in"), "/out",
                                                mobile=mobile)
        return [os.path.basename(path) for path in outputs]

    def test_with_mobile_a_refused_character_is_mapped(self, tmp_path):
        assert self._named(tmp_path, True) == ["Part - Finale (Live)"]

    def test_without_it_the_name_stands(self, tmp_path):
        assert self._named(tmp_path, False) == ["Part: Finale? <Live>"]


class TestEveryOutputIsNamedInsideTheOutputFolder:
    """Whatever the cleaning takes away, each book keeps a name of its own,
    with nothing trailing it, directly under the output folder."""

    def _named(self, tmp_path, *folders):
        for folder in folders:
            (tmp_path / "in" / folder).mkdir(parents=True)
        _inputs, outputs = ca.name_output_files(str(tmp_path / "in"), "/out")
        assert {os.path.dirname(path) for path in outputs} == {"/out"}
        return [os.path.basename(path) for path in outputs]

    def test_a_name_that_is_all_number_carries_no_trailing_space(
            self, tmp_path):
        assert self._named(tmp_path, "Track01", "Track02") == ["01", "02"]

    def test_a_word_that_ends_one_name_is_not_a_crop_of_another(
            self, tmp_path):
        """"Track" closing one name is not the cut-off start of the other
        name's "Trackers Guide": folder names are not truncated."""
        assert self._named(tmp_path, "Back Track", "Trackers Guide") == [
            "Back Track", "Trackers Guide"]

    def test_names_that_clean_to_the_same_text_are_not_emptied(
            self, tmp_path):
        """Cleaned, both read "Alpha", and the common text of the pair is the
        whole of it. Telling them apart is the taken-name refusal's job."""
        assert self._named(tmp_path, "Alpha", "Alpha.") == ["Alpha", "Alpha"]


class TestTheChapterSourceAFolderHolds:
    """Which source a book's chapters come from, decided by what its folder
    holds: the cue sheet wins only while the music is one file, and a cue does
    not override the split a multi-track input asks for."""

    def _drive(self, monkeypatch, tmp_path, tracks, with_cue):
        folder = tmp_path / "Book"
        folder.mkdir()
        for number in range(1, len(tracks) + 1):
            (folder / ("%02d.mp3" % number)).write_text("")
        if with_cue:
            (folder / "Book.cue").write_text('FILE "01.mp3" WAVE\n')
        scan = ca.Scan(str(folder))
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        cue_calls, file_calls = [], []

        def fake_concat_format(_folder, base_name, fmt, _ram, _ffmpeg, _run):
            with open("%s.%s" % (base_name, ca.FORMATS[fmt][1]), "w") as handle:
                handle.write("x")
            return [str(folder / ("%02d.mp3" % number))
                    for number in range(1, len(tracks) + 1)]

        def fake_cue(cue):
            cue_calls.append(cue)
            return ["a chapter from the cue"]

        def fake_files(concat_list):
            file_calls.append(concat_list)
            return []

        monkeypatch.setattr(ca, "concat_format", fake_concat_format)
        monkeypatch.setattr(ca.cuechapters, "chapters_from_cue", fake_cue)
        monkeypatch.setattr(ca.chapters, "chapters_from_files", fake_files)
        monkeypatch.setattr(ca.chapters, "embed_chapters",
                            lambda *a, **k: "")
        monkeypatch.setattr(ca.thumbnails, "embed_thumbnail",
                            lambda *a, **k: "")
        monkeypatch.setattr(ca.durationcheck, "checking", lambda: False)

        run = ca.Run(verbose=False, ffmpeg="ffmpeg", script_dir=str(scratch),
                     have_mkvtoolnix=False, thumbnail_resolution="x",
                     model_meter="", contents_meter="")
        run._build(scan, str(folder), str(scratch / "Book.mp3"), "mp3",
                   "MP3", str(scratch))
        return scan, cue_calls, file_calls

    def test_one_track_beside_a_cue_reads_its_chapters_from_the_cue(
            self, monkeypatch, tmp_path):
        scan, cue_calls, file_calls = self._drive(
            monkeypatch, tmp_path, ["one"], with_cue=True)
        assert scan.audio_files == 1
        assert cue_calls == [str(tmp_path / "Book" / "Book.cue")]
        assert file_calls == []

    def test_two_tracks_take_their_chapters_from_the_files_not_the_cue(
            self, monkeypatch, tmp_path):
        scan, cue_calls, file_calls = self._drive(
            monkeypatch, tmp_path, ["one", "two"], with_cue=True)
        assert scan.audio_files == 2
        assert cue_calls == []
        assert len(file_calls) == 1
        assert len(file_calls[0]) == 2

    def test_one_track_without_a_cue_reads_its_own_chapters(self,
                                                            monkeypatch,
                                                            tmp_path):
        scan, cue_calls, file_calls = self._drive(
            monkeypatch, tmp_path, ["one"], with_cue=False)
        assert scan.audio_files == 1
        assert cue_calls == []
        assert len(file_calls) == 1


class TestABooksModelStepsShareOneTimeLimit:
    """A slow or failing model holds a book up for llmItemSeconds at most and
    never costs it: the book is written with what was found by then."""

    def _build(self, monkeypatch, tmp_path, titles, embed=lambda *_a: ""):
        folder = tmp_path / "Book"
        folder.mkdir()
        for number in (1, 2):
            (folder / ("%02d.mp3" % number)).write_text("")
        scratch = tmp_path / "scratch"
        scratch.mkdir()

        def fake_concat_format(_folder, base_name, fmt, _ram, _ffmpeg, _run):
            with open("%s.%s" % (base_name, ca.FORMATS[fmt][1]), "w") as handle:
                handle.write("x")
            return [str(folder / "01.mp3"), str(folder / "02.mp3")]

        monkeypatch.setattr(ca, "concat_format", fake_concat_format)
        monkeypatch.setattr(ca.chapters, "chapters_from_files",
                            lambda _list: ["one", "two"])
        monkeypatch.setattr(ca.chaptersteps.aicontents, "book_titles", titles)
        monkeypatch.setattr(ca.chapters, "embed_chapters", embed)
        monkeypatch.setattr(ca.thumbnails, "embed_thumbnail", lambda *a, **k: "")
        monkeypatch.setattr(ca.aibooktags, "enabled", lambda: False)
        monkeypatch.setattr(ca.durationcheck, "checking", lambda: False)
        run = ca.Run(verbose=False, ffmpeg="ffmpeg", script_dir=str(scratch),
                     have_mkvtoolnix=False, thumbnail_resolution="x",
                     model_meter="", contents_meter="")
        return run._build(ca.Scan(str(folder)), str(folder),
                          str(scratch / "Book"), "mp3", "MP3", str(scratch))

    def test_the_steps_run_under_the_setting_s_limit(self, monkeypatch, tmp_path):
        monkeypatch.setenv("llmItemSeconds", "120")
        seen = []

        def titles(*args, **kwargs):
            seen.append(ca.llmclient._seconds_left())
            return args[2]

        assert self._build(monkeypatch, tmp_path, titles)
        assert seen and seen[0] is not None and 110 < seen[0] <= 120
        assert ca.llmclient._deadline() is None

    def test_a_model_past_the_limit_still_leaves_the_book(self, monkeypatch, tmp_path):
        monkeypatch.setenv("llmItemSeconds", "0.2")
        asked = []

        def titles(*args, **kwargs):
            time.sleep(0.3)
            try:
                ca.llmclient.Llm(api="openai", url="http://127.0.0.1:9/v1",
                                 model="m").ask("s", "u")
            except ca.llmclient.LlmError as error:
                asked.append(error)
            return args[2]

        built = self._build(monkeypatch, tmp_path, titles)
        assert built.endswith("Book.mp3") and os.path.isfile(built)
        assert isinstance(asked[0], ca.llmclient.OutOfTimeError)

    def test_the_titles_are_made_better(self, monkeypatch, tmp_path):
        embedded = []
        monkeypatch.setattr(ca.chapterimprove, "improved",
                            lambda titles, about, **_more: [
                                title.split(": ")[1] for title in titles]
                            if about == "Book" else titles)
        rows = ["CHAPTER01=00:00:00.000", "CHAPTER01NAME=Part One: Salt",
                "CHAPTER02=00:00:09.000", "CHAPTER02NAME=Part Two: Rope"]
        assert self._build(
            monkeypatch, tmp_path, lambda *_a, **_k: rows,
            embed=lambda _file, lines, _scratch: embedded.append(list(lines)))
        assert embedded == [[rows[0], "CHAPTER01NAME=Salt",
                             rows[2], "CHAPTER02NAME=Rope"]]

    def test_a_step_that_breaks_still_leaves_the_book(self, monkeypatch, tmp_path):
        def titles(*args, **kwargs):
            raise ValueError("the model's answer made no sense")

        built = self._build(monkeypatch, tmp_path, titles)
        assert built.endswith("Book.mp3") and os.path.isfile(built)


class TestTheRunHoldsTheModelServers:
    """The servers are held by the run's own process around the whole queue,
    not by the worker that asks first - which would stop it when it ends."""

    def _run(self, monkeypatch, tmp_path, models, existing=False):
        source = tmp_path / "in"
        (source / "Book").mkdir(parents=True)
        (source / "Book" / "01.mp3").write_text("")
        output = tmp_path / "out"
        output.mkdir()
        if existing:
            (output / "Book.mp3").write_text("x")
        ram = tmp_path / "ram"
        ram.mkdir()
        events = []

        @contextlib.contextmanager
        def held(llms, slots_dir, _log):
            events.append(("hold", list(llms), slots_dir.startswith(str(ram))))
            yield
            events.append(("let go",))

        monkeypatch.setattr(ca, "run_models", lambda: models)
        monkeypatch.setattr(ca.llmclient, "held_for_run", held)
        monkeypatch.setattr(ca, "books_at_once", lambda _dir: 4)
        monkeypatch.setattr(ca.workerpool, "map",
                            lambda items, jobs, work: events.append(("map",)))
        monkeypatch.setattr(ca.safety, "trap_run_abort", lambda: None)
        monkeypatch.chdir(tmp_path)
        ca._run_with_scratch(str(ram), str(source), str(output), False,
                             str(tmp_path), False)
        return events

    def test_around_the_whole_queue(self, monkeypatch, tmp_path):
        events = self._run(monkeypatch, tmp_path, ["a model"])
        assert events == [("hold", ["a model"], True), ("map",), ("let go",)]

    def _held(self, events) -> list:
        return [event[1] for event in events if event[0] == "hold"]

    def test_not_without_a_model_to_ask(self, monkeypatch, tmp_path):
        assert self._held(self._run(monkeypatch, tmp_path, [])) == [[]]

    def test_not_when_every_book_is_already_there(self, monkeypatch, tmp_path):
        assert self._held(self._run(monkeypatch, tmp_path, ["a model"],
                                    existing=True)) == [[]]

    def test_without_ai_no_model_is_held(self, monkeypatch):
        from medialib.lib import runcontext
        monkeypatch.setattr(runcontext, "get", lambda name, default="": default)
        assert ca.run_models() == []
