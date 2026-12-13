"""Tests for medialib.lib.chunkdecision - whether a run cuts its long files.

The cases are the shapes a real run takes, each asked the way the run asks it:
file sizes and extensions only. What is asserted is the decision and not the
figures behind it, since the figures are measurements and move when they are
measured again; a decision that flips when they do would be one the census or
the costs got wrong.
"""

import time

import pytest

from medialib.lib import chunkdecision, enums

pytestmark = pytest.mark.pure

GB = 1_000_000_000
MB = 1_000_000


def _decide(tracks, workers=32, threads=None, mono=False, bitrate=46,
            codec="opus", probe=None, verdicts=None, background=0.0):
    return chunkdecision.decide(
        tracks, workers, threads or workers, mono, bitrate,
        50000 if mono else 90000,
        lambda ext: ext in enums.VIDEO_EXTENSIONS,
        lambda ext: ext in enums.ALWAYS_TRANSCODE_EXTENSIONS, codec, probe,
        verdicts, background)


class TestNothingToDecide:
    def test_an_empty_run_cuts_nothing(self):
        assert _decide([]).chunked == frozenset()

    def test_one_worker_never_cuts(self):
        """One chunk per core is one chunk: there is nothing to cut into."""
        assert _decide([("m4b", 2 * GB)], workers=1).chunked == frozenset()


class TestFewLongFiles:
    def test_a_lone_long_book_is_cut(self):
        """Sixteen hours on one core of thirty-two is the whole machine
        waiting on one encode."""
        decision = _decide([("flac", 2 * GB)])
        assert decision.chunked == {0}
        assert decision.expected < decision.whole / 4

    def test_as_many_long_books_as_cores_are_cut_on_a_big_machine(self):
        tracks = [("flac", 1 * GB)] * 4
        assert _decide(tracks, workers=32).chunked == {0, 1, 2, 3}

    def test_a_pool_narrower_than_the_machine_still_cuts(self):
        """Four workers on thirty-two threads each run faster than a full
        house would, and the balanced queue that chunking is weighed against
        has to be measured at that pace too."""
        tracks = [("flac", 5 * GB)] * 2
        assert _decide(tracks, workers=4, threads=32).chunked == {0, 1}

    def test_but_not_on_a_quad_core(self):
        """Four books on four cores already keep every core busy to the end."""
        tracks = [("flac", 1 * GB)] * 4
        assert _decide(tracks, workers=4).chunked == frozenset()

    def test_a_long_book_among_short_tracks_is_the_one_cut(self):
        tracks = [("flac", 2 * GB)] + [("m4a", 30 * MB)] * 200
        assert _decide(tracks).chunked == {0}


class TestManyFiles:
    def test_a_backlog_that_dwarfs_its_longest_file_cuts_nothing(self):
        """The longest file ends long before the backlog does."""
        tracks = [("m4b", 300 * MB)] + [("mp3", 40 * MB)] * 20000
        assert _decide(tracks).chunked == frozenset()

    def test_long_books_that_outnumber_the_cores_are_not_cut(self):
        """The longest starts at once and finishes while the eight books that
        found no core at first are still encoding: the end of the run is not
        waiting on it alone."""
        assert _decide([("flac", 300 * MB)] * 40).chunked == frozenset()

    def test_short_tracks_alone_are_never_cut(self):
        tracks = [("m4a", 20 * MB)] * 500
        assert _decide(tracks).chunked == frozenset()

    def test_a_large_queue_decides_quickly(self):
        """The decision is made before the queue starts, so it has to be
        cheap next to the run, not just correct."""
        tracks = [("mp3", (i % 97 + 1) * MB) for i in range(100_000)]
        tracks += [("m4b", 3 * GB)]
        start = time.monotonic()
        _decide(tracks)
        assert time.monotonic() - start < 5


class TestABusyMachine:
    """The shelf's books are judged on the rate the probe reads off them, not
    on their format: the ones it confirms at the long rate are the ones a cut
    could win. Beside another process's work the machine has not drained, and
    the long books then cost their full-load time to the end - so more of the
    shelf is worth cutting for it."""

    # A shelf of books of uneven length, about as many as the cores: the
    # longest is twice what each core gets of the whole shelf.
    HOURS = (8.7, 8.0, 7.5, 7.4, 7.3, 7.1, 7.0, 6.9, 6.9, 6.0, 5.7, 5.6, 5.5,
             5.5, 5.4, 5.3, 5.3, 5.1, 5.0, 4.9, 4.8, 4.7, 4.5, 4.4, 4.0, 3.6,
             3.5, 3.5)

    def _shelf(self, background):
        hours = self.HOURS
        return _decide([("m4b", int(h * 3600 * 128000 / 8)) for h in hours],
                       probe=lambda i: ("aac", 2, 128000, hours[i] * 3600),
                       background=background)

    def test_on_an_idle_machine_the_confirmed_books_are_cut(self):
        """The probe is asked of the top of the shelf - the books the census
        cannot rule out - and the ones it confirms are cut; the rest of the
        shelf is copied, and a copied shelf has no long tail to cut."""
        decision = self._shelf(0.0)
        assert 0 in decision.chunked
        assert len(self.HOURS) - 1 not in decision.chunked
        assert decision.expected < decision.whole

    def test_beside_other_work_more_of_the_shelf_is_cut(self):
        idle = self._shelf(0.0)
        busy = self._shelf(8.0)
        assert len(busy.chunked) > len(idle.chunked)
        assert 0 in busy.chunked
        assert len(self.HOURS) - 1 not in busy.chunked
        assert busy.expected < busy.whole

    def test_the_shortest_book_is_never_probed(self):
        """Asked only of the books a cut could win on: the one that is never
        cut is never probed at all."""
        hours = self.HOURS
        asked = []

        def probe(index):
            asked.append(index)
            return ("aac", 2, 128000, hours[index] * 3600)

        _decide([("m4b", int(h * 3600 * 128000 / 8)) for h in hours],
                probe=probe, background=8.0)
        assert len(hours) - 1 not in asked


class TestTheFloors:
    """Cutting is weighed in seconds of wall clock, and on a loaded machine
    the simulation can favour a cut by a fraction of one. Two floors keep a
    run from planning, cutting and joining for nothing."""

    # An album of ten songs, two to four minutes each, as 16-bit FLAC.
    SONGS = (172, 206, 164, 190, 225, 223, 183, 178, 99, 192)

    def _album(self, background):
        songs = self.SONGS
        return _decide([("flac", s * 1_040_000 // 8) for s in songs],
                       bitrate=120,
                       probe=lambda i: ("flac", 2, 1_040_000, songs[i]),
                       background=background)

    @pytest.mark.parametrize("background", [0.0, 12.0, 28.0])
    def test_an_album_of_songs_is_never_cut(self, background):
        """Each song is too short for two minute-long chunks, however busy
        the machine is."""
        assert self._album(background).chunked == frozenset()

    def test_without_the_length_floor_a_busy_machine_cut_them(self,
                                                          monkeypatch):
        """What the floor stops: a fraction of a second, which is also under
        the least saving worth a cut."""
        monkeypatch.setenv("audioChunkMinSeconds", "0")
        monkeypatch.setenv("audioChunkMinSavingSeconds", "0")
        decision = self._album(28.0)
        assert decision.chunked
        assert decision.whole - decision.expected < 10
        monkeypatch.setenv("audioChunkMinSavingSeconds", "10")
        assert self._album(28.0).chunked == frozenset()

    def test_a_long_book_still_clears_both(self):
        decision = _decide([("flac", 2 * GB)])
        assert decision.chunked == {0}
        assert decision.whole - decision.expected >= 10


class TestWhatTheBytesSay:
    def test_a_tree_already_in_opus_is_not_cut(self):
        """Nearly every Opus file is under the threshold and is kept as it is,
        so however long one is, leaving it whole costs next to nothing."""
        tracks = [("opus", 2 * GB)] + [("opus", 30 * MB)] * 100
        assert _decide(tracks).chunked == frozenset()

    def test_the_same_bytes_in_a_format_the_census_encodes_are(self):
        tracks = [("flac", 2 * GB)] + [("flac", 30 * MB)] * 100
        assert _decide(tracks).chunked == {0}

    def test_an_empty_file_beside_a_long_book_is_no_obstacle(self):
        """An empty file holds nothing a cutoff could fall below, so the
        search that walks the cutoff down has to stop short of it."""
        assert _decide([("flac", 0), ("flac", 300 * MB)]).chunked == {1}

    def test_a_run_of_nothing_but_empty_files_cuts_nothing(self):
        assert _decide([("m4b", 0)] * 3).chunked == frozenset()

    def test_the_decision_is_the_same_every_time(self):
        tracks = [("m4b", 900 * MB), ("mp3", 700 * MB)] + [
            ("mp3", 60 * MB)] * 300
        assert _decide(tracks) == _decide(tracks)

    @pytest.mark.parametrize("extension", enums.AUDIO_EXTENSIONS)
    def test_every_audio_extension_has_a_census(self, extension):
        """An extension outside the census is weighed as a guess."""
        assert chunkdecision.census_for(extension)


class TestProbingTheCandidates:
    """The census guesses what a file holds; the files it would cut are probed
    for what they really do, and weighed again with it."""

    def _probe(self, answers):
        asked = []

        def probe(index):
            asked.append(index)
            return answers.get(index)
        return probe, asked

    def test_only_the_files_it_would_cut_are_probed(self):
        tracks = [("m4b", 2 * GB)] + [("m4b", 30 * MB)] * 200
        probe, asked = self._probe({0: ("aac", 2, 96000, 2 * GB * 8 / 96000)})
        assert _decide(tracks, probe=probe).chunked == {0}
        assert asked == [0]

    def test_a_run_that_cuts_nothing_probes_nothing(self):
        probe, asked = self._probe({})
        _decide([("m4a", 20 * MB)] * 500, probe=probe)
        assert asked == []

    def test_a_file_shorter_than_its_bytes_suggest_moves_the_estimate(self):
        """Twice the rate is half the audio, and half the wall clock."""
        tracks = [("flac", 2 * GB)] + [("m4a", 30 * MB)] * 200
        guessed = _decide(tracks)
        probe, _asked = self._probe({0: ("flac", 2, 576000,
                                         2 * GB * 8 / 576000)})
        measured = _decide(tracks, probe=probe)
        assert measured.whole < guessed.whole * 0.7

    def test_a_file_under_the_threshold_is_not_cut_after_all(self):
        """Left alone, it costs next to nothing, so cutting it wins nothing."""
        tracks = [("mp3", 2 * GB)] + [("mp3", 30 * MB)] * 200
        probe, asked = self._probe({0: ("mp3", 2, 64000, 2 * GB * 8 / 64000)})
        assert _decide(tracks, probe=probe).chunked == frozenset()
        assert asked == [0]

    def test_a_folder_converted_whole_cuts_its_file_under_the_threshold(self):
        """-g converts it with its folder whatever its own rate, so it is
        weighed as the encode it will be - left whole, it is the one encode
        the whole run waits on at the end."""
        tracks = [("mp3", 2 * GB)] + [("mp3", 30 * MB)] * 200
        probe, _asked = self._probe({0: ("mp3", 2, 64000,
                                         2 * GB * 8 / 64000)})
        verdicts = [True] + [None] * 200
        assert _decide(tracks, probe=probe,
                       verdicts=verdicts).chunked == {0}

    def test_a_folder_kept_whole_cuts_nothing_over_the_threshold(self):
        tracks = [("mp3", 2 * GB)] + [("mp3", 30 * MB)] * 200
        probe, _asked = self._probe({0: ("mp3", 2, 128000,
                                         2 * GB * 8 / 128000)})
        assert _decide(tracks, probe=probe).chunked == {0}
        verdicts = [False] + [None] * 200
        assert _decide(tracks, probe=probe,
                       verdicts=verdicts).chunked == frozenset()

    def test_a_few_long_files_guessed_to_be_left_alone_are_probed_and_cut(self):
        """Most Opus is under the threshold, so the census alone never cuts
        it - and so would never probe it to find out it is not."""
        tracks = [("opus", 75 * MB), ("opus", 67 * MB), ("opus", 66 * MB)]
        assert _decide(tracks).chunked == frozenset()
        probe, asked = self._probe({
            index: ("opus", 2, 130000, size * 8 / 130000)
            for index, (_extension, size) in enumerate(tracks)})
        assert _decide(tracks, probe=probe).chunked == {0, 1, 2}
        assert sorted(asked) == [0, 1, 2]

    def test_and_cut_nothing_when_they_are_left_alone_after_all(self):
        tracks = [("opus", 75 * MB), ("opus", 67 * MB), ("opus", 66 * MB)]
        probe, asked = self._probe({
            index: ("opus", 2, 48000, size * 8 / 48000)
            for index, (_extension, size) in enumerate(tracks)})
        assert _decide(tracks, probe=probe).chunked == frozenset()
        assert sorted(asked) == [0, 1, 2]

    def test_a_file_the_probe_cannot_measure_keeps_its_guess(self):
        tracks = [("m4b", 2 * GB)] + [("m4b", 30 * MB)] * 200
        probe, asked = self._probe({})
        assert _decide(tracks, probe=probe) == _decide(tracks)
        assert asked == [0]

    def test_no_file_is_probed_twice(self):
        tracks = [("m4b", 1 * GB)] * 4 + [("mp3", 400 * MB)] * 4
        probe, asked = self._probe({})
        _decide(tracks, probe=probe)
        assert len(asked) == len(set(asked))
