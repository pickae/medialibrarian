"""A DVD-Audio title set's track table, read off its IFO."""

import struct

from medialib.lib import dvdaudio

TICKS = dvdaudio.PTS_PER_SECOND


def ats_ifo(titles, track_start=16, numbers=None):
    """An ``ATS_XX_0.IFO``: ``titles`` a list of each title's track lengths
    in seconds, its track records ``track_start`` bytes into each title
    record."""
    data = bytearray(4096)
    data[0:12] = b"DVDAUDIO-ATS"
    table = 2048
    struct.pack_into(">HH", data, table, len(titles), 0)
    offset = 8 + 8 * len(titles)
    for index, lengths in enumerate(titles):
        struct.pack_into(">HHI", data, table + 8 + index * 8,
                         0x8100 + index * 0x100, 0, offset)
        record = table + offset
        count = len(lengths)
        total = sum(int(length * TICKS) for length in lengths)
        struct.pack_into(">HBBI", data, record, 0, count, count, total)
        struct.pack_into(">H", data, record + 14,
                         track_start + 20 * count)
        first = 585
        for number, length in enumerate(lengths, 1):
            at = record + track_start + (number - 1) * 20
            label = numbers[number - 1] if numbers else number
            struct.pack_into(">HHBBII", data, at, 0xc010, 0, label, 0, first,
                             int(length * TICKS))
            first += int(length * TICKS)
        offset += track_start + 20 * count + 12 * count
    return bytes(data)


class TestReading:
    def test_a_title_s_tracks_are_read(self):
        titles = dvdaudio.read_ats(ats_ifo([[180.5, 240.0, 61.25]]))
        assert [track.number for track in titles[0].tracks] == [1, 2, 3]
        assert [track.seconds for track in titles[0].tracks] == [
            180.5, 240.0, 61.25]
        assert titles[0].seconds == 481.75

    def test_track_records_18_bytes_in_are_read_too(self):
        """The notes the layout comes from are not sure of this offset."""
        titles = dvdaudio.read_ats(ats_ifo([[100.0, 200.0]], track_start=18))
        assert [track.seconds for track in titles[0].tracks] == [100.0, 200.0]

    def test_tracks_that_are_not_numbered_1_to_n_are_no_table(self):
        assert dvdaudio.read_ats(ats_ifo([[100.0, 200.0]],
                                         numbers=[1, 3])) is None

    def test_another_file_is_no_table(self):
        assert dvdaudio.read_ats(b"DVDVIDEO-VTS" + b"\0" * 4096) is None
        assert dvdaudio.read_ats(b"DVDAUDIO-ATS") is None

    def test_a_title_whose_tracks_do_not_add_up_is_no_table(self):
        data = bytearray(ats_ifo([[100.0, 200.0]]))
        record = 2048 + 16
        struct.pack_into(">I", data, record + 4, 900 * TICKS)
        assert dvdaudio.read_ats(bytes(data)) is None


class TestTimes:
    def test_the_titles_run_one_after_the_other(self):
        titles = dvdaudio.read_ats(ats_ifo([[10.0, 20.0], [5.0]]))
        assert dvdaudio.track_times(titles) == [
            (0.0, 10.0), (10.0, 20.0), (30.0, 5.0)]
