"""A raw CD image's layout, read off its cue sheet: where the audio is, and
the cue sheet of that audio once it is one file."""

from medialib.lib import cdimages

SECTOR = cdimages.SECTOR_BYTES

ALL_AUDIO = """REM GENRE Ambient
PERFORMER "The Lanterns"
TITLE "Quiet Harbour"
FILE "Quiet Harbour.bin" BINARY
  TRACK 01 AUDIO
    TITLE "First Light"
    INDEX 01 00:00:00
  TRACK 02 AUDIO
    TITLE "Low Tide"
    INDEX 00 00:03:00
    INDEX 01 00:05:00
"""

MIXED_MODE = """TITLE "Quiet Harbour"
FILE "disc.bin" BINARY
  TRACK 01 MODE1/2352
    INDEX 01 00:00:00
  TRACK 02 AUDIO
    TITLE "First Light"
    INDEX 00 00:04:00
    INDEX 01 00:06:00
  TRACK 03 AUDIO
    TITLE "Low Tide"
    INDEX 01 00:08:00
"""

ENHANCED = """FILE "disc.bin" BINARY
  TRACK 01 AUDIO
    TITLE "First Light"
    INDEX 01 00:00:00
  TRACK 02 AUDIO
    TITLE "Low Tide"
    INDEX 01 00:02:00
  TRACK 03 MODE2/2352
    INDEX 01 00:04:00
"""

ONE_FILE_A_TRACK = """FILE "Track 01.bin" BINARY
  TRACK 01 AUDIO
    TITLE "First Light"
    INDEX 01 00:00:00
FILE "Track 02.bin" MOTOROLA
  TRACK 02 AUDIO
    TITLE "Low Tide"
    INDEX 00 00:00:00
    INDEX 01 00:01:00
"""


def _seconds(count):
    return count * cdimages.FRAMES_PER_SECOND * SECTOR


class TestReading:
    def test_the_sheet_s_parts_are_read(self):
        sheet = cdimages.parse_cue(ALL_AUDIO)
        assert sheet.header == ["REM GENRE Ambient", 'PERFORMER "The Lanterns"',
                                'TITLE "Quiet Harbour"']
        assert sheet.files == [("Quiet Harbour.bin", "BINARY")]
        assert [track.number for track in sheet.tracks] == [1, 2]
        assert sheet.tracks[1].indexes == {0: 225, 1: 375}
        assert sheet.tracks[1].lines == ['TITLE "Low Tide"']

    def test_an_unquoted_file_name_is_read(self):
        sheet = cdimages.parse_cue("FILE disc.img BINARY\n  TRACK 01 AUDIO\n"
                                   "    INDEX 01 00:00:00\n")
        assert sheet.files == [("disc.img", "BINARY")]

    def test_a_sheet_in_windows_1252_is_read(self, tmp_path):
        path = tmp_path / "disc.cue"
        path.write_bytes('TITLE "Caf\xe9"\nFILE "disc.bin" BINARY\n'
                         .encode("cp1252"))
        assert cdimages.read_cue(str(path)).header == ['TITLE "Café"']


class TestImageFiles:
    def test_the_files_are_found_whatever_their_case_and_path(self, tmp_path):
        (tmp_path / "QUIET HARBOUR.BIN").write_bytes(b"")
        sheet = cdimages.parse_cue(ALL_AUDIO.replace(
            '"Quiet Harbour.bin"', '"C:\\Rips\\Quiet Harbour.bin"'))
        assert cdimages.image_files(sheet, str(tmp_path)) == [
            str(tmp_path / "QUIET HARBOUR.BIN")]

    def test_a_wave_image_s_sheet_is_not_a_raw_image_s(self, tmp_path):
        (tmp_path / "disc.wav").write_bytes(b"")
        sheet = cdimages.parse_cue('FILE "disc.wav" WAVE\n')
        assert cdimages.image_files(sheet, str(tmp_path)) is None

    def test_a_missing_file_is_no_image(self, tmp_path):
        sheet = cdimages.parse_cue(ALL_AUDIO)
        assert cdimages.image_files(sheet, str(tmp_path)) is None


class TestLayout:
    def test_an_all_audio_disc_is_the_whole_image(self):
        sheet = cdimages.parse_cue(ALL_AUDIO)
        found = cdimages.layout(sheet, [_seconds(9)])
        assert not found.refused
        assert found.segments == [cdimages.Segment(0, 0, 225),
                                  cdimages.Segment(0, 225, 675)]
        assert [track.indexes for track in found.tracks] == [
            {1: 0}, {0: 225, 1: 375}]
        assert found.seconds == 9

    def test_a_mixed_mode_disc_s_data_track_is_left_out(self):
        sheet = cdimages.parse_cue(MIXED_MODE)
        found = cdimages.layout(sheet, [_seconds(10)])
        assert found.data_tracks == 1
        assert found.segments == [cdimages.Segment(0, 300, 600),
                                  cdimages.Segment(0, 600, 750)]
        assert [track.indexes for track in found.tracks] == [
            {0: 0, 1: 150}, {1: 300}]

    def test_an_enhanced_cd_s_data_track_is_left_out(self):
        sheet = cdimages.parse_cue(ENHANCED)
        found = cdimages.layout(sheet, [_seconds(30)])
        assert found.data_tracks == 1
        assert found.frames == 300

    def test_one_file_a_track_is_joined(self):
        sheet = cdimages.parse_cue(ONE_FILE_A_TRACK)
        found = cdimages.layout(sheet, [_seconds(2), _seconds(3)])
        assert found.segments == [cdimages.Segment(0, 0, 150),
                                  cdimages.Segment(1, 0, 225)]
        assert found.tracks[1].indexes == {0: 150, 1: 225}
        assert cdimages.byte_order(sheet, 1) == "big"

    def test_a_data_disc_is_refused(self):
        sheet = cdimages.parse_cue('FILE "disc.bin" BINARY\n'
                                   "  TRACK 01 MODE1/2352\n"
                                   "    INDEX 01 00:00:00\n")
        assert "data disc" in cdimages.layout(sheet, [_seconds(5)]).refused

    def test_cooked_data_sectors_are_refused(self):
        sheet = cdimages.parse_cue(MIXED_MODE.replace("MODE1/2352",
                                                      "MODE1/2048"))
        assert "not raw" in cdimages.layout(sheet, [_seconds(10)]).refused

    def test_a_sheet_of_another_disc_is_refused(self):
        sheet = cdimages.parse_cue(ALL_AUDIO)
        assert "another disc" in cdimages.layout(sheet, [_seconds(2)]).refused

    def test_a_track_without_index_01_is_refused(self):
        sheet = cdimages.parse_cue('FILE "disc.bin" BINARY\n'
                                   "  TRACK 01 AUDIO\n"
                                   "    INDEX 00 00:00:00\n")
        assert "INDEX 01" in cdimages.layout(sheet, [_seconds(5)]).refused


class TestTheAudioSheet:
    def test_the_audio_s_sheet_names_the_flac_and_renumbers(self):
        sheet = cdimages.parse_cue(MIXED_MODE)
        found = cdimages.layout(sheet, [_seconds(10)])
        assert cdimages.audio_cue(sheet, found, "disc.flac") == (
            'TITLE "Quiet Harbour"\n'
            'FILE "disc.flac" WAVE\n'
            "  TRACK 01 AUDIO\n"
            '    TITLE "First Light"\n'
            "    INDEX 00 00:00:00\n"
            "    INDEX 01 00:02:00\n"
            "  TRACK 02 AUDIO\n"
            '    TITLE "Low Tide"\n'
            "    INDEX 01 00:04:00\n")

    def test_the_audio_s_sheet_reads_back_as_the_same_tracks(self):
        sheet = cdimages.parse_cue(ONE_FILE_A_TRACK)
        found = cdimages.layout(sheet, [_seconds(2), _seconds(3)])
        again = cdimages.parse_cue(cdimages.audio_cue(sheet, found, "x.flac"))
        assert [track.indexes for track in again.tracks] == [
            track.indexes for track in found.tracks]
