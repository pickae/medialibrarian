"""What convert-video reads out of ffprobe's and ffmpeg's own output.

Fed what the tools really print: ffprobe's JSON for a frame's side data, and
the summary lines idet writes to stderr when its input ends. The probes that
produce them on real files are in `test_convert_video_media.py`.
"""

import json
import subprocess

import pytest

from medialib.cli import convert_video_source as videosource

pytestmark = pytest.mark.pure

MASTERING = {
    "side_data_type": "Mastering display metadata",
    "red_x": "35400/50000", "red_y": "14600/50000",
    "green_x": "8500/50000", "green_y": "39850/50000",
    "blue_x": "6550/50000", "blue_y": "2300/50000",
    "white_point_x": "15635/50000", "white_point_y": "16450/50000",
    "min_luminance": "50/10000", "max_luminance": "40000000/10000",
}
LIGHT = {"side_data_type": "Content light level metadata",
         "max_content": 1000, "max_average": 400}
HDR10PLUS = {"side_data_type": "HDR Dynamic Metadata SMPTE2094-40 (HDR10+)",
             "application version": 1, "num_windows": 1}
MASTER = ("G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)"
          "L(40000000,50)")


class TestTheMasteringDisplayOfASource:

    @pytest.fixture
    def display(self, monkeypatch):
        def run(transfer, side_data):
            frames = json.dumps({"frames": [{"side_data_list": side_data}]},
                                indent=4)
            asked = []

            def probe(argv):
                asked.append(argv)
                return transfer + "\n" if len(asked) == 1 else frames

            monkeypatch.setattr(videosource, "_probe", probe)
            return videosource.hdr_master_display("film.mkv")
        return run

    def test_a_pq_source_with_both_records(self, display):
        assert display("smpte2084", [HDR10PLUS, MASTERING, LIGHT]) == (
            MASTER + " 1000,400")

    def test_an_av1_source_is_read_in_the_same_units(self, display):
        """Its fractions have a denominator of their own."""
        assert display("smpte2084", [{
            "side_data_type": "Mastering display metadata",
            "red_x": "46399/65536", "red_y": "19137/65536",
            "green_x": "11141/65536", "green_y": "52232/65536",
            "blue_x": "8585/65536", "blue_y": "3015/65536",
            "white_point_x": "20493/65536", "white_point_y": "21561/65536",
            "min_luminance": "82/16384", "max_luminance": "1024000/256"}]) == (
            MASTER + " 0,0")

    def test_no_light_level_record_is_zero_zero(self, display):
        assert display("smpte2084", [MASTERING]) == MASTER + " 0,0"

    def test_an_hlg_source_that_carries_it_keeps_it(self, display):
        assert display("arib-std-b67", [MASTERING, LIGHT]) == (
            MASTER + " 1000,400")

    def test_an_hlg_source_without_it_has_none(self, display):
        assert display("arib-std-b67", [LIGHT]) == ""

    def test_an_sdr_source_has_none(self, display):
        assert display("bt709", [MASTERING, LIGHT]) == ""

    def test_a_probe_that_printed_nothing_has_none(self, monkeypatch):
        answers = iter(["smpte2084\n", ""])
        monkeypatch.setattr(videosource, "_probe", lambda argv: next(answers))
        assert videosource.hdr_master_display("film.mkv") == ""


IDET_TAIL = (
    "[Parsed_idet_0 @ 0x5602a1e4c2c0] Repeated Fields: Neither:  1199 Top:"
    "     1 Bottom:     0\n"
    "[Parsed_idet_0 @ 0x5602a1e4c2c0] Single frame detection: TFF:    52 BFF:"
    "     0 Progressive:   917 Undetermined:   231\n"
    "[Parsed_idet_0 @ 0x5602a1e4c2c0] Multi frame detection: TFF:   %d BFF:"
    "     %d Progressive:   %d Undetermined:    19\n"
)


class TestHowTheFieldsOfASourceWereCounted:

    @pytest.fixture
    def counts(self, monkeypatch):
        def run(stderr):
            class Done:
                pass

            Done.stderr = stderr.encode()
            monkeypatch.setattr(subprocess, "run",
                                lambda argv, **kwargs: Done())
            return videosource.interlace_counts("film.mkv")
        return run

    def test_the_multi_frame_counts_are_the_ones_taken(self, counts):
        assert counts("frame= 1200 fps=410 q=-0.0 Lsize=N/A\n"
                      + IDET_TAIL % (3, 0, 1178)) == (3, 0, 1178)

    def test_a_telecined_source(self, counts):
        assert counts(IDET_TAIL % (478, 0, 703)) == (478, 0, 703)

    def test_a_source_that_could_not_be_decoded_is_not_measured(self, counts):
        assert counts("film.mkv: Invalid data found when processing input\n"
                      ) is None

    def test_no_ffmpeg_is_not_measured(self, monkeypatch):
        def missing(argv, **kwargs):
            raise FileNotFoundError(2, "No such file or directory: 'ffmpeg'")

        monkeypatch.setattr(subprocess, "run", missing)
        assert videosource.interlace_counts("film.mkv") is None


class TestWhetherDolbyVisionIsTheOnlyPicture:
    """A picture in Dolby's own colour format has wrong colours in any encode
    that does not apply or carry its RPU."""

    @pytest.fixture
    def only(self, monkeypatch):
        def run(profile=None, compatibility=0, codec="hevc",
                transfer="unknown", signal=None):
            stream = {"codec_name": codec, "color_transfer": transfer}
            if profile is not None:
                stream["side_data_list"] = [{
                    "side_data_type": "DOVI configuration record",
                    "dv_profile": profile,
                    "dv_bl_signal_compatibility_id": compatibility}]
            frame = {"side_data_list": [] if signal is None else [
                {"side_data_type": "Dolby Vision Metadata",
                 "signal_color_space": signal}]}
            monkeypatch.setattr(
                videosource, "_probe",
                lambda argv: json.dumps({"frames": [frame]}
                                        if "-show_frames" in argv
                                        else {"streams": [stream]}))
            return videosource.dolby_vision_only("film.mkv")
        return run

    @pytest.mark.parametrize("profile, compatibility, codec", [
        (5, 0, "hevc"), (8, 0, "hevc"), (10, 0, "av1")])
    def test_a_base_layer_compatible_with_nothing(self, only, profile,
                                                  compatibility, codec):
        assert only(profile, compatibility, codec)

    @pytest.mark.parametrize("profile, compatibility", [
        (8, 1), (8, 2), (8, 4), (10, 1), (7, 6)])
    def test_a_base_layer_that_plays_by_itself(self, only, profile,
                                               compatibility):
        assert not only(profile, compatibility)

    def test_profile_7_is_hdr10_whatever_its_record_says(self, only):
        assert not only(7, 0)

    def test_a_stream_that_lost_its_record_is_known_by_its_first_frame(
            self, only):
        assert only(signal=2)

    def test_an_rpu_over_another_picture_is_not_one(self, only):
        assert not only(signal=0)

    def test_a_stream_that_states_its_colours_is_not_decoded(self, only):
        assert not only(transfer="smpte2084", signal=2)

    def test_an_ordinary_stream_is_not_one(self, only):
        assert not only()

    def test_an_unreadable_file_is_not_one(self, monkeypatch):
        monkeypatch.setattr(videosource, "_probe", lambda argv: "")
        assert not videosource.dolby_vision_only("film.mkv")

    def test_it_is_encoded_as_pq_though_it_states_no_transfer(
            self, monkeypatch):
        monkeypatch.setattr(videosource, "video_color_space",
                            lambda path: ("", "tv", ""))
        monkeypatch.setattr(videosource, "dolby_vision_only",
                            lambda path: path == "p5.mkv")
        assert videosource.encoded_transfer("p5.mkv") == "smpte2084"
        assert videosource.encoded_transfer("sdr.mkv") == ""


class TestInterlaceCountsFallback:

    def test_hardware_decode_failure_falls_back_to_cpu(self, monkeypatch):
        seen = []

        def run(argv, **_kwargs):
            seen.append(list(argv))
            if "-hwaccel" in argv:
                return subprocess.CompletedProcess(argv, 1, b"", b"")
            return subprocess.CompletedProcess(
                argv, 0, b"",
                b"Multi frame detection: TFF: 10 BFF: 0 Progressive: 90\n")

        monkeypatch.setattr(videosource.subprocess, "run", run)
        assert videosource.interlace_counts("film.mkv", "-hwaccel cuda") == (
            10, 0, 90)
        assert len(seen) == 2
        assert "-hwaccel" in seen[0] and "-hwaccel" not in seen[1]
