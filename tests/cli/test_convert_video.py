"""The white box for medialib/cli/convert_video.py.

The helpers that belong to libraries - the resolution ladder, the chunk
directory, the grain measurement, the clock formatting - have white boxes of
their own, so what is here is what this script owns: the profile tables, the
quality level and its resolution bias, the chunk plan, the argument string, and
the -t decision.
"""

import re
import sys

import pytest

from medialib.cli import convert_video as cv
from medialib.cli import convert_video_encode as encode
from medialib.cli import convert_video_source as videosource
from medialib.lib import clioptions, resolutions, toolcapture

pytestmark = pytest.mark.pure

# A table of the script's own shape, so the lookup is tested rather than the rows.
TABLE = """
av1Soft|-c:v libsvtav1 -crf 24
passthrough|-c:v copy
"""


class TestProfileArgs:

    def test_a_named_row_gives_its_arguments(self):
        assert cv.profile_args(TABLE, "av1Soft") == "-c:v libsvtav1 -crf 24"
        assert cv.profile_args(TABLE, "passthrough") == "-c:v copy"

    def test_an_unknown_name_refuses_and_lists_what_it_knows(self):
        """A typo in -p or -a has to stop the run before a file is touched, and
        the message that stops it is the list."""
        with pytest.raises(cv.UnknownProfile) as raised:
            cv.profile_args(TABLE, "nope")
        text = raised.value.text()
        assert 'Unknown profile "nope"' in text
        assert "av1Soft" in text and "passthrough" in text

    def test_every_shipped_profile_is_a_row_that_names_an_encoder(self):
        """A row whose arguments name no -c:v would encode with whatever ffmpeg
        defaults to."""
        for name, _sep, args in cv._rows(cv.VIDEO_PROFILES):
            assert cv.encoder_of(args), name

    def test_every_shipped_audio_profile_is_a_row_that_names_an_audio_encoder(self):
        """The audio table's own way of saying it: a row whose arguments name
        no -c:a would let ffmpeg pick the audio codec itself."""
        for name, _sep, args in cv._rows(cv.AUDIO_PROFILES):
            assert "-c:a" in args, name

    def test_aac_is_shipped_with_the_audio_profiles(self):
        assert cv.profile_args(cv.AUDIO_PROFILES, "aac") == "-c:a aac"


class TestUserProfileFiles:
    """~/.config/medialib/video-profiles and audio-profiles: the rows a host
    keeps over the built-ins, in the built-ins' own name|arguments form."""

    pytestmark = pytest.mark.fs

    @pytest.fixture
    def profile_home(self, tmp_path, monkeypatch):
        home = tmp_path / "config" / "medialib"
        home.mkdir(parents=True)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
        return home

    def test_a_user_video_row_is_added_after_the_builtins(self, profile_home):
        (profile_home / "video-profiles").write_text(
            "x264|-c:v libx264 -crf 18\n")
        merged = [name for name, _sep, _args in cv._rows(cv.video_profiles())]
        builtins = [name for name, _sep, _args
                    in cv._rows(cv.VIDEO_PROFILES)]
        assert merged[:len(builtins)] == builtins
        assert merged[len(builtins):] == ["x264"]
        assert cv.profile_args(cv.video_profiles(), "x264") \
            == "-c:v libx264 -crf 18"

    def test_a_user_row_with_a_builtins_name_replaces_it(self, profile_home):
        (profile_home / "video-profiles").write_text(
            "av1BluRay|-c:v libx265 -crf 10\n")
        merged = cv.video_profiles()
        assert cv.profile_args(merged, "av1BluRay") == "-c:v libx265 -crf 10"
        # A row the file does not touch keeps its built-in arguments.
        builtins = {name: args for name, _sep, args
                    in cv._rows(cv.VIDEO_PROFILES)}
        assert cv.profile_args(merged, "av1Fast") == builtins["av1Fast"]

    def test_comments_and_blank_lines_are_ignored(self, profile_home):
        (profile_home / "video-profiles").write_text(
            "# the host's own rows\n\nx264|-c:v libx264 -crf 18\n   \n")
        assert cv.user_video_profile_names() == ["x264"]

    def test_the_later_of_two_rows_with_one_name_stands(self, profile_home):
        (profile_home / "video-profiles").write_text(
            "x264|-c:v libx264 -crf 18\nx264|-c:v libx264 -crf 30\n")
        assert cv.profile_args(cv.video_profiles(), "x264") \
            == "-c:v libx264 -crf 30"

    def test_the_audio_file_is_read_the_same_way(self, profile_home):
        (profile_home / "audio-profiles").write_text(
            "myAac|-c:a aac -b:a 96k\n")
        assert cv.user_audio_profile_names() == ["myAac"]
        assert cv.profile_args(cv.audio_profiles(), "myAac") \
            == "-c:a aac -b:a 96k"

    def test_without_a_file_the_builtins_are_whole(self, profile_home):
        assert cv._rows(cv.video_profiles()) == cv._rows(cv.VIDEO_PROFILES)
        assert cv._rows(cv.audio_profiles()) == cv._rows(cv.AUDIO_PROFILES)

    @pytest.mark.parametrize("line", ["fast", "fast|", " |-c:v libx264"])
    def test_a_line_that_is_not_a_row_refuses_naming_the_line(
            self, profile_home, line):
        (profile_home / "video-profiles").write_text(
            "# header\nx264|-c:v libx264 -crf 18\n%s\n" % line)
        with pytest.raises(cv.UserProfileError) as raised:
            cv.video_profiles()
        assert raised.value.number == 3
        text = raised.value.text()
        assert "video-profiles" in text
        assert "line 3" in text


class TestTheHelpListsWhatAnOptionTakes:
    """A user choosing a profile or a tier reads the names off -h."""

    pytestmark = pytest.mark.fs

    @pytest.fixture(autouse=True)
    def profile_home(self, tmp_path, monkeypatch):
        home = tmp_path / "config" / "medialib"
        home.mkdir(parents=True)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
        return home

    @staticmethod
    def _listed(letter):
        """The names after "One of:" in that option's own help."""
        page = clioptions.page(cv.spec("convert-video"))
        entry = re.split(r"\n    -(?=[A-Za-z][, ])", page)
        (text,) = [part for part in entry if part.startswith(letter + ",")]
        names = re.search(r"One of: (.*?)\.(?:\s|$)", text, re.DOTALL)
        return re.split(r",\s+", names.group(1))

    def test_every_video_profile(self):
        assert self._listed("p") == ["auto"] + [
            name for name, _sep, _args in cv._rows(cv.VIDEO_PROFILES)]

    def test_every_audio_profile(self):
        assert self._listed("a") == [
            name for name, _sep, _args in cv._rows(cv.AUDIO_PROFILES)]

    @pytest.mark.parametrize("letter", ["m", "u"])
    def test_every_tier_and_its_other_names(self, letter):
        assert self._listed(letter) == [
            name for tier in resolutions.TABLE
            for name in (tier.name, *tier.aliases)]

    def test_the_users_own_profiles_too(self, profile_home):
        (profile_home / "video-profiles").write_text("x264|-c:v libx264\n")
        (profile_home / "audio-profiles").write_text("myAac|-c:a aac\n")
        assert self._listed("p")[-1] == "x264"
        assert self._listed("a")[-1] == "myAac"

    def test_a_malformed_profile_file_does_not_take_the_help_away(
            self, profile_home):
        (profile_home / "audio-profiles").write_text("not a row\n")
        assert "opus" in self._listed("a")


class TestEncodersTheRowsHaveNeverSeen:
    """A user row may name whatever encoder it names - x264, QSV: the
    machinery that keys behaviour on the encoder inside the arguments
    degrades for them the way it should."""

    def test_the_x264_row_runs_on_the_software_machinery(self):
        args = "-c:v libx264 -crf 18 -preset slow"
        assert cv.encoder_of(args) == "libx264"
        assert cv.video_quality_flag(args) == "-crf"
        assert cv.video_quality_max(args) == 51
        assert cv.pix_fmt_for(args) == "yuv420p10le"
        # The resolution bias moves its level like any crf profile's.
        assert cv.apply_video_quality(args, width=3840,
                                      height=2160) == \
            "-c:v libx264 -crf 20 -preset slow"

    def test_a_qsv_row_takes_the_hardware_pixel_format(self):
        assert cv.pix_fmt_for("-c:v h264_qsv -b:v 4M") == "p010le"

    def test_a_row_with_no_quality_level_is_left_where_the_profile_put_it(self):
        args = "-c:v libx264 -b:v 4M"
        assert cv.video_quality_flag(args) == ""
        assert cv.apply_video_quality(args, width=3840, height=2160) == args


class TestQualityBias:
    """Signed, and to be ADDED, so positive means a higher CRF/CQ: softer and
    smaller. A continuous log2 curve over 16:9-equivalent display width,
    anchored at 1080p = 0 and clamped to [-6, +2]."""

    @pytest.mark.parametrize("width,height,expected", [
        (7680, 4320, 2), (3840, 2160, 2), (2560, 1440, 1),
        (1920, 1080, 0), (1280, 720, -2), (1024, 576, -3),
        (854, 480, -4), (640, 360, -6), (320, 240, -6),
    ])
    def test_each_size_follows_the_curve(self, width, height, expected):
        assert cv.quality_bias_for(width, height) == expected

    @pytest.mark.parametrize("width,height,expected", [
        (2880, 2160, 2), (3840, 1600, 2), (3836, 1600, 2),
        (1916, 800, 0), (1440, 1080, 0),
    ])
    def test_cropped_scope_and_4_3_frames_avoid_tier_cliffs(
            self, width, height, expected):
        assert cv.quality_bias_for(width, height) == expected

    def test_anamorphic_sar_is_judged_at_displayed_width(self):
        # 720x576 with 64:45 SAR displays 1024 wide (-3); 720x480 with 32:27
        # displays 853 wide (-4).
        assert cv.quality_bias_for(720, 576, "64:45") == -3
        assert cv.quality_bias_for(720, 480, "32:27") == -4

    def test_an_unreadable_size_is_not_biased_in_either_direction(self):
        """The profile's own level stands rather than a guess."""
        assert cv.quality_bias_for("", "") == 0


class TestQualityBiasSpellings:
    """Generated from the curve, so the run cannot advertise a bias it will not
    apply."""

    def test_it_leads_with_the_top_tier(self):
        assert cv.quality_bias_spellings().startswith("4320p +2, 2160p +2")

    def test_the_neutral_rung_is_not_written_as_plus_zero(self):
        """Which would only look like a decision that was made."""
        assert "1080p 0," in cv.quality_bias_spellings()

    def test_every_tier_is_spelled_with_the_bias_it_gets(self):
        """Every rung of the ladder, the SD range below it and a size nobody
        could read, each with the sign of the bias a file that size gets."""
        spelled = cv.quality_bias_spellings().split(", ")
        for tier in resolutions.TABLE:
            bias = cv.quality_bias_for(tier.width, tier.height)
            assert "%s %s" % (tier.name, "%+d" % bias if bias else "0") in spelled
        assert "SD -3..-6" in spelled
        assert "unknown 0" in spelled


class TestChunkCount:
    """Driven by resolution rather than length: the smaller the frames, the less
    work a single encoder spreads across cores."""

    @pytest.mark.parametrize("width,height,expected", [
        (3840, 2160, 1), (2560, 1440, 2), (1920, 1080, 3),
        (1280, 720, 4), (854, 480, 6),
    ])
    def test_each_tier_at_the_reference_core_count(self, width, height,
                                                   expected):
        assert cv.chunk_count_for(width, height, 32) == expected

    @pytest.mark.parametrize("width,height,expected", [
        (2880, 2160, 1), (3840, 1600, 1), (1440, 1080, 3), (1920, 800, 3),
    ])
    def test_either_dimension_reaches_the_tier(self, width, height, expected):
        assert cv.chunk_count_for(width, height, 32) == expected

    @pytest.mark.parametrize("cores,width,height,expected", [
        (16, 1920, 1080, 2), (16, 3840, 2160, 1),
        (64, 1920, 1080, 6), (64, 3840, 2160, 2),
    ])
    def test_it_scales_linearly_with_the_machines_cores(self, cores, width,
                                                        height, expected):
        assert cv.chunk_count_for(width, height, cores) == expected

    def test_it_never_drops_below_one(self):
        assert cv.chunk_count_for(3840, 2160, 1) == 1

    def test_an_unreadable_size_takes_the_middle_rung(self):
        """Its own tier rather than a guessed number of pixels: safe in both
        directions."""
        assert cv.chunk_count_for("", "", 32) == 3

    def test_a_half_read_size_is_classified_by_the_axis_that_came_through(self):
        assert cv.chunk_count_for("", 2160, 32) == 1


class TestCroppedSize:
    """What the frame measures once its bands are off - one answer, because the
    scale filter, the quality bias and the chunk count all read it."""

    def test_no_crop_leaves_the_size_as_it_came(self):
        assert cv.cropped_size(1920, 1080, "") == (1920, 1080)

    def test_a_crop_answers_with_its_own_size(self):
        assert cv.cropped_size(1920, 1080, "1920:800:0:140") == ("1920", "800")

    @pytest.mark.parametrize("crop", ["1920:800", "1920:800:0:140:2",
                                      "1920:800:0:x", ""])
    def test_a_rectangle_that_is_not_one_changes_nothing(self, crop):
        """A malformed crop is not a smaller frame: it is no measurement at all,
        and the frame it arrived in is the one that stands."""
        assert cv.cropped_size(1920, 1080, crop) == (1920, 1080)


class TestVideoFilterArgs:
    """The ceiling only ever scales DOWN, and only when the source is really above
    it: a filter that resamples the picture is not free."""

    def test_without_a_ceiling_nothing_is_scaled(self):
        assert cv.video_filter_args(3840, 2160, "") == ""

    @pytest.mark.parametrize("width,height,expected", [
        (3840, 2160, " -vf scale=1920:1080"),
        (3840, 1600, " -vf scale=1920:800"),
        (2880, 2160, " -vf scale=1440:1080"),
    ])
    def test_a_larger_source_is_capped_with_its_aspect_kept(self, width,
                                                            height, expected):
        assert cv.video_filter_args(width, height, "1080p") == expected

    @pytest.mark.parametrize("width,height", [(1920, 1080), (1280, 720)])
    def test_a_source_at_or_below_the_ceiling_is_left_alone(self, width,
                                                            height):
        """Nothing is ever scaled UP: the pixels to fill a bigger frame do not
        exist."""
        assert cv.video_filter_args(width, height, "1080p") == ""

    def test_a_size_that_could_not_be_read_is_left_alone(self):
        """Rather than guessed at, since a wrong guess would resample the
        picture."""
        assert cv.video_filter_args("", "", "1080p") == ""

    def test_the_scaled_size_is_even_on_both_sides(self):
        """An odd size would be rejected by the 10-bit 4:2:0 pixel formats these
        profiles encode in."""
        assert cv.video_filter_args(2048, 858, "1080p") == " -vf scale=1920:804"

    def test_an_alias_names_the_same_ceiling(self):
        assert cv.video_filter_args(7680, 4320, "4k") == " -vf scale=3840:2160"

    def test_a_crop_alone_is_the_whole_chain(self):
        assert cv.video_filter_args(1920, 1080, "",
                                    "1920:800:0:140") == " -vf crop=1920:800:0:140"

    def test_the_crop_comes_before_the_scale(self):
        """The ceiling is a ceiling on the PICTURE: scaling first would spend the
        tier's pixels on black."""
        assert cv.video_filter_args(3840, 2160, "1080p", "3840:1600:0:280") == (
            " -vf crop=3840:1600:0:280,scale=1920:800")

    def test_the_ceiling_is_measured_against_what_is_left_after_the_crop(self):
        """A widescreen picture inside a taller frame is under the ceiling once
        its bands are off, and is then not resampled at all - where the same
        source uncropped would have been scaled to 1440x1080."""
        assert cv.video_filter_args(1920, 1440, "1080p", "") == (
            " -vf scale=1440:1080")
        assert cv.video_filter_args(1920, 1440, "1080p", "1920:1080:0:180") == (
            " -vf crop=1920:1080:0:180")


class TestWithChunkEnd:

    def test_a_file_without_filters_gets_a_trim_of_its_own(self):
        assert cv.with_chunk_end("-c:v libx265 -crf 24", "40.000") == (
            "-c:v libx265 -crf 24 -vf trim=end=40.000")

    def test_the_trim_goes_first_in_an_existing_chain(self):
        """One -vf only: ffmpeg keeps the last of several, which would drop the
        crop or the trim."""
        args = "-c:v libx265 -pix_fmt yuv420p10le -vf crop=1920:800:0:140"
        merged = cv.with_chunk_end(args, "40.000")
        assert merged == ("-c:v libx265 -pix_fmt yuv420p10le "
                          "-vf trim=end=40.000,crop=1920:800:0:140")
        assert merged.count("-vf") == 1

    def test_what_was_sought_ahead_of_the_cut_is_dropped_too(self):
        assert cv.with_chunk_end("-crf 24", "40.000", "15.000") == (
            "-crf 24 -vf trim=start=15.000:end=55.000,setpts=PTS-15.000/TB")
        assert cv.with_chunk_end("-crf 24", "", "15.000") == (
            "-crf 24 -vf trim=start=15.000,setpts=PTS-15.000/TB")

    def test_a_chunk_that_runs_to_the_end_is_left_alone(self):
        assert cv.with_chunk_end("-crf 24", "") == "-crf 24"


class TestEqualBoundaries:

    def test_three_chunks_are_two_equal_cuts(self):
        assert cv.equal_boundaries(120, 3) == ["40.000", "80.000"]

    def test_four_chunks_are_three(self):
        assert cv.equal_boundaries(120, 4) == ["30.000", "60.000", "90.000"]

    @pytest.mark.parametrize("count", [1, 0, -1])
    def test_one_chunk_has_no_interior_boundaries(self, count):
        assert cv.equal_boundaries(120, count) == []


class TestPixFmt:
    """10-bit for every source, SDR or HDR, because it avoids banding at no
    meaningful cost."""

    @pytest.mark.parametrize("args", ["-c:v libsvtav1 -crf 24",
                                      "-c:v libx265 -crf 20"])
    def test_a_software_encoder_takes_the_planar_format(self, args):
        assert cv.pix_fmt_for(args) == "yuv420p10le"

    @pytest.mark.parametrize("args", ["-c:v hevc_nvenc -preset p6",
                                      "-c:v h264_vaapi"])
    def test_hardware_frames_take_the_semi_planar_one(self, args):
        assert cv.pix_fmt_for(args) == "p010le"


class TestMergeParam:

    def test_it_prepends_into_an_existing_value(self):
        """Prepending rather than appending is what lets a caller inject a key the
        row also carries: duplicate keys have no defined precedence."""
        assert cv.merge_param("-c:v libx265 -x265-params profile=main10",
                              "-x265-params", "master-display=G(1,2)") == \
            "-c:v libx265 -x265-params master-display=G(1,2):profile=main10"

    def test_it_appends_the_flag_when_it_is_not_there(self):
        assert cv.merge_param("-c:v libsvtav1", "-svtav1-params",
                              "content-light=1,2") == \
            "-c:v libsvtav1 -svtav1-params content-light=1,2"


class TestNvencEngines:
    """A guess from the model, because the real count needs the Video Codec SDK -
    and always overridable with -e."""

    def test_the_5090_exposes_three(self):
        assert cv.nvenc_engines_for("NVIDIA GeForce RTX 5090") == 3

    @pytest.mark.parametrize("name", ["NVIDIA GeForce RTX 4090",
                                      "NVIDIA RTX A1000 Laptop GPU", ""])
    def test_every_other_card_defaults_to_two(self, name):
        """A safe value: an extra session on a one-engine card time-slices, it is
        not an error."""
        assert cv.nvenc_engines_for(name) == 2

    def test_nvenc_chunk_count_adapts_to_duration_and_batch(self):
        assert cv.nvenc_chunk_count(1, 1800.0) == 1
        # Regular short batch -> no chunking (parallel whole files instead).
        assert cv.nvenc_chunk_count(3, 300.0, whole_batch=True) == 1
        # Shorter files (< 20 min) stick to one chunk per engine.
        assert cv.nvenc_chunk_count(3, 600.0) == 3
        assert cv.nvenc_chunk_count(3, 1199.0) == 3
        assert cv.nvenc_chunk_count(2, 600.0) == 2
        # Longer files (20+ min) subdivide up to 3x engines so per-chunk grain
        # measurement overlaps encoding and reduces tail latency.
        assert cv.nvenc_chunk_count(3, 1200.0) == 6
        assert cv.nvenc_chunk_count(3, 1800.0) == 9
        assert cv.nvenc_chunk_count(2, 1800.0) == 6


class TestDolbyVisionArgs:
    """Mode 1 carries the source's RPU through, 0 explicitly strips it so ffmpeg's
    auto default cannot turn it on behind the script's back, and an empty mode - a
    source that is not Dolby Vision at all - must change nothing."""

    X265 = "-c:v libx265 -crf 20 -preset slow -x265-params profile=main10"
    AV1 = "-c:v libsvtav1 -crf 30 -preset 6 -svtav1-params tune=0"
    NVENC = "-c:v hevc_nvenc -preset p6 -cq 24 -profile:v main10"

    @pytest.mark.parametrize("args", [X265, AV1, NVENC])
    def test_a_non_dolby_vision_source_leaves_the_arguments_untouched(self,
                                                                      args):
        assert cv.dolby_vision_args(args, "") == args

    def test_x265_with_it_on_merges_the_VBV_settings(self):
        """x265 refuses to code an RPU without them."""
        assert cv.dolby_vision_args(self.X265, "1") == (
            "-c:v libx265 -crf 20 -preset slow -x265-params "
            "vbv-maxrate=160000:vbv-bufsize=160000:profile=main10 "
            "-dolbyvision 1")

    def test_x265_with_it_off_adds_no_VBV_settings(self):
        assert cv.dolby_vision_args(self.X265, "0") == self.X265 + \
            " -dolbyvision 0"

    @pytest.mark.parametrize("mode", ["1", "0"])
    def test_svtav1_only_gets_the_switch(self, mode):
        """It has no such requirement."""
        assert cv.dolby_vision_args(self.AV1, mode) == \
            "%s -dolbyvision %s" % (self.AV1, mode)

    @pytest.mark.parametrize("mode", ["1", "0"])
    def test_nvenc_is_untouched_either_way(self, mode):
        """It cannot code an RPU at all and has no option to set."""
        assert cv.dolby_vision_args(self.NVENC, mode) == self.NVENC


class TestVideoSourceFor:
    """The source itself, unless a dual-layer profile 7 file was normalised to 8.1
    first - in which case every video encode has to read THAT. Audio, subtitles
    and the mux never come through here: the intermediate has none of them."""

    @pytest.mark.skipif(sys.platform == "win32",
                     reason="POSIX path layout; os.path.join uses the "
                            "platform's separator")
    def test_an_ordinary_source_is_encoded_from_itself(self):
        assert cv.video_source_for("sub/film.mkv", "/lib/in") == \
            "/lib/in/sub/film.mkv"

    def test_a_normalised_source_is_encoded_from_the_prepared_file(self):
        assert cv.video_source_for("sub/film.mkv", "/lib/in",
                                   "/dev/shm/scratch/dv81.mkv") == \
            "/dev/shm/scratch/dv81.mkv"


class TestTheQualityKnob:
    """The same knob under two names: -crf for the software encoders, -cq for the
    NVENC ones. The constrained rows have neither - they target an average bitrate,
    so there is no level for -q to override."""

    @pytest.mark.parametrize("args,expected", [
        ("-c:v libsvtav1 -crf 30", "-crf"),
        ("-c:v hevc_nvenc -cq 24", "-cq"),
        ("-c:v libsvtav1 -b:v 3000k -qmin 30", ""),
    ])
    def test_the_flag_a_row_sets_its_quality_with(self, args, expected):
        assert cv.video_quality_flag(args) == expected

    def test_qmin_is_not_mistaken_for_a_quality_level(self):
        """The constrained rows use it as a floor under an average bitrate."""
        assert cv.video_quality_flag("-c:v libsvtav1 -b:v 600k -qmin 35") == ""

    @pytest.mark.parametrize("args,expected", [
        ("-c:v libsvtav1 -crf 30", 63),
        ("-c:v libx265 -crf 20", 51),
        ("-c:v hevc_nvenc -cq 24", 51),
    ])
    def test_the_top_of_each_encoders_scale(self, args, expected):
        assert cv.video_quality_max(args) == expected


class TestApplyVideoQuality:

    AV1 = "-c:v libsvtav1 -crf 30 -preset 6"
    NVENC = "-c:v hevc_nvenc -preset p7 -cq 24 -b:v 0"

    def test_a_given_level_replaces_the_rows_own(self):
        assert cv.apply_video_quality(self.AV1, 1920, 1080, given=True,
                                      quality="18") == \
            "-c:v libsvtav1 -crf 18 -preset 6"

    def test_and_is_used_for_every_file_whatever_its_tier(self):
        """-q is what turns the bias off."""
        for width, height in ((3840, 2160), (854, 480)):
            assert cv.apply_video_quality(self.AV1, width, height, given=True,
                                          quality="18") == \
                "-c:v libsvtav1 -crf 18 -preset 6"

    @pytest.mark.parametrize("width,height,expected", [
        (3840, 2160, 32), (1920, 1080, 30), (1280, 720, 28), (854, 480, 26),
    ])
    def test_without_one_the_rows_level_moves_with_the_tier(self, width,
                                                            height, expected):
        assert cv.apply_video_quality(self.AV1, width, height) == \
            "-c:v libsvtav1 -crf %d -preset 6" % expected

    def test_the_nvenc_flag_is_moved_the_same_way(self):
        assert cv.apply_video_quality(self.NVENC, 3840, 2160) == \
            "-c:v hevc_nvenc -preset p7 -cq 26 -b:v 0"

    def test_a_film_with_its_noise_left_in_is_encoded_softer(self):
        assert cv.apply_video_quality(self.AV1, 3840, 2160, softer=4) == \
            "-c:v libsvtav1 -crf 36 -preset 6"

    def test_a_level_given_by_hand_is_not_made_softer(self):
        assert "-crf 20 " in cv.apply_video_quality(
            self.AV1, 3840, 2160, given=True, quality="20", softer=4)

    def test_the_bias_is_clamped_to_the_encoders_scale(self):
        """So the clamp and the -q validation cannot disagree about what the
        encoder will accept."""
        assert cv.apply_video_quality("-c:v libx265 -crf 50", 7680, 4320) == \
            "-c:v libx265 -crf 51"
        assert cv.apply_video_quality("-c:v libx265 -crf 1", 854, 480) == \
            "-c:v libx265 -crf 0"

    def test_a_row_with_no_quality_flag_comes_back_untouched(self):
        """Safe to apply to every profile, which is what lets the validation be
        the one place a mismatch is reported."""
        row = "-c:v libsvtav1 -b:v 3000k -qmin 30"
        assert cv.apply_video_quality(row, 3840, 2160) == row

    def test_a_flag_with_no_number_is_left_exactly_as_written(self):
        """Rather than having a level invented for it."""
        row = "-c:v libsvtav1 -crf -preset 6"
        assert cv.apply_video_quality(row, 3840, 2160) == row

    def test_an_unreadable_size_leaves_the_rows_own_level(self):
        assert cv.apply_video_quality(self.AV1, "", "") == self.AV1


class TestApplyNvencTune:

    ROW = "-c:v hevc_nvenc -preset p7 -tune uhq -rc vbr"

    def test_the_wanted_tuning_leaves_the_row_alone(self):
        assert cv.apply_nvenc_tune(self.ROW, "uhq") == self.ROW

    def test_a_build_that_cannot_take_it_gets_the_fallback(self):
        assert cv.apply_nvenc_tune(self.ROW, "hq") == \
            "-c:v hevc_nvenc -preset p7 -tune hq -rc vbr"

    def test_a_row_with_no_tuning_is_untouched(self):
        """So it is safe to apply to everything, software rows included."""
        row = "-c:v libsvtav1 -crf 30"
        assert cv.apply_nvenc_tune(row, "hq") == row


class TestBuildVideoArgs:
    """The assembly: which encoder-specific parameter the HDR fragment is merged
    into, where the pixel format, the colour arguments and the scale filter land,
    and that the Dolby Vision switch is applied last.

    The three readers that would need a real file are stubbed, so what is under
    test is purely the assembly.
    """

    HDR10 = " -color_primaries bt2020 -color_trc smpte2084 -colorspace bt2020nc"
    HLG = " -color_primaries bt2020 -color_trc arib-std-b67 -colorspace bt2020nc"
    DISPLAY = ("G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)"
               "L(10000000,1) 1000,400")

    @pytest.fixture
    def build(self, monkeypatch):
        def run(base, colour="", display="", dimensions=("1920", "1080"),
                **settings):
            monkeypatch.setattr(videosource, "video_color_args",
                                lambda path: colour)
            monkeypatch.setattr(videosource, "hdr_master_display",
                                lambda path: display)
            monkeypatch.setattr(videosource, "video_dimensions",
                                lambda path: dimensions + ("", ""))
            return cv.build_video_args(base, "in.mkv", cv.Settings(**settings))
        return run

    def test_an_SDR_source_gets_the_pixel_format_and_the_colour_tags(self,
                                                                     build):
        assert build("-c:v libx265 -crf 20",
                     colour=" -color_primaries bt709 -color_trc bt709") == (
            "-c:v libx265 -crf 20 -pix_fmt yuv420p10le "
            "-color_primaries bt709 -color_trc bt709")

    def test_a_source_with_no_colour_tags_has_none_invented(self, build):
        assert build("-c:v libx265 -crf 20") == \
            "-c:v libx265 -crf 20 -pix_fmt yuv420p10le"

    def test_HDR10_into_x265_merges_the_metadata_and_the_PQ_optimisation(
            self, build):
        """hdr-opt reasons about where the PQ curve puts its steps."""
        built = build("-c:v libx265 -crf 20", colour=self.HDR10,
                      display=self.DISPLAY)
        assert built.startswith(
            "-c:v libx265 -crf 20 -x265-params hdr-opt=1:repeat-headers=1:"
            "master-display=G(8500,39850)B(6550,2300)R(35400,14600)"
            "WP(15635,16450)L(10000000,1):max-cll=1000,400 ")
        assert built.endswith("-pix_fmt yuv420p10le" + self.HDR10)

    def test_an_HLG_source_keeps_the_metadata_but_drops_the_PQ_only_switch(
            self, build):
        """BT.2100 permits an HLG stream to carry the same static metadata and
        some graders write it, so it is copied - but hdr-opt has no business on
        one."""
        built = build("-c:v libx265 -crf 20", colour=self.HLG,
                      display=self.DISPLAY)
        assert "hdr-opt" not in built
        assert "master-display=G(8500,39850)" in built

    def test_the_same_source_into_svtav1_uses_its_spelling_and_units(self, build):
        """Transfer-agnostic: there is no PQ-only switch on that side to
        withhold."""
        assert build("-c:v libsvtav1 -crf 30", colour=self.HLG,
                     display=self.DISPLAY) == (
            "-c:v libsvtav1 -crf 30 -svtav1-params mastering-display="
            "G(0.17,0.797)B(0.131,0.046)R(0.708,0.292)WP(0.3127,0.329)"
            "L(1000,0.0001):content-light=1000,400 -pix_fmt yuv420p10le"
            + self.HLG)

    @pytest.mark.parametrize("mode,switch", [
        ("1", " -dolbyvision 1"), ("0", " -dolbyvision 0"), ("", ""),
    ])
    def test_the_dolby_vision_switch_joins_the_encoder_arguments(
            self, build, mode, switch):
        """Before the pixel format and colour tags, which are appended after the
        whole encoder block."""
        assert build("-c:v libsvtav1 -crf 30", colour=" -colorspace bt2020nc",
                     dolby_vision_mode=mode) == (
            "-c:v libsvtav1 -crf 30%s -pix_fmt yuv420p10le -colorspace bt2020nc"
            % switch)

    def test_a_picture_converted_to_hdr10_is_tagged_as_what_it_becomes(
            self, build):
        """The source states no colours, or IPT; neither is true of the
        output."""
        built = build("-c:v libsvtav1 -crf 30", colour=" -colorspace ipt-c2",
                      dolby_vision_mode="0", dolby_vision_to_hdr10=True)
        assert built == (
            "-c:v libsvtav1 -crf 30 -dolbyvision 0 -pix_fmt yuv420p10le"
            + cv.HDR10_COLOR_ARGS + " -vf " + cv.DOLBY_VISION_TO_HDR10)

    def test_the_conversion_sits_between_the_crop_and_the_downscale(
            self, build):
        """Its colours are applied to the source's own pixels, not to resampled
        ones, and none are spent on the bands."""
        built = build("-c:v hevc_nvenc -cq 24", dimensions=("3840", "2160"),
                      crop="3840:1600:0:280", max_resolution="1080p",
                      dolby_vision_to_hdr10=True)
        chain = built.partition(" -vf ")[2]
        assert chain.startswith("crop=3840:1600:0:280,libplacebo=")
        assert chain.endswith(",scale=1920:800")

    def test_x265_with_HDR_and_DV_carries_all_three(self, build):
        built = build("-c:v libx265 -crf 20", colour=self.HDR10,
                      display="G(1,2)B(3,4)R(5,6)WP(7,8)L(9,10) 100,50",
                      dolby_vision_mode="1")
        assert "vbv-maxrate=160000" in built
        assert "master-display=G(1,2)" in built
        assert "-dolbyvision 1" in built

    def test_a_hardware_encoder_gets_the_hardware_pixel_format(self, build):
        assert build("-c:v hevc_nvenc -cq 24") == \
            "-c:v hevc_nvenc -cq 24 -pix_fmt p010le"

    def test_the_quality_override_is_applied_here(self, build):
        """So every caller encodes at the level the run settled on."""
        assert build("-c:v libsvtav1 -crf 30", quality_given=True,
                     quality="18") == \
            "-c:v libsvtav1 -crf 18 -pix_fmt yuv420p10le"

    def test_and_the_bias_when_there_is_none(self, build):
        assert build("-c:v libsvtav1 -crf 30",
                     dimensions=("3840", "2160")) == \
            "-c:v libsvtav1 -crf 32 -pix_fmt yuv420p10le"

    def test_the_grain_level_and_fast_decode_are_merged_for_svtav1(self,
                                                                   build):
        """The two settings the row deliberately leaves out, because they are
        decided per file and per run."""
        built = build("-c:v libsvtav1 -crf 30 -svtav1-params tune=0",
                      grain_level="12", fast_decode="2")
        assert "-svtav1-params film-grain=12:film-grain-denoise=1:" \
            "fast-decode=2:tune=0" in built

    def test_the_denoise_accompanies_the_synthesis(self, build):
        """Asking for synthesis without it would store the source's grain AND
        re-generate more on top of it."""
        built = build("-c:v libsvtav1 -crf 30", grain_level="12")
        assert "film-grain=12:film-grain-denoise=1" in built

    def test_the_gpu_filter_takes_the_denoise_off_the_encoder(self, build):
        """Asking the encoder to denoise a picture the filter has already
        taken care of would spend the CPU time the filter is there to save."""
        built = build("-c:v libsvtav1 -crf 30", grain_level="12",
                      scrub_binary="/bin/scrub")
        assert "film-grain=12" in built
        assert "film-grain-denoise" not in built

    def test_dolby_vision_rpu_keeps_the_encoder_denoise(self, build):
        """Carrying a Dolby Vision RPU skips the GPU scrub pipe so per-frame
        RPU side data reaches libsvtav1, and the encoder denoises in-process."""
        built = build("-c:v libsvtav1 -crf 30", grain_level="12",
                      scrub_binary="/bin/scrub", dolby_vision_mode="1")
        assert "film-grain=12:film-grain-denoise=1" in built

    def test_svt_av1_essential_strips_qm_min_zero_and_keeps_other_qm_min(
            self, build):
        built = build(self.ROW, svt_av1_essential=True)
        assert "qm-min" not in built
        assert "tune=0:enable-qm=1:qm-max=15" in built
        anim = build("-c:v libsvtav1 -crf 30 -svtav1-params tune=0:qm-min=8",
                     svt_av1_essential=True)
        assert "qm-min=8" in anim

    def test_svt_av1_essential_low_memory_gated_by_available_ram(
            self, build, monkeypatch):
        # 4K (1 worker on 32 cores) needs ~18 GiB: tight on 16 GiB, fine on 32 GiB.
        monkeypatch.setattr(cv.hostmem, "available_ram_bytes",
                            lambda: 16 * 1024 ** 3)
        tight = build(self.ROW, dimensions=("3840", "2160"),
                      svt_av1_essential=True, cores=32)
        assert "low-memory=1" in tight

        monkeypatch.setattr(cv.hostmem, "available_ram_bytes",
                            lambda: 32 * 1024 ** 3)
        plenty = build(self.ROW, dimensions=("3840", "2160"),
                       svt_av1_essential=True, cores=32)
        assert "low-memory=1" not in plenty

        # 64 cores runs 2 x 4K workers (~36 GiB): tight on 32 GiB.
        two_workers = build(self.ROW, dimensions=("3840", "2160"),
                            svt_av1_essential=True, cores=64)
        assert "low-memory=1" in two_workers

        # Unreadable RAM probe (0) must never force low-memory=1.
        monkeypatch.setattr(cv.hostmem, "available_ram_bytes", lambda: 0)
        unknown = build(self.ROW, dimensions=("3840", "2160"),
                        svt_av1_essential=True, cores=32)
        assert "low-memory=1" not in unknown

        # Never emitted on mainline or SVT-AV1-HDR.
        monkeypatch.setattr(cv.hostmem, "available_ram_bytes",
                            lambda: 8 * 1024 ** 3)
        assert "low-memory=1" not in build(self.ROW, dimensions=("3840", "2160"),
                                           svt_av1_hdr=True, cores=32)

    def test_svt_av1_essential_disables_luminance_qp_bias_on_hdr_only(
            self, build):
        pq = build(self.ROW, colour=self.HDR10, svt_av1_essential=True)
        hlg = build(self.ROW, colour=self.HLG, svt_av1_essential=True)
        sdr = build(self.ROW, colour=" -color_primaries bt709 -color_trc bt709",
                    svt_av1_essential=True)
        assert "luminance-qp-bias=0" in pq
        assert "luminance-qp-bias=0" in hlg
        assert "luminance-qp-bias=0" not in sdr

    def test_neither_is_merged_for_an_encoder_that_has_no_such_knob(self,
                                                                    build):
        built = build("-c:v hevc_nvenc -cq 24", grain_level="12",
                      fast_decode="2")
        assert "film-grain" not in built and "fast-decode" not in built

    ROW = ("-c:v libsvtav1 -crf 30 -svtav1-params tune=0:enable-qm=1:"
           "qm-min=0:qm-max=15")

    def test_svt_av1_hdr_keeps_its_own_quantisation_matrix_floor(self, build):
        built = build(self.ROW, svt_av1_hdr=True)
        assert "qm-min" not in built
        assert "tune=0:enable-qm=1:qm-max=15" in built

    def test_mainline_gets_the_row_as_written(self, build):
        """No SVT-AV1-HDR build: the status quo, key for key."""
        assert "qm-min=0" in build(self.ROW)

    @pytest.mark.parametrize("fork", ["svt_av1_hdr", "svt_av1_essential"])
    def test_a_fork_is_not_asked_to_keep_the_grain_its_own_way(self, build,
                                                               fork):
        built = build(self.ROW, grain_level="12", **{fork: True})
        assert "film-grain=12:film-grain-denoise=1" in built
        assert "tune=0" in built and "distortion-bias" not in built

    def test_neither_touches_an_encoder_that_is_not_svtav1(self, build):
        assert build("-c:v libx265 -crf 20", svt_av1_hdr=True) == \
            "-c:v libx265 -crf 20 -pix_fmt yuv420p10le"

    def test_the_downscale_filter_is_appended_last(self, build):
        assert build("-c:v libsvtav1 -crf 30", dimensions=("3840", "2160"),
                     max_resolution="1080p").endswith(" -vf scale=1920:1080")

    def test_the_bias_follows_the_ENCODED_size_not_the_source(self, build):
        """With -r in play those differ, and it is the encoded frame that decides
        whether a level is generous or mean."""
        built = build("-c:v libsvtav1 -crf 30", dimensions=("3840", "2160"),
                      max_resolution="1080p")
        assert built.startswith("-c:v libsvtav1 -crf 30 ")


    def test_an_upscaled_file_has_no_scale_or_crop_left_for_ffmpeg(self,
                                                                    build):
        """The upscaler crops and sizes the frames itself; what is left is the
        new picture's signalling, stamped onto the frames as well."""
        built = build("-c:v libx265 -crf 20", dimensions=("720", "480"),
                      colour=" -colorspace smpte170m", max_resolution="720p",
                      crop="720:360:0:60", upscale_size="1920x1080")
        assert "scale=" not in built and "crop=" not in built
        assert built == (
            "-c:v libx265 -crf 20 -pix_fmt yuv420p10le -color_primaries bt709 "
            "-color_trc bt709 -colorspace bt709 -color_range tv -vf setparams="
            "color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv")

    def test_and_is_biased_as_the_tier_it_is_enlarged_to(self, build):
        """An SD source coded at 1080p is a 1080p encode: no SD bias."""
        assert "-crf 26 " in build("-c:v libsvtav1 -crf 26",
                                   dimensions=("720", "480"),
                                   upscale_size="1920x1080")
        assert "-crf 22 " in build("-c:v libsvtav1 -crf 26",
                                   dimensions=("720", "480"))


class TestUpscaledColour:
    """The upscaler hands its frames over in the 709 matrix at limited range,
    whatever the source was in."""

    def test_the_matrix_and_range_are_stated_the_rest_kept(self):
        assert videosource.upscaled_color_args(
            " -color_primaries smpte170m -color_trc smpte170m "
            "-colorspace smpte170m -color_range pc") == (
            " -color_primaries smpte170m -color_trc smpte170m "
            "-colorspace bt709 -color_range tv")

    def test_a_source_that_named_nothing_gets_709_throughout(self):
        assert videosource.upscaled_color_args("") == (
            " -color_primaries bt709 -color_trc bt709 -colorspace bt709 "
            "-color_range tv")

    def test_the_filter_carries_the_same_values_in_its_own_spelling(self):
        assert videosource.color_setparams(
            " -color_primaries bt470bg -color_trc bt709 -colorspace bt709 "
            "-color_range tv") == ("setparams=color_primaries=bt470bg:"
                                   "color_trc=bt709:colorspace=bt709:range=tv")


class TestTheFields:
    """The warning goes by the majority; an upscale needs nearly all of it."""

    @pytest.mark.parametrize("counts,verdict", [
        ((0, 0, 500), "progressive"), ((300, 0, 200), "interlaced"),
        ((0, 250, 250), "unknown"), ((0, 0, 0), "unknown"), (None, "unknown"),
    ])
    def test_the_verdict_is_the_majority_of_the_classified(self, counts,
                                                           verdict):
        assert videosource.interlace_verdict_of(counts) == verdict

    def test_a_clean_progressive_source_may_be_upscaled(self):
        assert videosource.upscale_blocked_by_fields((0, 0, 500)) == ""
        assert videosource.upscale_blocked_by_fields((10, 5, 485)) == ""

    def test_a_telecined_one_is_not_though_the_majority_says_progressive(self):
        """Two woven frames in every five: 40%, and a progressive verdict."""
        counts = (200, 0, 300)
        assert videosource.interlace_verdict_of(counts) == "progressive"
        assert ("40% of its measured frames"
                in videosource.upscale_blocked_by_fields(counts))

    @pytest.mark.parametrize("counts", [None, (0, 0, 0)])
    def test_nor_one_whose_fields_could_not_be_measured(self, counts):
        assert videosource.upscale_blocked_by_fields(counts) == (
            "its fields could not be measured")


class TestTheVideoOnlyFailsafe:
    """The intermediate is kept under the source's name plus a marker, and only
    when the video pass really produced a COMPLETE encode."""

    def test_the_path_is_marked_and_forced_to_matroska(self):
        assert cv.video_only_path_for("A Movie.mp4", "/out") == \
            "/out/A Movie (video only).mkv"

    def test_it_keeps_the_sources_sub_folder(self):
        assert cv.video_only_path_for("sub/A Movie.mkv", "/out") == \
            "/out/sub/A Movie (video only).mkv"


class TestVideoIntermediateComplete:
    """A missing, empty or short video.mkv means the video pass itself failed - a
    chunk that died leaves a short re-join, and half a video is not worth
    keeping."""

    @pytest.fixture
    def probe(self, tmp_path, monkeypatch):
        def run(duration, content="x"):
            if content is not None:
                (tmp_path / "video.mkv").write_text(content)
            monkeypatch.setattr(videosource, "_probe",
                                lambda argv: str(duration))
            return cv.video_intermediate_complete(str(tmp_path), 100)
        return run

    def test_a_missing_intermediate_is_not_complete(self, tmp_path,
                                                    monkeypatch):
        monkeypatch.setattr(videosource, "_probe", lambda argv: "100")
        assert cv.video_intermediate_complete(str(tmp_path), 100) is False

    def test_an_empty_one_is_not_either(self, probe):
        """Caught before probing."""
        assert probe(100, content="") is False

    @pytest.mark.parametrize("duration", [100, 101, 99.5, 99])
    def test_as_long_or_longer_is_complete(self, probe, duration):
        """The one-second tolerance absorbs the rounding between a container's
        duration and the sum of the chunks."""
        assert probe(duration) is True

    @pytest.mark.parametrize("duration", [98.9, 50, 0])
    def test_more_than_a_second_short_is_not(self, probe, duration):
        assert probe(duration) is False


class TestTheAudioTracks:
    """What each track is encoded with: a track wider than -d is downmixed,
    and is then priced as what it has become. The shared layout decision
    settles the count the encode carries, and the track is priced at that."""

    def _args(self, channels, profile="opus", custom="", downmix="stereo",
              layout=""):
        return cv.audio_track_args(channels, cv.Settings(
            audio_profile=profile, custom_audio_bitrate=custom,
            downmix=downmix), layout)

    @pytest.mark.parametrize("channels", ["6", "8"])
    def test_a_surround_track_is_downmixed_to_stereo(self, channels):
        args, bitrate = self._args(channels)
        assert args == "-ac 2 -c:a libopus"
        # And priced as stereo, not as the surround track it was.
        assert bitrate == "120"

    @pytest.mark.parametrize("channels, bitrate", [
        ("5", "220"), ("6", "250"), ("7", "285"), ("8", "320")])
    def test_surround_keeps_the_count_and_prices_it_as_it_comes_out(
            self, channels, bitrate):
        args, found = self._args(channels, downmix="7.1")
        assert args == "-ac %s -c:a libopus" % channels
        assert found == bitrate

    @pytest.mark.parametrize("channels, layout, named, bitrate", [
        ("3", "3.0", "3.0", "150"), ("4", "quad", "quad", "185"),
        ("4", "quad(side)", "quad", "185")])
    def test_surround_names_a_layout_libopus_takes_another_shape(
            self, channels, layout, named, bitrate):
        args, found = self._args(channels, downmix="7.1", layout=layout)
        assert args == "-channel_layout %s -c:a libopus" % named
        assert found == bitrate

    @pytest.mark.parametrize("channels, layout", [
        ("3", "unknown"), ("4", "")])
    def test_a_layout_without_a_name_is_still_downmixed(
            self, channels, layout):
        args, found = self._args(channels, downmix="7.1", layout=layout)
        assert args == "-ac 2 -c:a libopus"
        assert found == "120"

    @pytest.mark.parametrize("channels, layout, bitrate", [
        ("2", "stereo", "100"), ("6", "5.1", "100"), ("1", "mono", "100")])
    def test_mono_changes_every_track(self, channels, layout, bitrate):
        args, found = self._args(channels, downmix="mono", layout=layout)
        assert args == ("-c:a libopus" if channels == "1"
                        else "-ac 1 -c:a libopus")
        assert found == bitrate

    def test_a_track_wider_than_the_ceiling_is_folded_to_it(self):
        args, found = self._args("8", downmix="5.1", layout="7.1")
        assert args == "-ac 6 -c:a libopus"
        assert found == "250"

    @pytest.mark.parametrize("channels", ["9", "12"])
    def test_surround_folds_a_wider_source_down_to_seven_one(self, channels):
        """Past eight channels Opus has no layout to offer at all."""
        args, found = self._args(channels, downmix="7.1")
        assert args == "-ac 8 -c:a libopus"
        assert found == "320"

    @pytest.mark.parametrize("channels,bitrate", [("2", "120"), ("1", "100")])
    def test_stereo_and_mono_keep_their_channels_and_their_own_bitrate(
            self, channels, bitrate):
        args, found = self._args(channels)
        assert "-ac " not in args
        assert found == bitrate

    def test_an_unreadable_channel_count_is_not_downmixed(self):
        """Left as it is rather than guessed at, and priced from the stereo
        fallback the lookup already had."""
        args, bitrate = self._args("N/A")
        assert "-ac " not in args
        assert bitrate == "120"

    def test_a_pinned_bitrate_still_downmixes(self):
        """-b says nothing about channels, and the downmix is what makes the
        encode possible at all."""
        args, bitrate = self._args("6", profile="opusCustom", custom="96")
        assert args == "-ac 2 -c:a libopus"
        assert bitrate == "96"

    def test_the_passthrough_profile_copies_rather_than_encoding(self):
        """Which is what makes the run skip the audio pass entirely."""
        args, _bitrate = self._args("6", profile="passthrough")
        assert "-c:a copy" in args

    @pytest.mark.parametrize("channels,bitrate", [("2", "120"), ("1", "100")])
    def test_surround_leaves_stereo_and_mono_alone(self, channels, bitrate):
        """Nothing is ever widened, so -d has nothing to do for them."""
        args, found = self._args(channels, downmix="7.1")
        assert "-ac " not in args
        assert found == bitrate

    def test_surround_leaves_an_unreadable_count_alone(self):
        args, bitrate = self._args("N/A", downmix="7.1")
        assert "-ac " not in args
        assert bitrate == "120"

    def test_a_pinned_bitrate_still_keeps_the_channels(self):
        """-b says nothing about channels, and -d's decision stands on its own."""
        args, bitrate = self._args("6", profile="opusCustom", custom="96",
                                   downmix="7.1")
        assert args == "-ac 6 -c:a libopus"
        assert bitrate == "96"


class TestTheAudioPass:
    """The per-track processes of the audio pass: what the probe is asked, and
    the ffmpeg each track is given - the seam between the shared layout
    decision and the encode."""

    def _runs(self, downmix, probed, monkeypatch):
        """ONE file's audio pass, the probe and the processes stubbed,
        handing back the probe's argv and each track's (bitrate, track args)."""
        import multiprocessing

        settings = cv.Settings(input_dir="/in", downmix=downmix)
        asked = []
        tracks = []

        def prober(argv):
            asked.append(argv)
            return probed

        class _Process:
            def __init__(self, target, args):
                self._target = target
                self._args = args
                self.exitcode = 0

            def start(self):
                tracks.append(self._args)

            def join(self):
                pass

        monkeypatch.setattr(videosource, "_probe", prober)
        monkeypatch.setattr(multiprocessing, "Process", _Process)
        encode.encode_audio_all("film.mkv", "/chunks", settings)
        return asked, tracks

    @pytest.mark.parametrize("probed, expected", [
        ("6,5.1(side)", ("250", "-ac 6 -c:a libopus")),
        ("3,3.0", ("150", "-channel_layout 3.0 -c:a libopus")),
        ("3,2.1", ("250", "-af pan=5.1|FL=FL|FR=FR|LFE=LFE -c:a libopus")),
        ("9,unknown", ("320", "-ac 8 -c:a libopus")),
        ("2,stereo", ("120", "-c:a libopus"))])
    def test_surround_gives_each_track_its_own_call(self, monkeypatch,
                                                    probed, expected):
        _asked, tracks = self._runs("7.1", probed, monkeypatch)
        assert len(tracks) == 1
        _source, index, bitrate, track_args, _out, _label = tracks[0]
        assert index == "0"
        assert (bitrate, track_args) == expected

    def test_a_track_listed_under_its_program_too_is_one_track(self,
                                                               monkeypatch):
        """What ffprobe 8.0 prints for a transport stream."""
        _asked, tracks = self._runs("stereo", "2\n1\n\n2\n1\n", monkeypatch)
        assert [track[1] for track in tracks] == ["0", "1"]

    @pytest.mark.parametrize("probed, expected", [
        ("6", ("120", "-ac 2 -c:a libopus")),
        ("1", ("100", "-c:a libopus"))])
    def test_without_surround_the_pass_is_what_it_was(self, monkeypatch,
                                                      probed, expected):
        _asked, tracks = self._runs("stereo", probed, monkeypatch)
        assert len(tracks) == 1
        _source, index, bitrate, track_args, _out, _label = tracks[0]
        assert index == "0"
        assert (bitrate, track_args) == expected

    def test_the_probe_asks_for_the_layout_only_when_its_needed(
            self, monkeypatch):
        asked, _ = self._runs("7.1", "6,5.1", monkeypatch)
        assert asked[0][asked[0].index("-show_entries") + 1] == \
            "stream=channels,channel_layout"
        asked, _ = self._runs("stereo", "6", monkeypatch)
        assert asked[0][asked[0].index("-show_entries") + 1] == \
            "stream=channels"

    def test_the_track_argv_is_the_fixed_prefix_around_the_track_args(
            self, monkeypatch):
        """What -d moves is the middle of the argv - the channel flags and the
        rate - and the map and the mux around them stay where they were."""
        asked = []

        def tool(argv, label):
            asked.append(argv)
            return toolcapture.ToolRun(argv, 0, toolcapture.ToolOutput())

        monkeypatch.setattr(encode.toolcapture, "run", tool)
        monkeypatch.setattr(encode.safety, "trap_worker_abort", lambda: None)
        with pytest.raises(SystemExit):
            encode._encode_audio_track("/in/film.mkv", "0", "250",
                                       "-ac 6 -c:a libopus",
                                       "/chunks/audio00.mka")
        assert len(asked) == 1
        argv = asked[0]
        assert argv[0] == "ffmpeg"
        assert argv[argv.index("-map") + 1:] == [
            "0:a:0", "-vn", "-sn", "-ac", "6", "-c:a", "libopus", "-b:a",
            "250k", "-f", "matroska", "/chunks/audio00.mka"]


class TestWarnSourceGeometry:
    """Detected and reported, never corrected: deinterlacing picks a field order,
    a cadence and an output frame rate, un-squeezing picks a target pixel grid,
    and each is a judgement some material defeats and nothing can undo."""

    def _lines(self, verdict, sar):
        found = []
        cv.warn_source_geometry("a.mkv", verdict, sar, log=found.append)
        return found

    def test_an_interlaced_source_is_warned_about(self):
        assert any("is interlaced" in line
                   for line in self._lines("interlaced", "1:1"))

    @pytest.mark.parametrize("verdict", ["", "unknown", "N/A", "progressive"])
    def test_everything_else_is_not(self, verdict):
        assert not any("interlaced" in line
                       for line in self._lines(verdict, "1:1"))

    def test_a_non_square_pixel_aspect_is_warned_about(self):
        assert any("non-square pixels" in line
                   for line in self._lines("progressive", "16:15"))

    @pytest.mark.parametrize("sar", ["", "unknown", "N/A", "0:1", "1:1"])
    def test_a_square_or_unrecorded_one_is_not(self, sar):
        """0:1 is ffprobe for "no pixel aspect recorded", which is not the same
        claim as a non-square one."""
        assert not any("non-square" in line
                       for line in self._lines("progressive", sar))

    def test_a_source_that_is_both_gets_both(self):
        assert len(self._lines("interlaced", "16:15")) == 2


class TestConversionWorthwhile:
    """The three steps a file has to get past, on canned measurements. The MODEL
    is the bitrate library's and is tested there; what is asserted here is the
    DECISION taken with it - which sources are skipped, which are converted, and
    that each answer says what it was judged on."""

    @pytest.fixture
    def decide(self, monkeypatch):
        def run(stats, width=1920, height=1080, enc_width=1920,
                enc_height=1080, grain="0", saving="50", grain_level="0"):
            monkeypatch.setattr(cv.videobitrate, "video_bitrate_stats",
                                lambda path: stats)
            lines = []
            settings = cv.Settings(input_dir="/in", encoder="libsvtav1",
                                   hardware_encode=False,
                                   grain_level=grain_level,
                                   required_saving=saving)
            verdict = cv.conversion_worthwhile(
                "a.mkv", width, height, enc_width, enc_height, grain,
                settings, log=lines.append)
            return verdict, "\n".join(lines)
        return run

    def test_a_starved_source_is_skipped(self, decide):
        """It cannot be improved by encoding it again, only degraded a generation
        further."""
        worth, why = decide("h264 24 3000 stated")
        assert worth is False
        assert "is already starved - about 5000 kbit/s would be adequate" in why

    def test_an_adequate_source_with_no_room_to_save_is_skipped_too(self,
                                                                    decide):
        """Adequate is not enough on its own: the question is whether the OUTPUT
        would still be adequate on what is left after the saving."""
        worth, why = decide("h264 24 5500 stated")
        assert worth is False
        assert "only 2750 would be left after saving 50%" in why

    def test_the_same_source_converts_when_less_is_demanded(self, decide):
        """Which is the whole point of the number being an option rather than a
        constant."""
        worth, _why = decide("h264 24 5500 stated", saving="30")
        assert worth is True

    def test_a_generous_source_is_converted(self, decide):
        worth, why = decide("h264 24 12000 stated")
        assert worth is True
        assert "so 50% can be saved and it stays adequate" in why

    def test_the_output_is_judged_at_the_size_it_is_ENCODED_at(self, decide):
        """So a 4K source with nothing to give at 4K may still be worth
        converting to 1080p."""
        assert decide("h264 24 15500 stated", width=3840, height=2160,
                      enc_width=3840, enc_height=2160)[0] is False
        assert decide("h264 24 15500 stated", width=3840, height=2160,
                      enc_width=1920, enc_height=1080)[0] is True

    def test_grain_cuts_both_ways(self, decide):
        """Coded, it is noise that costs the new codec nearly as much as it cost
        the old one; synthesised, it is denoised out and the output needs far
        less."""
        assert decide("h264 24 9000 stated", grain="40")[0] is False
        assert decide("h264 24 9000 stated", grain="40",
                      grain_level="12")[0] is True

    def test_an_unreadable_measurement_converts_anyway_and_says_so(self,
                                                                   decide):
        """The test exists to avoid pointless work, and refusing a file over a
        missing measurement would lose a conversion that may well be worth
        doing."""
        worth, why = decide("h264 24  ")
        assert worth is True
        assert "could not measure the source video bitrate" in why

    def test_an_unreadable_frame_size_converts_anyway(self, decide):
        assert decide("h264 24 6000 stated", width="", height="",
                      enc_width="", enc_height="")[0] is True


class TestSvtBuildRank:
    """The SVT-AV1 build taken for HDR and for SDR sources, and the grain
    settled on each."""

    def _rank(self, hdr, builds):
        from medialib.cli import convert_video_probes as probes
        rank = probes.SvtBuildRank(hdr)
        for binary, facts in builds.items():
            rank.seen[binary] = probes.SvtBuildFacts(*facts)
        return rank

    @pytest.mark.parametrize("hdr,order", [
        (True, ["hdr", "mainline", "essential"]),
        (False, ["essential", "mainline", "hdr"]),
    ])
    def test_the_fork_made_for_the_source_comes_first(self, hdr, order):
        """Whatever its release: the best one here is the oldest."""
        builds = {"/bin/" + kind: (kind, (4, 3 + place, 0))
                  for place, kind in enumerate(order)}
        rank = self._rank(hdr, builds)
        assert sorted(builds, key=rank, reverse=True) == [
            "/bin/" + kind for kind in order]
        note = rank.note("/bin/" + order[0])
        assert "best one here for %s sources" % ("HDR" if hdr else "SDR") in note
        # The choice says nothing of the builds it beat; those are what -v
        # adds, from passed_over.
        assert "/bin/" not in note
        passed = rank.passed_over("/bin/" + order[0])
        assert "mainline 4.4.0 in /bin/mainline" in passed
        assert "/bin/" + order[0] not in passed

    def test_a_build_without_rivals_needs_no_reason(self):
        rank = self._rank(False, {"/bin/a": ("hdr", (4, 3, 1))})
        assert rank.note("/bin/a") == ""
        assert rank.passed_over("/bin/a") == ""

    def test_settle_grain(self):
        from medialib.cli import convert_video_startup as startup
        settings = cv.Settings(encoder="libsvtav1", video_profile="av1BluRay")
        assert startup._settle_grain(settings, "") == ("0", True)
        assert startup._settle_grain(settings, "0") == ("0", True)
        assert startup._settle_grain(settings, "scrub") == ("0", True)
        assert startup._settle_grain(settings, "off") == ("0", False)
        assert startup._settle_grain(settings, "15") == ("15", False)
        # -g film measures as 0 asks, and says so of the whole film: the flag
        # is settled afresh by every call, whatever came before it.
        assert startup._settle_grain(settings, "film") == ("0", True)
        assert settings.grain_whole_film
        startup._settle_grain(settings, "0")
        assert not settings.grain_whole_film
        settings.video_profile = "av1Animation"
        assert startup._settle_grain(settings, "") == ("0", False)
        assert startup._settle_grain(settings, "0") == ("0", True)
        assert startup._settle_grain(settings, "scrub") == ("0", True)
        assert startup._settle_grain(settings, "film") == ("0", True)
        settings.encoder = "libx265"
        assert startup._settle_grain(settings, "0") == ("0", False)

    def test_nvenc_defaults_to_scrub(self):
        from medialib.cli import convert_video_startup as startup
        settings = cv.Settings(encoder="av1_nvenc", video_profile="av1Nvenc")
        assert startup._settle_grain(settings, "") == ("0", True)
        assert startup._settle_grain(settings, "off") == ("0", False)
        assert startup._settle_grain(settings, "0") == ("0", True)
        assert startup._settle_grain(settings, "scrub") == ("0", True)
        assert startup._settle_grain(settings, "film") == ("0", True)

    def test_nvenc_default_scrub_falls_back_without_nvcc_but_explicit_refuses(
            self, monkeypatch):
        from medialib.cli import convert_video_startup as startup
        said = []
        monkeypatch.setattr(startup, "log", lambda line: said.append(line))
        monkeypatch.setattr(startup, "_decode_accel", lambda: ("", "software"))
        monkeypatch.setattr(startup, "_gpu_name", lambda: "RTX 4090")
        monkeypatch.setattr(startup.probes, "nvenc_works", lambda _e: True)
        monkeypatch.setattr(startup.probes, "nvenc_tune_works",
                            lambda _e, _t: True)
        monkeypatch.setattr(startup.probes, "encoder_takes_master_display",
                            lambda _e: True)
        monkeypatch.setattr(startup.probes, "encoder_takes_dolby_vision",
                            lambda _e: False)

        # Default (no -g) settles grainscrub when available.
        monkeypatch.setattr(startup.grainscrub, "settle", lambda: "/bin/scrub")
        settings = cv.Settings(encoder="av1_nvenc", video_profile="av1Nvenc",
                               grain_option="")
        startup._detect_hardware(settings, "")
        assert settings.scrub_binary == "/bin/scrub"

        # hevcNvenc never touches grainscrub.
        hevc = cv.Settings(encoder="hevc_nvenc", video_profile="hevcNvenc",
                           grain_option="")
        startup._detect_hardware(hevc, "")
        assert not hevc.scrub_binary

        # Without nvcc: default falls back cleanly; explicit -g scrub refuses.
        def no_nvcc():
            raise startup.grainscrub.Unavailable("no nvcc")
        monkeypatch.setattr(startup.grainscrub, "settle", no_nvcc)
        said.clear()
        fallback = cv.Settings(encoder="av1_nvenc", video_profile="av1Nvenc",
                               grain_option="")
        startup._detect_hardware(fallback, "")
        assert not fallback.scrub_binary
        assert any("without scrubbing" in line for line in said)

        explicit = cv.Settings(encoder="av1_nvenc", video_profile="av1Nvenc",
                               grain_option="scrub")
        with pytest.raises(SystemExit):
            startup._detect_hardware(explicit, "")

    @pytest.mark.parametrize("profile, grain, refused", [
        ("av1Nvenc", "", ""), ("av1Nvenc", "0", ""), ("av1Nvenc", "scrub", ""),
        ("av1Nvenc", "off", ""), ("av1Nvenc", "film", ""),
        ("av1Nvenc", "12", "takes -g 0, scrub, film or off"),
        ("av1BluRay", "scrub", ""), ("av1BluRay", "film", ""),
        ("hevcNvenc", "0", "only applies to the AV1 profiles"),
    ])
    def test_which_grain_a_profile_takes(self, profile, grain, refused):
        from medialib.cli import convert_video_startup as startup
        said = startup._validate(cv.Settings(video_profile=profile),
                                 cv.profile_args(cv.video_profiles(), profile), grain, "")
        assert refused in said and bool(said) == bool(refused)

    def test_only_what_is_to_be_taken_out_is_measured_ahead(self):
        nvenc = {"encoder": "av1_nvenc", "grain_probe_wanted": True}
        assert not cv.measures_noise(cv.Settings(**nvenc))
        scrub = cv.Settings(**nvenc, scrub_binary="/bin/scrub")
        assert cv.measures_noise(scrub)
        assert not cv.scrubs_grain(scrub)
        scrub.grain_level = "12"
        assert cv.scrubs_grain(scrub)
        scrub.dolby_vision_mode = "0"
        assert cv.scrubs_grain(scrub)
        scrub.dolby_vision_mode = "1"
        assert not cv.scrubs_grain(scrub)
        scrub.dolby_vision_mode = ""
        scrub.upscale_size = "1920x1080"
        assert not cv.scrubs_grain(scrub)

    def test_grain_work_is_only_pursued_where_there_is_some(self):
        from medialib.cli import convert_video_startup as startup
        settings = cv.Settings(encoder="libsvtav1", video_profile="av1BluRay")
        assert startup._grain_work_possible(settings)
        settings.grain_option = "off"
        assert not startup._grain_work_possible(settings)
        settings.grain_option = ""
        settings.video_profile = "av1Animation"
        assert not startup._grain_work_possible(settings)
        settings.video_profile = "av1BluRay"
        settings.grain_option = "12"
        assert startup._grain_work_possible(settings)

    def test_the_software_scrub_is_proven_on_the_card_or_not_used(
            self, monkeypatch):
        from medialib.cli import convert_video_startup as startup
        from medialib.lib import gpu
        said = []
        monkeypatch.setattr(startup, "log", lambda line: said.append(line))
        settings = cv.Settings(encoder="libsvtav1", video_profile="av1BluRay")

        monkeypatch.setattr(gpu, "card_mib", lambda: None)
        startup._settle_software_scrub(settings)
        assert not settings.scrub_binary
        assert len(said) == 1 and "no NVIDIA card" in said[0]

        said.clear()
        monkeypatch.setattr(gpu, "card_mib", lambda: 8192)

        def no_toolkit():
            raise startup.grainscrub.Unavailable("nvcc is nowhere")
        monkeypatch.setattr(startup.grainscrub, "settle", no_toolkit)
        startup._settle_software_scrub(settings)
        assert not settings.scrub_binary
        assert len(said) == 1 and "nvcc is nowhere" in said[0]

        made = []
        said.clear()
        monkeypatch.setattr(startup.grainscrub, "settle", lambda: "/bin/scrub")
        monkeypatch.setattr(startup.grainscrub, "works",
                            lambda binary: made.append(binary))
        startup._settle_software_scrub(settings)
        assert settings.scrub_binary == "/bin/scrub"
        assert made == ["/bin/scrub"]
        assert said == []

    def test_the_filters_come_out_of_the_arguments(self):
        assert cv.without_filters("-c:v x -vf crop=1:2,scale=3:4 -cq 5") == (
            "crop=1:2,scale=3:4", "-c:v x -cq 5")
        assert cv.without_filters("-c:v x -vf crop=1:2") == ("crop=1:2", "-c:v x")
        assert cv.without_filters("-c:v x") == ("", "-c:v x")

    BUILDS = {
        "/bin/mainline": ("mainline", (4, 3, 1)),
        "/bin/hdr": ("hdr", (4, 3, 1)),
        "/bin/essential": ("essential", (4, 3, 1)),
    }

    def _facts(self, builds):
        from medialib.cli import convert_video_probes as probes
        return {binary: probes.SvtBuildFacts(*facts)
                for binary, facts in builds.items()}

    def test_each_file_gets_the_build_for_it(self):
        from medialib.cli import convert_video_probes as probes
        builds = self._facts(self.BUILDS)
        assert probes.svt_build_for_file(builds, True) == "/bin/hdr"
        assert probes.svt_build_for_file(builds, False) == "/bin/essential"

    def test_the_newer_release_of_one_kind_is_taken(self):
        from medialib.cli import convert_video_probes as probes
        same = self._facts({"/a/ffmpeg": ("essential", (4, 3, 0)),
                            "/b/ffmpeg": ("essential", (4, 3, 1))})
        assert probes.svt_build_for_file(same, False) == "/b/ffmpeg"

    @pytest.mark.parametrize("transfer,hdr", [
        ("smpte2084", True), ("arib-std-b67", True), ("bt709", False),
        ("", False)])
    def test_pq_and_hlg_are_hdr(self, monkeypatch, transfer, hdr):
        from medialib.cli import convert_video_probes as probes
        monkeypatch.setattr(probes.videosource, "encoded_transfer",
                            lambda path: transfer)
        assert probes.is_hdr("a.mkv") is hdr

    def test_a_tie_goes_to_the_earlier_rung(self):
        from medialib.cli import convert_video_probes as probes
        builds = self._facts({"/a/ffmpeg": ("hdr", (4, 3, 1)),
                              "/b/ffmpeg": ("hdr", (4, 3, 1))})
        assert probes.svt_build_for_file(builds, True) == "/a/ffmpeg"

    def test_svt_fork_pins_the_kind(self):
        from medialib.cli import convert_video_probes as probes
        builds = self._facts(self.BUILDS)
        assert probes.svt_build_for_file(
            builds, True, "essential") == "/bin/essential"
        assert probes.svt_build_for_file(
            builds, False, "hdr") == "/bin/hdr"
        assert probes.svt_build_for_file(
            self._facts({"/bin/hdr": ("hdr", (4, 3, 1))}),
            False, "essential") == ""
        rank = probes.SvtBuildRank(False, "hdr")
        for binary, facts in builds.items():
            rank.seen[binary] = facts
        assert rank("/bin/essential") is False
        assert rank("/bin/hdr")
        assert "-F hdr" in rank.note("/bin/hdr")

    @pytest.mark.parametrize("kind", ["mainline", "hdr", "essential"])
    def test_the_grain_is_measured_on_every_build(self, kind):
        from medialib.cli import convert_video_probes as probes
        from medialib.cli import convert_video_startup as startup
        settings = cv.Settings(encoder="libsvtav1", video_profile="av1BluRay")
        startup.apply_svt_build(settings, probes.SvtBuildFacts(kind, (4, 3, 1)))
        assert settings.grain_probe_wanted
        assert settings.svt_av1_hdr is (kind == "hdr")
        assert settings.svt_av1_essential is (kind == "essential")

    def test_the_video_encode_runs_the_files_own_build(self):
        assert cv.video_ffmpeg(cv.Settings()) == "ffmpeg"
        assert cv.video_ffmpeg(cv.Settings(svt_ffmpeg="/opt/x/ffmpeg")) \
            == "/opt/x/ffmpeg"

    @pytest.mark.parametrize("profile,fork,refused", [
        ("av1BluRay", "essential", ""),
        ("av1BluRay", "psy", "must be one of hdr, essential, mainline"),
        ("x265Fast", "hdr", "only applies to the AV1 software profiles"),
    ])
    def test_svt_fork_is_validated(self, profile, fork, refused):
        from medialib.cli import convert_video_startup as startup
        settings = cv.Settings(video_profile=profile, svt_fork=fork)
        why = startup._validate(settings, cv.profile_args(
            cv.video_profiles(), profile), "", "")
        assert (refused in why) if refused else why == ""

