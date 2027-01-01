"""Tests for medialib.lib.plexnames - the naming conventions a movie folder
is renamed into, for whichever server the run writes for.

What is pinned here is the part that cannot be read off any one name: the ORDER
the three conventions go in (a stacking token has to stay last or the parts stop
stacking), which file belongs to which film when several share a prefix, and
that feeding the module its own output returns no work - the property the whole
phase rests on, since it runs on every ingest over a library that is mostly
already named.
"""

import pytest

from medialib.lib import clioptions, mediaserver, plexnames

pytestmark = pytest.mark.pure

TAG = "{imdb-tt0000001}"


class TestReadingAStem:
    def test_the_plain_film_carries_neither_marker(self):
        assert plexnames.read_stem("The Movie (1999)", "The Movie (1999)") == ("", "")

    def test_a_parenthesised_version_becomes_an_edition(self):
        assert plexnames.read_stem(
            "The Movie (1999)", "The Movie (1999) (Original Mono Track)") \
            == ("Original Mono Track", "")

    def test_a_bare_version_word_becomes_an_edition(self):
        assert plexnames.read_stem("The Movie (1999)", "The Movie (1999) colorized") \
            == ("Colorized", "")

    def test_a_stacking_token_is_read_as_a_part_and_not_as_an_edition(self):
        assert plexnames.read_stem("The Movie (1968)", "The Movie (1968) Part1") \
            == ("", "Part1")

    @pytest.mark.parametrize("token", ["cd1", "CD2", "part3", "pt4", "disc5",
                                       "disk6", "dvd7", "Part.8"])
    def test_every_token_plex_stacks_on_is_recognised(self, token):
        assert plexnames.read_stem("Film (2020)", "Film (2020) " + token) \
            == ("", token)

    def test_a_word_that_merely_ends_in_a_number_is_an_edition(self):
        assert plexnames.read_stem("Film (2020)", "Film (2020) Remux2") \
            == ("Remux2", "")

    def test_an_edition_already_tagged_is_read_back_verbatim(self):
        assert plexnames.read_stem(
            "The Movie (1999)", "The Movie (1999) {imdb-tt1} {edition-Colorized}") \
            == ("Colorized", "")

    def test_an_edition_and_a_part_are_read_together(self):
        assert plexnames.read_stem(
            "Film (2020)", "Film (2020) {edition-Director's Cut} cd2") \
            == ("Director's Cut", "cd2")


class TestAnEditionName:
    def test_a_lower_case_name_gets_its_capital(self):
        assert plexnames.edition_name("colorized") == "Colorized"

    def test_a_name_that_has_capitals_of_its_own_is_left_alone(self):
        assert plexnames.edition_name("Reissue mono soundtrack") \
            == "Reissue mono soundtrack"

    @pytest.mark.parametrize("wrapped", ["(Director's Cut)", "[Director's Cut]"])
    def test_one_layer_of_wrapping_comes_off(self, wrapped):
        assert plexnames.edition_name(wrapped) == "Director's Cut"

    def test_braces_cannot_survive_into_the_tag_that_uses_them(self):
        # The tag has no escape for its own delimiters, so a name carrying one
        # would end the tag early and leave the rest as loose text.
        assert plexnames.edition_name("a {weird} print") == "A (weird) print"


class TestDownloadDetailsAreNeverEditions:
    """What a download says about its own file - a resolution, a bit depth,
    an HDR form, a codec, a source, an audio layout, an encoder or a release
    group's marks - is no edition of the film, whatever the name it arrives
    wearing."""

    @pytest.mark.parametrize("leftover", [
        # A real download's whole scene-release suffix.
        "2160p 4K HDR10+ DV Hybrid WEB-DL Dual Audio [Hindi + English] "
        "ESub ~ RemxDoc",
        # A bracketed download-detail group on its own.
        "(1080p BluRay x265 10bit Tigole)",
        # A source or a mark on its own.
        "DVD", "BluRay", "WEB-DL", "NTSC",
    ])
    def test_a_leftover_saying_the_file_is_no_edition(self, leftover):
        assert plexnames.edition_name(leftover) == ""

    def test_a_bracketed_download_group_beside_an_edition_keeps_the_edition(
            self):
        assert plexnames.edition_name(
            "50th Anniv (1080p BluRay x265 10bit Tigole)") == "50th Anniv"
        assert plexnames.edition_name(
            "Director's Cut (1080p BluRay)") == "Director's Cut"

    def test_blacklisted_fragments_come_off_before_settling(self, tmp_path):
        fragments = tmp_path / "fragments.txt"
        fragments.write_text("Tigole\nAMZN\n5.1\n", encoding="utf-8")
        plan = plexnames.folder_renames(
            "Film (2020)", TAG,
            ["Film (2020) AMZN 5.1 Tigole.mkv",
             "Film (2020) Extended AMZN Tigole.mkv"],
            fragments_file=str(fragments))
        assert plan == [
            ("Film (2020) AMZN 5.1 Tigole.mkv",
             "Film (2020) " + TAG + ".mkv"),
            ("Film (2020) Extended AMZN Tigole.mkv",
             "Film (2020) " + TAG + " {edition-Extended}.mkv"),
        ]

    def test_residue_carrying_a_parenthesised_year_keeps_the_id_tag_in_place(
            self):
        plan = plexnames.folder_renames(
            "Film (2020)", TAG, ["Film (2020) (1984) Marek Halvor.mkv"])
        assert plan == [
            ("Film (2020) (1984) Marek Halvor.mkv",
             "Film (2020) " + TAG + " (1984) Marek Halvor.mkv"),
        ]

    def test_one_stray_mark_comes_off_and_the_film_s_words_stay(self):
        assert plexnames.edition_name("2001 Restoration 1080p") \
            == "2001 Restoration"
        assert plexnames.read_stem(
            "Falcons Forever (1988)",
            "Falcons Forever (1988) 2001 Restoration 1080p")[0] \
            == "2001 Restoration"

    def test_a_ripper_s_tail_is_not_part_of_a_name(self):
        assert plexnames.edition_name("Extended ~ RG") == "Extended"

    def test_read_stem_leaves_those_out_too(self):
        base = "Motor City (2026)"
        stem = (base + " {tmdb-87513} 2160p 4K HDR10+ DV Hybrid WEB-DL Dual "
                "Audio [Hindi + English] ESub ~ RemxDoc")
        assert plexnames.read_stem(base, stem) == ("", "")

    def test_a_written_tag_is_read_back_whatever_it_says(self):
        # The rule is what gets WRITTEN into a tag, not what stands in one:
        # a tag already on the disk reads back verbatim, and a rerun over a
        # library keeps it.
        stem = ("Mary Poppins (1964) {imdb-tt0058331} {edition-50th Anniv "
                "(1080p BluRay x265 10bit Tigole)}")
        assert plexnames.read_stem("Mary Poppins (1964)", stem)[0] \
            == "50th Anniv (1080p BluRay x265 10bit Tigole)"

    def test_what_the_film_itself_carries_still_is_an_edition(self):
        base = "Your Film (2020)"
        assert plexnames.read_stem(base, base + " Director's Cut")[0] \
            == "Director's Cut"
        assert plexnames.read_stem(base, base + " English")[0] == "English"


class TestSynthesisingEditionsFromNames:
    """With -A a model is there to be asked what an edition of a film is, and
    the renaming rules do not settle one on their own; without it they go on
    reading a file's leftover words as its edition where those words name no
    download detail."""

    def test_without_a_model_the_rules_still_name_what_they_can(self):
        plan = plexnames.folder_renames(
            "Film (2020)", TAG, ["Film (2020) colorized.mkv"])
        assert plan == [("Film (2020) colorized.mkv",
                         "Film (2020) " + TAG + " {edition-Colorized}.mkv")]

    def test_with_one_nothing_is_settled_and_the_words_stay(self):
        plan = plexnames.folder_renames(
            "Film (2020)", TAG, ["Film (2020) colorized.mkv"],
            synthesise_editions=False)
        assert plan == [("Film (2020) colorized.mkv",
                         "Film (2020) " + TAG + " colorized.mkv")]

    def test_a_model_verdict_is_written_even_then(self):
        plan = plexnames.folder_renames(
            "Film (2020)", TAG, ["Film (2020) colorized.mkv"],
            synthesise_editions=False,
            modelled={"Film (2020) colorized.mkv": "Colorized"})
        assert plan == [("Film (2020) colorized.mkv",
                         "Film (2020) " + TAG + " {edition-Colorized}.mkv")]

    def test_a_written_label_reads_back_even_when_nothing_is_synthesised(
            self):
        assert plexnames.read_stem(
            "Film (2020)",
            "Film (2020) [imdbid-tt0000001] - Colorized",
            synthesise=False) == ("Colorized", "")


class TestStrayWords:
    """What a stem says beyond the folder's base, its id tags, any written
    edition marker and the stacking token: the words a rename has to settle
    on as an edition, take off as download detail, or leave where they
    stand."""

    def test_the_words_beyond_the_folder_s_base(self):
        assert plexnames.stray_words(
            "Film (2020)", "Film (2020) colorized") == "colorized"

    def test_tags_and_part_tokens_come_out_and_the_words_stay(self):
        assert plexnames.stray_words(
            "Film (2020)", "Film (2020) {imdb-tt1} Weird Part1") == "Weird"

    def test_a_written_marker_leaves_nothing_to_judge(self):
        assert plexnames.stray_words(
            "Film (2020)", "Film (2020) {edition-Director's Cut}") == ""

    def test_a_stem_that_is_only_the_base_has_none(self):
        assert plexnames.stray_words("Film (2020)", "Film (2020)") == ""

    def test_a_stem_of_another_folder_has_none(self):
        assert plexnames.stray_words("Other Film (1999)",
                                     "Some Film (1999) x") == ""


class TestWhatNoAnswerSettlesOnStaysWithTheFilm:
    """Without a settlement - no surefire word for the rules, no verdict
    from a model - the download's marks come off, the film's own leftover
    words stay on the name under the id tag for whoever shelves it, and a
    whole release's worth of marks is junk that comes off clean."""

    def test_a_scene_dump_comes_off_clean(self):
        plan = plexnames.folder_renames(
            "Film (2020)", TAG,
            ["Film (2020) 2160p 4K HDR10+ DV WEB-DL Dual Audio ESub ~ RG.mkv"])
        assert plan == [("Film (2020) 2160p 4K HDR10+ DV WEB-DL Dual Audio "
                         "ESub ~ RG.mkv", "Film (2020) " + TAG + ".mkv")]

    def test_one_stray_mark_leaves_the_words_under_the_tag(self):
        plan = plexnames.folder_renames(
            "Film (2020)", TAG, ["Film (2020) Weird 1080p.mkv"])
        assert plan == [("Film (2020) Weird 1080p.mkv",
                         "Film (2020) " + TAG + " Weird.mkv")]

    def test_words_no_rule_places_stay_under_the_tag(self):
        plan = plexnames.folder_renames(
            "Film (2020)", TAG, ["Film (2020) 1984 Marek Halvor.mkv"])
        assert plan == [("Film (2020) 1984 Marek Halvor.mkv",
                         "Film (2020) " + TAG + " 1984 Marek Halvor.mkv")]

    def test_and_a_second_run_over_them_changes_nothing(self):
        base = "Film (2020)"
        plan = plexnames.folder_renames(
            base, TAG, ["Film (2020) 1984 Marek Halvor.mkv"])
        assert plexnames.folder_renames(base, TAG, [plan[0][1]]) == []

    def test_a_folder_release_carries_only_where_it_settles(self):
        carried = plexnames.folder_renames(
            "Film (2020)", TAG, ["Film (2020).mkv"],
            edition="Extended Edition")
        assert carried == [("Film (2020).mkv",
                            "Film (2020) " + TAG
                            + " {edition-Extended Edition}.mkv")]
        gated = plexnames.folder_renames(
            "Film (2020)", TAG, ["Film (2020) 1080p.mkv"], edition="1080p")
        assert gated == [("Film (2020) 1080p.mkv",
                          "Film (2020) " + TAG + ".mkv")]


class TestTheSeparatorThatOnlyIntroducedAnEdition:
    """What a file puts between the film and the version it is of belongs to
    neither, and read_stem hands it over with the version."""

    @pytest.mark.parametrize("written", [
        "- colorized", ": colorized", "| colorized", "- - colorized",
        "– colorized", "colorized -",
    ])
    def test_it_is_not_part_of_the_name(self, written):
        assert plexnames.edition_name(written) == "Colorized"

    def test_and_a_separator_alone_is_no_edition_at_all(self):
        """A split film written "<film> - Part 1" leaves the dash behind once
        the stacking token is accounted for. As an edition it reads
        "{edition--}", which offers Plex a picker entry with nothing in it and
        stops the two halves stacking."""
        assert plexnames.read_stem("Falkenauge (1964)",
                                   "Falkenauge (1964) - Part 1") \
            == ("", "Part1")

    @pytest.mark.parametrize("nothing", ["-", " - ", "--", "(-)", ".", "|"])
    def test_punctuation_is_never_a_name(self, nothing):
        assert plexnames.edition_name(nothing) == ""

    def test_a_version_that_is_only_digits_still_is_one(self):
        """The guard is "no letter or digit", not "no letter": a restoration
        names itself by its year and nothing else."""
        assert plexnames.edition_name("- 2001") == "2001"


class TestAssemblingAStem:
    def test_the_stacking_token_goes_last(self):
        """Plex matches the stacking suffix at the END of the name: a tag after
        it stops the parts stacking at all."""
        assert plexnames.plex_stem("The Movie (1968)", TAG, "", "Part1") \
            == "The Movie (1968) " + TAG + " Part1"

    def test_an_edition_sits_between_the_id_and_the_part(self):
        assert plexnames.plex_stem("Film (2020)", TAG, "Colorized", "cd1") \
            == "Film (2020) " + TAG + " {edition-Colorized} cd1"

    def test_without_a_tag_the_name_is_the_film_itself(self):
        assert plexnames.plex_stem("Film (2020)", "", "", "") == "Film (2020)"


class TestTheFilesOfOneFolder:
    def _one_folder(self):
        return ["The Movie (1999) (Original Mono Track).mkv",
                "The Movie (1999) (Original Mono Track).en.srt",
                "The Movie (1999) (Original Mono Track) 2 Commentary.srt",
                "The Movie (1999) colorized.mkv",
                "The Movie (1999) colorized.nl.srt",
                "The Movie (1999) (old).mkv",
                "cover.jpg"]

    def test_each_film_and_its_sidecars_take_the_same_new_stem(self):
        plan = dict(plexnames.folder_renames("The Movie (1999)", TAG,
                                             self._one_folder()))
        edition = "The Movie (1999) " + TAG + " {edition-Original Mono Track}"
        assert plan["The Movie (1999) (Original Mono Track).mkv"] \
            == edition + ".mkv"
        assert plan["The Movie (1999) (Original Mono Track).en.srt"] \
            == edition + ".en.srt"
        assert plan["The Movie (1999) colorized.nl.srt"] \
            == "The Movie (1999) " + TAG + " {edition-Colorized}.nl.srt"

    def test_a_commentary_transcript_follows_its_own_film(self):
        """It shares a prefix with the shorter film name in the same folder, so
        the longest match is what keeps it with the film it transcribes."""
        plan = dict(plexnames.folder_renames("The Movie (1999)", TAG,
                                             self._one_folder()))
        assert plan["The Movie (1999) (Original Mono Track) 2 Commentary.srt"] \
            == ("The Movie (1999) " + TAG
                + " {edition-Original Mono Track}.2 Commentary.srt")

    def test_the_copy_an_improvement_kept_is_not_renamed(self):
        plan = dict(plexnames.folder_renames("The Movie (1999)", TAG,
                                             self._one_folder()))
        assert "The Movie (1999) (old).mkv" not in plan

    def test_a_file_belonging_to_no_film_is_left_alone(self):
        plan = dict(plexnames.folder_renames("The Movie (1999)", TAG,
                                             self._one_folder()))
        assert "cover.jpg" not in plan

    def test_the_parts_of_a_split_film_keep_their_tokens(self):
        plan = dict(plexnames.folder_renames(
            "The Movie (1968)", TAG,
            ["The Movie (1968) Part1.mkv", "The Movie (1968) Part2.mkv",
             "The Movie (1968) Part1.en.srt"]))
        assert plan["The Movie (1968) Part2.mkv"] \
            == "The Movie (1968) " + TAG + " Part2.mkv"
        assert plan["The Movie (1968) Part1.en.srt"] \
            == "The Movie (1968) " + TAG + " Part1.en.srt"

    def test_a_second_pass_over_its_own_output_has_nothing_to_do(self):
        names = self._one_folder()
        renamed = dict(plexnames.folder_renames("The Movie (1999)", TAG, names))
        settled = [renamed.get(name, name) for name in names]
        assert plexnames.folder_renames("The Movie (1999)", TAG, settled) == []

    def test_a_folder_tagged_but_never_renamed_inside_is_put_right(self):
        """What the version that renamed only the folder left behind."""
        plan = dict(plexnames.folder_renames(
            "The Movie (1999)", TAG,
            ["The Movie (1999).mkv", "The Movie (1999).en.srt"]))
        assert plan == {
            "The Movie (1999).mkv": "The Movie (1999) " + TAG + ".mkv",
            "The Movie (1999).en.srt": "The Movie (1999) " + TAG + ".en.srt"}


class TestTheEditionAFolderCarries:
    """What the folder said about the release, for the films in it that say
    nothing of their own - which is how a folder sheds those words without
    losing them."""

    def test_a_film_naming_no_release_takes_the_folders(self):
        plan = dict(plexnames.folder_renames(
            "The Movie (1999)", TAG,
            ["The Movie (1999).mkv", "The Movie (1999).en.srt"],
            edition="Extended Edition"))
        assert plan == {
            "The Movie (1999).mkv":
                "The Movie (1999) " + TAG + " {edition-Extended Edition}.mkv",
            "The Movie (1999).en.srt":
                "The Movie (1999) " + TAG
                + " {edition-Extended Edition}.en.srt"}

    def test_a_film_naming_its_own_keeps_it(self):
        plan = dict(plexnames.folder_renames(
            "The Movie (1999)", TAG, ["The Movie (1999) colorized.mkv"],
            edition="Extended Edition"))
        assert plan["The Movie (1999) colorized.mkv"] \
            == "The Movie (1999) " + TAG + " {edition-Colorized}.mkv"

    def test_the_stacking_token_still_comes_last(self):
        plan = dict(plexnames.folder_renames(
            "The Movie (1968)", TAG,
            ["The Movie (1968) Part1.mkv", "The Movie (1968) Part2.mkv"],
            edition="Extended Edition"))
        assert plan["The Movie (1968) Part2.mkv"] \
            == ("The Movie (1968) " + TAG
                + " {edition-Extended Edition} Part2.mkv")

    def test_the_report_reads_it_out_with_the_rest(self):
        assert plexnames.editions_in(
            "The Movie (1999)",
            ["The Movie (1999).mkv", "The Movie (1999) colorized.mkv"],
            "Extended Edition") == ["Colorized", "Extended Edition"]


class TestTheKeptCopy:
    """Whether a name is the original an improved remux kept - the one rule
    every phase reads to leave a finished copy alone."""

    @pytest.mark.parametrize("name", [
        "The Movie (1999) (old).mkv",
        "The Movie (1999) " + TAG + " (old).mkv",
        "The Movie (1999) " + TAG + " {edition-Colorized} (old).mkv",
        "The Movie (1968) " + TAG + " Part1 (old).mkv"])
    def test_the_suffix_comes_last_whatever_tags_precede_it(self, name):
        assert plexnames.is_kept_copy(name) is True

    def test_a_whole_path_is_read_by_its_last_segment(self):
        assert plexnames.is_kept_copy(
            "/library/The Movie (1999)/The Movie (1999) (old).mkv") is True

    @pytest.mark.parametrize("name", [
        "The Movie (1999).mkv",
        "The Movie (1999) {edition-Old}.mkv",
        "The Movie (1999) (old).en.srt",
        "Something (old).mp4"])
    def test_and_nothing_else_is_one(self, name):
        assert plexnames.is_kept_copy(name) is False

    @pytest.mark.parametrize("name", [
        "The Movie (1999) - old.mkv",
        "The Movie (1999) " + TAG + " - old.mkv",
        "The Movie (1999) " + TAG + " {edition-Colorized} - old.mkv",
        "The Movie (1999) [imdbid-tt0000001] - Colorized - old.mkv"])
    def test_a_copy_kept_as_a_version_label_is_one_too(self, name):
        """Written " - old" now, the spelling Jellyfin groups with the film's
        other versions; " (old)" stops it grouping any of them."""
        assert plexnames.is_kept_copy(name) is True

    def test_a_new_copy_is_written_as_a_version_label(self):
        assert plexnames.OLD_SUFFIX == " - old.mkv"
        assert plexnames.LEGACY_OLD_SUFFIX in plexnames.OLD_SUFFIXES

    @pytest.mark.parametrize("name,stem", [
        ("The Movie (1999) - old.mkv", "The Movie (1999)"),
        ("The Movie (1999) (old).mkv", "The Movie (1999)"),
        ("The Movie (1999).mkv", "")])
    def test_the_film_a_copy_was_kept_of(self, name, stem):
        assert plexnames.kept_copy_stem(name) == stem

    @pytest.mark.parametrize("name,stem", [
        ("The Movie (1999) - old.mp4", "The Movie (1999)"),
        ("The Movie (1999) - OLD.AVI", "The Movie (1999)"),
        ("The Movie (1999) - old.en.srt", "")])
    def test_an_original_that_was_not_matroska_keeps_its_extension(
            self, name, stem):
        """The improve remux writes an MP4 straight into Matroska, and keeps
        the MP4 as it was - under its own extension."""
        assert plexnames.kept_copy_stem(name) == stem
        assert plexnames.is_kept_copy(name) is bool(stem)

    @pytest.mark.parametrize("movie,old", [
        ("/f/The Movie (1999).mkv", "/f/The Movie (1999) - old.mkv"),
        ("/f/The Movie (1999).MP4", "/f/The Movie (1999) - old.mp4")])
    def test_the_name_a_copy_is_kept_under(self, movie, old):
        assert plexnames.old_name_for(movie) == old

    def test_a_kept_copy_is_never_renamed_for_jellyfin(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        tag = "[imdbid-tt0000001]"
        named = "The Movie (1999) " + tag
        assert plexnames.folder_renames("The Movie (1999)", tag, [
            named + ".mkv", named + " - old.mkv"]) == []


class TestReadingAFolderName:
    def test_an_untagged_folder_keeps_its_whole_name(self):
        assert plexnames.untagged_base("The Movie (1999)") == ("The Movie (1999)", "")

    def test_a_tagged_folder_hands_back_both_halves(self):
        assert plexnames.untagged_base("The Movie (1999) " + TAG) \
            == ("The Movie (1999)", TAG)

    def test_a_tmdb_tag_is_read_and_kept(self):
        assert plexnames.untagged_base("The Movie (1999) {tmdb-1234}") \
            == ("The Movie (1999)", "{tmdb-1234}")


class TestTheFolderALooseFilmBelongsIn:
    """A file says which cut it is; the folder holding it says only which film
    it is. So the words after the year come off the folder's name, and the two
    cuts of one film are given one folder rather than a folder each."""

    def test_the_film_and_its_year_are_the_whole_name(self):
        assert plexnames.folder_for("The Movie (1999)") == "The Movie (1999)"

    def test_the_release_the_file_names_is_not_the_folders(self):
        assert plexnames.folder_for("The Movie (1999) Extended Edition") \
            == "The Movie (1999)"

    def test_both_cuts_of_one_film_name_one_folder(self):
        assert plexnames.folder_for("The Movie (1999)") \
            == plexnames.folder_for("The Movie (1999) Extended Edition")

    def test_an_edition_already_written_as_a_tag_comes_off_too(self):
        assert plexnames.folder_for(
            "The Movie (1999) {edition-Extended Edition}") \
            == "The Movie (1999)"

    def test_both_halves_of_a_split_film_name_one_folder(self):
        assert plexnames.folder_for("The Movie (1999) Part2") \
            == "The Movie (1999)"

    def test_the_id_is_the_folders_own_and_is_kept(self):
        assert plexnames.folder_for("The Movie (1999) " + TAG + " colorized") \
            == "The Movie (1999) " + TAG

    def test_the_last_year_is_the_one_read(self):
        assert plexnames.folder_for("Nighthawk (1999) (2005) remaster") \
            == "Nighthawk (1999) (2005)"

    def test_a_name_with_no_year_has_nothing_to_cut_at(self):
        assert plexnames.folder_for("The Movie") == "The Movie"

    def test_a_year_inside_the_title_is_not_cut_at(self):
        """Read as the film's date, the way a folder's own name reads it - the
        title's own "(1999)" is all there is, so it is the date."""
        assert plexnames.folder_for("Rivertown 2049") == "Rivertown 2049"


class TestWhatPlexReadsExtrasOutOf:
    """Which folder names may sit inside a film's own folder."""

    @pytest.mark.parametrize("name", plexnames.BONUS_FOLDERS)
    def test_every_folder_plex_knows_is_one(self, name):
        assert plexnames.is_bonus_folder_name(name) is True

    def test_a_disc_naming_the_film_before_it_still_counts(self):
        assert plexnames.is_bonus_folder_name("The Movie Featurettes") is True

    @pytest.mark.parametrize("spelling", ["Extras", "extras", "EXTRAS",
                                          "Bonus Extras"])
    def test_the_spelling_found_in_the_wild_counts_in_any_case(self, spelling):
        assert plexnames.is_bonus_folder_name(spelling) is True

    @pytest.mark.parametrize("name", ["Subs", "The Movie (1999)", "Disc 2",
                                      "featurettes"])
    def test_anything_else_is_not_one(self, name):
        assert plexnames.is_bonus_folder_name(name) is False


class TestWhetherAFolderHoldsOneFilm:
    def test_a_single_movie_is_that_film(self):
        assert plexnames.one_film_in("Film (2020)", ["Film (2020).mkv"]) \
            == ["Film (2020).mkv"]

    def test_tagged_editions_are_one_film(self):
        names = ["Film (2020) " + TAG + " {edition-Colorized}.mkv",
                 "Film (2020) " + TAG + " {edition-Theatrical}.mkv"]
        assert plexnames.one_film_in("Film (2020) " + TAG, names) == sorted(names)

    def test_parts_are_one_film_even_before_the_library_is_tagged(self):
        """A stacking token is already systematic, so a split film needs no tag
        to be told apart from a folder holding two features."""
        names = ["The Movie (1968) Part1.mkv", "The Movie (1968) Part2.mkv"]
        assert plexnames.one_film_in("The Movie (1968)", names) == names

    def test_untagged_versions_are_not_yet_one_film(self):
        """They become one once the tagging has written their editions - which
        is the run after this one, tagging being the last phase."""
        assert plexnames.one_film_in(
            "The Movie (1999)", ["The Movie (1999) colorized.mkv",
                             "The Movie (1999) (Reissue mono soundtrack).mkv"]) == []

    def test_two_features_in_one_folder_are_still_ambiguous(self):
        assert plexnames.one_film_in("Box Set",
                                     ["Part One.mkv", "Part Two.mkv"]) == []

    def test_the_kept_copy_is_not_one_of_the_films(self):
        assert plexnames.one_film_in(
            "Film (2020)", ["Film (2020).mkv", "Film (2020) (old).mkv"]) \
            == ["Film (2020).mkv"]


BASE = "Le seigneur de Val-Mont (1961)"


class TestAPartWrittenWithItsNumberHeldOff:
    """Plex's scanner wants the number against the keyword. "Part 1" is the
    same token written by a person, and is a spelling to correct rather than a
    folder to give up on."""

    @pytest.mark.parametrize("written,tight", [
        ("Part 1", "Part1"),
        ("part 2", "part2"),
        ("cd 3", "cd3"),
        ("disc  4", "disc4"),
        ("pt. 5", "pt5"),
        ("Part - 6", "Part6"),
    ])
    def test_it_is_read_as_the_token_it_is(self, written, tight):
        assert plexnames.read_stem("Film (2020)", "Film (2020) " + written) \
            == ("", tight)

    def test_and_written_back_where_plex_reads_it(self):
        assert plexnames.folder_renames(
            "Film (2020)", TAG,
            ["Film (2020) Part 1.mkv", "Film (2020) Part 2.mkv"]) \
            == [("Film (2020) Part 1.mkv", "Film (2020) " + TAG + " Part1.mkv"),
                ("Film (2020) Part 2.mkv", "Film (2020) " + TAG + " Part2.mkv")]

    def test_a_part_with_a_title_after_it_is_still_not_a_token(self):
        """Nothing can make it stack: the token has to come last, and there is
        a title sitting after it."""
        edition = plexnames.read_stem(
            "Film (2020)", "Film (2020) Part 1 - The Escape")[0]
        assert edition == "Part 1 - The Escape"
        assert plexnames.names_a_part(edition)

    def test_the_parts_of_one_film_are_one_film(self):
        assert plexnames.one_film_in(
            "Film (2020)", ["Film (2020) Part 1.mkv", "Film (2020) Part 2.mkv"]) \
            == ["Film (2020) Part 1.mkv", "Film (2020) Part 2.mkv"]


class TestTheIdIsWrittenOnce:
    """plex_stem is the one place an id goes on, so a leftover that still
    carries one has it written twice."""

    def test_a_sidecar_already_carrying_the_tag_does_not_get_a_second(self):
        """It matches the folder's bare stem, because the film's own stem
        carries an edition it has not got - so its own tag is leftover."""
        base, tag = "The Movie (1999)", "{imdb-tt0000001}"
        names = ["The Movie (1999) " + tag + " {edition-Av1}.mkv",
                 "The Movie (1999) " + tag + ".en.srt"]
        assert plexnames.folder_renames(base, tag, names) == []

    def test_and_what_the_leftover_goes_on_to_say_is_kept(self):
        base, tag = "The Movie (1999)", "{imdb-tt0000001}"
        names = ["The Movie (1999) " + tag + " {edition-Av1}.mkv",
                 "The Movie (1999) " + tag + ".2 Commentary.srt"]
        assert plexnames.folder_renames(base, tag, names) == []


class TestWhoseSlipItIs:
    """The single-slip reading says two names are one name and cannot say which
    of them got it right. What can is how many names each spelling has."""

    MISSPELT = "The Moive (1999)"
    RIGHT = "The Movie (1999)"
    TAG = "{imdb-tt0000001}"

    def test_the_films_spelling_and_how_many_files_said_it(self):
        names = [self.RIGHT + " " + self.TAG + ".mkv",
                 self.RIGHT + " " + self.TAG + ".en.srt",
                 self.RIGHT + " " + self.TAG + ".de.srt"]
        assert plexnames.films_own_spelling(self.MISSPELT, names) == (
            self.RIGHT, 3)

    def test_but_not_where_the_folder_already_agrees(self):
        names = [self.RIGHT + " " + self.TAG + ".mkv"]
        assert plexnames.films_own_spelling(self.RIGHT, names) == ("", 0)

    def test_nor_where_the_two_are_further_apart_than_one_slip(self):
        names = ["Some Other Film (1999) " + self.TAG + ".mkv"]
        assert plexnames.films_own_spelling(self.MISSPELT, names) == ("", 0)

    def test_nor_where_the_films_disagree_among_themselves(self):
        """An edition or a part puts more than the title between the two names,
        and which part of that the slip is in is not a thing to guess at."""
        names = [self.RIGHT + " " + self.TAG + " Part1.mkv",
                 self.RIGHT + " " + self.TAG + " Part2.mkv"]
        assert plexnames.films_own_spelling(self.MISSPELT, names) == ("", 0)


class TestBringingANameOntoTheFoldersOwn:
    """A file that says the folder's film in a different spelling is that film
    written by another hand, not a second film."""

    @pytest.mark.parametrize("name,wanted", [
        ("le seigneur de val mont (1961).mkv", BASE + ".mkv"),
        ("Le Seigneur De Val-Mont (1961).mkv", BASE + ".mkv"),
        ("Le seigneur de Val Mont (1961).mkv", BASE + ".mkv"),
        ("Le seigneur de Val-Mont.mkv", BASE + ".mkv"),
        ("le seigneur de val mont (1961) part 1.mkv", BASE + " part 1.mkv"),
        ("Le Seigneur de Val-Mont.en.srt", BASE + ".en.srt"),
    ])
    def test_the_spelling_is_corrected_and_the_rest_comes_through(self, name,
                                                                   wanted):
        assert plexnames.onto_base(BASE, name) == wanted

    @pytest.mark.parametrize("code", ["de", "en", "es", "fr", "it", "nl"])
    def test_and_the_language_survives_a_year_the_spelling_disagrees_about(
            self, code):
        """A sidecar may have to give its language up to be RECOGNISED as this
        film - the reading that folds the year away folds a ".de" after it away
        too - and what is recognised away is not thereby renamed away. The
        language is the one thing the file says that no sibling says, and a
        ".de.srt" that comes back ".srt" is a subtitle Plex can no longer tell
        the language of.
        """
        base = "Val-Mont: Part II (1968)"
        name = "Val-Mont Part II (1968).%s.srt" % code
        assert plexnames.onto_base(base, name) == base + ".%s.srt" % code

    def test_but_only_a_language_is_put_back(self):
        """Not every short dotted tail is a language. A roman numeral sitting
        where one would sit is part of the title, and carrying it through would
        write it twice."""
        assert plexnames.onto_base(
            "Falkenauge II (1979)",
            "falkenauge.II.mkv") == "Falkenauge II (1979).mkv"

    @pytest.mark.parametrize("name", [
        "Some Other Film.mkv",
        "The Lord of Val-Mont (1961).mkv",
        "Le seigneur de Val-Mont (1961).mkv",
    ])
    def test_and_a_name_this_film_cannot_be_read_out_of_is_left(self, name):
        assert plexnames.onto_base(BASE, name) == ""

    def test_the_copy_an_improved_remux_kept_is_never_respelled(self):
        assert plexnames.onto_base(BASE, "le seigneur de val mont (old).mkv") == ""

    def test_a_rename_that_would_land_on_a_held_name_is_dropped(self):
        """The two files are then genuinely two, whatever their names say."""
        assert plexnames.spelling_renames(
            BASE, [BASE + ".mkv", "le seigneur de val mont (1961).mkv"]) == {}

    def test_the_whole_folder_is_respelled_and_tagged_in_one_plan(self):
        assert plexnames.folder_renames(
            BASE, TAG, ["le seigneur de val mont (1961) part 1.mkv",
                        "le seigneur de val mont (1961) part 2.mkv"]) \
            == [("le seigneur de val mont (1961) part 1.mkv",
                 BASE + " " + TAG + " part1.mkv"),
                ("le seigneur de val mont (1961) part 2.mkv",
                 BASE + " " + TAG + " part2.mkv")]

    def test_a_folder_already_right_still_returns_no_work(self):
        assert plexnames.folder_renames(
            BASE + " " + TAG, "", [BASE + " " + TAG + ".mkv"]) == []


class TestTheMarkerAFileManagerLeft:
    @pytest.mark.parametrize("name", [
        BASE + " (1).mkv",
        BASE + " (copy).mkv",
        BASE + " - Copy.mkv",
        BASE + " (another copy).mkv",
    ])
    def test_a_lone_copy_just_loses_its_marker(self, name):
        assert plexnames.spelling_renames(BASE, [name]) == {name: BASE + ".mkv"}

    def test_two_of_them_keep_both_names(self):
        """Which of the two to keep is not a naming question."""
        names = [BASE + ".mkv", BASE + " (1).mkv"]
        assert plexnames.spelling_renames(BASE, names) == {}

    def test_the_year_is_not_a_copy_number(self):
        assert plexnames.spelling_renames(BASE, [BASE + ".mkv"]) == {}


class TestACommentaryFollowsItsFilm:
    """A transcript is "<film> <track> <name>", and the track's number reads as
    a sequel's on its own - so it is respelled with its film, not by itself."""

    FOLDER = "Film Of The Night (1983)"
    TALK = " 2 Commentary By Two People.en.srt"
    DOTTED = ".2 Commentary By Two People.en.srt"

    def test_a_lower_case_film_keeps_one_year_on_its_transcript(self):
        film = "film of the night (1983)"
        assert plexnames.folder_renames(
            self.FOLDER, TAG, [film + ".mkv", film + self.TALK]) == [
            (film + self.TALK, self.FOLDER + " " + TAG + self.DOTTED),
            (film + ".mkv", self.FOLDER + " " + TAG + ".mkv")]

    def test_a_film_without_the_year_takes_its_transcript_along(self):
        film = "Film Of The Night"
        assert plexnames.folder_renames(
            self.FOLDER, TAG, [film + ".mkv", film + self.TALK]) == [
            (film + self.TALK, self.FOLDER + " " + TAG + self.DOTTED),
            (film + ".mkv", self.FOLDER + " " + TAG + ".mkv")]

    def test_the_folders_year_is_never_left_over(self):
        assert plexnames.onto_base(
            self.FOLDER, "film of the night (1983) 2 Commentary.en.srt") == ""

    def test_a_second_run_has_nothing_to_do(self):
        named = self.FOLDER + " " + TAG
        assert plexnames.folder_renames(
            self.FOLDER, TAG, [named + ".mkv", named + self.DOTTED]) == []


class TestTaggingAFolderNothingCanRename:
    """The id is known even where which file is which release is not."""

    @pytest.mark.parametrize("stem,wanted", [
        ("Some Other Film", "Some Other Film " + TAG),
        ("Film (2020) Part1", "Film (2020) " + TAG + " Part1"),
        ("Film (2020) {edition-Colorized}",
         "Film (2020) " + TAG + " {edition-Colorized}"),
    ])
    def test_the_tag_goes_in_front_of_what_has_to_stay_last(self, stem, wanted):
        assert plexnames.retag(stem, TAG) == wanted

    def test_a_stem_that_already_carries_one_is_left_alone(self):
        assert plexnames.retag("Film (2020) {imdb-tt9}", TAG) \
            == "Film (2020) {imdb-tt9}"

    def test_every_sidecar_follows_its_own_film(self):
        assert plexnames.id_tag_renames(
            TAG, ["A Film.mkv", "A Film.en.srt", "B Film.mkv"]) \
            == [("A Film.en.srt", "A Film " + TAG + ".en.srt"),
                ("A Film.mkv", "A Film " + TAG + ".mkv"),
                ("B Film.mkv", "B Film " + TAG + ".mkv")]

    def test_the_ids_a_folder_already_holds_are_read_off_its_films(self):
        assert plexnames.ids_in(["A " + TAG + ".mkv", "B " + TAG + ".mkv",
                                 "C {imdb-tt0000002}.mkv"]) \
            == {TAG, "{imdb-tt0000002}"}

    def test_a_sidecar_is_not_one_of_the_films(self):
        assert plexnames.ids_in(["A.mkv", "A " + TAG + ".en.srt"]) == set()


class TestAYearWithADigitWrong:
    """A folder dated 1988 beside a file of it dated 1998 is one of them
    mistyped. The leftover reads as a bare number, which is also what a copy's
    "(1)" reads as, and they are nothing like each other."""

    @pytest.mark.parametrize("text", ["1988", "1998", "2017", " 1979 "])
    def test_a_bare_year_is_a_year(self, text):
        assert plexnames.is_only_a_year(text)

    @pytest.mark.parametrize("text", ["1", "2", "12", "0998", "99", "12345",
                                      "2019 Restoration", "Colorized"])
    def test_and_anything_else_is_not(self, text):
        assert not plexnames.is_only_a_year(text)

    def test_the_file_is_read_as_this_film_dated_differently(self):
        assert plexnames.read_stem("Falcons Forever (1988)",
                                   "Falcons Forever (1988) (1998)") \
            == ("1998", "")

    def test_a_file_dated_differently_is_brought_onto_the_folders_name(self):
        """It is this film - the title says so and only the year differs - so
        it is not a stray; what it is instead is the folder's own business."""
        assert plexnames.onto_base("Falcons Forever (1988)",
                                   "Falcons Forever (1998).mkv") \
            == "Falcons Forever (1988) (1998).mkv"


class TestANumberedSequelIsNotAnEdition:
    """The reading that makes "Falkenauge" match the folder "Falkenauge I (1963)"
    also makes "Falkenauge II (1964).mkv" match it, with the "II" left over as
    though it were an edition. It is the sequel."""

    @pytest.mark.parametrize("name", [
        "Falkenauge II (1964).mkv",
        "Falkenauge 2.mkv",
        "Falkenauge II.mkv",
        "Falkenauge III (1965).mkv",
    ])
    def test_a_bare_number_after_the_title_names_another_film(self, name):
        assert plexnames.onto_base("Falkenauge I (1963)", name) == ""

    @pytest.mark.parametrize("name,wanted", [
        ("Falkenauge (1963).mkv", "Falkenauge I (1963).mkv"),
        ("Falkenauge I (1963) (1).mkv", "Falkenauge I (1963).mkv"),
        ("Falkenauge 1 (1963).mkv", "Falkenauge I (1963).mkv"),
    ])
    def test_while_the_first_of_the_series_still_comes_home(self, name, wanted):
        assert plexnames.onto_base("Falkenauge I (1963)", name) == wanted

    def test_a_number_in_brackets_is_not_a_sequel(self):
        """It is a year or a copy's marker, and both say something about THIS
        film rather than naming another."""
        assert plexnames.onto_base("Falcons Forever (1988)",
                                   "Falcons Forever (1998).mkv") \
            == "Falcons Forever (1988) (1998).mkv"

    def test_nor_is_a_part(self):
        assert plexnames.onto_base("Film (2020)", "film (2020) part 1.mkv") \
            == "Film (2020) part 1.mkv"


class TestANumberLeftOutOfTheFolderName:
    """A library that wrote "Steel Halo Silence" for a film the
    catalogue calls "Steel Halo 2: Silence"."""

    def test_the_file_that_kept_the_number_is_still_this_film(self):
        assert plexnames.onto_base(
            "Steel Halo Silence (2004)",
            "Steel Halo 2 Silence (2004) HD.mkv") \
            == "Steel Halo Silence (2004) HD.mkv"

    def test_and_the_folder_stops_holding_a_film_that_is_not_its_own(self):
        assert plexnames.strays_in(
            "Steel Halo Silence (2004)",
            [plexnames.onto_base(
                "Steel Halo Silence (2004)",
                "Steel Halo 2 Silence (2004) HD.mkv")]) == []

    def test_a_sequel_of_its_own_is_still_not_this_film(self):
        assert plexnames.onto_base("Steel Halo Silence (2004)",
                                   "Steel Halo 3 (2006).mkv") == ""


class TestALanguageKeptAsAnEdition:
    """A library that cannot mux every language into one file keeps one file
    per language and writes the language after the year."""

    AKA = ("Le Seigneur de Val-Mont", "The Lord of Val-Mont")

    def test_the_language_becomes_an_edition_and_the_title_the_folders(self):
        assert plexnames.alias_renames(
            "Le Seigneur de Val-Mont (1961)",
            ["The Lord of Val-Mont (1961) English.mkv"], self.AKA) \
            == {"The Lord of Val-Mont (1961) English.mkv":
                "Le Seigneur de Val-Mont (1961) English.mkv"}

    def test_and_the_whole_folder_reads_as_editions(self):
        plan = plexnames.folder_renames(
            "Le Seigneur de Val-Mont (1961)", TAG,
            ["The Lord of Val-Mont (1961) English.mkv"], self.AKA)
        assert plan == [("The Lord of Val-Mont (1961) English.mkv",
                         "Le Seigneur de Val-Mont (1961) " + TAG
                         + " {edition-English}.mkv")]

    @pytest.mark.parametrize("name", [
        "The Lord of Val-Mont (1961).mkv",
        "The Lord of Val-Mont.mkv",
    ])
    def test_a_name_that_says_only_the_title_is_left_alone(self, name):
        """Its title is the only thing distinguishing it, and rewriting that
        would throw away which language the file is."""
        assert plexnames.alias_renames("Le Seigneur de Val-Mont (1961)",
                                       [name], self.AKA) == {}

    def test_nor_is_a_repeated_year_an_edition(self):
        assert plexnames.alias_renames(
            "Le Seigneur de Val-Mont (1961)",
            ["The Lord of Val-Mont (1961).mkv"], self.AKA) == {}

    def test_and_a_numbered_sequel_is_still_another_film(self):
        assert plexnames.alias_renames(
            "Le Seigneur de Val-Mont (1961)",
            ["The Lord of Val-Mont 2 (1964).mkv"], self.AKA) == {}

    def test_without_the_catalogue_nothing_is_recognised(self):
        assert plexnames.alias_renames(
            "Le Seigneur de Val-Mont (1961)",
            ["The Lord of Val-Mont (1961) English.mkv"], ()) == {}


class TestAPrefixThatIsOnlyOneWordOfTheTitle:
    """A cut that meets a catalogue title on ONE word only is not a cut after
    a title. The head is a prefix of the title the name itself says, and the
    leftover is that title's continuation - which a rename would write twice."""

    def test_a_roman_numeral_does_not_say_a_film(self):
        # "II" folds to "2", and a title written in a script the fold cannot
        # read leaves the same bare numeral in its keys.
        assert plexnames.alias_renames(
            "Hollow Creek II: The Stone (1982)",
            ["II: The Stone (1982).de.srt"],
            ("Hollow Creek II: The Stone", "Б II: Д")) == {}

    def test_nor_does_the_head_of_a_shorter_title(self):
        # "Stone One" reads as "Stone" with its one dropped, and "Stone" on
        # its own is not the film "Stone One".
        assert plexnames.alias_renames(
            "Hollow Creek: Stone One (2024)",
            ["Stone One (2024).es.srt"],
            ("Hollow Creek: Stone One", "Stone One")) == {}

    def test_a_title_said_whole_is_still_a_title(self):
        # The guard is on the meeting and not on the name: a title of several
        # words said whole is still said.
        assert plexnames.alias_renames(
            "Hollow Creek II: The Stone (1982)",
            ["Hollow Creek Stone (1982) Theatrical.srt"],
            ("Hollow Creek II: The Stone", "Hollow Creek Stone")) \
            == {"Hollow Creek Stone (1982) Theatrical.srt":
                "Hollow Creek II: The Stone (1982) Theatrical.srt"}


class TestASourceIsNotAPart:
    """A keyword that is also the name of a SOURCE says which one the file was
    made from. A keyword that only ever names a piece says nothing of the
    kind."""

    @pytest.mark.parametrize("edition", ["DVD", "dvd"])
    def test_a_source_with_no_number_is_an_edition(self, edition):
        assert not plexnames.names_a_part(edition)

    @pytest.mark.parametrize("edition", ["disc", "Disk", "CD", "Pt", "part"])
    def test_but_a_piece_word_with_no_number_is_a_part_that_lost_one(
            self, edition):
        """Which is the thing to report, not to write into an edition tag
        nobody chose."""
        assert plexnames.names_a_part(edition)

    @pytest.mark.parametrize("edition", ["Part 1 - The Escape", "disc 3",
                                         "Part2", "cd.4", "DVD 2", "dvd1"])
    def test_and_a_number_makes_a_part_of_any_of_them(self, edition):
        assert plexnames.names_a_part(edition)

    def test_so_a_source_is_a_file_detail_and_never_an_edition(self):
        """Which disc a file came off is something the download says about
        itself, not a cut of the film: the two sources of one film stop being
        two editions and answer no edition at all."""
        base = "Falcons Forever (1988)"
        assert [plexnames.read_stem(base, base + " " + source)[0]
                for source in ("DVD", "BluRay")] == ["", ""]


class TestTheYearAFileWroteWithoutBrackets:
    """A file named in another language carries its date the way its owner
    wrote it, and either way that date is the folder's rather than part of a
    title a catalogue would know."""

    AKA = ("The Bright Road", "Den Ljusa Vagen")
    BASE = "The Bright Road (1992)"

    def test_the_bare_year_is_read_as_the_folders_own(self):
        assert plexnames.untitled_base("Den Ljusa Vagen 1992", "1992") \
            == "Den Ljusa Vagen"

    def test_but_only_that_year_and_never_another(self):
        """A title may END in a year, and taking it for the date would file the
        film under a name it does not have."""
        assert plexnames.untitled_base("Rivertown 2049", "2017") \
            == "Rivertown 2049"

    def test_a_translated_title_in_parts_is_this_film_in_parts(self):
        assert plexnames.alias_renames(
            self.BASE, ["Den Ljusa Vagen 1992 Part%d.mkv" % part
                        for part in (1, 2)], self.AKA) \
            == {"Den Ljusa Vagen 1992 Part1.mkv": self.BASE + " Part1.mkv",
                "Den Ljusa Vagen 1992 Part2.mkv": self.BASE + " Part2.mkv"}

    def test_and_the_catalogue_recognises_it_under_its_own_title(self):
        assert plexnames.named_by_catalogue(
            ["Den Ljusa Vagen 1992 Part1.mkv"], self.AKA, self.BASE) \
            == {"Den Ljusa Vagen 1992 Part1.mkv": "Den Ljusa Vagen"}


class TestTheWiderReadingsAFolderHasToBeVouchedFor:
    """Two readings say the folder's own name is not the only name its film
    answers to, and neither is anything the two strings could have said."""

    def test_a_spelling_the_caller_vouched_for_brings_a_file_home(self):
        """The file is dated a year off, and something has said the two years
        are one film."""
        assert plexnames.spelling_renames(
            "Dust and Distance (1953)", ["Dust and Distance (1952).mkv"],
            also=("Dust and Distance (1952)",)) \
            == {"Dust and Distance (1952).mkv": "Dust and Distance (1953).mkv"}

    def test_and_without_the_vouching_the_year_stands_where_it_was(self):
        """Which of the two dates is right is not a thing to guess at."""
        assert plexnames.spelling_renames(
            "Dust and Distance (1953)", ["Dust and Distance (1952).mkv"]) \
            == {"Dust and Distance (1952).mkv":
                "Dust and Distance (1953) (1952).mkv"}

    def test_one_letter_wrong_is_read_only_when_typos_are_allowed(self):
        folder = "Thinner Than Air (1935)"
        name = "Thinner Then Air (1935) colorized.mkv"
        assert plexnames.spelling_renames(folder, [name]) == {}
        assert plexnames.spelling_renames(folder, [name], typos=True) \
            == {name: "Thinner Than Air (1935) colorized.mkv"}

    def test_and_the_guess_never_claims_a_name_a_reading_wanted(self):
        """The plain pass runs first and holds every name it takes."""
        folder = "Thinner Than Air (1935)"
        assert plexnames.spelling_renames(
            folder, ["thinner than air (1935).mkv",
                     "Thinner Then Air (1935).mkv"], typos=True) \
            == {"thinner than air (1935).mkv": folder + ".mkv"}

    def test_a_number_is_still_not_a_letter(self):
        """A digit is never a slip: it is the sequel, or the year."""
        assert plexnames.spelling_renames(
            "Falkenauge 2 (1964)", ["Falkenauge 3 (1965).mkv"],
            typos=True) == {}


class TestTheFileNameLimit:
    """A name that will not fit, which is the one thing the tagging can want to
    do that the filesystem refuses outright.

    An id tag is seventeen characters the names did not have, and a
    commentary's transcript is already the film, the track's number and the
    whole of the way the track announces itself. Where the tag pushes one of
    those past the limit it is cut back into the track's name - at the very
    place the transcription cuts its own stem, so the file stays the file the
    next run goes looking for. Nothing else in a movie folder may be cut.
    """

    FOLDER = "Harbour Lights (1979)"

    def _spoken(self, characters: int) -> str:
        """A track name of exactly ``characters``, as a commentary announces
        itself."""
        return ("Commentary by the director and the cast recorded in 2003 "
                * 10)[:characters]

    def _sidecar(self, suffix: str = ".en.srt") -> str:
        """A commentary output as long as one may be: a name that fits, and
        that the id tag and nothing else pushes past the limit."""
        room = plexnames.NAME_MAX_BYTES - len("%s 2 %s" % (self.FOLDER, suffix))
        return "%s 2 %s%s" % (self.FOLDER, self._spoken(room), suffix)

    def test_a_name_is_measured_in_bytes_and_not_in_characters(self):
        assert plexnames.fits_name("é" * 127)
        assert not plexnames.fits_name("é" * 128)

    def test_a_commentary_the_tag_pushes_over_is_cut_into_the_track_name(self):
        name = self._sidecar()
        assert plexnames.fits_name(name)
        cropped: list = []
        over_limit: list = []
        plan = plexnames.folder_renames(
            self.FOLDER, TAG, [self.FOLDER + ".mkv", name], (), None,
            cropped, over_limit)
        target = dict(plan)[name]
        assert over_limit == []
        assert cropped == [(name, target)]
        assert plexnames.fits_name(target)
        assert target.startswith("%s %s.2 Commentary by" % (self.FOLDER, TAG))
        assert target.endswith(".en.srt")

    def test_and_it_is_cut_where_the_transcription_cuts_its_own_stem(self):
        """The two cuts are one cut, or the next run writes the transcript
        again under the name it looked for and did not find."""
        name = self._sidecar()
        plan = plexnames.folder_renames(
            self.FOLDER, TAG, [self.FOLDER + ".mkv", name])
        spoken = name[len("%s 2 " % self.FOLDER):-len(".en.srt")]
        stem = "%s %s.2 %s" % (self.FOLDER, TAG, spoken)
        assert dict(plan)[name] == \
            stem[:plexnames.COMMENTARY_STEM_MAX_BYTES] + ".en.srt"

    def test_every_output_of_one_track_is_cut_to_the_same_stem(self):
        """The opus and the transcript are one commentary, and a cut that took
        them to different names would leave the audio behind."""
        srt, opus = self._sidecar(".en.srt"), self._sidecar(".opus")
        plan = dict(plexnames.folder_renames(
            self.FOLDER, TAG, [self.FOLDER + ".mkv", srt, opus]))
        assert plan[srt][:-len(".en.srt")] == plan[opus][:-len(".opus")]

    def test_a_cut_name_is_left_alone_the_second_time_around(self):
        """The property the whole phase rests on: its own output is no work."""
        name = self._sidecar()
        renamed = dict(plexnames.folder_renames(
            self.FOLDER, TAG, [self.FOLDER + ".mkv", name]))
        assert plexnames.folder_renames(
            self.FOLDER, TAG,
            ["%s %s.mkv" % (self.FOLDER, TAG), renamed[name]]) == []

    def test_a_sidecar_that_is_not_a_commentary_is_refused_whole(self):
        """No track number, so nothing in this name says which part of it a cut
        may reach."""
        room = plexnames.NAME_MAX_BYTES - len("%s .en.srt" % self.FOLDER)
        name = "%s %s.en.srt" % (self.FOLDER, self._spoken(room))
        cropped: list = []
        over_limit: list = []
        plan = plexnames.folder_renames(
            self.FOLDER, TAG, [self.FOLDER + ".mkv", name], (), None,
            cropped, over_limit)
        assert cropped == []
        assert [refused for refused, _target in over_limit] == [name]
        assert name not in dict(plan)

    def test_a_movie_file_is_never_cut_to_fit(self):
        """A film's own name is the film; there is nothing in it to spare."""
        folder = "%s (1979)" % ("Harbour Lights and the Longer Afternoon " * 6)
        name = folder + ".mkv"
        over_limit: list = []
        plan = plexnames.folder_renames(folder, TAG, [name], (), None, None,
                                        over_limit)
        assert [refused for refused, _target in over_limit] == [name]
        assert plan == []

    def test_a_cut_that_would_reach_the_track_number_is_refused(self):
        """The number says which of a film's commentaries the file is of, so a
        name that can only be made to fit by cutting it is not made to fit.

        A film named at just that length: the tag ends where the number begins,
        and every character of the track's own name is already past the limit.
        """
        folder = ("Harbour Lights by Night " * 10)[
            :plexnames.COMMENTARY_STEM_MAX_BYTES - len(TAG) - len(" ") - 2]
        name = "%s 2 Commentary.en.srt" % folder
        assert plexnames.fits_name(name)
        cropped: list = []
        over_limit: list = []
        plexnames.folder_renames(folder, TAG, [folder + ".mkv", name], (),
                                 None, cropped, over_limit)
        assert cropped == []
        assert [refused for refused, _target in over_limit] == [name]

    def test_a_cut_comes_in_under_the_limit_in_bytes(self):
        """A track name of two-byte characters is cut further than a count of
        characters would have cut it."""
        folder = "Härbøür Lights (1979)"
        name = "%s 3 %s.en.srt" % (folder, "é" * 200)
        plan = plexnames.folder_renames(folder, TAG, [folder + ".mkv", name])
        assert plexnames.fits_name(dict(plan)[name])

    def test_the_tag_only_path_cuts_and_refuses_the_same_way(self):
        """A folder nothing can rename still gains its id, and the limit has
        the same say over that name as over any other."""
        commentary = self._sidecar()
        room = plexnames.NAME_MAX_BYTES - len("%s .en.srt" % self.FOLDER)
        stray = "%s %s.en.srt" % (self.FOLDER, self._spoken(room))
        cropped: list = []
        over_limit: list = []
        plexnames.id_tag_renames(TAG, [self.FOLDER + ".mkv", commentary,
                                       stray], cropped, over_limit)
        assert [name for name, _target in cropped] == [commentary]
        assert [name for name, _target in over_limit] == [stray]


class TestConformToFolder:
    """A name that never got the dot before its mkv, brought back to the
    folder's own spelling - and the names that are not the folder's film at all
    left for the caller to report."""

    BASE = "Hollow Ridge (1981)"
    TAG = "{imdb-tt0000001}"

    def test_a_doubled_year_is_the_only_leftover_that_passes(self):
        # The one name in the wild that started this: the year said a second
        # time, the dot before the mkv never written.
        stem = "Hollow Ridge (1981) {imdb-tt0000001} 1981"
        assert plexnames.conform_to_folder(self.BASE, self.TAG, stem) == \
            ("Hollow Ridge (1981) {imdb-tt0000001}", False)

    def test_the_repaired_name_is_the_folder_spelling_with_the_tag(self):
        assert plexnames.conform_to_folder(
            self.BASE, self.TAG, "Hollow Ridge (1981) {imdb-tt0000001} 1981") == \
            ("Hollow Ridge (1981) {imdb-tt0000001}", False)

    def test_the_doubled_year_is_read_bracketed_or_bare(self):
        assert plexnames.conform_to_folder(
            "Film (2020)", self.TAG, "Film 2020 {imdb-tt0000001} 2020") == \
            ("Film (2020) {imdb-tt0000001}", False)

    def test_an_already_conformed_name_comes_back_unchanged(self):
        stem = "Hollow Ridge (1981) {imdb-tt0000001}"
        assert plexnames.conform_to_folder(self.BASE, self.TAG, stem) == \
            (stem, False)

    def test_a_stacking_token_is_read_off_and_kept_last(self):
        assert plexnames.conform_to_folder(
            "Film (2020)", self.TAG, "Film (2020) {imdb-tt0000001} cd2") == \
            ("Film (2020) {imdb-tt0000001} cd2", False)

    def test_a_loose_stacking_token_is_written_back_tight(self):
        assert plexnames.conform_to_folder(
            "Film (2020)", self.TAG, "Film (2020) {imdb-tt0000001} Part 2") == \
            ("Film (2020) {imdb-tt0000001} Part2", False)

    def test_a_doubled_year_and_a_part_are_both_accounted_for(self):
        assert plexnames.conform_to_folder(
            "Film (2020)", self.TAG, "Film (2020) {imdb-tt0000001} 2020 cd2") == \
            ("Film (2020) {imdb-tt0000001} cd2", False)

    def test_a_word_of_its_own_is_unfixable(self):
        # An edition the folder's spelling does not name: the caller reports
        # it rather than guess at what the word is for.
        assert plexnames.conform_to_folder(
            "Film (2020)", self.TAG, "Film (2020) {imdb-tt0000001} Remastered") \
            == ("", True)

    def test_a_word_the_folder_never_said_is_unfixable(self):
        assert plexnames.conform_to_folder(
            "The Grey and Winding Marsh (1981)", self.TAG,
            "The Grey Marsh (1981) {imdb-tt0000001}") == ("", True)

    def test_a_year_grown_onto_a_part_word_is_not_read_as_a_part(self):
        assert plexnames.conform_to_folder(
            "Film (1981)", self.TAG, "Film (1981) {imdb-tt0000001} Part1981") \
            == ("", True)

    def test_a_name_with_no_tag_is_not_conformed(self):
        assert plexnames.conform_to_folder(
            self.BASE, self.TAG, "Hollow Ridge (1981) 1981") == ("", False)

    def test_a_name_with_another_tag_is_not_conformed(self):
        assert plexnames.conform_to_folder(
            self.BASE, self.TAG,
            "Hollow Ridge (1981) {tmdb-9} 1981") == ("", False)

    def test_a_folder_with_no_tag_conforms_nothing(self):
        assert plexnames.conform_to_folder(
            "Hollow Ridge (1981)", "",
            "Hollow Ridge (1981) 1981") == ("", False)


class TestIdKey:
    """The key a film is recorded under across runs: its id, and the edition
    and part that keep two versions or two halves of it apart."""

    def test_the_file_s_own_id(self):
        assert plexnames.id_key(
            "Films/The Movie (1999)/The Movie (1999) %s.mkv" % TAG) == TAG

    def test_the_folder_s_id_when_the_file_has_none(self):
        assert plexnames.id_key(
            "Films/The Movie (1999) {tmdb-42}/The Movie (1999).mkv") \
            == "{tmdb-42}"

    def test_an_edition_and_a_part_are_part_of_the_key(self):
        assert plexnames.id_key(
            "F/The Movie (1999) %s {edition-Colorized} Part2.mkv" % TAG) \
            == TAG + " {edition-Colorized} Part2"

    def test_an_untagged_film_has_no_key(self):
        assert plexnames.id_key("Films/The Movie (1999)/The Movie (1999).mkv") \
            == ""


class TestTheNamingSetting:
    """The mediaServerNaming setting: which server the names are written for."""

    def test_the_default_is_plex(self):
        assert plexnames.naming_style() == "plex"

    def test_the_value_is_read_case_insensitively(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "JELLYFIN")
        assert plexnames.naming_style() == "jellyfin"

    def test_a_server_the_table_does_not_know_is_refused(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "kodi")
        with pytest.raises(clioptions.UsageError) as error:
            plexnames.naming_style()
        assert '"kodi"' in error.value.message
        assert "plex" in error.value.message
        assert "jellyfin" in error.value.message

    def test_an_empty_setting_follows_the_media_server(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "")
        monkeypatch.setenv("mediaServer", "jellyfin")
        assert plexnames.naming_style() == "jellyfin"

    def test_unset_it_follows_the_media_server(self, monkeypatch):
        monkeypatch.delenv("mediaServerNaming", raising=False)
        monkeypatch.setenv("mediaServer", "jellyfin")
        assert plexnames.naming_style() == "jellyfin"

    def test_set_it_wins_over_the_media_server(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "plex")
        monkeypatch.setenv("mediaServer", "jellyfin")
        assert plexnames.naming_style() == "plex"

    def test_both_is_a_way_to_write_names_and_no_server(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "both")
        assert plexnames.naming_style() == "both"
        monkeypatch.setenv("mediaServer", "both")
        with pytest.raises(clioptions.UsageError):
            mediaserver.provider()

    def test_a_media_server_the_registry_does_not_know_is_refused(self, monkeypatch):
        monkeypatch.delenv("mediaServerNaming", raising=False)
        monkeypatch.setenv("mediaServer", "kodi")
        with pytest.raises(clioptions.UsageError) as error:
            plexnames.naming_style()
        assert "mediaServer setting" in error.value.message


class TestWritingForBoth:
    """Names that Plex and Jellyfin both read."""

    FILM = "Film (2020) {imdb-tt0120737}"

    @pytest.fixture(autouse=True)
    def both(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "both")

    @pytest.mark.parametrize("edition", ["", "Colorized", "Colorized AV1"])
    @pytest.mark.parametrize("part", ["", "Part1"])
    def test_a_name_is_read_back_as_it_was_written(self, edition, part):
        tag = plexnames.id_tag("imdb", "tt0120737")
        stem = plexnames.plex_stem("Film (2020)", tag, edition, part)
        assert stem == self.FILM + (" - {edition-%s}" % edition if edition else "") \
            + (" - " + part if part else "")
        assert plexnames.read_stem("Film (2020)", stem) == (edition, part)
        assert plexnames.film_key(stem) == "Film (2020)"

    def test_the_converted_copy_is_marked_with_the_tag(self):
        for stem, copy in (
                ("", " - {edition-AV1}"), (" - Part1", " - {edition-AV1} - Part1"),
                (" - {edition-Colorized}", " - {edition-Colorized AV1}")):
            assert plexnames.converted_stem(self.FILM + stem) == self.FILM + copy
            assert plexnames.is_converted_copy(self.FILM + copy + ".mkv")


class TestWritingForJellyfin:
    """The names as the run writes them with the setting on jellyfin."""

    def test_the_id_tag_is_written_its_way(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        assert plexnames.id_tag("imdb", "tt0120737") == "[imdbid-tt0120737]"
        assert plexnames.id_tag("tmdb", "12345") == "[tmdbid-12345]"

    def test_the_edition_is_written_as_a_version_label(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        assert plexnames.plex_stem(
            "Film (2020)", "[imdbid-tt0120737]", "Colorized", "") \
            == "Film (2020) [imdbid-tt0120737] - Colorized"
        assert plexnames.plex_stem(
            "Film (2020)", "[imdbid-tt0120737]", "Colorized", "Part1") \
            == "Film (2020) [imdbid-tt0120737] - Colorized - Part1"
        assert plexnames.plex_stem(
            "Film (2020)", "[imdbid-tt0120737]", "", "Part1") \
            == "Film (2020) [imdbid-tt0120737] - Part1"
        assert plexnames.plex_stem("Film (2020)", "", "Colorized", "") \
            == "Film (2020) - Colorized"

    def test_the_converted_copy_is_marked_its_way(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        assert plexnames.converted_stem("Film (2020) [imdbid-tt0120737]") \
            == "Film (2020) [imdbid-tt0120737] - AV1"
        assert plexnames.converted_stem(
            "Film (2020) [imdbid-tt0120737] - Colorized") \
            == "Film (2020) [imdbid-tt0120737] - Colorized AV1"
        assert plexnames.converted_stem(
            "Film (2020) [imdbid-tt0120737] - Colorized Part1") \
            == "Film (2020) [imdbid-tt0120737] - Colorized AV1 - Part1"
        assert plexnames.converted_stem(
            "Film (2020) [imdbid-tt0120737] Part1") \
            == "Film (2020) [imdbid-tt0120737] - AV1 - Part1"

    def test_the_mark_is_read_back_its_way(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        assert plexnames.is_converted_copy(
            "Film (2020) [imdbid-tt0120737] - AV1.mkv")
        assert plexnames.is_converted_copy(
            "Film (2020) [imdbid-tt0120737] - Colorized AV1 Part1.mkv")
        assert not plexnames.is_converted_copy(
            "Film (2020) [imdbid-tt0120737] - Colorized.mkv")
        # ...and the Plex mark still is, whatever the setting writes now.
        assert plexnames.is_converted_copy(
            "Film (2020) {imdb-tt0120737} {edition-AV1}.mkv")


class TestReadingEitherWay:
    """Names written either way, read back by a run set for either."""

    def test_a_jellyfin_folder_is_read_back(self):
        assert plexnames.untagged_base(
            "Film (2020) [imdbid-tt0120737]") \
            == ("Film (2020)", "[imdbid-tt0120737]")
        assert plexnames.untagged_base(
            "Film (2020) [imdb-tt0120737]") \
            == ("Film (2020)", "[imdb-tt0120737]")
        assert plexnames.untagged_base(
            "Film (2020) {tmdbid-12345}") == ("Film (2020)", "{tmdbid-12345}")

    def test_the_version_label_is_read_as_an_edition(self):
        assert plexnames.read_stem(
            "Film (2020)", "Film (2020) [imdbid-tt0120737] - Colorized") \
            == ("Colorized", "")
        assert plexnames.read_stem(
            "Film (2020)", "Film (2020) [imdbid-tt0120737] - colorized") \
            == ("Colorized", "")
        assert plexnames.read_stem(
            "Film (2020)",
            "Film (2020) [imdbid-tt0120737] - Colorized Part1") \
            == ("Colorized", "Part1")

    def test_the_label_comes_off_the_film_key_where_a_tag_is_written(self):
        assert plexnames.film_key(
            "Film (2020) [imdbid-tt0120737] - Colorized") == "Film (2020)"
        assert plexnames.film_key(
            "Film (2020) [imdbid-tt0120737] - Colorized Part1") \
            == "Film (2020)"
        assert plexnames.film_key(
            "Film (2020) %s {edition-Colorized}" % TAG) == "Film (2020)"

    def test_a_part_s_own_name_is_not_a_version_label(self):
        assert plexnames.film_key(
            "The Film (1961) %s Part 1 - The Escape" % TAG) \
            == "The Film (1961) Part 1 - The Escape"

    def test_a_dash_with_no_tag_on_either_side_stays(self):
        assert plexnames.film_key("Film (2020) - The Sequel") \
            == "Film (2020) - The Sequel"

    def test_the_id_is_read_the_same_under_either_writing(self):
        assert plexnames.id_of("Film (2020) [imdbid-tt0120737]") \
            == ("imdb", "tt0120737")
        assert plexnames.id_of("Film (2020) {tmdbid-12345}") \
            == ("tmdb", "12345")
        assert plexnames.canonical_id("[imdbid-tt0120737]") \
            == "{imdb-tt0120737}"
        assert plexnames.canonical_id("[tmdb-12345]") == "{tmdb-12345}"
        assert plexnames.canonical_id("{imdb-tt0120737}") \
            == "{imdb-tt0120737}"

    def test_the_key_follows_the_film_across_a_switch(self):
        assert plexnames.id_key(
            "F/Film (2020) [imdbid-tt0120737]/"
            "Film (2020) [imdbid-tt0120737] - Colorized.mkv") \
            == "{imdb-tt0120737} {edition-Colorized}"
        assert plexnames.id_key(
            "F/Film (2020) {imdb-tt0120737}/"
            "Film (2020) {imdb-tt0120737} {edition-Colorized}.mkv") \
            == "{imdb-tt0120737} {edition-Colorized}"

    def test_a_name_is_tagged_after_the_year_its_way(self):
        assert plexnames.retag("Film (2020)", "[imdbid-tt0120737]") \
            == "Film (2020) [imdbid-tt0120737]"
        assert plexnames.retag("Film (2020) - Colorized", "[imdbid-tt0120737]") \
            == "Film (2020) [imdbid-tt0120737] - Colorized"
        assert plexnames.retag("The Film (1961) Part 1 - The Escape", TAG) \
            == "The Film (1961) %s Part 1 - The Escape" % TAG

    def test_a_label_is_kept_whole_from_the_name_cleaner(self):
        assert plexnames.split_tags(
            "Film (2020) [imdbid-tt0120737] - Director's Cut") \
            == ("Film (2020)", "[imdbid-tt0120737] - Director's Cut")


class TestSwitchingTheServer:
    """A library named for one server, met by a run set for the other."""

    def test_plain_names_are_written_its_way(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        plan = plexnames.folder_renames(
            "Film (2020)", "[imdbid-tt0120737]",
            ["Film (2020).mkv", "Film (2020) - Colorized.mkv"])
        assert plan == [("Film (2020) - Colorized.mkv",
                         "Film (2020) [imdbid-tt0120737] - Colorized.mkv"),
                        ("Film (2020).mkv",
                         "Film (2020) [imdbid-tt0120737].mkv")]

    def test_the_names_a_run_wrote_are_its_own_output(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        assert plexnames.folder_renames(
            "Film (2020)", "[imdbid-tt0120737]",
            ["Film (2020) [imdbid-tt0120737] - Colorized.mkv",
             "Film (2020) [imdbid-tt0120737].mkv"]) == []

    def test_a_plex_library_is_met_its_way(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        plan = plexnames.folder_renames(
            "Film (2020)", "[imdbid-tt0120737]",
            ["Film (2020) {imdb-tt0120737} {edition-Colorized}.mkv"])
        assert plan == [("Film (2020) {imdb-tt0120737} {edition-Colorized}.mkv",
                         "Film (2020) [imdbid-tt0120737] - Colorized.mkv")]


class TestACommentaryTitledByItsName:
    """Jellyfin reads a sidecar's title out of its name - the part between the
    film and the language - and Plex reads none, so the track's number is held
    off the film by a dot whichever server the names are for, and the
    commentary's name is the title Jellyfin's player shows. A transcript an
    older run held off with a space is renamed in place."""

    FOLDER = "Film Of The Night (1983)"
    JTAG = "[imdbid-tt0000001]"
    PLEX_TALK = " 2 Commentary By Two People.en.srt"
    JELLY_TALK = ".2 Commentary By Two People.en.srt"

    def test_the_number_is_held_off_by_a_dot(self):
        assert plexnames.COMMENTARY_SEPARATOR == "."

    def test_a_spaced_transcript_is_renamed_for_jellyfin(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        named = self.FOLDER + " " + self.JTAG
        assert plexnames.folder_renames(
            self.FOLDER, self.JTAG,
            [named + ".mkv", named + self.PLEX_TALK,
             named + " 2 Commentary By Two People.opus"]) == [
            (named + self.PLEX_TALK, named + self.JELLY_TALK),
            (named + " 2 Commentary By Two People.opus",
             named + ".2 Commentary By Two People.opus")]

    def test_and_for_plex_too(self):
        named = self.FOLDER + " " + TAG
        assert plexnames.folder_renames(
            self.FOLDER, TAG, [named + ".mkv", named + self.PLEX_TALK]) == [
            (named + self.PLEX_TALK, named + self.JELLY_TALK)]

    def test_with_an_edition_the_dot_follows_the_whole_film_name(self, monkeypatch):
        """The transcript belongs to the version whose whole name it starts
        with - edition and all - and Jellyfin attaches it to that one only."""
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        film = self.FOLDER + " " + self.JTAG + " - Director's Cut"
        assert plexnames.folder_renames(
            self.FOLDER, self.JTAG, [film + ".mkv", film + self.JELLY_TALK]) == []

    def test_a_second_run_has_nothing_to_do(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        named = self.FOLDER + " " + self.JTAG
        assert plexnames.folder_renames(
            self.FOLDER, self.JTAG, [named + ".mkv", named + self.JELLY_TALK]) == []

    def test_a_plain_sidecar_is_no_commentary_output(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        named = self.FOLDER + " " + self.JTAG
        assert plexnames.folder_renames(
            self.FOLDER, self.JTAG, [named + ".mkv", named + ".en.forced.srt"]) == []

    def test_a_dotted_transcript_is_cut_only_into_its_name(self):
        wanted = self.FOLDER + " " + self.JTAG
        tail = ".2 " + "Commentary " * 40 + ".en.srt"
        cut = plexnames.crop_commentary(wanted, tail)
        assert cut.startswith(wanted + ".2 Commentary") and cut.endswith(".en.srt")
        assert plexnames.fits_name(cut)


class TestAFilmNotMatroskaYet:
    """A main movie stays the video it arrived as until the improve remux
    writes it into Matroska, and is a film to every phase before that."""

    @pytest.mark.parametrize("name", [
        "The Movie (1999).mkv", "The Movie (1999).mp4",
        "The Movie (1999).M4V", "The Movie (1999).webm"])
    def test_it_is_a_movie_file(self, name):
        assert plexnames.is_movie_file(name) is True

    @pytest.mark.parametrize("name", [
        "The Movie (1999).en.srt", "The Movie (1999) - old.mp4",
        "The Movie (1999).nfo"])
    def test_and_its_sidecars_and_kept_copy_are_not(self, name):
        assert plexnames.is_movie_file(name) is False

    def test_its_stem_takes_the_extension_off_whatever_its_length(self):
        assert plexnames.video_stem("The Movie (1999).webm") == \
            "The Movie (1999)"
        assert plexnames.video_stem("The Movie (1999).en.srt") == \
            "The Movie (1999).en.srt"

    def test_its_subtitles_follow_it_through_a_retag(self):
        tag = "[imdbid-tt0000001]"
        assert plexnames.id_tag_renames(
            tag, ["The Movie (1999).webm", "The Movie (1999).en.srt"]) == [
            ("The Movie (1999).en.srt", "The Movie (1999) %s.en.srt" % tag),
            ("The Movie (1999).webm", "The Movie (1999) %s.webm" % tag)]


class TestAPartHeldOffWithADash:
    """" - Part1", as Jellyfin's versions need it, beside "Part1"."""

    BASE = "Moss (1999)"
    STEMS = [(edition, part) for edition in (
        "", "Director's Cut", "AV1", "Director's Cut AV1")
        for part in ("", "Part1", "cd2")]

    @pytest.mark.parametrize("server,tag", [
        ("plex", "{imdb-tt0000001}"), ("jellyfin", "[imdbid-tt0000001]")])
    @pytest.mark.parametrize("edition,part", STEMS)
    def test_what_is_written_is_read_back_and_written_the_same(
            self, monkeypatch, server, tag, edition, part):
        monkeypatch.setenv("mediaServerNaming", server)
        stem = plexnames.plex_stem(self.BASE, tag, edition, part)
        assert plexnames.read_stem(self.BASE, stem) == (edition, part)
        assert plexnames.film_key(stem) == self.BASE
        assert plexnames.folder_renames(self.BASE, tag, [stem + ".mkv"]) == []
        bare = plexnames.plex_stem(self.BASE, "", edition, part)
        assert plexnames.retag(bare, tag) == stem
        assert plexnames.split_tags(stem) == (
            self.BASE, stem[len(self.BASE) + 1:])
        if "AV1" not in edition:
            converted = plexnames.converted_stem(stem)
            assert converted == plexnames.plex_stem(
                self.BASE, tag, (edition + " AV1").strip(), part)
            assert plexnames.is_converted_copy(converted + ".mkv")

    @pytest.mark.parametrize("stem,key", [
        ("Moss (1999) - Part1", "Moss (1999)"),
        ("Moss (1999) - Part - 6", "Moss (1999)"),
        ("Moss (1999) {imdb-tt0000001} - {edition-Director's Cut} - Part1",
         "Moss (1999)"),
        ("Moss (1999) - The Sequel - Part1", "Moss (1999) - The Sequel")])
    def test_the_dash_is_no_part_of_the_film(self, stem, key):
        assert plexnames.film_key(stem) == key

    def test_a_folder_named_with_a_space_is_put_right(self, monkeypatch):
        monkeypatch.setenv("mediaServerNaming", "jellyfin")
        tag = "[imdbid-tt0000001]"
        assert plexnames.folder_renames(self.BASE, tag, [
            "Moss (1999) %s - Director's Cut Part1.mkv" % tag,
            "Moss (1999) %s Part1.mkv" % tag,
            "Moss (1999) %s Part1.en.srt" % tag]) == [
            ("Moss (1999) %s - Director's Cut Part1.mkv" % tag,
             "Moss (1999) %s - Director's Cut - Part1.mkv" % tag),
            ("Moss (1999) %s Part1.en.srt" % tag,
             "Moss (1999) %s - Part1.en.srt" % tag),
            ("Moss (1999) %s Part1.mkv" % tag,
             "Moss (1999) %s - Part1.mkv" % tag)]

    def test_a_name_with_the_dash_is_the_folder_s_own(self, monkeypatch):
        tag = "{imdb-tt0000001}"
        assert plexnames.conform_to_folder(
            self.BASE, tag, "Moss (1999) %s - Part1" % tag) \
            == ("Moss (1999) %s Part1" % tag, False)
