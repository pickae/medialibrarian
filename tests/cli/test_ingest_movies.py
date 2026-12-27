"""The white box for medialib/cli/ingest_movies.py.

The naming and classification rules. `is_commentary_name` and `normalize_title`
are library functions with white boxes of their own, so what is here is the five
rules this script owns.
"""

import os

import pytest

from medialib.cli import ingest_movies as im
from medialib.cli import ingest_movies_layout as layoutphase
from medialib.cli import ingest_movies_mux as muxphase
from medialib.cli import ingest_movies_run as run
from medialib.cli import ingest_movies_tracks as trackmodel
from medialib.lib import clioptions

pytestmark = pytest.mark.pure


class TestRename:
    """The movie-specific rules layered on the shared cleaner: dots and
    underscores to spaces, an empty trailing bracket pair dropped, whitespace
    collapsed, and a trailing four-digit year wrapped in parentheses."""

    @pytest.mark.parametrize("raw", ["Some.Movie.Title", "Some_Movie_Title",
                                     "Some.Movie_Title"])
    def test_dots_and_underscores_become_spaces(self, raw):
        assert layoutphase.rename(raw) == "Some Movie Title"

    def test_whitespace_runs_collapse(self):
        assert layoutphase.rename("Some    Movie") == "Some Movie"

    def test_leading_and_trailing_whitespace_is_trimmed(self):
        assert layoutphase.rename("   Some Movie   ") == "Some Movie"

    def test_an_apostrophe_does_not_break_the_collapse(self):
        """The apostrophe itself is dropped earlier by the shared cleaner's
        punctuation pass; what matters here is that the name comes through
        collapsed rather than the whole rename failing."""
        assert layoutphase.rename("Dante's   Peak") == "Dantes Peak"

    @pytest.mark.parametrize("tagged", [
        "Some Movie (2020) {imdb-tt0120737}",
        "Some Movie (2020) {imdb-tt0120737} {edition-Director's Cut}",
        "Some Movie (2020) {imdb-tt0120737} {edition-Colorized} Part.2"])
    def test_a_plex_tag_comes_through_exactly_as_written(self, tagged):
        """Every rule here would change one: the apostrophe pass renames the
        edition, and the dot pass unstacks a "Part.2". A tag is a convention
        rather than a release's noise, and the sidecars are named after it."""
        assert layoutphase.rename(tagged) == tagged

    def test_the_title_in_front_of_a_tag_is_still_cleaned(self):
        assert layoutphase.rename("Some.Movie_2020 {imdb-tt0120737}") \
            == "Some Movie (2020) {imdb-tt0120737}"

    @pytest.mark.parametrize("raw", ["Some Movie ()", "Some Movie ( )"])
    def test_an_empty_trailing_bracket_pair_is_dropped(self, raw):
        """A film whose year was stripped by an earlier pass is otherwise left
        with a bare "()" hanging off it."""
        assert layoutphase.rename(raw) == "Some Movie"

    @pytest.mark.parametrize("raw,expected", [
        ("Some Movie 1999", "Some Movie (1999)"),
        ("Some.Movie.2018", "Some Movie (2018)"),
        ("Some Movie-2004", "Some Movie (2004)"),
        ("Some Movie-Sequel 2002", "Some Movie-Sequel (2002)"),
    ])
    def test_a_trailing_year_is_parenthesised(self, raw, expected):
        assert layoutphase.rename(raw) == expected

    def test_a_number_no_film_can_be_dated_stays_in_the_title(self):
        assert layoutphase.rename("Some.Movie.2099") == "Some Movie 2099"

    def test_an_already_parenthesised_year_is_left_alone(self):
        """The pattern is four digits, so the last four characters of an
        already-wrapped year are "999)" and match nothing."""
        assert layoutphase.rename("Some Movie (1999)") == "Some Movie (1999)"

    def test_a_trailing_non_year_number_is_not_parenthesised(self):
        assert layoutphase.rename("Movie 3001") == "Movie 3001"

    def test_a_leading_find_prefix_survives_the_dots_pass(self):
        """The rename phases feed paths straight from `find .`, so the leading
        "./" must survive becoming "  "."""
        assert layoutphase.rename("./Some.Movie.1999") == "./Some Movie (1999)"

    def test_it_is_idempotent_on_its_own_output(self):
        """The rename phases repeat until the names stabilise, so a name that is
        already clean has to come back unchanged."""
        once = layoutphase.rename("Some.Movie.1999")
        assert layoutphase.rename(once) == once


class TestAudioStreamIndex:
    """mkvmerge's single cross-type track number as the 0-based per-type index
    ffmpeg's "-map 0:a:N" wants: how many audio tracks precede it."""

    @pytest.mark.parametrize("track,types,expected", [
        (2, ["video", "audio"], 0),
        (3, ["video", "audio", "audio"], 1),
        (4, ["video", "audio", "audio", "audio"], 2),
    ])
    def test_the_ordinary_layout(self, track, types, expected):
        assert trackmodel.audio_stream_index(track, types) == expected

    @pytest.mark.parametrize("track,types,expected", [
        (4, ["video", "audio", "subtitles", "audio"], 1),
        (4, ["video", "subtitles", "subtitles", "audio"], 0),
    ])
    def test_subtitles_between_the_audio_tracks_do_not_count(self, track,
                                                             types, expected):
        assert trackmodel.audio_stream_index(track, types) == expected

    @pytest.mark.parametrize("track,expected", [(1, 0), (2, 1)])
    def test_a_file_with_no_video_at_all(self, track, expected):
        assert trackmodel.audio_stream_index(track, ["audio", "audio"]) == expected

    def test_the_type_match_is_a_substring_match(self):
        """mkvmerge's type strings are the spelled-out plurals."""
        assert trackmodel.audio_stream_index(3, ["video", "audio", "subtitles"]) == 1


class TestIsImageSubCodec:
    """The three bitmap subtitle codecs, as mkvmerge spells them."""

    @pytest.mark.parametrize("codec", ["S_HDMV/PGS", "S_VOBSUB", "S_DVBSUB"])
    def test_a_bitmap_codec_is_one(self, codec):
        assert trackmodel.is_image_sub_codec(codec) is True

    def test_the_match_is_case_insensitive(self):
        assert trackmodel.is_image_sub_codec("s_hdmv/pgs") is True

    @pytest.mark.parametrize("codec", ["S_TEXT/UTF8", "S_TEXT/ASS",
                                       "S_TEXT/SSA", "S_TEXT/WEBVTT", ""])
    def test_a_text_codec_is_not(self, codec):
        assert trackmodel.is_image_sub_codec(codec) is False


class TestIsBonusFolder:
    """Film folder, or bonus material?

    A wrong answer either skips a film entirely or treats a two-minute trailer as
    a feature. The enum is DERIVED from the category table, and that derivation is
    the property worth pinning: every folder the classifier can sort an extra
    into has to be recognised here, whatever the table is revised to say.
    """

    @pytest.mark.parametrize("subfolder",
                             [name for name, _keywords in im.BONUS_CATEGORIES])
    def test_every_category_folder_is_bonus_material(self, subfolder):
        assert im.is_bonus_folder("./A Film (2020)/" + subfolder) is True

    def test_featurettes_is_too(self):
        """Not a row of the table - it is the folder extras land in before they
        are sorted into those."""
        assert im.is_bonus_folder("./A Film (2020)/Featurettes") is True

    @pytest.mark.parametrize("spelling", ["Extras", "extras", "EXTRAS",
                                          "Movie Extras"])
    def test_an_extras_folder_in_any_case(self, spelling):
        """What a release brings before anything has been renamed."""
        assert im.is_bonus_folder("./A Film (2020)/" + spelling) is True

    @pytest.mark.parametrize("folder", [
        "./A Film (2020)", "./The Other Guys (2010)",
        "./Trailers of Doom (2001)", "./Box Set/Film (1999)",
    ])
    def test_a_film_folder_is_not(self, folder):
        """Including the ones whose TITLE contains a category word: the match is
        on the END of the folder name, and a film folder ends in its year."""
        assert im.is_bonus_folder(folder) is False

    def test_a_trailing_slash_makes_no_difference(self):
        assert im.is_bonus_folder("./A Film (2020)/Featurettes/") is True


class TestIsLosslessTrackCodec:
    """Which Matroska audio tracks get an opus.

    Read from mkvmerge's codec_id, which wraps the codec in "A_..." and sometimes
    a suffix, so the enum is matched as a substring.
    """

    @pytest.mark.parametrize("codec", [
        "A_FLAC", "A_TRUEHD", "A_DTS", "A_DTS/EXPRESS", "A_PCM/INT/LIT",
        "A_PCM/FLOAT/IEEE", "A_APE",
    ])
    def test_a_lossless_track_codec_is_transcoded(self, codec):
        assert trackmodel.is_lossless_track_codec(codec) is True

    @pytest.mark.parametrize("codec", ["A_AC3", "A_EAC3", "A_AAC", "A_OPUS",
                                       "A_VORBIS", "A_MPEG/L3", ""])
    def test_a_lossy_one_is_not(self, codec):
        assert trackmodel.is_lossless_track_codec(codec) is False

    def test_the_codec_id_is_matched_case_insensitively(self):
        assert trackmodel.is_lossless_track_codec("a_flac") is True


class TestBonusCategoryFor:
    """Which Plex folder an extra belongs in. The table's order is the priority:
    the first matching category wins."""

    @pytest.mark.parametrize("name,expected", [
        ("The Making Of.mkv", "Behind The Scenes"),
        ("Deleted Scene 3.mkv", "Deleted Scenes"),
        ("Alternate Ending.mkv", "Deleted Scenes"),
        ("Interview with the Director.mkv", "Interviews"),
        ("Interviews.mkv", "Interviews"),
        ("A Short Interview with the Director.mkv", "Interviews"),
        ("A Short.mkv", "Shorts"),
        ("Animated Shorts.mkv", "Shorts"),
        ("Short_Film.mkv", "Shorts"),
        ("Theatrical Trailer.mkv", "Trailers"),
        ("Trailers.mkv", "Trailers"),
        ("Preview.mkv", "Trailers"),
        ("TV Spot.mkv", "Trailers"),
        ("TVSpot.mkv", "Trailers"),
        ("TV Promo.mkv", "Trailers"),
        ("Blooper Reel.mkv", "Scenes"),
        ("Gag Reel.mkv", "Scenes"),
        ("Screen Test.mkv", "Scenes"),
        ("Screentest.mkv", "Scenes"),
        ("Critical Review.mkv", "Other"),
        ("Audience Q & A.mkv", "Interviews"),
        ("Cast Roundtable.mkv", "Interviews"),
        ("Gespräch mit dem Regisseur.mkv", "Interviews"),
        ("Conversazione con la regista.mkv", "Interviews"),
        ("Hinter den Kulissen.mkv", "Behind The Scenes"),
        ("Detras de las camaras.mkv", "Behind The Scenes"),
        ("Scenes coupees.mkv", "Deleted Scenes"),
        ("Sce\u0300nes coupe\u0301es.mkv", "Deleted Scenes"),
        ("Unused Footage.mkv", "Deleted Scenes"),
        ("Cortometraggio.mkv", "Shorts"),
        ("Bande-annonce VF.mkv", "Trailers"),
        ("Sneak Peek.mkv", "Trailers"),
        ("Tomas Falsas.mkv", "Scenes"),
        ("Trivia Track.mkv", "Other"),
    ])
    def test_a_keyword_lands_its_extra(self, name, expected):
        assert im.bonus_category_for(name) == expected

    @pytest.mark.parametrize("name", [
        "Feature Film.mkv",
        "Spotlight on the Score.mkv",
        "The Contest Winners.mkv",
        "Latest News.mkv",
        "Greatest Moments.mkv",
        "Engagement Party Scene.mkv",
        "Chateau Tour.mkv",
        "Shortened Opening.mkv",
        "Promotional Gallery.mkv",
        "Featurette.mkv",
        "Photo Gallery.mkv",
        "Storyboard Comparison.mkv",
        "Making the Music.mkv",
        "Going Gaga.mkv",
        "The Quietest Moment.mkv",
        "The Promontory.mkv",
    ])
    def test_false_positives_and_unmatched_names_stay_put(self, name):
        """Substrings inside longer words (spot in Spotlight, test in
        Contest/Latest/Greatest, gag in Engagement, chat in Chateau, short in
        Shortened, promo in Promotional) must not misclassify an extra, and
        names with no matching keyword stay unmatched for the optional model."""
        assert im.bonus_category_for(name) == ""

    @pytest.mark.parametrize("category, keyword", [
        (category, keyword) for category, keywords in im.BONUS_CATEGORIES
        for keyword in keywords])
    def test_no_earlier_row_takes_a_keyword(self, category, keyword):
        assert im.bonus_category_for(keyword + ".mkv") == category
        assert im.bonus_category_for(keyword.upper() + ".mkv") == category

    def test_the_first_matching_row_wins(self):
        """"short" comes before "trailer", so a name holding both lands in
        Shorts; "interview" comes before "short", so a short interview lands
        in Interviews."""
        assert im.bonus_category_for("Short Trailer.mkv") == "Shorts"
        assert im.bonus_category_for("A Short Interview.mkv") == "Interviews"


class TestLanguageAllowed:
    """Which languages the improved copy keeps: the first audio track's and
    the kept languages, plus the ones there is nothing to judge."""

    @pytest.mark.parametrize("language", ["eng", "en", "ENG"])
    def test_english_is_kept_by_default(self, language):
        assert trackmodel.language_allowed(language, "ger") is True

    def test_and_so_is_the_first_audio_tracks_own_language(self):
        assert trackmodel.language_allowed("ger", "ger") is True

    @pytest.mark.parametrize("language", ["", "null", "und"])
    def test_a_language_there_is_nothing_to_judge_is_kept(self, language):
        assert trackmodel.language_allowed(language, "ger") is True

    def test_no_linguistic_content_is_kept(self):
        """zxx is an isolated score or effects, not a second soundtrack."""
        assert trackmodel.language_allowed("zxx", "ger") is True

    @pytest.mark.parametrize("language", ["fra", "spa", "ita"])
    def test_any_other_language_is_excessive(self, language):
        assert trackmodel.language_allowed(language, "ger") is False

    @pytest.mark.parametrize("language", ["de", "deu", "ger"])
    def test_a_kept_language_is_kept_however_it_is_spelled(self, language):
        """The match goes through languages.speaks: the two-letter code, the
        639-2/T and the 639-2/B spelling are all the same German."""
        assert trackmodel.language_allowed(language, "jpn", ("de",)) is True

    @pytest.mark.parametrize("language", ["ita", "spa", "fra"])
    def test_a_language_not_kept_is_excessive_with_another_setting(self, language):
        assert trackmodel.language_allowed(language, "jpn", ("de",)) is False

    def test_english_is_kept_only_while_the_setting_names_it(self):
        assert trackmodel.language_allowed("eng", "jpn", ("de",)) is False
        assert trackmodel.language_allowed("eng", "jpn", ("de", "en")) is True

    def test_every_language_the_setting_names_is_kept(self):
        assert trackmodel.language_allowed("ita", "jpn", ("de", "it")) is True
        assert trackmodel.language_allowed("fra", "jpn", ("de", "it")) is False


class TestTheKeptLanguagesSetting:
    """keepLanguages: the setting's value, read once and held as a tuple of
    codes, refused when the language table does not know a code."""

    def test_unset_is_english(self, monkeypatch):
        monkeypatch.delenv("keepLanguages", raising=False)
        assert trackmodel.kept_languages() == ("en",)

    def test_empty_is_the_unset_one(self, monkeypatch):
        monkeypatch.setenv("keepLanguages", "")
        assert trackmodel.kept_languages() == ("en",)

    def test_the_list_is_held_in_order_and_the_commas_and_spaces_are_gone(
            self, monkeypatch):
        monkeypatch.setenv("keepLanguages", " de , fr,it")
        assert trackmodel.kept_languages() == ("de", "fr", "it")

    def test_a_code_is_read_the_way_the_table_spells_it(self, monkeypatch):
        monkeypatch.setenv("keepLanguages", "DE")
        assert trackmodel.kept_languages() == ("de",)

    def test_a_code_iso_does_not_know_is_refused(self, monkeypatch):
        monkeypatch.setenv("keepLanguages", "en,xx")
        with pytest.raises(clioptions.UsageError) as error:
            trackmodel.kept_languages()
        assert '"xx"' in error.value.message

    def test_every_refusal_names_every_unknown_code(self, monkeypatch):
        monkeypatch.setenv("keepLanguages", "xx,yy")
        with pytest.raises(clioptions.UsageError) as error:
            trackmodel.kept_languages()
        assert '"xx"' in error.value.message
        assert '"yy"' in error.value.message


class TestTheFilmsOriginalLanguage:
    """With TMDb's word for the language a film was made in, that language and
    English are kept in place of the first audio track's."""

    def _tracks(self):
        return [
            trackmodel.Track(id="0", type="video", codec="V_MPEGH/ISO/HEVC"),
            trackmodel.Track(id="1", type="audio", codec="A_AC3", channels="6",
                             language="ger", language_ietf="de", default="true"),
            trackmodel.Track(id="2", type="audio", codec="A_AC3", channels="6",
                             language="jpn", language_ietf="ja"),
            trackmodel.Track(id="3", type="audio", codec="A_AC3", channels="6",
                             language="eng", language_ietf="en"),
            trackmodel.Track(id="4", type="audio", codec="A_AC3", channels="2",
                             language="fre", language_ietf="fr",
                             name="Commentary", commentary="true"),
            trackmodel.Track(id="5", type="subtitles", codec="S_HDMV/PGS",
                             language="ger", language_ietf="de"),
            trackmodel.Track(id="6", type="subtitles", codec="S_HDMV/PGS",
                             language="jpn", language_ietf="ja"),
        ]

    def _kept(self, tmp_path, tracks, original, spoken=("xx",)):
        """``spoken`` defaults to a list naming none of the tracks, so the
        first audio track is not kept for being spoken in the film."""
        im.decide_actions(tracks, str(tmp_path / "film.mkv"),
                          str(tmp_path / "ram"), original, spoken)
        return [t.id for t in tracks if t.action != "drop"]

    def test_it_replaces_the_first_audio_track_s(self, tmp_path):
        assert self._kept(tmp_path, self._tracks(), "ja", ("ja",)) \
            == ["0", "2", "3", "4", "6"]

    def test_an_english_film_keeps_english_alone(self, tmp_path):
        assert self._kept(tmp_path, self._tracks(), "en", ("en",)) \
            == ["0", "3", "4"]

    def test_the_first_track_s_is_kept_too_when_spoken_in_the_film(
            self, tmp_path):
        """TMDb has some films' original language wrong, and some films are
        made in several: a first track TMDb lists as spoken is kept."""
        assert self._kept(tmp_path, self._tracks(), "en", ("de", "en")) \
            == ["0", "1", "3", "4", "5"]

    def test_and_when_tmdb_lists_no_spoken_languages(self, tmp_path):
        assert self._kept(tmp_path, self._tracks(), "ja", ()) \
            == ["0", "1", "2", "3", "4", "5", "6"]

    def test_chinese_tracks_are_one_language_however_tagged(self, tmp_path):
        """Cantonese and Mandarin: "chi" alike on most discs, "yue" and
        "cmn" on precise ones, "cn" and "zh" to TMDb."""
        tracks = [
            trackmodel.Track(id="0", type="video", codec="V_MPEGH/ISO/HEVC"),
            trackmodel.Track(id="1", type="audio", codec="A_AC3", channels="6",
                             language="chi", language_ietf="yue"),
            trackmodel.Track(id="2", type="audio", codec="A_AC3", channels="6",
                             language="chi", language_ietf="cmn"),
            trackmodel.Track(id="3", type="audio", codec="A_AC3", channels="6",
                             language="chi", language_ietf="zh-Hant-HK"),
            trackmodel.Track(id="4", type="audio", codec="A_AC3", channels="6",
                             language="eng", language_ietf="en"),
        ]
        for original in ("cn", "zh"):
            assert self._kept(tmp_path, tracks, original, (original,)) \
                == ["0", "1", "2", "3", "4"]

    def test_one_the_file_has_no_soundtrack_in_keeps_the_old_rule(
            self, tmp_path):
        """A dubbed-only release keeps the dub it leads with."""
        assert self._kept(tmp_path, self._tracks(), "ko") \
            == ["0", "1", "3", "4", "5"]

    def test_a_commentary_in_it_is_no_soundtrack_in_it(self, tmp_path):
        """French is only the commentary's: the film is not on the disc in
        French, so the first audio track's language stands."""
        assert self._kept(tmp_path, self._tracks(), "fr") \
            == ["0", "1", "3", "4", "5"]

    def test_without_one_the_first_audio_track_s_stands(self, tmp_path):
        assert self._kept(tmp_path, self._tracks(), "") \
            == ["0", "1", "3", "4", "5"]


class TestReadTrackInfo:
    """The mkvmerge identification folded into per-track fields.

    A property the file does not carry - no track name, no channel count on a
    subtitle, an absent commentary flag or language - reads as the literal
    string "null", which is what every comparison downstream is written
    against.
    """

    PAYLOAD = """{
      "tracks": [
        { "id": 0, "type": "video",
          "properties": { "codec_id": "V_MPEG4/ISO/AVC" } },
        { "id": 1, "type": "audio",
          "properties": { "codec_id": "A_TRUEHD", "audio_channels": 8,
                          "track_name": "Surround 7.1", "flag_commentary": false,
                          "language": "eng" } },
        { "id": 2, "type": "audio",
          "properties": { "codec_id": "A_AC3", "audio_channels": 6,
                          "flag_commentary": true } },
        { "id": 3, "type": "subtitles",
          "properties": { "codec_id": "S_TEXT/UTF8", "track_name": "English SDH",
                          "language": "ger" } }
      ]
    }"""

    @pytest.fixture
    def read(self, monkeypatch):
        class Done:
            returncode = 0
            stdout = self.PAYLOAD.encode()
        monkeypatch.setattr(im.subprocess, "run", lambda *a, **k: Done())
        return im.read_track_info("/does/not/matter.mkv")

    def test_every_track_is_read(self, read):
        names, _codecs, _channels, _comments, types, _langs = read
        assert len(names) == 4
        assert types == ["video", "audio", "audio", "subtitles"]

    def test_the_codecs_come_through_in_track_order(self, read):
        _names, codecs, _channels, _comments, _types, _langs = read
        assert codecs == ["V_MPEG4/ISO/AVC", "A_TRUEHD", "A_AC3",
                          "S_TEXT/UTF8"]

    def test_a_missing_name_is_the_literal_null_and_spaces_survive(self, read):
        names, _codecs, _channels, _comments, _types, _langs = read
        assert names == ["null", "Surround 7.1", "null", "English SDH"]

    def test_channels_are_null_where_the_track_type_has_none(self, read):
        _names, _codecs, channels, _comments, _types, _langs = read
        assert channels == ["null", "8", "6", "null"]

    def test_the_commentary_flag_keeps_its_three_states(self, read):
        _names, _codecs, _channels, comments, _types, _langs = read
        assert comments == ["null", "false", "true", "null"]

    def test_a_language_survives_verbatim(self, read):
        _names, _codecs, _channels, _comments, _types, langs = read
        assert langs == ["null", "eng", "null", "ger"]

    def test_a_file_that_cannot_be_identified_yields_no_tracks(self,
                                                               monkeypatch):
        class Done:
            returncode = 2
            stdout = b"not json"
        monkeypatch.setattr(im.subprocess, "run", lambda *a, **k: Done())
        assert im.read_track_info("/x.mkv") == ([], [], [], [], [], [])



def _sets_by_track(arguments: list) -> dict:
    """mkvpropedit's arguments read back as ``{track: [(flag, value), ...]}``,
    every ``--set`` under the ``--edit`` it follows."""
    by_track: dict = {}
    current = None
    for flag, value in zip(arguments[::2], arguments[1::2], strict=True):
        if flag == "--edit":
            current = by_track.setdefault(value, [])
        else:
            assert flag == "--set" and current is not None
            key, _eq, setting = value.partition("=")
            current.append((key, setting))
    return by_track


class TestTagArguments:
    """The language a track's name says is the one tag mkvpropedit is given:
    two tags would leave whichever came last."""

    def _languages(self, name):
        tracks = [trackmodel.Track(id="0", type="video"),
                  trackmodel.Track(id="1", type="audio", name=name)]
        sets = _sets_by_track(muxphase._tag_arguments(tracks))["track:2"]
        return [value for key, value in sets if key == "language"]

    def test_a_name_with_one_language_word_is_tagged_with_it(self):
        assert self._languages("German Dolby Digital") == ["deu"]

    @pytest.mark.parametrize("name", ["German dub (English original)",
                                      "English, with French titles",
                                      "Deutsch / English"])
    def test_a_name_with_two_gets_one_tag_the_first_listed_language(self,
                                                                   name):
        assert self._languages(name) == ["eng"]

    def test_two_lower_priority_words_still_give_one_tag(self):
        assert self._languages("Italian dub of the Spanish cut") == ["spa"]


class TestRoleFlagsFromTheName:
    """A name that says forced or SDH, in any of the words the library knows,
    sets the flag the container did not."""

    def _flags(self, name):
        tracks = [trackmodel.Track(id="0", type="video"),
                  trackmodel.Track(id="1", type="subtitles", name=name)]
        sets = _sets_by_track(muxphase._tag_arguments(tracks))["track:2"]
        return {key for key, value in sets if value == "1"}

    @pytest.mark.parametrize("name", ["English SDH", "English (CC)",
                                      "Hearing Impaired", "Hörgeschädigte"])
    def test_an_sdh_name(self, name):
        assert "flag-hearing-impaired" in self._flags(name)

    @pytest.mark.parametrize("name", ["Forced", "Français (forcés)",
                                      "Erzwungen"])
    def test_a_forced_name(self, name):
        assert "flag-forced" in self._flags(name)

    def test_a_plain_name_sets_neither(self):
        flags = self._flags("English")
        assert "flag-forced" not in flags
        assert "flag-hearing-impaired" not in flags


class TestTheOriginalFlag:
    """The original flag marks the film in the language TMDb says it was
    made in: its soundtrack and its full subtitles, and nothing else - not a
    commentary, an audio description, a dub, or a forced or SDH subtitle."""

    @staticmethod
    def _film():
        return [
            trackmodel.Track(id="0", type="video"),
            trackmodel.Track(id="1", type="audio", language="jpn", name="Main"),
            trackmodel.Track(id="2", type="audio", language="eng", name="English dub"),
            trackmodel.Track(id="3", type="audio", language="jpn",
                             name="Commentary by the director"),
            trackmodel.Track(id="4", type="audio", language="jpn",
                             visual_impaired="true"),
            trackmodel.Track(id="5", type="subtitles", language="jpn"),
            trackmodel.Track(id="6", type="subtitles", language="jpn",
                             forced="true"),
            trackmodel.Track(id="7", type="subtitles", language="jpn",
                             hearing_impaired="true"),
            trackmodel.Track(id="8", type="subtitles", language="jpn",
                             commentary="true"),
            trackmodel.Track(id="9", type="subtitles", language="eng")]

    @staticmethod
    def _original(arguments):
        return {track: value for track, sets in
                _sets_by_track(arguments).items()
                for key, value in sets if key == "flag-original"}

    def test_set_on_the_soundtrack_and_full_subtitle_and_cleared_elsewhere(
            self):
        assert self._original(muxphase._tag_arguments(self._film(),
                                                      original="ja")) == {
            "track:2": "1", "track:3": "0", "track:4": "0", "track:5": "0",
            "track:6": "1", "track:7": "0", "track:8": "0", "track:9": "0",
            "track:10": "0"}

    def test_left_alone_when_the_original_language_is_unknown(self):
        assert self._original(muxphase._tag_arguments(self._film())) == {}

    def test_left_alone_when_the_file_has_no_soundtrack_in_it(self):
        """A release that comes dubbed and nothing else: TMDb's language is
        not one the file can be said to carry the film in."""
        tracks = [trackmodel.Track(id="0", type="video"),
                  trackmodel.Track(id="1", type="audio", language="ger"),
                  trackmodel.Track(id="2", type="subtitles", language="jpn")]
        assert self._original(muxphase._tag_arguments(tracks, original="ja")) == {}

    def test_judged_on_the_language_the_name_gives_the_track(self):
        tracks = [trackmodel.Track(id="0", type="video"),
                  trackmodel.Track(id="1", type="audio", language="jpn"),
                  trackmodel.Track(id="2", type="audio", language="und",
                                   name="Japanese 2.0")]
        assert self._original(muxphase._tag_arguments(tracks, original="ja")) \
            == {"track:2": "1", "track:3": "1"}

    def test_a_subtitle_measured_as_sdh_is_not_the_original(self):
        tracks = [trackmodel.Track(id="0", type="video"),
                  trackmodel.Track(id="1", type="audio", language="jpn"),
                  trackmodel.Track(id="2", type="subtitles", language="jpn")]
        assert self._original(muxphase._tag_arguments(
            tracks, {"2": ("full", "sdh")}, original="ja")) \
            == {"track:2": "1", "track:3": "0"}

    def test_any_spelling_of_the_language_counts(self):
        """TMDb writes a film's language as one code; the track may spell it
        in any of its tags."""
        track = trackmodel.Track(type="audio", language="ger", language_ietf="de")
        assert trackmodel.is_original_version(track, "de")
        assert not trackmodel.is_original_version(track, "")


class TestAudioDescriptions:
    """A narration for the blind is dropped where its language has a
    soundtrack of its own, and kept where it is all a kept language has."""

    def _dropped(self, *tracks):
        tracks = [trackmodel.Track(id="0", type="video", codec="V_MPEGH/ISO/HEVC"),
                  *tracks]
        return [tracks[position].id
                for position in im.drop_audio_descriptions(tracks)]

    @staticmethod
    def _audio(id, language, ietf, **fields):
        return trackmodel.Track(id=id, type="audio", codec="A_AC3", channels="6",
                                language=language, language_ietf=ietf, **fields)

    def test_one_beside_its_language_s_soundtrack_is_dropped(self):
        assert self._dropped(
            self._audio("1", "eng", "en"),
            self._audio("2", "eng", "en", visual_impaired="true")) == ["2"]

    @pytest.mark.parametrize("name", ["Audio Description", "Descriptive Audio",
                                      "Audiodescription", "Audiodeskription",
                                      "English AD"])
    def test_it_is_known_by_its_name_too(self, name):
        assert self._dropped(
            self._audio("1", "eng", "en"),
            self._audio("2", "eng", "en", name=name)) == ["2"]

    def test_the_only_track_in_a_language_stays(self):
        assert self._dropped(
            self._audio("1", "eng", "en"),
            self._audio("2", "fre", "fr", visual_impaired="true")) == []

    def test_a_commentary_is_no_soundtrack_to_stand_in_for_it(self):
        assert self._dropped(
            self._audio("1", "eng", "en", name="Audio Description"),
            self._audio("2", "eng", "en", name="Commentary",
                        commentary="true")) == []

    def test_a_dropped_soundtrack_does_not_count(self):
        soundtrack = self._audio("1", "fre", "fr")
        soundtrack.action = "drop"
        assert self._dropped(
            soundtrack,
            self._audio("2", "fre", "fr", visual_impaired="true")) == []

    def test_an_untagged_one_goes_beside_any_soundtrack(self):
        assert self._dropped(
            self._audio("1", "eng", "en"),
            self._audio("2", "und", "und", name="Audio Description")) == ["2"]

    def test_a_named_commentary_is_not_one(self):
        """A commentary whose name says "describing" is still a commentary."""
        assert self._dropped(
            self._audio("1", "eng", "en"),
            self._audio("2", "eng", "en", name="Commentary describing scenes",
                        commentary="true")) == []


class TestKeepEverythingDropsNothing:
    def test_no_track_is_dropped_or_swapped(self, tmp_path):
        tracks = TestTheFilmsOriginalLanguage()._tracks()
        assert im.decide_actions(tracks, str(tmp_path / "film.mkv"),
                                 str(tmp_path / "ram"), "en", ("en",),
                                 keep_parts=frozenset({"audio", "tracks"})) \
            is False
        assert [t.action for t in tracks] == ["keep"] * len(tracks)

    def _with_the_opus_of_track_three_in_ram(self, tmp_path, monkeypatch):
        """The opus of track 3 waiting in the ram scratch, the way the
        transcode leaves it: isfile, the only way decide_actions sees it, is
        stubbed, because the mirror of the film's own path under the scratch
        that lossless_path works out is not a directory every platform can make."""
        movie = str(tmp_path / "film.mkv")
        opus = im.lossless_path(str(tmp_path / "ram"), movie, "3")
        real = os.path.isfile

        def isfile(path):
            return path == opus or real(path)
        monkeypatch.setattr(im.os.path, "isfile", isfile)
        return movie

    def test_the_audio_part_swaps_nothing_but_still_drops(
            self, tmp_path, monkeypatch):
        """The part takes away the opus swap, not the drops: the excessive
        languages still go, and the lossless track that stays is not swapped
        for its opus."""
        tracks = TestTheFilmsOriginalLanguage()._tracks()
        movie = self._with_the_opus_of_track_three_in_ram(tmp_path,
                                                          monkeypatch)
        assert im.decide_actions(tracks, movie, str(tmp_path / "ram"),
                                 "en", ("en",),
                                 keep_parts=frozenset({"audio"}))
        assert [t.action for t in tracks] == [
            "keep", "drop", "drop", "keep", "keep", "drop", "drop"]

    def test_without_it_the_lossless_track_is_swapped_for_its_opus(
            self, tmp_path, monkeypatch):
        tracks = TestTheFilmsOriginalLanguage()._tracks()
        movie = self._with_the_opus_of_track_three_in_ram(tmp_path,
                                                          monkeypatch)
        assert im.decide_actions(tracks, movie, str(tmp_path / "ram"),
                                 "en", ("en",))
        assert [t.action for t in tracks] == [
            "keep", "drop", "drop", "swap", "keep", "drop", "drop"]

    def test_the_tracks_part_drops_nothing_but_still_swaps(self, tmp_path,
                                                           monkeypatch):
        """The part takes away the drops, not the opus: every track stays,
        and the lossless one is swapped for its opus the way a run that
        keeps its languages does."""
        tracks = TestTheFilmsOriginalLanguage()._tracks()
        movie = self._with_the_opus_of_track_three_in_ram(tmp_path,
                                                          monkeypatch)
        assert im.decide_actions(tracks, movie, str(tmp_path / "ram"),
                                 "en", ("en",),
                                 keep_parts=frozenset({"tracks"}))
        assert [t.action for t in tracks] == [
            "keep", "keep", "keep", "swap", "keep", "keep", "keep"]


@pytest.mark.fs
class TestTheRunCarriesAClock:
    """ingest-movies is a long run, so its lines carry the time they were
    said; the run settles the clock before it asks for any of its inputs,
    and exports it, so the phases it ends with stamp their lines the same
    way."""

    def test_a_run_settles_the_clock(self, monkeypatch):
        monkeypatch.delenv("LOG_TIMESTAMPS", raising=False)
        from medialib.lib import runcontext
        assert run.main(["no-such-dir"]) == 1
        assert runcontext.get("LOG_TIMESTAMPS") == "1"
        assert os.environ.get("LOG_TIMESTAMPS") == "1"
