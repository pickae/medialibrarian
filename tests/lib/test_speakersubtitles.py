"""A transcript that tells its speakers apart, written two ways -
medialib.lib.speakersubtitles - and where those two go.

What is pinned: the ASS puts each speaker's name, small and faded, above what
they say, with the cue's times; the plain srt is the same cues with the labels
taken off; one voice, or every voice named alike, gives no ASS; a commentary
transcribed with its speakers lands as both files once synced, and a sync that
fails leaves neither; and the mux appends both, the ASS first, telling an ASS
track already in the film from an srt one by its codec.
"""

import pytest

from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_tracks as trackmodel
from medialib.lib import commentarytranscription as ct
from medialib.lib import speakersubtitles as subs

LABELLED = """1
00:00:01,000 --> 00:00:03,500
[SPEAKER_00]: Hi, I'm Jane.

2
00:00:04,000 --> 00:01:02,010
[SPEAKER_01]: And I'm John,
glad to be here.

3
01:00:05,000 --> 01:00:06,000
[SPEAKER_00]: Look at {this}.
"""

CALLED = {"SPEAKER_00": "Jane Doe", "SPEAKER_01": "Speaker 2"}


@pytest.mark.pure
class TestTheTwoForms:
    def test_the_plain_copy_is_the_same_cues_without_labels(self):
        assert subs.plain_text(LABELLED) == LABELLED.replace(
            "[SPEAKER_00]: ", "").replace("[SPEAKER_01]: ", "")

    def test_each_name_is_small_and_faded_above_what_is_said(self):
        events = [line for line in subs.ass_text(LABELLED, CALLED).splitlines()
                  if line.startswith("Dialogue:")]
        assert events == [
            "Dialogue: 0,0:00:01.00,0:00:03.50,Default,,0,0,0,,"
            "{\\rSpeaker}Jane Doe{\\r}\\NHi, I'm Jane.",
            "Dialogue: 0,0:00:04.00,0:01:02.01,Default,,0,0,0,,"
            "{\\rSpeaker}Speaker 2{\\r}\\NAnd I'm John,\\Nglad to be here.",
            "Dialogue: 0,1:00:05.00,1:00:06.00,Default,,0,0,0,,"
            "{\\rSpeaker}Jane Doe{\\r}\\NLook at (this).",
        ]

    def test_the_speaker_style_is_smaller_and_grey(self):
        styles = {line.split(",")[0]: line.split(",")
                  for line in subs.ass_text(LABELLED, CALLED).splitlines()
                  if line.startswith("Style:")}
        assert int(styles["Style: Speaker"][2]) < int(styles["Style: Default"][2])
        assert styles["Style: Speaker"][3] == subs.NAME_COLOUR

    def test_two_speakers_in_one_cue_each_get_their_name(self):
        text = ("1\n00:00:01,000 --> 00:00:02,000\n"
                "[SPEAKER_00]: Yes. [SPEAKER_01]: No.\n")
        event = subs.ass_text(text, CALLED).splitlines()[-1]
        assert event.endswith("{\\rSpeaker}Jane Doe{\\r}\\NYes.\\N"
                              "{\\rSpeaker}Speaker 2{\\r}\\NNo.")

    @pytest.mark.parametrize("codec, form", [
        ("S_TEXT/ASS", "ass"), ("S_TEXT/SSA", "ass"), ("ass", "ass"),
        ("S_TEXT/UTF8", "srt"), ("subrip", "srt"), ("", "srt")])
    def test_a_track_s_form_is_its_codec(self, codec, form):
        assert subs.form_of_codec(codec) == form


@pytest.mark.fs
class TestTheCopiesOnDisk:
    def test_several_voices_give_an_ass_and_a_plain_srt(self, tmp_path):
        srt = tmp_path / "Film.2 Commentary.en.srt"
        srt.write_text(LABELLED)
        assert subs.write_speaker_copies(str(srt), CALLED)
        assert "SPEAKER" not in srt.read_text()
        assert "Jane Doe" not in srt.read_text()
        assert "Jane Doe" in (tmp_path / "Film.2 Commentary.en.ass").read_text()

    def test_every_voice_named_alike_gives_no_ass(self, tmp_path):
        srt = tmp_path / "Film.2 Commentary.en.srt"
        srt.write_text(LABELLED)
        same = {"SPEAKER_00": "Jane Doe", "SPEAKER_01": "Jane Doe"}
        assert not subs.write_speaker_copies(str(srt), same)
        assert "SPEAKER" not in srt.read_text()
        assert not (tmp_path / "Film.2 Commentary.en.ass").exists()


GPU = {"device": "cuda", "model": "m", "modelMulti": "mm"}


@pytest.mark.fs
class TestATranscribedCommentary:
    def _transcribe(self, monkeypatch, tmp_path, synced):
        def anywhere(mka, out_dir, whisper_srt, *args):
            with open(whisper_srt, "w", encoding="utf-8") as handle:
                handle.write(LABELLED)
            return True, True, False

        monkeypatch.setattr(ct, "_speakers_here", lambda plan: True)
        monkeypatch.setattr(ct, "_transcribe_anywhere", anywhere)
        monkeypatch.setattr(ct.aispeakernames, "voices",
                            lambda path, about, log: CALLED)
        monkeypatch.setattr(ct, "sync_subtitle", lambda *args: synced)
        monkeypatch.setattr(ct, "SYNC_SETTLE_SECONDS", 0)
        srt = tmp_path / "Film.2 Commentary by Jane Doe and John Roe.en.srt"
        ct.transcribe_commentary(
            "\x1f".join([str(tmp_path / "a.mka"), str(srt), "transcribe",
                         "en", str(srt)]),
            GPU, "10", "no", str(tmp_path), lambda line: None)
        return srt, srt.with_suffix(".ass")

    def test_it_lands_as_an_ass_and_a_plain_srt(self, monkeypatch, tmp_path):
        srt, ass = self._transcribe(monkeypatch, tmp_path, 0)
        assert "Jane Doe" in ass.read_text()
        assert "SPEAKER" not in srt.read_text()
        assert "Hi, I'm Jane." in srt.read_text()

    def test_a_failed_sync_leaves_neither(self, monkeypatch, tmp_path):
        srt, ass = self._transcribe(monkeypatch, tmp_path, 1)
        assert not srt.exists() and not ass.exists()

    def test_a_rerun_throws_both_away(self, tmp_path):
        stem = ct.commentary_stem(str(tmp_path / "Film"), 2, "Commentary")
        for extension in (".en.srt", ".en.ass"):
            open(stem + extension, "w").close()
        ct._remove_sidecars(ct.commentary_prefix(str(tmp_path / "Film"), 2))
        assert list(tmp_path.iterdir()) == []


@pytest.mark.fs
class TestTheMux:
    def _gather(self, tmp_path, in_the_film=()):
        base = str(tmp_path / "Film (2020)")
        stem = ct.commentary_stem(base, 1, "Commentary by Director")
        for extension in (".en.srt", ".en.ass"):
            open(stem + extension, "w").close()
        tracks = [trackmodel.Track(
            id="1", type="audio", codec="A_AC3", channels="2",
            language="eng", name="Commentary by Director", commentary="true",
            default="false", forced="false")]
        tracks += [trackmodel.Track(
            id=str(at), type="subtitles", codec=codec, channels="null",
            language="eng", name="Commentary by Director", commentary="true",
            default="false", forced="false")
            for at, codec in enumerate(in_the_film, start=2)]
        return [(srt[len(stem):], title) for srt, _language, title
                in rules.gather_commentary_transcripts(base, tracks)]

    def test_both_are_appended_the_ass_first_under_one_title(self, tmp_path):
        assert self._gather(tmp_path) == [
            (".en.ass", "Commentary by Director"),
            (".en.srt", "Commentary by Director")]

    def test_a_film_with_the_srt_already_gets_the_ass(self, tmp_path):
        assert self._gather(tmp_path, ["S_TEXT/UTF8"]) == [
            (".en.ass", "Commentary by Director")]

    def test_a_film_with_both_gets_neither(self, tmp_path):
        assert self._gather(tmp_path, ["S_TEXT/ASS", "S_TEXT/UTF8"]) == []


DOWNLOADED_ASS = """\ufeff[Script Info]
ScriptType: v4.00+

[V4+ Styles]
Format: Name, Fontname, Fontsize
Style: Default,Arial,64

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Comment: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,not shown
Dialogue: 0,0:00:04.50,0:00:06.00,Default,,0,0,0,,{\\an8}{\\i1}Later{\\i0}, then
Dialogue: 0,0:00:01.00,0:00:02.25,Default,,0,0,0,,First line,\\Nsecond line
Dialogue: 0,0:00:03.00,0:00:04.00,Default,,0,0,0,,{\\p1}m 0 0 l 10 10{\\p0}
"""


class TestADownloadedAss:
    """A subtitle downloaded as ASS, made into its plain SubRip copy."""

    def test_every_event_that_says_something_is_a_cue_in_order(self):
        assert subs.subrip_text(DOWNLOADED_ASS) == (
            "1\n00:00:01,000 --> 00:00:02,250\nFirst line,\nsecond line\n\n"
            "2\n00:00:04,500 --> 00:00:06,000\n<i>Later</i>, then\n\n")

    def test_the_fields_are_read_in_the_order_its_format_line_gives(self):
        text = ("[Events]\nFormat: Start, End, Text\n"
                "Dialogue: 0:00:01.00,0:00:02.00,Hello, you\n")
        assert subs.ass_cues(text) == [(1000, 2000, "Hello, you")]

    def test_an_italic_left_open_is_closed(self):
        text = ("[Events]\nFormat: Start, End, Text\n"
                "Dialogue: 0:00:01.00,0:00:02.00,{\\i1}Hello\n")
        assert subs.ass_cues(text)[0][2] == "<i>Hello</i>"

    def test_the_events_its_srt_no_longer_says_are_dropped(self):
        said = subs.said_lines("<i>Later</i>, then")
        text, dropped = subs.without_unsaid(DOWNLOADED_ASS, said)
        assert dropped == 1
        assert "First line" not in text
        assert "Later" in text and "{\\p1}" in text and "Comment:" in text
        assert text.startswith("[Script Info]")
