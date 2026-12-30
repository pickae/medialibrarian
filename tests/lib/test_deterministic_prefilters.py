"""Focused tests for deterministic pre-filters added before LLM fallbacks."""

from medialib.lib import (
    aicontentkind,
    aifragments,
    aimusic,
    aitrackrole,
    subtitleads,
)


def test_deterministic_prefilters(tmp_path):
    # subtitleads.clean_signatures
    srt = tmp_path / "movie.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nDownloaded from www.opensubtitles.org\n\n"
        "2\n00:00:05,000 --> 00:00:07,000\nActual dialogue.\n",
        encoding="utf-8",
    )
    assert subtitleads.clean_signatures(str(srt)) == 1
    assert "opensubtitles" not in srt.read_text(encoding="utf-8")

    # aifragments.classify_deterministic
    doc = aifragments.FragmentsDoc(
        lines=("# Codecs",),
        sections=(aifragments.Section("Codecs", 1, ()),),
        existing=frozenset(),
    )
    resolved, remaining = aifragments.classify_deterministic(
        [(10, "x265"), (4, "UnknownWord")], doc
    )
    assert [d.token for d in resolved] == ["x265"]
    assert remaining == [(4, "UnknownWord")]

    # aicontentkind.deterministic_kind
    assert aicontentkind.deterministic_kind("My Great Podcast")[0] == "podcast"
    assert aicontentkind.deterministic_kind("Mystery", tracks=["book.m4b"])[0] == "audiobook"

    # aimusic.deterministic_mbid
    album = tmp_path / "album"
    album.mkdir()
    track = album / "01.flac"
    track.write_bytes(b"")
    mbid = "12345678-1234-1234-1234-1234567890ab"
    assert aimusic.deterministic_mbid(
        str(album), probe=lambda _p: (180.0, {"musicbrainz_albumid": mbid})
    ) == mbid

    # aitrackrole deterministic role helpers
    assert aitrackrole.deterministic_audio_role("Director's Commentary") == "commentary"
    assert aitrackrole.deterministic_audio_role("Audiodeskription") == "description"
    assert aitrackrole.deterministic_subtitle_role("English SDH") == "sdh"
    assert aitrackrole.deterministic_subtitle_role("Forced Signs") == "forced"
