"""Tests for medialib.lib.mediafacts."""

from medialib.lib import mediafacts


def test_valid_mbid():
    assert mediafacts.valid_mbid("12345678-1234-1234-1234-1234567890ab")
    assert mediafacts.valid_mbid("12345678-1234-1234-1234-1234567890AB")
    assert not mediafacts.valid_mbid("not-a-uuid")
    assert not mediafacts.valid_mbid("")


def test_format_duration_and_prompt():
    assert mediafacts.format_duration(125) == "2:05"
    assert mediafacts.format_duration(3661) == "1:01:01"
    facts = mediafacts.MediaFacts(
        duration_s=142.0,
        width=1920,
        height=1080,
        video_codec="h264",
        audio_tracks=(
            mediafacts.StreamFact(
                kind="audio", codec="aac", language="eng",
                title="Director Commentary", channels=2,
            ),
        ),
        subtitle_tracks=(
            mediafacts.StreamFact(
                kind="subtitle", codec="subrip", language="eng",
                title="SDH",
            ),
        ),
        chapter_titles=("Intro", "Main"),
        chapter_count=2,
        tags=(("title", "Behind the Camera"),),
    )
    rendered = mediafacts.format_for_prompt(facts)
    assert "2:22" in rendered
    assert "1920x1080" in rendered
    assert "Director Commentary" in rendered
    assert "Behind the Camera" in rendered
