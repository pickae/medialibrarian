"""Tests for medialib.lib.bonuscategories."""

from medialib.lib import bonuscategories


def test_multilingual_keywords_and_exclusions():
    assert bonuscategories.category_for("Geschnittene Szenen.mkv") == "Deleted Scenes"
    assert bonuscategories.category_for("Hinter den Kulissen.mkv") == "Behind The Scenes"
    assert bonuscategories.category_for("Bande-annonce officielle.mkv") == "Trailers"
    assert bonuscategories.category_for("B-Roll Footage.mkv") == "Behind The Scenes"
    # Excluded / intentionally left for Featurettes / LLM fallback
    assert bonuscategories.category_for("Photo Gallery.mkv") == ""
    assert bonuscategories.category_for("Storyboard Comparison.mkv") == ""
    assert bonuscategories.category_for("Making the Music.mkv") == ""


def test_match_from_dvdcompare():
    disc_extras = (
        "Deleted Scenes: The Lost Escape (12:30)",
        "Trailers: Theatrical Preview (2:15)",
        "Interviews: Cast & Crew Q&A (18:00)",
        "Behind The Scenes: Making the Film (45:00)",
    )
    assert bonuscategories.match_from_dvdcompare(
        "The Lost Escape.mkv", disc_extras, duration_s=750.0
    ) == "Deleted Scenes"
    assert bonuscategories.match_from_dvdcompare(
        "Theatrical Preview.mkv", disc_extras, duration_s=135.0
    ) == "Trailers"
    assert bonuscategories.match_from_dvdcompare(
        "Unrelated Clip.mkv", disc_extras, duration_s=500.0
    ) == ""
