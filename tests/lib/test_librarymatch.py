"""Shared media-server library match verification: path-vs-identity rules
(built on titlematch and filmmatch), moved-file resolution, rescans and
end-of-run mismatch reporting."""

from __future__ import annotations

import pytest

from medialib.lib import librarymatch, mediaserver

pytestmark = pytest.mark.pure


class TestTagsAndNames:
    def test_tags_compatible_across_providers_and_spellings(self):
        assert librarymatch.tags_compatible("{tmdb-123}", "[tmdbid-123]")
        assert librarymatch.tags_compatible("{tmdb-123}", "{tvdb-77}")
        assert librarymatch.tags_compatible("", "{tmdb-123}")
        assert not librarymatch.tags_compatible("{tmdb-123}", "{tmdb-999}")
        assert not librarymatch.tags_compatible("{imdb-tt01}", "[imdbid-tt02]")

    def test_names_item_uses_titlematch_and_filmmatch_rungs(self):
        # Articles, accents, punctuation, aka
        assert librarymatch.names_item(
            "The Café Moss", "2005", "", ["Cafe Moss"], "2005", [])
        assert librarymatch.names_item(
            "Port Moss aka Moss Harbour", "2005", "", ["Moss Harbour"], "2005", [])
        # Same-year single typo (titlematch.one_slip_apart)
        assert librarymatch.names_item(
            "Moss Harbur", "2005", "", ["Moss Harbour"], "2005", [])
        # Same-year subtitle segment
        assert librarymatch.names_item(
            "Sandfall", "2021", "", ["Sandfall: Part One"], "2021", [])
        # Near year (1 year apart, festival vs release): exact fold allowed
        assert librarymatch.names_item(
            "Moss Harbour", "2006", "", ["Moss Harbour"], "2005", [])
        # Two years apart: rejected
        assert not librarymatch.names_item(
            "Moss Harbour", "2007", "", ["Moss Harbour"], "2005", [])
        # Different provider tag on path does not reject when only tmdb is known
        assert librarymatch.names_item(
            "Moss Harbour", "2005", "{tvdb-77}", ["Moss Harbour"], "2005",
            ["{tmdb-123}"])
        # Same provider tag mismatch rejects even with matching title
        assert not librarymatch.names_item(
            "Moss Harbour", "2005", "{tmdb-999}", ["Moss Harbour"], "2005",
            ["{tmdb-123}"])


class TestMismatchLog:
    def test_deduplicates_per_folder_and_reports_summary(self):
        log = librarymatch.MismatchLog()
        assert log.record(librarymatch.Mismatch(
            "misfiled", "/lib/Moss Harbour", '"Moss Harbour Kids"',
            '"Moss Harbour (2005)"'))
        assert not log.record(librarymatch.Mismatch(
            "misfiled", "/lib/Moss Harbour", '"Moss Harbour Kids"',
            '"Moss Harbour (2005)"'))
        assert log.record(librarymatch.Mismatch(
            "split_folder", "/lib/Moss Harbour",
            '"Moss Harbour", "Moss Harbour Kids"', "Moss Harbour (2005)"))
        lines: list[str] = []
        log.report("Plex", lines.append)
        assert lines[0] == "Plex: 2 library match(es) to fix on the server:"
        assert any("Moss Harbour Kids" in line and "misfiled" not in line
                   for line in lines[1:])
        assert any("splits this folder" in line for line in lines[1:])

    def test_ask_rescans_handles_missing_method_and_errors(self):
        lines: list[str] = []

        class NoRescan:
            pass

        librarymatch.ask_rescans(NoRescan(), "Jellyfin", {"/lib/A"}, lines.append)
        assert lines == ["Jellyfin: scan /lib/A again - it has not seen it "
                         "since it moved"]

        class Failing:
            def rescan(self, _folder):
                raise mediaserver.MediaServerError("boom")

        lines.clear()
        librarymatch.ask_rescans(Failing(), "Plex", {"/lib/A"}, lines.append)
        assert lines == ["Plex: could not ask it to scan /lib/A again (boom)"]
