"""What cannot be seen goes, and what a script needs stays."""

import pytest

from medialib.lib.visibletext import visible

pytestmark = pytest.mark.pure


@pytest.mark.parametrize("text, seen", [
    ("a\x00b\x1f\x7f\x85", "ab"), ("a\u200bb\ufeff\u00ad", "ab"),
    ("\u202eevil\u202c", "evil"), ("half \ud83d", "half "), ("\ue000x", "x"),
    ("Café – „Grüße“ 東京 👩\u200d🚀", "Café – „Grüße“ 東京 👩\u200d🚀"),
    ("می\u200cخواهم", "می\u200cخواهم")])
def test_only_what_shows_is_left(text, seen):
    assert visible(text) == seen
