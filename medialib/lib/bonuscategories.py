"""Canonical Plex bonus-material categories, keyword rules, and deterministic
dvdcompare matching.

Shared by ``ingest-movies``, ``ingest-series``, :mod:`medialib.lib.aibonuscategory`,
and :mod:`medialib.lib.ailistproposals` so every command and fallback agrees on
the same folder names, multilingual keywords, and exclusion rules.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence

from medialib.lib import languages, plexnames

__all__ = [
    "BONUS_FOLDERS",
    "TARGET_CATEGORIES",
    "BONUS_CATEGORIES",
    "BONUS_EXCLUSIONS",
    "BONUS_FOLDER_NAMES",
    "category_for",
    "matches_for",
    "match_from_dvdcompare",
]

# Every Plex bonus folder (re-exported from plexnames for one source of truth).
BONUS_FOLDERS = plexnames.BONUS_FOLDERS

# Plex bonus-material categories and the keywords that identify them, in priority
# order - the first matching row wins. A keyword is found anywhere in the name, in
# any case, with or without its accents (:func:`languages.unaccented`), and is
# spelled as the disc of its language spells it; the English ones come first.
# https://support.plex.tv/articles/local-files-for-trailers-and-extras/
BONUS_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Behind The Scenes", (
        "behind the scene", "behind-the-scene", "making of", "making-of",
        "inside", "revealed", "filming", "backstage", "behind the camera",
        "on the set", "on location", "set visit", "set tour", "b-roll",
        "production diar", "video diar", "effects breakdown", "vfx breakdown",
        "electronic press kit", "epk", "production notes", "costume design",
        "set design", "visual effects", "special effects",
        # German, Dutch, Swedish, Danish, Norwegian
        "hinter den kulissen", "dreharbeiten", "entstehung",
        "achter de schermen", "bakom kulisserna", "bag kulisserne",
        "bak kulissene",
        # French, Spanish, Portuguese, Italian
        "coulisses", "tournage", "detrás de las cámaras", "detrás de cámaras",
        "así se hizo", "cómo se hizo", "rodaje", "bastidores",
        "por trás das câmeras", "dietro le quinte",
        # Polish, Czech, Hungarian, Finnish, Turkish
        "za kulisami", "zákulisí", "z natáčení", "így készült",
        "kulissien takana", "kamera arkası",
        # Russian, Japanese, Korean, Chinese
        "за кадром", "как снимали", "о съёмках", "メイキング", "메이킹",
        "幕后", "幕後")),
    ("Deleted Scenes", (
        "deleted scene", "delete scene", "extended scene", "alternate",
        "deleted footage", "deleted sequence", "unused scene", "unused footage",
        "additional scene", "lost scene", "omitted scene", "alternative ending",
        "alternative opening", "alternative scene", "extended ending",
        "cut scene", "cut scenes", "removed scene", "removed scenes",
        # German, Dutch, Swedish, Danish and Norwegian
        "entfallene szene", "gelöschte szene", "geschnittene szene",
        "erweiterte szene", "alternatives ende", "verwijderde scène",
        "borttagna scener", "bortklippta scener", "slettede scener",
        # French, Spanish and Portuguese, Italian
        "scène coupée", "scènes coupées", "scène supprimée",
        "scènes supprimées", "fin alternative", "escena eliminada",
        "escenas eliminadas", "final alternativo", "cenas deletadas",
        "cenas cortadas", "cenas excluídas", "cenas eliminadas",
        "scena eliminata", "scene eliminate", "scene tagliate",
        "finale alternativo",
        # Polish, Czech, Hungarian, Finnish, Turkish
        "usunięte sceny", "sceny usunięte", "vymazané scény",
        "vystřižené scény", "kimaradt jelenet", "törölt jelenet",
        "poistetut kohtaukset", "silinmiş sahne", "silinen sahne",
        # Russian, Japanese, Korean, Chinese
        "удалённые сцены", "вырезанные сцены", "未公開シーン", "削除シーン",
        "삭제 장면", "삭제장면", "删减片段", "刪減片段")),
    ("Interviews", languages.SPOKEN_KEYWORDS + languages.SPOKEN_TITLE_KEYWORDS + (
        "press conference", "cast and crew", "cast & crew", "roundtable",
        "panel discussion", "pressekonferenz", "conférence de presse",
        "rueda de prensa", "conferenza stampa")),
    ("Shorts", (
        "short", "kurzfilm", "korte film", "kortfilm", "court métrage",
        "court-métrage", "courts métrages", "courts-métrages", "cortometraje",
        "curta-metragem", "curta metragem", "cortometragg", "krótkometraż",
        "krátký film", "rövidfilm", "lyhytelokuva", "kısa film",
        "короткометраж", "短編", "단편", "短片")),
    ("Trailers", (
        "trailer", "teaser", "preview", "spot", "promo", "sneak peek",
        "tv commercial", "coming attraction", "radio spot", "sizzle reel",
        "vorschau", "bande-annonce", "bande annonce", "zwiastun", "upoutávka",
        "előzetes", "fragman", "трейлер", "тизер", "予告", "예고", "预告", "預告")),
    ("Scenes", (
        "test", "blooper", "outtake", "gag", "reel", "out-take", "goof",
        "flubs", "audition", "line-o-rama", "line o rama",
        "drehpannen", "versprecher", "probeaufnahmen",
        "bêtisier", "tomas falsas", "erros de gravação", "errori sul set",
        "papere", "кинопробы", "неудачные дубли", "ng集", "ngシーン")),
    ("Other", (
        "review", "trivia", "video essay", "still gallery", "image gallery",
        "stills gallery", "art gallery", "poster gallery", "concept art gallery",
        "music video", "rezension", "filmkritik", "recensie", "recension",
        "reseña", "recenzja", "recenze", "рецензия", "レビュー", "리뷰",
        "影评", "影評", "bildergalerie", "galerie photos", "galería de fotos")),
)

# The target Plex bonus subfolders an extra may be moved into from Featurettes.
TARGET_CATEGORIES: tuple[str, ...] = tuple(
    name for name, _keywords in BONUS_CATEGORIES)

# Every folder name that holds bonus material rather than a film.
BONUS_FOLDER_NAMES: tuple[str, ...] = ("Featurettes",) + TARGET_CATEGORIES

# Longer words that contain a short bonus keyword as a false substring.
# Blanked out before checking that keyword so run-together names like "TVSpot"
# and "Screentest" still match while "Spotlight", "Contest" or "Chateau" do not.
BONUS_EXCLUSIONS: dict[str, tuple[str, ...]] = {
    "talk": ("stalk",),
    "chat": ("chateau",),
    "spot": ("spotlight", "hotspot", "despot", "spotting", "spotted",
             "spotless"),
    "promo": ("promotional", "promontor"),
    "test": ("contest", "protest", "detest", "attest", "latest", "greatest",
             "hottest", "fastest", "brightest", "darkest", "sweetest",
             "smartest", "shortest", "fittest", "slightest", "tightest",
             "lightest", "quietest", "softest", "swiftest", "cutest",
             "neatest", "politest", "testament", "testimon", "testif",
             "intestin"),
    "gag": ("gaga", "engag", "luggage", "baggage", "mortgage"),
    "reel": ("freelanc", "reelect"),
    "review": ("preview",),
    "epk": ("pepk",),
}

# "short" is matched as a standalone word (singular or plural) so
# "Shortened Opening" does not land in Shorts while "A Short", "Animated
# Shorts" and "Short_Film" do.
_SHORT_WORD = re.compile(r"(?<![a-z])shorts?(?![a-z])")
_EPK_WORD = re.compile(r"(?<![a-z])epk(?![a-z])")
_NON_WORD = re.compile(r"[^a-z0-9]+")
_DURATION_RE = re.compile(r"\((\d+):(\d{2})(?::(\d{2}))?\)")


def _keyword_matches(keyword: str, folded: str) -> bool:
    """Whether ``keyword`` matches ``folded``, after blanking false-positive
    superstrings for short keywords and anchoring ``short``/``epk``."""
    if keyword == "short":
        return _SHORT_WORD.search(folded) is not None
    if keyword == "epk":
        return _EPK_WORD.search(folded) is not None
    exclusions = BONUS_EXCLUSIONS.get(keyword)
    if exclusions:
        cleaned = folded
        for word in exclusions:
            if word in cleaned:
                cleaned = cleaned.replace(word, " ")
        return keyword in cleaned
    return keyword in folded


def matches_for(name: str) -> tuple[str, ...]:
    """Every Plex bonus category whose keywords match ``name``, in priority
    order. Empty when none match."""
    folded = languages.unaccented(name)
    found: list[str] = []
    for subfolder, keywords in BONUS_CATEGORIES:
        if any(_keyword_matches(languages.unaccented(keyword), folded)
               for keyword in keywords):
            found.append(subfolder)
    return tuple(found)


def category_for(name: str) -> str:
    """Which Plex bonus folder an extra belongs in, or "" for one that stays put.

    The table's order is the priority: the first matching category wins.
    """
    found = matches_for(name)
    return found[0] if found else ""


def _norm_tokens(text: str) -> set[str]:
    cleaned = _NON_WORD.sub(" ", languages.unaccented(text)).strip()
    return {tok for tok in cleaned.split() if len(tok) >= 3}


def _line_duration_seconds(line: str) -> float:
    match = _DURATION_RE.search(line)
    if not match:
        return 0.0
    first, second, third = match.group(1), match.group(2), match.group(3)
    if third is not None:
        return int(first) * 3600 + int(second) * 60 + int(third)
    return int(first) * 60 + int(second)


def match_from_dvdcompare(name: str, disc_extras: Sequence[str],
                          duration_s: float = 0.0) -> str:
    """Deterministically infer a Plex bonus category from cached ``dvdcompare``
    listing lines before asking an LLM.

    Matches ``name`` (stripped of extension) against listing lines by token
    overlap (and optional duration tolerance when ``duration_s`` is known),
    then applies :func:`category_for` to the matched listing line's full text
    (which often carries a section label like ``"Making of: ..."`` or
    ``"Deleted Scene: ..."`` missing from the filename). Returns ``""`` unless
    one unambiguous category matches.
    """
    if not disc_extras:
        return ""
    stem = os.path.splitext(os.path.basename(name))[0]
    stem_tokens = _norm_tokens(stem)
    if not stem_tokens:
        return ""
    categories: set[str] = set()
    for line in disc_extras:
        if not line or not line.strip():
            continue
        line_tokens = _norm_tokens(line)
        if not line_tokens:
            continue
        overlap = len(stem_tokens & line_tokens)
        ratio = overlap / len(stem_tokens)
        if ratio < 0.75 or overlap < 2:
            continue
        if duration_s > 0:
            line_dur = _line_duration_seconds(line)
            if line_dur > 0 and abs(line_dur - duration_s) > max(10.0, duration_s * 0.08):
                continue
        cat = category_for(line)
        if cat:
            categories.add(cat)
    return next(iter(categories)) if len(categories) == 1 else ""
