r"""A recreated document as an HTML page and as an EPUB 3 book.

:func:`write` takes what :mod:`medialib.lib.ailatex` had a model transcribe -
the pages run together, levelled and referenced as the LaTeX project is -
and renders it twice over, with nothing new asked of any model and no
program run:

- **HTML**, as arXiv's papers carry theirs: one page of its own, the
  formulas as MathML with the TeX inside an annotation (:mod:`medialib.lib.
  mathtexml`), the figures as the pictures cut out of the scan, the
  references as links that lead. No script and no network: every browser
  since 2023 holds MathML Core, which is the reason arXiv moved to MathML
  rather than to pictures of formulas.
- **EPUB 3**, which is a zip of those pages plus a package document.
  Version 3 and not 2 because 3 is the version whose content documents may
  hold MathML natively - the equations stay equations in the book, not
  pictures of them - and whose navigation document readers open as the
  table of contents. One file per chapter, as :func:`medialib.lib.
  latexsource.split_chapters` divided the document, so a reader turns by
  chapter and the navigation leads to each. An EPUB is a zip of XHTML, and
  these are those XHTML.

What no table of :mod:`medialib.lib.mathtexml` holds, and no rule below
names, stands as its source and is counted, so nothing is lost unseen.
"""

from __future__ import annotations

import base64
import datetime
import html as _html
import os
import re
import unicodedata
import uuid
import zipfile
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from medialib.lib import latexsource, mathtexml, runlog

__all__ = ["write"]

_LEVELS = latexsource.LEVELS

# Environments whose body is a displayed formula. mathtexml knows the tables
# of rows and cells; here they are only told apart from the prose.
_DISPLAYS = frozenset(("equation", "align", "gather", "multline",
                       "flalign", "alignat", "eqnarray", "split",
                       "subequations"))
_TABLE_ENVS = frozenset(("tabular", "tabularx", "longtable", "array"))
# Environments worn as the document wears them: the tag and its class.
_PROSE_WRAPS = {"quote": "blockquote.", "quotation": "blockquote.",
               "verse": "blockquote.", "displayquote": "blockquote.",
               "center": "div.center",
               "flushright": "div.flush-right", "flushleft": "div.flush-left",
               "abstract": "section.abstract", "verbatim": "pre.verbatim",
               "alltt": "pre.verbatim", "minipage": "div.minipage",
               "threeparttable": "div.threeparttable",
               "tablenotes": "div.tablenotes",
               "sidewaysfigure": "div.float-side",
               "sidewaystable": "div.float-side",
               "wrapfigure": "div.float-wrap", "wraptable": "div.float-wrap"}
# Theorem-like environments: a bold name and number of their own, then the
# body. "statement" is the one the prompt asks for; the rest are held for
# whatever a model writes anyway.
_THEOREMS = frozenset(("statement", "theorem", "lemma", "corollary",
                       "definition", "example", "remark", "assumption",
                       "property", "conjecture", "problem", "exercise",
                       "proposition", "axiom", "fact", "claim",
                       "procedure", "criteria", "convention", "notation",
                       "case", "summary", "solution", "hint", "reminder",
                       "answer", "question", "task"))

# What the walk of one block stops at: an environment of any name, a
# heading, the contents, a displayed formula in \[ \], or a picture laid in
# the text. Everything else is prose, which _inline reads.
_HEADLINE = re.compile(r"\\(%s)\*?(?![A-Za-z])\s*\{" % "|".join(_LEVELS))
_STOP = re.compile(
    (r"\\begin\s*\{([A-Za-z*]+)\}"
     r"|" + r"\\(?:%s)\*?(?![A-Za-z])\s*\{" % "|".join(_LEVELS)
     + r"|\\tableofcontents(?![A-Za-z])"
     r"|\\\[[\s\S]*?\\\]"
     r"|\\(?:includegraphics|drawing)\s*(?:\[[^\]]*\])?\s*\{[^}]*\}"),
    re.S)
_PICTURE = re.compile(
    r"\\(?:includegraphics|drawing)\s*(?:\[([^\]]*)\])?\s*\{([^}]*)\}")

# A paragraph the typesetting repair could not mend, held as its source
# under a monospace setting and a comment of apology: shown as written.
_UNTYPE = re.compile(r"\{\s*\\small\s*\\ttfamily\s*\\raggedright\s*%+[^\n]*\n"
                     r"([\s\S]*?)\\par\s*\}")


def _unescape(text: str) -> str:
    """What :func:`medialib.lib.latexsource.escaped` wrote, as the words it
    was: the line breaks between them and the signs it doubled."""
    text = re.sub(r"\\\\\n", "\n", text)
    for said, wear in (("\\textbackslash{}", "\\"),
                       ("\\textasciitilde{}", "~"),
                       ("\\textasciicircum{}", "^")):
        text = text.replace(said, wear)
    return re.sub(r"\\([&%$#_{}])", r"\1", text)

# The marks LaTeX prints for itself, as the signs they are.
_SIGNS = {"textbackslash": "\\", "slash": "/", "textasciitilde": "~",
          "textasciicircum": "^", "textquotedbl": '"',
          "textperiodcentered": "·", "ldots": "…", "dots": "…",
          "cdots": "⋯", "vdots": "⋮", "ddots": "⋱", "euro": "€",
          "pounds": "£", "copyright": "©", "registered": "®",
          "S": "§", "P": "¶", "dag": "†", "ddag": "‡", "micro": "µ",
          "degree": "°", "vert": "∣", "Vert": "∥", "mid": "∣",
          "colon": ":", "ell": "ℓ", "hbar": "ħ", "imath": "ı",
          "jmath": "ȷ", "aleph": "ℵ", "wp": "℘", "Re": "ℜ", "Im": "ℑ",
          "infty": "∞", "prime": "′", "angle": "∠", "square": "□",
          "blacksquare": "■", "lozenge": "◇", "diamond": "♢",
          "triangle": "△", "flat": "♭", "natural": "♮", "sharp": "♯",
          "checkmark": "✓", "textrightarrow": "→", "textarrowleft": "←",
          "ae": "æ", "AE": "Æ", "oe": "œ", "OE": "Œ", "aa": "å",
          "AA": "Å", "ss": "ß", "textregistered": "®", "texteuro": "€",
          # The Greek alphabet, for the symbols a page writes among its
          # words without dressing them as formulas.
          "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ",
          "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ", "eta": "η",
          "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ",
          "varkappa": "ϰ", "lambda": "λ", "mu": "μ", "nu": "ν",
          "xi": "ξ", "pi": "π", "rho": "ρ", "varrho": "ϱ",
          "sigma": "σ", "varsigma": "ς", "tau": "τ", "upsilon": "υ",
          "phi": "φ", "varphi": "ϕ", "chi": "χ", "psi": "ψ",
          "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ",
          "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ",
          "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
           # The mark a proof ends with.
           "qedhere": "∎", "qed": "∎", "QED": "∎",
           # The degree worn among words.
           "textdegree": "°", "textunderscore": "_"}

# The control symbols of the prose, as what they print.
_CTRL = {"$": "$", "%": "%", "&": "&amp;", "#": "#", "_": "_", "{": "{",
         "}": "}", "|": "∣", "-": "−", "=": "=", ",": "", ";": "",
         ":": "", "!": "", ".": "", "'": "’", "`": "‘", "~": "&#160;",
         "/": "", "@": ""}

# The accents LaTeX writes over a letter, as the marks they put on it: the
# signs that come before the letter, and the worded ones, each with whether
# its letter stands in a group of its own.
_MARKS = {"'": "\u0301", "`": "\u0300", "^": "\u0302", "~": "\u0303",
          '"': "\u0308", ".": "\u0307", "=": "\u0304"}
_ACCENTED = {"u": ("\u0306", False), "v": ("\u030C", False),
             "H": ("\u030B", False), "c": ("\u0327", True),
             "r": ("\u030A", True), "k": ("\u0328", True),
             "b": ("\u0331", False), "d": ("\u0323", False)}

# Commands that say nothing on a page of their own: the settings of the
# paper, which HTML and the reader settle for themselves. The number is how
# many braced groups each takes.
_DROP = {
    "noindent": 0, "centering": 0, "raggedright": 0, "raggedleft": 0,
    "par": 0, "linebreak": 0, "nolinebreak": 0, "clearpage": 0,
    "newpage": 0, "pagebreak": 0, "nopagebreak": 0, "vfill": 0,
    "hfill": 0, "bigskip": 0, "medskip": 0, "smallskip": 0,
    "allowdisplaybreaks": 0, "protect": 0, "today": 0, "appendix": 0,
    "mainmatter": 0, "backmatter": 0, "frontmatter": 0, "maketitle": 0,
    "kill": 0, "samepage": 0, "flushbottom": 0, "raggedbottom": 0,
    "phantomsection": 0, "selectfont": 0, "normalsize": 0, "small": 0,
    "large": 0, "Large": 0, "LARGE": 0, "huge": 0, "Huge": 0, "HUGE": 0,
    "tiny": 0, "scriptsize": 0, "footnotesize": 0, "mdseries": 0,
    "bfseries": 0, "itshape": 0, "slshape": 0, "scshape": 0,
    "upshape": 0, "ignorespaces": 0, "openany": 0, "openright": 0,
    "sloppy": 0, "fussy": 0, "indent": 0, "leavevmode": 0,
    "fill": 0, "textwidth": 0, "quad": 0, "qquad": 0, "thickspace": 0,
    "medspace": 0, "negthinspace": 0, "allowbreak": 0,
    "displaystyle": 0, "textstyle": 0, "scriptstyle": 0,
    "scriptscriptstyle": 0, "mathchoice": 4, "hrulefill": 0,
    "labelsep": 0, "parskip": 0, "parsep": 0, "topsep": 0, "itemsep": 0,
    "enskip": 0, "enspace": 0, "nobreakspace": 0, "endgraf": 0,
    "vspace": 1, "vspace*": 1, "hspace": 1, "hspace*": 1, "hskip": 1,
    "vskip": 1, "addvspace": 1, "color": 1, "pagecolor": 1,
    "hyphenation": 1, "linepenalty": 1, "clubpenalty": 1,
    "widowpenalty": 1, "displaywidowpenalty": 1, "thispagestyle": 1, "pagestyle": 1, "markright": 1,
    "enlargethispage": 1, "urlstyle": 1, "hypersetup": 1,
    "captionsetup": 1, "fontsize": 2, "lstset": 1, "sisetup": 1,
    "tcbset": 1, "endfirsthead": 0, "endhead": 0, "endfoot": 0,
    "endlastfoot": 0,
    "raisebox": 2, "setlength": 2, "addtocounter": 2, "setcounter": 2,
    "renewcommand": 2, "newcommand": 2, "providecommand": 2,
    "colorlet": 2, "markboth": 2, "definecolor": 3, "oldstylenums": 1,
    # The font commands of LaTeX 2.09, which hold for the group they are
    # in and say nothing of their own here.
    "it": 0, "bf": 0, "rm": 0, "tt": 0, "sl": 0, "sc": 0, "cal": 0,
}

# The sizing words a transcription leaves about a delimiter or a relation:
# they say nothing on a page, and the sign they size follows as itself.
_BIG_WORDS = frozenset(("big", "Big", "bigg", "Bigg", "bigl", "bigr",
                        "Bigl", "Bigr", "biggr", "Biggr", "bigm", "Bigm",
                        "biggm", "Biggm"))

# The emphasis the transcription prompt asks for, and its HTML.
_EMPHASIS = {"textbf": "strong", "emph": "em", "textit": "em",
             "textsl": "em", "underline": "u", "texttt": "code",
             "textsc": "span.sc", "textrm": "span.rm", "textmd": "span",
             "textnormal": "span", "text": "span", "mbox": "span",
             "hbox": "span", "mathrm": "span", "mathbf": "strong",
             "boldsymbol": "strong", "symbfit": "strong"}

# How an enumerate's label option is worn.
_STYLES = ((r"(\alph*)", "lower-alpha"), (r"(\Alph*)", "upper-alpha"),
           (r"(\roman*)", "lower-roman"), (r"(\Roman*)", "upper-roman"),
           (r"(\arabic*)", "decimal"), ("1.", "decimal"),
           ("a)", "lower-alpha"), ("a.", "lower-alpha"), ("-", "none"),
           ("•", "none"))

_RTL = frozenset(("ar", "fa", "he", "ur"))

# The words the book wears where LaTeX would print its own, in the
# languages latexsource names a babel file for; English where a language is
# not there. (contents, proof, abstract, notes, figure, table)
_WORDS = {
    "en": ("Contents", "Proof", "Abstract", "Notes", "Figure", "Table"),
    "fr": ("Table des matières", "Preuve", "Résumé", "Notes", "Figure",
           "Tableau"),
    "de": ("Inhalt", "Beweis", "Zusammenfassung", "Anmerkungen",
           "Abbildung", "Tabelle"),
    "nl": ("Inhoud", "Bewijs", "Samenvatting", "Voetnoten", "Figuur",
           "Tabel"),
    "es": ("Índice", "Demostración", "Resumen", "Notas", "Figura",
           "Tabla"),
    "it": ("Indice", "Dimostrazione", "Riassunto", "Note", "Figura",
           "Tabella"),
    "pt": ("Índice", "Demonstração", "Resumo", "Notas", "Figura",
           "Tabela"),
    "pl": ("Spis treści", "Dowód", "Streszczenie", "Przypisy", "Rysunek",
           "Tabela"),
    "cs": ("Obsah", "Důkaz", "Shrnutí", "Poznámky", "Obrázek", "Tabulka"),
    "hu": ("Tartalom", "Bizonyítás", "Kivonat", "Jegyzetek", "Ábra",
           "Táblázat"),
    "tr": ("İçindekiler", "Kanıt", "Özet", "Notlar", "Şekil", "Tablo"),
    "ru": ("Содержание", "Доказательство", "Аннотация", "Примечания",
           "Рисунок", "Таблица"),
    "el": ("Περιεχόμενα", "Απόδειξη", "Περίληψη", "Σημειώσεις", "Εικόνα",
           "Πινάκας"),
    "sv": ("Innehåll", "Bevis", "Sammanfattning", "Fotnoter", "Figur",
           "Tabell"),
    "da": ("Indhold", "Bevis", "Resume", "Fodnoter", "Figur", "Tabel"),
    "no": ("Innhold", "Bevis", "Sammendrag", "Fotnoter", "Figur",
           "Tabell"),
    "fi": ("Sisällys", "Todistus", "Tiivistelmä", "Alaviitteet", "Kuva",
           "Taulukko"),
    "ro": ("Cuprins", "Demostrație", "Rezumat", "Note", "Figură",
           "Tabel"),
    "uk": ("Зміст", "Доведення", "Анотація", "Примітки", "Рисунок",
           "Таблиця"),
    "la": ("Index", "Probatio", "Compendium", "Notae", "Figura",
           "Tabula"),
}


def _word(language: str, at: int) -> str:
    row = _WORDS.get(language) or _WORDS["en"]
    usual = _WORDS["en"]
    return row[at] if 0 <= at < len(row) else usual[at]


# --- the sheet ----------------------------------------------------------------

_CSS = """
body{font-family:Georgia,'Times New Roman',serif;line-height:1.45;
margin:0 auto;max-width:44em;padding:1em 1.2em 3em;color:#111;background:#fff}
h1,h2,h3,h4,h5,h6{line-height:1.2;margin:1.4em 0 0.5em;font-weight:700}
h1{font-size:1.5em}h2{font-size:1.25em}h3{font-size:1.1em}h4,h5,h6{font-size:1em}
p{margin:0 0 0.7em;text-align:justify}
header.titlepage{text-align:center;margin:2em 0 3em}
header.titlepage h1{font-size:1.7em;margin-bottom:0.6em}
.doc-authors,.doc-date{margin:0.3em 0}
nav.toc{margin:1.5em 0 2em;border:1px solid #999;padding:0.8em 1.2em}
nav.toc h2{font-size:1.1em;margin:0 0 0.5em}
nav.toc ol{margin:0;padding-left:1.3em;list-style:none}
nav.toc li{margin:0.25em 0}
nav.toc ol ol{padding-left:1.1em;font-size:0.95em;list-style:disc}
a{color:inherit;text-decoration:none}a:hover{text-decoration:underline}
math{font-size:1.05em}
div.disp{overflow-x:auto;margin:0.9em 0;padding:0.1em 0}
figure.float{margin:1.2em auto;text-align:center;max-width:100%}
figure.float img{max-width:100%;height:auto}
figcaption{font-size:0.9em;margin-top:0.4em;text-align:justify}
.fno{font-weight:700}
table{border-collapse:collapse;margin:1em auto;font-size:0.95em;max-width:100%}
td,th{padding:0.25em 0.6em;vertical-align:top}
table.rt{border-top:2px solid #111}
table.rb{border-bottom:2px solid #111}
tbody tr.rule-top>td{border-top:1px solid #111}
div.stmt,div.proof{margin:0.9em 0}
div.stmt-b,div.proof-b{font-style:italic}
div.stmt-b math,div.proof-b math{font-style:normal}
.stmt-h,.proof-h{font-weight:700}
.proof-h{font-style:italic}
blockquote{margin:0.8em 1.5em;font-style:italic}
blockquote math{font-style:normal}
div.center{text-align:center}
pre.verbatim{font-family:monospace;white-space:pre-wrap;margin:0.8em 0;font-size:0.9em}
pre.code,pre.algorithm{font-family:monospace;white-space:pre-wrap;margin:0.8em 0;font-size:0.88em;
padding:0.6em 0.8em;border:1px solid #bbb;overflow-x:auto}
aside.callout{margin:1em 0;padding:0.7em 1em;border-left:3px solid #666;
background:rgba(127,127,127,0.08)}
aside.callout p.callout-h{margin:0 0 0.4em}
div.tablenotes{font-size:0.88em;margin:0.3em auto 1em}
mark{background:rgba(255,213,79,0.35);color:inherit;padding:0 0.1em}
ol.bibl{margin:0.6em 0;padding-left:0;list-style:none}
ol.bibl li{margin:0.35em 0;padding-left:2.2em;text-indent:-2.2em}
section.footnotes{margin-top:2.5em;border-top:1px solid #999;padding-top:0.6em;font-size:0.85em}
section.footnotes h2{font-size:1em}
p.fn{margin:0.3em 0;text-align:left}
.fnno{font-weight:700}
sup.fnref{font-size:0.75em;line-height:0;vertical-align:super}
.backlink{font-size:0.9em}
ul.i,ol.i,dl.i{margin:0.5em 0 0.8em;padding-left:1.6em}
dl.i dt{font-weight:700}
dl.i dd{margin:0 0 0.4em 1.2em}
li{margin:0.2em 0}
code,span.rm{font-family:monospace}
span.sc{font-variant:small-caps}
hr{border:0;border-top:1px solid #999;margin:1.5em 0}
span.rule{vertical-align:middle}
span.cap{font-style:italic;font-size:0.95em}
div.flush-right{text-align:right}div.flush-left{text-align:left}
span.fbox{border:1px solid currentcolor;padding:0 0.2em}
pre.untyped{font-family:monospace;white-space:pre-wrap;font-size:0.85em;
background:rgba(127,127,127,0.12);padding:0.5em 0.7em;margin:0.8em 0;overflow-x:auto}
@media (prefers-color-scheme:dark){body{background:#111;color:#ddd}
nav.toc{border-color:#555}table.rt,table.rb{border-color:#ddd}
tbody tr.rule-top>td{border-color:#ddd}}
""".strip() + "\n"

_XML_DECL = '<?xml version="1.0" encoding="UTF-8"?>\n'
_DOCTYPE = "<!DOCTYPE html>\n"
_XHTML_OPEN = ('<html xmlns="http://www.w3.org/1999/xhtml" '
               'xmlns:epub="http://www.idpf.org/2007/ops"')
_CONTAINER = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
<rootfiles>
<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
</rootfiles>
</container>
"""


def _escape(text: str) -> str:
    return _html.escape(text, quote=False)


def _attr(text: str) -> str:
    return _html.escape(text, quote=True).replace("&#x27;", "'")


def _safe(name: str, taken: set[str], fallback: str) -> str:
    """A file name or id out of anything: the letters and digits it may
    hold, and a number behind it where it holds none or collides."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    stem = slug or fallback
    name, count = stem, 2
    while name in taken:
        name, count = "%s-%d" % (stem, count), count + 1
    taken.add(name)
    return name


def _plain(text: str) -> str:
    """What a title says, without its marks: for a navigation entry and the
    package document."""
    said = re.sub(r"\$[^$]*\$", " ", text)
    said = re.sub(r"<[^>]+>", " ", said)
    said = re.sub(r"\\[A-Za-z]+\*?", " ", said)
    said = re.sub(r"[{}\\&%$#_~^]", " ", said)
    said = _html.unescape(said)
    return re.sub(r"\s+", " ", said).strip()


# --- the walkers ---------------------------------------------------------------

def _group(text: str, at: int) -> tuple[str, int]:
    """The group opening at ``at`` (a "{"), its content, and where the text
    goes on past it. ``("", at)`` where there is no group there."""
    if at >= len(text) or text[at] != "{":
        return "", at
    return _upto(text, at, "{", "}")


def _upto(text: str, at: int, opening: str, closing: str) -> tuple[str, int]:
    """What the group at ``at`` holds when it opens with ``opening`` and
    closes with ``closing``, and where the text goes on. ``("", at)`` where
    no such group is there."""
    while at < len(text) and text[at] in " \t":
        at += 1
    if at >= len(text) or text[at] != opening:
        return "", at
    depth, start = 0, at + 1
    while at < len(text):
        char = text[at]
        if char == "\\":
            at += 2
            continue
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if not depth:
                return text[start:at], at + 1
        at += 1
    return text[start:], len(text)


def _env_span(text: str, at: int, name: str) -> tuple[int, int, int]:
    """One environment's body and where it ends: ``at`` is the start of its
    ``\\begin``, and its own nestings are counted. ``(body start, body end,
    end past the \\end)``."""
    begun = re.compile(r"\\begin\s*\{%s\}" % re.escape(name)).match(text, at)
    if not begun:
        return at, len(text), len(text)
    start = begun.end()
    step = re.compile(r"\\(?:begin|end)\s*\{%s\}" % re.escape(name))
    nest, cursor = 1, start
    while cursor < len(text):
        hit = step.search(text, cursor)
        if not hit:
            return start, len(text), len(text)
        if hit[0].startswith("\\begin"):
            nest += 1
        else:
            nest -= 1
            if not nest:
                return start, hit.start(), hit.end()
        cursor = hit.end()
    return start, len(text), len(text)


_LISTY = re.compile(
    r"\\(?:begin|end)\s*\{(itemize|enumerate|description)\*?\}")


def _list_items(body: str) -> list[tuple[str, str]]:
    """The items of a list: what each is marked with, and its body, split
    at the ``\\item`` of the list's own level."""
    step = re.compile(r"\\item(?![A-Za-z])\s*(?:\[([^\]]*)\])?")
    starts: list[tuple[int, int, str]] = []
    depth = 0
    at = 0
    while at < len(body):
        char = body[at]
        if char == "\\":
            hit = _LISTY.match(body, at)
            if hit:
                depth += 1 if hit[0].startswith("\\begin") else -1
                at = hit.end()
                continue
            mark = step.match(body, at)
            if mark and not depth:
                starts.append((at, mark.end(), mark[1] or ""))
                at = mark.end()
                continue
            at += 2 if at + 1 < len(body) else 1
            continue
        at += 1
    out: list[tuple[str, str]] = []
    for at, (_begin, stop_at, word) in enumerate(starts):
        stop = starts[at + 1][0] if at + 1 < len(starts) else len(body)
        out.append((word, body[stop_at:stop]))
    return out


def _bib_items(body: str) -> list[tuple[str, str, str]]:
    """The entries of a bibliography: what each is shown as, its key, and
    its text."""
    step = re.compile(r"\\bibitem(?![A-Za-z])\s*(?:\[([^\]]*)\])?\s*"
                      r"(?:\{([^}]*)\})?")
    hits = list(step.finditer(body))
    out: list[tuple[str, str, str]] = []
    for idx, hit in enumerate(hits):
        stop = hits[idx + 1].start() if idx + 1 < len(hits) else len(body)
        out.append((hit[1] or "", hit[2] or "", body[hit.end():stop]))
    return out


_RULE = re.compile(r"\\(toprule|midrule|bottomrule|hline|hrule"
                   r"|cline\s*\{[^}]*\})")


class _Book:
    """One document on its way to a page and a book: what it has seen -
    the labels, the footnotes, the headings - and what it writes."""

    def __init__(self, folder: str, parts: Sequence[tuple[str, str]],
                 front: Mapping[str, str], title: str, language: str,
                 figures: str, log: Callable[[str], None]) -> None:
        self.folder = folder
        # The paragraphs the repair loop left as source go out as blocks of
        # their own; here they are noted and marked where they stood.
        self.untyped: list[str] = []
        self.parts = [(name, _UNTYPE.sub(self._note_untyped, body))
                      for name, body in parts]
        self.front = dict(front)
        self.title = title
        self.language = (language or "").lower()
        self.figures = figures if os.path.isdir(figures) else ""
        self.log = log
        # What every label of the document leads to, and what a mention of
        # it says: (the file, the id, the words).
        self.labels: dict[str, tuple[str, str, str]] = {}
        self.used: set[str] = set()
        self.footnotes: dict[str, list[tuple[int, str]]] = {}
        self.toc: list[tuple[str, int, str, str]] = []
        self.files: list[str] = []
        self.head_seq = 0
        self.fn_seq = 0
        self.unknown_math: set[str] = set()
        self.unknown_text: set[str] = set()
        self.missing: list[str] = []
        taken: set[str] = set()
        self.names = [_safe(name or "front", taken, "front")
                      for name, _body in self.parts]
        whole = "\n\n".join(body for _name, body in self.parts)
        found = re.findall(r"\\(%s)(?![A-Za-z])" % "|".join(_LEVELS),
                           whole)
        self.shift = min((_LEVELS.index(one) for one in found), default=0)

    # -- the run

    def run(self, html: bool, epub: bool, epub_name: str) -> None:
        fragments = []
        for at, (_name, body) in enumerate(self.parts):
            file = self.names[at] + ".xhtml"
            self.files.append(file)
            self.footnotes.setdefault(file, [])
            pieces = [self._title_page()] if at == 0 else []
            for block in latexsource.blocks(body):
                pieces.extend(self._flow(block, file, 0))
            pieces.append(self._footnote_section(file))
            fragments.append("".join(pieces))
        if html:
            # One page: every anchor of the document leads within itself.
            self._write_html([self._resolve(f, "", False)
                              for f in fragments])
        if epub:
            # A book of files: a lead to another chapter names its file.
            self._write_epub([self._resolve(f, self.files[at], True)
                              for at, f in enumerate(fragments)],
                             epub_name)
        self._say()

    def _say(self) -> None:
        if self.unknown_math:
            names = sorted(self.unknown_math)
            self.log("  %d formula passage(s) left as TeX source: %s%s"
                     % (len(names), ", ".join(names[:8]),
                        ", …" if len(names) > 8 else ""))
        if self.unknown_text:
            names = sorted(self.unknown_text)
            self.log("  %d command(s) held no HTML, and stand as source: %s%s"
                     % (len(names), ", ".join(names[:8]),
                        ", …" if len(names) > 8 else ""))
        for name in self.missing:
            self.log("  the picture %s is not in the project, and was left "
                     "out" % name)

    # -- the flow of one block

    def _flow(self, text: str, file: str, depth: int) -> list[str]:
        """One block of the source as XML: its environments, headings and
        pictures set apart, its prose read by :meth:`_inline`."""
        if depth > 12:
            return ["<p>%s</p>" % _escape(text)] if text.strip() else []
        out: list[str] = []
        prose: list[str] = []

        def flush() -> None:
            said = "".join(prose).strip()
            del prose[:]
            if said:
                out.append("<p>%s</p>" % self._inline(said, file, depth))

        at = 0
        while at < len(text):
            stop = _STOP.search(text, at)
            if not stop:
                prose.append(text[at:])
                break
            prose.append(text[at:stop.start()])
            place = stop.start()
            said = stop[0]
            if said.startswith("\\begin"):
                name = stop[1]
                start, end, past = _env_span(text, place, name)
                flush()
                out.append(self._environment(name, text[start:end],
                                             text[place:past], file, depth))
                at = past
                continue
            heading = _HEADLINE.match(text, place)
            if heading:
                title, after = _group(text, heading.end() - 1)
                flush()
                out.append(self._heading(heading[1], title, file))
                at = after
                continue
            if said == "\\tableofcontents":
                flush()
                out.append("@@TOC@@")
                at = stop.end()
                continue
            picture = _PICTURE.match(text, place)
            if picture:
                flush()
                out.append(self._picture(picture[1] or "", picture[2],
                                         file, ""))
                at = picture.end()
                continue
            if said.startswith("\\["):
                flush()
                out.append('<div class="disp">%s</div>'
                           % mathtexml.convert(said[2:-2], display=True,
                                               unknown=self.unknown_math.add))
                at = stop.end()
                continue
            prose.append(said)
            at = stop.end()
        flush()
        return out

    def _flow_body(self, body: str, file: str, depth: int) -> str:
        """A body that holds whole blocks of its own: its paragraphs, its
        displays and its pictures, in order."""
        out: list[str] = []
        for block in latexsource.blocks(body):
            out.extend(self._flow(block, file, depth))
        return "".join(out)

    def _environment(self, name: str, body: str, span: str, file: str,
                     depth: int) -> str:
        """One environment as XML, by what the environment is."""
        base = name.rstrip("*")
        if base in _DISPLAYS or base in mathtexml.TABLE_ENVS:
            tags: list = []
            said = mathtexml.convert(span, display=True,
                                     unknown=self.unknown_math.add,
                                     tags=tags)
            for numbers in tags:
                if not numbers:
                    continue
                ident = mathtexml.anchor(numbers[0])
                self.used.add(ident)
                for number in numbers:
                    self.labels["eq:" + number] = (file, ident,
                                                  "(%s)" % number)
            return '<div class="disp">%s</div>' % said
        if base in ("figure", "table"):
            return self._float(base, body, file)
        if base == "algorithm":
            return self._float("figure", body, file)
        if base == "lstlisting":
            code = body
            opt = re.match(r"\s*\[([^\]]*)\]\s*", code)
            if opt:
                code = code[opt.end():]
            return '<pre class="code"><code>%s</code></pre>' % _escape(
                code.strip("\n"))
        if base in ("algorithmic", "algorithm2e"):
            return '<pre class="algorithm">%s</pre>' % self._algorithmic(
                body, file, depth + 1)
        if base == "tcolorbox":
            inner = body
            head = ""
            opt = re.match(r"\s*\[([^\]]*)\]", inner)
            if opt:
                inner = inner[opt.end():]
                m = re.search(r"title\s*=\s*(?:\{([^}]*)\}|([^,\]]+))", opt[1])
                if m:
                    title = (m[1] if m[1] is not None else m[2]).strip()
                    if title:
                        head = '<p class="callout-h"><strong>%s</strong></p>' \
                            % self._inline(title, file, depth + 1)
            return '<aside class="callout">%s%s</aside>' % (
                head, self._flow_body(inner, file, depth + 1))
        if base in ("itemize", "enumerate", "description"):
            return self._list(base, body, file, depth)
        if base == "thebibliography":
            return self._bibliography(body, file)
        if base in _TABLE_ENVS:
            return self._tabular(body, file, kind=base)
        if base in _PROSE_WRAPS:
            wear = _PROSE_WRAPS[base]
            tag, _, clazz = wear.partition(".")
            clazz_attr = ' class="%s"' % clazz if clazz else ""
            if tag == "pre":
                return "<pre%s>%s</pre>" % (clazz_attr, _escape(body))
            return "<%s%s>%s</%s>" % (
                tag, clazz_attr, self._flow_body(body, file, depth + 1), tag)
        if base == "proof":
            return ('<div class="proof"><span class="proof-h">%s.</span> '
                    '<div class="proof-b">%s</div></div>'
                    % (_word(self.language, 1),
                       self._flow_body(body, file, depth + 1)))
        if base in _THEOREMS:
            title, after = _group(body, body.find("{")) \
                if re.match(r"\s*\{", body) else ("", 0)
            head = ("<p class=\"stmt-h\"><strong>%s.</strong></p>"
                    % self._inline(title, file, depth + 1)) if title else ""
            return ('<div class="stmt">%s<div class="stmt-b">%s</div></div>'
                    % (head, self._flow_body(body[after:], file, depth + 1)))
        # An environment no rule names: its body still stands, in a div of
        # its own, and the run says which.
        self.unknown_text.add("\\begin{%s}" % name)
        title, after = ("", 0)
        if re.match(r"\s*\{", body):
            title, after = _group(body, body.find("{"))
        head = "<p><strong>%s</strong></p>" % self._inline(title, file,
                                                           depth + 1) \
            if title else ""
        return ('<div class="env-%s">%s%s</div>'
                % (_safe(name, set(), "env"), head,
                   self._flow_body(body[after:], file, depth + 1)))

    # -- the pieces

    def _heading(self, level: str, title: str, file: str) -> str:
        self.head_seq += 1
        ident = "h-%d" % self.head_seq
        place = _LEVELS.index(level) - self.shift + 1
        tag = "h%d" % min(6, max(1, place))
        said = self._inline(title, file, 0)
        self.toc.append((file, place, ident, said))
        return '<%s id="%s" class="h-%s">%s</%s>' % (
            tag, _attr(ident), _safe(level, set(), "h"), said, tag)

    def _label(self, key: str, file: str, wanted: str, words: str) -> str:
        """Where a label leads, its id made whole where the document holds
        the same one twice; the id it ends on is the one to write."""
        ident = wanted
        count = 2
        while ident in self.used:
            ident = "%s-%d" % (wanted, count)
            count += 1
        self.used.add(ident)
        self.labels[key] = (file, ident, words)
        return ident

    def _picture(self, options: str, src: str, file: str, alt: str) -> str:
        """A picture cut out of the scan, as wide as the model gave it and
        no wider than the page."""
        name = os.path.basename(src.replace("\\", "/"))
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".gif")):
            name += ".png"
        here = os.path.join(self.figures, name) if self.figures else ""
        if not here or not os.path.isfile(here):
            if name not in self.missing:
                self.missing.append(name)
            return ""
        wide = re.search(r"width\s*=\s*([\d.]+)\s*\\linewidth", options)
        style = ' style="width:%d%%"' % round(float(wide[1]) * 100) if wide \
            else ""
        return '<img src="%s" alt="%s"%s/>' % (
            _attr("figures/" + name), _attr(alt), style)

    def _float(self, kind: str, body: str, file: str) -> str:
        """A figure or table as printed: its picture or its table, and its
        caption under the number it is printed with."""
        body = re.sub(r"^\s*\[[^\]]*\]", "", body, count=1)
        word = _word(self.language, 4 if kind == "figure" else 5)
        label = re.search(r"\\label\s*\{\s*((?:fig|tab)\w*:\s*[^}]*)\}",
                          body)
        number = ""
        ident = ""
        if label:
            key = re.sub(r"\s+", "", label[1])
            number = key.split(":", 1)[1] if ":" in key else ""
            ident = self._label(key, file, re.sub(r"[^\w.-]", "-", key),
                                "%s %s" % (word, number))
            body = body.replace(label[0], "", 1)
        caption = ""
        starred = False
        star = re.search(r"\\caption\s*\*\s*\{", body)
        found = star or re.search(r"\\caption\s*\{", body)
        if star:
            starred = True
        if found:
            title, after = _group(body, found.end() - 1)
            caption = self._inline(title, file, 0)
            body = body[:found.start()] + body[after:]
        body = _dropped(body)
        pieces: list[str] = []
        # The alt text holds no marks and no leads: plain words only.
        said = _plain(re.sub(r"@@\w*:[^@]*@@", " ",
                             re.sub(r"<[^>]+>", " ", caption)))
        words = ("%s%s %s" % (word, (" " + number) if number else "",
                              (": " + said) if said else "")).strip() \
            if number or said else ""
        for hit in re.finditer(
                r"\\(?:includegraphics|drawing)\s*(?:\[([^\]]*)\])?\s*"
                r"\{([^}]*)\}", body):
            pieces.append(self._picture(hit[1] or "", hit[2], file, words))
        left = _PICTURE.sub("", body).strip()
        if left:
            pieces.append(self._flow_body(left, file, 0))
        mark = ' id="%s"' % _attr(ident) if ident else ""
        head = ('<span class="fno">%s%s. </span>'
                % (word, (" " + number) if number else "")) \
            if number and not starred else ""
        face = "<figcaption>%s%s</figcaption>" % (head, caption) \
            if caption or head else ""
        return '<figure class="float float-%s"%s>%s%s</figure>' % (
            kind, mark, "".join(piece for piece in pieces if piece), face)

    def _list(self, kind: str, body: str, file: str, depth: int) -> str:
        options = re.match(r"\s*\[([^\]]*)\]", body)
        items = _list_items(body)
        if kind == "description":
            out = ['<dl class="i">']
            for mark, content in items:
                term = self._inline(mark, file, depth + 1) if mark else ""
                said = self._flow_body(content, file, depth + 1)
                out.append("%s<dd>%s</dd>" % (
                    "<dt>%s</dt>" % term if term else "", said))
            out.append("</dl>")
            return "".join(out)
        style, start = "", ""
        if options and kind == "enumerate":
            said = options[1]
            for mark, wear in _STYLES:
                if mark in said:
                    style = wear
                    break
            numbered = re.search(r"start\s*=\s*(\d+)", said)
            start = numbered[1] if numbered else ""
        tag = "ul" if kind == "itemize" else "ol"
        wear = ' style="list-style-type:%s"' % style if style else ""
        lead = ' start="%s"' % start if start else ""
        out = ['<%s class="i"%s%s>' % (tag, wear, lead)]
        for _mark, content in items:
            out.append("<li>%s</li>"
                       % self._flow_body(content, file, depth + 1))
        out.append("</%s>" % tag)
        return "".join(out)

    def _bibliography(self, body: str, file: str) -> str:
        out = ['<ol class="bibl">']
        for at, (shown, key, content) in enumerate(_bib_items(body), 1):
            # A numbered reference wears its key as its number, as the
            # pages print them; the rest wear the order of the list.
            number = key if key.isdigit() else str(at)
            label = shown or "[%s]" % number
            words = label[1:-1] if label.startswith("[") and \
                label.endswith("]") else label
            ident = _safe(("bib-" + key) if key else "bib-entry-%d" % at,
                          self.used, "bib-entry")
            if key:
                self.labels["bib:" + key] = (file, ident, words)
            out.append('<li id="%s"><span class="bno">%s</span> %s</li>'
                       % (_attr(ident), _escape(label),
                          self._flow_body(content, file, 0)))
        out.append("</ol>")
        return "".join(out)

    def _algorithmic(self, body: str, file: str, depth: int) -> str:
        """Tone down an ``algpseudocode`` / ``algorithm2e`` body into clean
        indented HTML pseudocode."""
        lines: list[str] = []
        indent = 0
        for raw in body.splitlines():
            line = raw.strip()
            if not line or re.fullmatch(r"\[[^\]]*\]", line):
                continue
            if re.match(r"\\End(?:If|For|While|Function|Procedure|Loop)\b",
                        line):
                indent = max(0, indent - 1)
                tag = re.match(r"\\End([A-Za-z]+)", line)[1].lower()
                lines.append("  " * indent + "<strong>end %s</strong>" % tag)
                continue
            if re.match(r"\\(?:Else|ElsIf)\b", line):
                indent = max(0, indent - 1)
            prefix = "  " * indent
            if (m := re.match(r"\\(Require|Ensure)\b\s*(.*)", line)):
                lines.append("%s<strong>%s:</strong> %s" % (
                    prefix, m[1], self._inline(m[2], file, depth)))
            elif (m := re.match(r"\\State\b\s*(.*)", line)):
                lines.append("%s%s" % (prefix, self._inline(m[1], file, depth)))
            elif (m := re.match(r"\\Return\b\s*(.*)", line)):
                lines.append("%s<strong>return</strong> %s" % (
                    prefix, self._inline(m[1], file, depth)))
            elif (m := re.match(r"\\(If|ElsIf|While|For|ForAll)\b\s*\{(.*)\}\s*$",
                                line)):
                kw = {"If": "if", "ElsIf": "else if", "While": "while",
                      "For": "for", "ForAll": "for all"}[m[1]]
                lines.append("%s<strong>%s</strong> %s" % (
                    prefix, kw, self._inline(m[2], file, depth)))
                indent += 1
            elif re.match(r"\\Else\b", line):
                lines.append("%s<strong>else</strong>" % prefix)
                indent += 1
            elif (m := re.match(
                    r"\\(Function|Procedure)\b\s*\{([^}]*)\}\s*\{([^}]*)\}",
                    line)):
                lines.append("%s<strong>%s</strong> %s(%s)" % (
                    prefix, m[1].lower(), _escape(m[2]),
                    self._inline(m[3], file, depth)))
                indent += 1
            else:
                lines.append("%s%s" % (prefix, self._inline(line, file, depth)))
        return "\n".join(lines)

    def _tabular(self, body: str, file: str, kind: str = "tabular") -> str:
        """A table as HTML: the rules booktabs prints as borders, a span as
        a span, and its cells read as prose."""
        if kind == "tabularx":
            width = re.match(r"\s*\{[^{}]*\}", body)
            if width:
                body = body[width.end():]
        specs = ["center"]
        said = re.match(r"\s*\{([^{}]*)\}", body)
        if said:
            specs = mathtexml.column_alignments(said[1]) or ["center"]
            body = body[said.end():]
        body = re.sub(r"\\end(?:firsthead|head|foot|lastfoot)\b", "", body)
        rows = mathtexml.split_rows(body)
        widest = max((len(row) for row in rows), default=0) or 1
        events: list[dict[str, Any]] = [
            {"top": [], "mid": False, "bottom": False, "above": False}
            for _ in rows]
        clean: list[list[str]] = []
        for at, row in enumerate(rows):
            kept = []
            for cell in row:
                source = cell
                while (hit := _RULE.search(source)):
                    mark = hit[1]
                    event = events[at]
                    if mark == "midrule":
                        event["mid"] = True
                    elif mark == "bottomrule":
                        event["bottom"] = True
                    elif mark == "toprule":
                        event["above"] = True
                    elif mark in ("hline", "hrule"):
                        event["top"].append((1, widest))
                    elif mark.startswith("cline"):
                        ends = re.findall(r"\d+", mark)
                        if len(ends) == 2:
                            event["top"].append((int(ends[0]),
                                                 int(ends[1])))
                    source = source[:hit.start()] + source[hit.end():]
                kept.append(source)
            clean.append(kept)
        # What the rules say of the whole table is read before the rows of
        # nothing but a rule at its end are eaten.
        above = any(event["above"] for event in events)
        below = any(event["bottom"] for event in events)
        while clean and not any(cell.strip() for cell in clean[-1]):
            clean.pop()
            events.pop()
        marked = next((at for at, event in enumerate(events)
                       if event["mid"]), -1)
        head_end = marked if marked >= 0 else 0
        covered: set[tuple[int, int]] = set()
        klass = "booktabs" + (" rt" if above else "") + (" rb" if below else "")
        out = ['<table class="%s">' % klass]
        for at, row in enumerate(clean):
            rule = ' class="rule-top"' if events[at]["top"] else ""
            head = at < head_end
            cells: list[str] = []
            col = 0
            while col < widest:
                if (at, col) in covered:
                    col += 1
                    continue
                source = row[col] if col < len(row) else ""
                across, down, align, content = _spans(source)
                decls: list[str] = []
                way = align or (specs[col] if col < len(specs) else "center")
                if way != "center":
                    decls.append("text-align:%s" % way)
                if any(one[0] <= col + 1 <= one[1]
                       for one in events[at]["top"]):
                    decls.append("border-top:1px solid")
                attrs = ""
                if across > 1:
                    attrs += ' colspan="%d"' % across
                if down > 1:
                    attrs += ' rowspan="%d"' % down
                    covered.update((at + below_, col)
                                   for below_ in range(1, down))
                if decls:
                    attrs += ' style="%s"' % ";".join(decls)
                tag = "th" if head else "td"
                cells.append("<%s%s>%s</%s>"
                             % (tag, attrs,
                                self._inline(content.strip(), file, 0), tag))
                col += max(1, across)
            out.append("<tr%s>%s</tr>" % (rule, "".join(cells)))
        out.append("</table>")
        return "".join(out)

    # -- the prose

    def _inline(self, text: str, file: str, depth: int) -> str:
        """A run of prose as XML: its signs, its emphasis, its quotes, its
        formulas and its references, and nothing of itself lost."""
        if depth > 12:
            return _escape(text)
        out: list[str] = []
        at = 0
        n = len(text)
        while at < n:
            char = text[at]
            if char == "\\":
                said, at = self._command(text, at, file, depth)
                out.append(said)
                continue
            if char == "$":
                found = re.match(r"\$([^$]+?)\$", text[at:])
                if found:
                    out.append(mathtexml.convert(found[1],
                                                unknown=self.unknown_math.add))
                    at += found.end()
                    continue
                out.append("$")
                at += 1
                continue
            if text[at:at + 2] == "``":
                out.append("“")
                at += 2
                continue
            if text[at:at + 2] == "''":
                out.append("”")
                at += 2
                continue
            if text[at:at + 3] == "---":
                out.append("—")
                at += 3
                continue
            if text[at:at + 2] == "--":
                out.append("–")
                at += 2
                continue
            if char == "`":
                out.append("‘")
                at += 1
                continue
            if char == "'":
                out.append("’")
                at += 1
                continue
            if char == "~":
                out.append("&#160;")
                at += 1
                continue
            if char in "&<>":
                out.append({"&": "&amp;", "<": "&lt;", ">": "&gt;"}[char])
                at += 1
                continue
            if char in "{}":
                at += 1
                continue
            out.append(char)
            at += 1
        return "".join(out)

    def _command(self, text: str, at: int, file: str,
                 depth: int) -> tuple[str, int]:
        """One command of the prose as XML and where the text goes on: the
        emphasis, the signs, the references, the notes, and the noise that
        says nothing."""
        nxt = text[at + 1:at + 2]
        if nxt == "\\":
            return "<br/>", at + 2
        if nxt == " ":
            return "&#160;", at + 2
        hit = re.match(r"\\([A-Za-z]+)", text[at:])
        if not hit:
            accented = self._accent(text, at)
            if accented is not None:
                return accented
            return _CTRL.get(nxt, _escape(nxt)), at + 2
        name = hit[1]
        end = at + hit.end()
        if name == "item":
            # An item with no list around it: the bullet stands for it.
            mark = ""
            after = end
            if text[end:end + 1] == "[":
                mark, after = _upto(text, end, "[", "]")
            said = "&#8226;&#8194;"
            if mark:
                said += self._inline(mark, file, depth + 1) + "&#8194;"
            return said, after
        if name == "u":
            # A Unicode escape some transcriptions leave in the text.
            four = re.match(r"[0-9a-fA-F]{4}", text[end:end + 4])
            if four:
                char = chr(int(four[0], 16))
                return (_escape(char) if char.isprintable() else ""), \
                    end + 4
        accented = self._accented_command(name, text, end)
        if accented is not None:
            return accented
        if name == "newline":
            return "<br/>", end
        if name == "ensuremath":
            inner, after = _group(text, end)
            if after > end:
                return mathtexml.convert(inner,
                                         unknown=self.unknown_math.add), \
                    after
        if name in ("ce", "pu"):
            inner, after = _group(text, end)
            if after > end:
                return '<span class="chem">%s</span>' % (
                    mathtexml.mhchem_html(inner)), after
        if name in ("qty", "SI"):
            _, cursor = _upto(text, end, "[", "]")
            val, cursor = _group(text, cursor)
            unit, cursor = _group(text, cursor)
            return mathtexml.si_qty_html(val, unit), cursor
        if name == "num":
            _, cursor = _upto(text, end, "[", "]")
            val, cursor = _group(text, cursor)
            return mathtexml.si_num_html(val), cursor
        if name in ("unit", "si"):
            _, cursor = _upto(text, end, "[", "]")
            unit, cursor = _group(text, cursor)
            return mathtexml.si_unit_html(unit), cursor
        if name == "ang":
            _, cursor = _upto(text, end, "[", "]")
            val, cursor = _group(text, cursor)
            marks = ("°", "′", "″")
            said = "".join(
                _escape(p.strip().replace("-", "−")) + m
                for p, m in zip(val.split(";"), marks, strict=False)
                if p.strip())
            return said, cursor
        if name in ("qtyrange", "SIrange"):
            _, cursor = _upto(text, end, "[", "]")
            low, cursor = _group(text, cursor)
            high, cursor = _group(text, cursor)
            unit, cursor = _group(text, cursor)
            return "%s–%s&#8239;%s" % (
                mathtexml.si_num_html(low), mathtexml.si_num_html(high),
                mathtexml.si_unit_html(unit)), cursor
        if name == "numrange":
            _, cursor = _upto(text, end, "[", "]")
            low, cursor = _group(text, cursor)
            high, cursor = _group(text, cursor)
            return "%s–%s" % (
                mathtexml.si_num_html(low), mathtexml.si_num_html(high)), cursor
        if name == "enquote":
            cursor = end
            single = text[cursor:cursor + 1] == "*"
            if single:
                cursor += 1
            inner, after = _group(text, cursor)
            if after > cursor:
                o, c = ("‘", "’") if single else ("“", "”")
                return "%s%s%s" % (
                    o, self._inline(inner, file, depth + 1), c), after
        if name == "lstinline":
            _, cursor = _upto(text, end, "[", "]")
            while cursor < len(text) and text[cursor] in " \t":
                cursor += 1
            if cursor < len(text):
                if text[cursor] == "{":
                    inner, after = _group(text, cursor)
                    return "<code>%s</code>" % _escape(inner), after
                delim = text[cursor]
                stop_at = text.find(delim, cursor + 1)
                if stop_at != -1:
                    return "<code>%s</code>" % _escape(
                        text[cursor + 1:stop_at]), stop_at + 1
        if name == "textcolor":
            # Tone down hardcoded print colors so dark-mode and e-ink EPUB
            # readers stay readable.
            _, cursor = _upto(text, end, "[", "]")
            _, cursor = _group(text, cursor)
            inner, cursor = _group(text, cursor)
            return self._inline(inner, file, depth + 1), cursor
        if name == "colorbox":
            _, cursor = _upto(text, end, "[", "]")
            _, cursor = _group(text, cursor)
            inner, cursor = _group(text, cursor)
            return '<span class="fbox">%s</span>' % (
                self._inline(inner, file, depth + 1)), cursor
        if name == "hl":
            inner, after = _group(text, end)
            if after > end:
                return "<mark>%s</mark>" % (
                    self._inline(inner, file, depth + 1)), after
        if name == "tnote":
            inner, after = _group(text, end)
            if after > end:
                return "<sup>%s</sup>" % (
                    self._inline(inner, file, depth + 1)), after
        if name in _EMPHASIS:
            inner, after = _group(text, end)
            wear = _EMPHASIS[name]
            tag, _, clazz = wear.partition(".")
            clazz_attr = ' class="%s"' % clazz if clazz else ""
            return "<%s%s>%s</%s>" % (
                tag, clazz_attr, self._inline(inner, file, depth + 1), tag), \
                after
        if name in ("mbox", "hbox", "mathrm", "text"):
            inner, after = _group(text, end)
            return self._inline(inner, file, depth + 1), after
        if name in ("footnote", "footnotetext", "thanks"):
            inner, after = _group(text, end)
            return self._footnote(inner, file, depth), after
        if name == "footnotemark":
            mark, after = _upto(text, end, "[", "]")
            return '<sup class="fnref">%s</sup>' % _escape(mark or "?"), \
                after
        if name in ("ref", "eqref", "autoref", "pageref", "Cref", "Vref",
                    "autopageref", "fullref", "Hyperref"):
            key, after = _group(text, end)
            return "@@xr:%s@@" % key.strip(), after
        if re.fullmatch(r"[Cc]ite[a-zA-Z]*", name):
            keys, after = _group(text, end)
            return "@@cite:%s@@" % keys.strip(), after
        if name in ("url", "href"):
            place, after = _group(text, end)
            if name == "href":
                title, after = _group(text, after)
                return '<a href="%s">%s</a>' % (
                    _attr(place), self._inline(title, file, depth + 1)), after
            return '<a href="%s">%s</a>' % (_attr(place), _escape(place)), \
                after
        if name in ("includegraphics", "drawing"):
            options, after = _upto(text, end, "[", "]")
            src, after = _upto(text, after, "{", "}")
            return self._picture(options or "", src, file, ""), after
        if name in ("left", "right") or name in _BIG_WORDS:
            # A sizing word about a delimiter or a relation: it says nothing
            # here, and the sign it sizes follows as itself.
            return "", end
        if name == "rule":
            _, cursor = _upto(text, end, "[", "]")
            wide, cursor = _upto(text, cursor, "{", "}")
            high, cursor = _upto(text, cursor, "{", "}")
            if re.fullmatch(r"[0-9.]+(?:pt|cm|mm|in|pc|em|ex|px|%)", wide) \
                    and re.fullmatch(r"[0-9.]+(?:pt|cm|mm|in|pc|em|ex|px)",
                                     high):
                return ('<span class="rule" style="display:inline-block;'
                        'width:%s;border-top:%s solid currentcolor"></span>'
                        % (_attr(wide), _attr(high)), cursor)
            return "", cursor
        if name == "mathbb":
            inner, after = _group(text, end)
            if after > end:
                return mathtexml.convert("\\mathbb{%s}" % inner,
                                         unknown=self.unknown_math.add), after
        if name == "ttfamily":
            inner, after = _group(text, end)
            if after > end:
                return "<code>%s</code>" % self._inline(
                    inner, file, depth + 1), after
            return "", end
        if name == "parbox":
            _, cursor = _upto(text, end, "[", "]")
            _, cursor = _upto(text, cursor, "{", "}")
            inner, cursor = _group(text, cursor)
            if inner:
                return self._inline(inner, file, depth + 1), cursor
        if name in ("textsubscript", "textsuperscript"):
            # A letter set below or above the line, as words wear it.
            inner, after = _group(text, end)
            if after > end:
                tag = "sub" if name.endswith("subscript") else "sup"
                return ("<%s>%s</%s>"
                        % (tag, self._inline(inner, file, depth + 1), tag),
                        after)
        if name in ("caption", "fbox"):
            # A caption worn outside its float, starred or not, or a box
            # drawn about words: the words stand, wearing how they were
            # marked.
            at = end
            if text[at:at + 1] == "*":
                at += 1
            inner, after = _group(text, at)
            if after > end:
                wear = "cap" if name.startswith("caption") else "fbox"
                return ('<span class="%s">%s</span>'
                        % (wear, self._inline(inner, file, depth + 1)), after)
        if name in _DROP:
            return "", _dropping(text, end, _DROP[name])
        if name in _SIGNS:
            return _SIGNS[name], end
        if name == "label":
            return "", _group(text, end)[1]
        if name == "texorpdfstring":
            inner, after = _group(text, end)
            _said, past = _group(text, after)
            return self._inline(inner, file, depth + 1), past
        # A command no rule holds: if a table of formulas knows it - an
        # \approx worn among the words, say - it stands as the formula it
        # is; else it stands as its source, arguments and all, and the run
        # counts it.
        formula = self._math_word(name, text, end)
        if formula is not None:
            return formula
        self.unknown_text.add("\\" + name)
        held = ""
        cursor = end
        for _ in range(2):
            probe = cursor
            while probe < len(text) and text[probe] in " \t":
                probe += 1
            if probe >= len(text) or text[probe] != "{":
                break
            piece, cursor = _upto(text, probe, "{", "}")
            held += "{" + piece + "}"
        return "<code>\\%s%s</code>" % (_escape(name), _escape(held)), cursor

    def _math_word(self, name: str, text: str,
                   end: int) -> tuple[str, int] | None:
        """A command from the formulas worn among the words, as ``(MathML,
        next_index)``; ``None`` where no table of them knows the command."""
        try:
            if name == "sqrt":
                at = end
                while at < len(text) and text[at] in " \t":
                    at += 1
                inner, after = _group(text, at)
                if after > at:
                    return (mathtexml.convert("\\sqrt{%s}" % inner,
                                              unknown=self.unknown_math.add),
                            after)
                return None
            probe = mathtexml.convert("\\" + name)
        except Exception:  # a malformed command degrades, never breaks
            return None
        if ("<mtext>\\%s</mtext>" % name) in probe:
            return None
        return probe, end

    def _note_untyped(self, match) -> str:
        """A paragraph the repair loop could not typeset: its words,
        unescaped, held aside under a mark the walk of the page leaves
        alone and :meth:`_resolve` answers to."""
        self.untyped.append('<pre class="untyped">%s</pre>'
                            % _escape(_unescape(match[1])))
        return "\ue000%d\ue001" % (len(self.untyped) - 1)

    def _accent(self, text: str, at: int) -> tuple[str, int] | None:
        """An accent written as a sign before a letter - \\'e, \\`a - as the
        letter wearing it."""
        mark = _MARKS.get(text[at + 1:at + 2])
        if not mark:
            return None
        base, past = self._letter(text, at + 2)
        if base is None:
            return None
        return _escape(unicodedata.normalize("NFC", base + mark)), past

    def _accented_command(self, name: str, text: str,
                          end: int) -> tuple[str, int] | None:
        """An accent written as a word - \\c{c}, \\r{a}, \\u a - as the
        letter wearing it."""
        said = _ACCENTED.get(name)
        if not said:
            return None
        mark, _grouped = said
        base: str | None
        if text[end:end + 1] == "{":
            inner, past = _group(text, end)
            base = inner.strip()
        else:
            base, past = self._letter(text, end)
        if not base:
            return None
        return _escape(unicodedata.normalize("NFC", base + mark)), past

    @staticmethod
    def _letter(text: str, at: int) -> tuple[str | None, int]:
        """One letter, or the content of a group holding none but that;
        ``(None, at)`` where there is no letter there."""
        while at < len(text) and text[at] in " \t":
            at += 1
        if at >= len(text):
            return None, at
        if text[at] == "{":
            inner, past = _group(text, at)
            inner = inner.strip()
            return (inner, past) if inner else (None, past)
        char = text[at]
        if char.isalpha():
            return char, at + 1
        return None, at

    def _footnote(self, text: str, file: str, depth: int) -> str:
        self.fn_seq += 1
        number = self.fn_seq
        said = self._inline(text, file, depth + 2) if text else ""
        self.footnotes.setdefault(file, []).append((number, said))
        return ('<sup class="fnref" id="fnref-%d"><a href="#fn-%d">%d</a>'
                "</sup>" % (number, number, number))

    # -- the references

    def _resolve(self, fragment: str, file: str, book: bool) -> str:
        """The tokens of one finished fragment as links: to what they name
        in this file or in another of the document. ``book`` says whether
        the fragments go into a book of files or into one page."""
        def lead(other: str, ident: str, words: str) -> str:
            href = "#" + ident if not book or other == file \
                else "%s#%s" % (other, ident)
            return '<a href="%s">%s</a>' % (_attr(href), _escape(words))

        def link(match: re.Match) -> str:
            kind, key = match[1], match[2]
            if kind == "xr":
                held = self.labels.get(key)
                if held:
                    return lead(held[0], held[1], held[2])
                return _escape(self._fallback(self.language, key))
            pieces = []
            for one in (piece.strip() for piece in key.split(",")):
                if not one:
                    continue
                held = self.labels.get("bib:" + one)
                if held:
                    pieces.append(lead(held[0], held[1], "[%s]" % held[2]))
                else:
                    pieces.append(_escape("[%s]" % one))
            return "[%s]" % ", ".join(pieces)

        said = re.sub(r"@@(xr|cite):([^@]*)@@", link, fragment)
        said = re.sub("\ue000(\\d+)\ue001",
                      lambda m: self.untyped[int(m[1])], said)
        return re.sub(r"@@TOC@@", lambda _m: self._toc(), said)

    @staticmethod
    def _fallback(language: str, key: str) -> str:
        """What a mention of something the document does not hold says."""
        prefix, _, rest = key.partition(":")
        if prefix == "fig":
            return "%s %s" % (_word(language, 4), rest)
        if prefix == "tab":
            return "%s %s" % (_word(language, 5), rest)
        if prefix == "eq":
            return "(%s)" % rest
        return key

    # -- the table of contents

    def _toc(self) -> str:
        if not self.toc:
            return ""
        tree = _tree(self.toc, lambda _file, ident: "#" + ident)
        return '<nav class="toc"><h2>%s</h2>%s</nav>' % (
            _word(self.language, 0), tree)

    # -- the title page and the notes

    def _title_page(self) -> str:
        front = self.front
        title = front.get("title") or self.title
        out = ['<header class="titlepage">']
        if title:
            out.append("<h1>%s</h1>" % self._inline(title, "", 0))
        authors = [one.strip() for one in
                   re.split(r"\\{2}\s*", front.get("author", ""))
                   if one.strip()]
        if authors:
            out.append('<p class="doc-authors">%s</p>' % "<br/>".join(
                self._inline(one, "", 0) for one in authors))
        if front.get("date"):
            out.append('<p class="doc-date">%s</p>'
                       % self._inline(front["date"], "", 0))
        out.append("</header>")
        return "".join(out)

    def _footnote_section(self, file: str) -> str:
        held = self.footnotes.get(file) or []
        if not held:
            return ""
        out = ['<section class="footnotes"><h2>%s</h2>'
               % _word(self.language, 3)]
        for number, said in held:
            out.append('<p class="fn" id="fn-%d"><span class="fnno">%d.</span> '
                       '%s <a class="backlink" href="#fnref-%d">&#8617;</a></p>'
                       % (number, number, said, number))
        out.append("</section>")
        return "".join(out)

    # -- the writing

    def _doc_title(self, at: int) -> str:
        file = self.files[at]
        for one, _place, _ident, said in self.toc:
            if one == file:
                return _plain(said)
        return self._untex(self.front.get("title") or self.title) \
            or self.names[at]

    def _untex(self, text: str) -> str:
        """What a title says, its marks worn and gone: for the package
        document, the book's own titles and the page's."""
        if not text:
            return ""
        said = self._inline(text, "", 0)
        return _plain(re.sub(r"@@\w*:[^@]*@@", " ", said))

    def _write_html(self, fragments: Sequence[str]) -> None:
        direction = ' dir="rtl"' if self.language in _RTL else ""
        title = self._untex(self.front.get("title") or self.title) \
            or "Document"
        head = ['<!DOCTYPE html>',
                '<html lang="%s"%s>' % (_attr(self.language or "und"),
                                        direction),
                "<head>", '<meta charset="utf-8"/>',
                '<meta name="viewport" content="width=device-width,'
                ' initial-scale=1"/>',
                "<title>%s</title>" % _escape(title),
                "<style>%s</style>" % _CSS, "</head>", "<body>"]
        path = os.path.join(self.folder, "index.html")
        said = "\n".join(head) + "".join(fragments) + "\n</body></html>\n"
        _write(path, self._folded(said))
        self.log("  wrote %s" % path)

    def _folded(self, html: str) -> str:
        """The page's pictures folded into the page itself, so that the one
        file travels and opens anywhere; a picture nowhere to be found
        leaves its lead standing."""
        cache: dict[str, str] = {}

        def wear(match):
            name = match[1]
            if name not in cache:
                here = os.path.join(self.figures, os.path.basename(name)) \
                    if self.figures else ""
                data = ""
                if here and os.path.isfile(here):
                    with open(here, "rb") as handle:
                        data = ("data:image/png;base64,"
                                + base64.b64encode(handle.read()).decode())
                cache[name] = data
            return 'src="%s"' % cache[name] if cache[name] else match[0]

        return re.sub(r'src="(figures/[^"]+)"', wear, html)

    def _write_epub(self, fragments: Sequence[str], name: str) -> None:
        ident = str(uuid.uuid4())
        stamp = datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ")
        lang = self.language or "und"
        title = self._untex(self.front.get("title") or self.title) \
            or self.names[0]
        docs = []
        for at, fragment in enumerate(fragments):
            file = self.files[at]
            docs.append((file, _XML_DECL + _DOCTYPE + _XHTML_OPEN
                         + ' xml:lang="%s" lang="%s"><head><title>%s</title>'
                         % (_attr(lang), _attr(lang),
                            _escape(_plain(self._doc_title(at))))
                         + '<link rel="stylesheet" type="text/css" '
                           'href="style.css"/></head><body>%s</body></html>'
                         % fragment))
        nav = _XML_DECL + _DOCTYPE + _XHTML_OPEN + ' xml:lang="%s" lang="%s">' \
            % (_attr(lang), _attr(lang)) + "<head><title>%s</title></head>" \
            % _escape(_word(self.language, 0)) + "<body>" + \
            '<nav epub:type="toc" id="toc"><h1>%s</h1>%s</nav>' \
            % (_escape(_word(self.language, 0)),
               _tree(self.toc,
                     lambda file, anchor_: "%s#%s" % (file, anchor_))) + \
            "</body></html>"
        pictures = self._pictures()
        items = [('nav', "nav.xhtml", "application/xhtml+xml",
                  ' properties="nav"'),
                 ("css", "style.css", "text/css", "")]
        items += [("f%d" % at, file, "application/xhtml+xml", "")
                  for at, (file, _said) in enumerate(docs)]
        items += [(one[0], one[1], one[2], "") for one in pictures]
        opf = ('<?xml version="1.0" encoding="UTF-8"?>\n'
               '<package xmlns="http://www.idpf.org/2007/opf" version="3.0"'
               ' unique-identifier="pub-id">\n<metadata'
               ' xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
               '<dc:identifier id="pub-id">urn:uuid:%s</dc:identifier>\n'
               "<dc:title>%s</dc:title>\n%s\n%s\n"
               '<meta property="dcterms:modified">%s</meta>\n'
               "</metadata>\n<manifest>\n%s\n</manifest>\n<spine>\n%s\n"
               "</spine>\n</package>\n") % (
            _attr(ident), _escape(title),
            "".join('<dc:creator>%s</dc:creator>'
                    % _escape(self._untex(one))
                    for one in self._authors()),
            '<dc:language>%s</dc:language>' % _attr(lang)
            if self.language else "",
            _attr(stamp),
            "".join('<item id="%s" href="%s" media-type="%s"%s/>'
                    % (_attr(one[0]), _attr(one[1]), one[2], one[3])
                    for one in items),
            "".join('<itemref idref="f%d"/>' % at
                    for at in range(len(docs))))
        path = os.path.join(self.folder, (name or "book") + ".epub")
        with zipfile.ZipFile(path, "w") as archive:
            info = zipfile.ZipInfo("mimetype", (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            archive.writestr(info, "application/epub+zip")
            _zwrite(archive, "META-INF/container.xml", _CONTAINER)
            _zwrite(archive, "OEBPS/content.opf", opf)
            _zwrite(archive, "OEBPS/nav.xhtml", nav)
            _zwrite(archive, "OEBPS/style.css", _CSS)
            for file, said in docs:
                _zwrite(archive, "OEBPS/" + file, said)
            for one in pictures:
                with open(one[3], "rb") as handle:
                    archive.writestr(_zinfo("OEBPS/" + one[1]),
                                     handle.read())
        self.log("  wrote %s" % path)

    def _pictures(self) -> list[tuple[str, str, str, str]]:
        """The figures of the project for the zip: their id in the package
        document, their place in it, their kind, and where they lie."""
        out = []
        if self.figures:
            taken: set[str] = set()
            for name in sorted(os.listdir(self.figures)):
                path = os.path.join(self.figures, name)
                if not os.path.isfile(path):
                    continue
                lower = name.lower()
                kind = "image/png" if lower.endswith(".png") else \
                    "image/jpeg" if lower.endswith((".jpg", ".jpeg")) else \
                    "image/gif" if lower.endswith(".gif") \
                    else "application/octet-stream"
                out.append((_safe(os.path.splitext(name)[0], taken, "g"),
                            "figures/" + name, kind, path))
        return out

    def _authors(self) -> list[str]:
        return [one.strip() for one in
                re.split(r"\\{2}\s*", self.front.get("author", ""))
                if one.strip()]


# --- the helpers ---------------------------------------------------------------

class _TocNode:
    __slots__ = ("html", "kids")

    def __init__(self, html: str) -> None:
        self.html = html
        self.kids: list[_TocNode] = []


def _tree(entries: Sequence[tuple], href: Callable[[str, str], str]) -> str:
    """The headings as a navigation: each an item, the deeper ones nested
    in it, however many levels the document skips."""
    root = _TocNode("")
    stack: list[tuple[int, _TocNode]] = [(0, root)]
    for file, place, ident, said in entries:
        while len(stack) > 1 and stack[-1][0] >= place:
            stack.pop()
        node = _TocNode('<a href="%s">%s</a>'
                        % (_attr(href(file, ident)), said))
        stack[-1][1].kids.append(node)
        stack.append((place, node))

    def render(nodes: Sequence[_TocNode]) -> str:
        if not nodes:
            return ""
        out = ["<ol>"]
        for node in nodes:
            out.append("<li>%s%s</li>" % (node.html, render(node.kids)))
        out.append("</ol>")
        return "".join(out)

    return render(root.kids)


def _dropped(text: str) -> str:
    """The text without the commands that say nothing on the page."""
    out: list[str] = []
    at = 0
    while at < len(text):
        nxt = text.find("\\", at)
        if nxt < 0:
            out.append(text[at:])
            break
        out.append(text[at:nxt])
        hit = re.match(r"\\([A-Za-z]+[\*]?)", text[nxt:])
        if not hit:
            out.append(text[nxt])
            at = nxt + 1
            continue
        name = hit[1]
        end = nxt + len(hit[0])
        if name in _DROP or name.rstrip("*") in _DROP:
            at = _dropping(text, end,
                           _DROP.get(name, _DROP.get(name.rstrip("*"), 0)))
            continue
        out.append(text[nxt:end])
        at = end
    return "".join(out)


def _dropping(text: str, at: int, how_many: int) -> int:
    """Where the text goes on past a command that says nothing, its
    optional argument and its braced groups eaten."""
    while at < len(text) and text[at] in " \t":
        at += 1
    if at < len(text) and text[at] == "[":
        _said, at = _upto(text, at, "[", "]")
    for _ in range(how_many):
        _said, after = _group(text, at)
        if after == at:
            break
        at = after
    return at


def _spans(source: str) -> tuple[int, int, str, str]:
    """A cell's colspan, rowspan, alignment and content, out of what it is
    marked with."""
    hit = re.match(r"\s*\\multicolumn(?![A-Za-z])\s*", source)
    if hit:
        across, after = _upto(source, hit.end(), "{", "}")
        spec, after = _upto(source, after, "{", "}")
        content, _after = _upto(source, after, "{", "}")
        align = ""
        for char in spec:
            if char in "lcr":
                align = {"l": "left", "c": "center", "r": "right"}[char]
                break
        try:
            return max(1, int(across or 1)), 1, align, content
        except ValueError:
            pass
    hit = re.match(r"\s*\\multirow(?![A-Za-z])\s*", source)
    if hit:
        down, after = _upto(source, hit.end(), "{", "}")
        if source[after:after + 1] == "[":
            _said, after = _upto(source, after, "[", "]")
        _said, after = _upto(source, after, "{", "}")
        content, _after = _upto(source, after, "{", "}")
        try:
            return 1, max(1, int(down or 1)), "", content
        except ValueError:
            pass
    return 1, 1, "", source


def _write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def _zwrite(archive: zipfile.ZipFile, name: str, text: str) -> None:
    archive.writestr(_zinfo(name), text.encode("utf-8"))


def _zinfo(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


def write(folder: str, parts: Sequence[tuple[str, str]], *,
          front: Mapping[str, str], title: str = "", language: str = "",
          figures: str = "", html: bool = True, epub: bool = False,
          epub_name: str = "",
          log: Callable[[str], None] = runlog.log) -> None:
    """Write a recreated document's HTML and/or its EPUB 3 book into
    ``folder``, beside the figures in ``figures``: ``index.html``, and
    ``epub_name.epub`` where an EPUB is asked for. ``parts`` are the
    document's pieces in reading order, each with the name its file gets -
    what :func:`medialib.lib.latexsource.split_chapters` gives - and
    ``front`` the title, authors and date taken off its first page."""
    book = _Book(folder, parts, front, title, language, figures, log)
    book.run(html, epub, epub_name)