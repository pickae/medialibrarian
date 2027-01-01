r"""A document's LaTeX source, put together from pages transcribed one by one.

A model is shown one page at a time (:mod:`medialib.lib.ailatex`), so what it
writes of a page knows nothing of the others. What makes one document of them
is worked out here, with no model:

- :func:`cleaned` takes a page's answer to the LaTeX it should have been: no
  fences, no preamble, printed equation numbers as ``\tag``, and none of the
  commands that could run a program or read a file (:data:`_UNSAFE`). A page
  is somebody else's text, and what is printed on it must not become a command
  on this machine.
- :func:`joined` runs the pages together: a sentence, a word cut by a hyphen
  or a bibliography broken by a page's end goes on, figures stay whole.
- :func:`numbered` gives the headings, figures and tables the numbers that are
  printed: by LaTeX's own counters, set where the print departs from them, so
  the source reads as if written by hand and every reference in the text still
  holds. Headings of one kind get one level, the one most of them were given.
- :func:`referenced` turns "Figure 3", "equation (12)" and "[7]" into links
  where the document has what they name.
- :func:`preamble` is the document class and packages: KOMA-Script on
  LuaLaTeX or XeLaTeX, an OpenType Computer Modern with its mathematics,
  microtype, booktabs - current, and nothing that will look dated or stop being kept up.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from typing import NamedTuple

from medialib.lib import headings
from medialib.lib.titlematch import roman_value

__all__ = ["CAPTION_START", "PACKAGE_SPECS", "PackageSpec", "SAMPLE", "SCAN",
           "Scan", "WEB_PORTABLE_PACKAGES",
           "blocks", "cleaned", "detect_packages", "drawn", "escaped", "filled",
           "front_matter", "joined", "named", "numbered", "outline",
           "package_hints", "package_preamble", "placed", "plain_words",
           "preamble", "referenced", "relevelled", "safe_package", "scans",
           "split_chapters", "tongue", "without_heads", "without_unknown",
           "without_unsafe", "words_of"]

# A page that says whether a TeX has what the source may use.
SAMPLE = r"""\section{One} Text\footnote{Note.} $\symbfit{x} \in \mathbb{R}$
\begin{align*} a &= \sqrt{b} \mdlgwhtsquare \tag{1} \end{align*}
\begin{tabular}{ll} \toprule a & b \\ \bottomrule \end{tabular}"""

# What unicode-math calls its own, for an engine it does not run in.
_CLASSIC = r"""\usepackage[T1]{fontenc}
\usepackage{lmodern, amssymb, mathrsfs, textcomp}
\newcommand{\symbfit}[1]{\boldsymbol{#1}}
\newcommand{\symbf}[1]{\mathbf{#1}}
\newcommand{\mdlgwhtsquare}{\square}
\newcommand{\mdlgblksquare}{\blacksquare}
\newcommand{\mdlgwhtlozenge}{\lozenge}
\newcommand{\rightdasharrow}{\dashrightarrow}
\newcommand{\lBrack}{[\![}
\newcommand{\rBrack}{]\!]}
\newcommand{\overparen}[1]{\overset{\frown}{#1}}"""
_FONTS = {"newcm": r"\usepackage{newcomputermodern}",
          "opentype": "\\usepackage{fontspec}\n\\usepackage{unicode-math}",
          "type1": _CLASSIC}

LEVELS = ("part", "chapter", "section", "subsection", "subsubsection",
          "paragraph")

# A picture's place on the scanned page, as the model gives it.
SCAN = re.compile(r"\\scan\s*\{\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,"
                  r"\s*([\d.]+)\s*\}\s*(?:\{\s*(\w*)\s*\})?")

_SPELLED_SCAN = re.compile(
    r"\$?\s*\\(?:text)?backslash(?:\{\})?\s*\$?\s*scan\s*\$?\s*\\?\{([\d\s.,]+)\\?\}"
    r"\s*\$?\s*\\?\{\s*\$?\s*(\w+)\s*\$?\s*\\?\}\$?")

# What could run a program, read or write a file, or build such a command out
# of pieces. None of it is ever needed to typeset a page.
_UNSAFE = re.compile(
    r"\\(?:[A-Za-z@]*lua[A-Za-z@]*|write\d*|immediate|openin|openout|read"
    r"|input|include|includeonly|InputIfFileExists|IfFileExists|openany"
    r"|usepackage|RequirePackage|documentclass|catcode|csname|endcsname"
    r"|scantokens|makeatletter|makeatother|ExplSyntax\w*|special|pdfliteral"
    r"|pdfobj|pdfextension|pdffeedback|everypar|everyjob|jobname|ShellEscape"
    r"|usetikzlibrary|usepgfplotslibrary|lstinputlisting|verbatiminput"
    r"|includegraphics|includepdf|def|edef|gdef|xdef|let|futurelet|newcommand"
    r"|renewcommand|providecommand|DeclareRobustCommand|NewDocumentCommand"
    r"|newenvironment|renewenvironment|loop|string|meaning|detokenize"
    r"|expandafter|AtBeginDocument|AtEndDocument|end\s*\{document\}"
    r"|begin\s*\{document\})(?![A-Za-z@])|\^\^")

_FLOATS = "figure|table"
_DISPLAYS = ("equation", "align", "gather", "multline", "flalign", "alignat",
             "eqnarray")
# A formula's number where the model put it in front or behind instead.
_LEADING = re.compile(r"^\s*(?:\\text\{)?\(\s*([0-9]+(?:\.[0-9]+)*[a-z']?)\s*\)\}?"
                      r"\s*(?:\\q?quad|~|\\[ ,;:]|&)+\s*")
_TRAILING = re.compile(r"(?:\\q?quad|~|\\[ ,;:]|\\hfill|\s)+(?:\\text\{)?"
                       r"\(\s*([0-9]+(?:\.[0-9]+)*[a-z']?)\s*\)\}?\s*$")

_WORDS_BEFORE = (
    r"[Ee]quations?|[EÉeé]quations?|[Ee]qs?\.|[Ee]qns?\.|[Rr]elations?"
    r"|[Ff]ormulas?|[Ff]ormulae|[Ff]ormules?|[Gg]leichung(?:en)?|[Gg]l\."
    r"|[Vv]ergelijking(?:en)?|[Ee]cuaci(?:ón|ones)|[Ee]quazion[ei]")
_FIGURE_WORDS = {
    "fig": r"[Ff]igures?|FIGURES?|[Ff]igs?\.|FIGS?\.|[Aa]bbildung(?:en)?"
           r"|[Aa]bb\.|[Ff]iguur|[Ff]iguren|[Aa]fbeelding(?:en)?|[Ff]iguras?"
           r"|[Ff]igur[ae]",
    "tab": r"[Tt]ables?|TABLES?|[Tt]ab\.|[Tt]ableaux?|[Tt]abellen?|[Tt]abel(?:len)?"
           r"|[Tt]ablas?|[Tt]abell[ae]"}

_BABEL = {
    "en": "english", "de": "ngerman", "fr": "french", "nl": "dutch",
    "es": "spanish", "it": "italian", "pt": "portuguese", "pl": "polish",
    "cs": "czech", "hu": "hungarian", "tr": "turkish", "ru": "russian",
    "el": "greek", "sv": "swedish", "da": "danish", "no": "norsk",
    "fi": "finnish", "ro": "romanian", "uk": "ukrainian", "la": "latin"}


# What unicode-math calls otherwise than the packages models know.
_RENAMED = {
    "bm": "symbfit", "boldsymbol": "symbfit", "pmb": "symbfit",
    "mathbbm": "mathbb", "mathds": "mathbb", "square": "mdlgwhtsquare",
    "blacksquare": "mdlgblksquare", "qedsymbol": "mdlgwhtsquare",
    "lozenge": "mdlgwhtlozenge", "dashrightarrow": "rightdasharrow",
    "restriction": "upharpoonright", "llbracket": "lBrack",
    "rrbracket": "rBrack", "wideparen": "overparen", "widebar": "overline",
    "nicefrac": "frac", "sfrac": "frac", "dd": "mathrm{d}"}
_RENAMING = re.compile(r"\\(%s)(?![A-Za-z])" % "|".join(_RENAMED))
# An index that is a command with an argument, in no braces: unicode-math
# takes the command alone for it.
_INDEX = re.compile(
    r"([_^])\s*(\\(?:math[a-z]+|sym[a-z]+|operatorname\*?|text[a-z]*|overline"
    r"|underline|bar|hat|tilde|vec|dot|ddot|widehat|widetilde)"
    r"\s*(?:\{[^{}]*\}|\\[A-Za-z]+|[A-Za-z0-9]))")


# How a caption printed under a figure or over a table begins.
CAPTION_START = re.compile(r"\s*(?:%s)\s*\d" % "|".join(_FIGURE_WORDS.values()))


class Scan(NamedTuple):
    """A picture on a page: its box in thousandths of the page's width and
    height, and what kind it is."""

    box: tuple[float, float, float, float]
    kind: str


# --- a page's answer

# Code-listing environments whose body must keep literal %, #, _ and spaces.
_CODE_ENV = re.compile(
    r"\\begin\{(lstlisting|verbatim)\}(?:\[[^\]]*\])?.*?\\end\{\1\}", re.S)


def cleaned(answer: str) -> str:
    """The LaTeX in a model's answer about one page."""
    text = unicodedata.normalize("NFC", answer.replace("\r\n", "\n"))
    fenced = re.search(r"^```\w*[ \t]*\n(.*?)\n```", text, re.S | re.M)
    if fenced and len(fenced[1]) > 0.4 * len(text):
        text = fenced[1]
    text = re.sub(r"^\s*```\w*\s*\n|\n```\s*$", "", text.strip() + "\n")
    inside = re.search(r"\\begin\s*\{document\}(.*?)(?:\\end\s*\{document\}|\Z)",
                       text, re.S)
    if inside:
        text = inside[1]
    text = "".join(char for char in text
                   if char in "\n\t" or unicodedata.category(char)[0] != "C")
    held_code: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        held_code.append(match[0])
        return "@@CODEBLOCK%d@@" % (len(held_code) - 1)

    text = _CODE_ENV.sub(_stash_code, text)
    text = re.sub(r"^%%+ *PAGE.*$", "", text, flags=re.M)
    text = re.sub(r"^%%+ *CONTENTS.*$", r"\\tableofcontents", text, flags=re.M)
    # A share is a share, whatever else a percent sign is a comment.
    text = re.sub(r"(?<=\d)(\s?)%(?!%)", r"\1\\%", text)
    text = re.sub(r"(?<!\\)%.*", "", text)
    # A heading and bold as Markdown has them.
    text = re.sub(r"^(#{1,5})\s+(?=\S)(.*)$", lambda match: "\\%s{%s}" % (
        LEVELS[min(len(match[1]), 4)], match[2].strip()), text, flags=re.M)
    text = re.sub(r"(?<![\\*])\*\*([^*\n$]+)\*\*(?!\*)", r"\\textbf{\1}", text)
    text = re.sub(r"(?<!\\)#", r"\\#", text)
    text = re.sub(r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{[^}]*\}", "", text)
    text = re.sub(r"\\(begin|end)\{(?:margin|wrap|sideways)(figure|table)\*?\}"
                  r"(?:\[[^\]]*\]|\{[^}]*\})*", r"\\\1{\2}", text)
    text = without_unsafe(text).replace(r"\maketitle", "")
    text = _closed(_displays(_ruled(_mended(text))))
    text = _floated(_headed(_listed(_untagged(_noted_once(text)))))
    text = _HEADING.sub(_spaced, _without_contents(text))
    for at, block in enumerate(held_code):
        text = text.replace("@@CODEBLOCK%d@@" % at, block)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


# A line of a printed table of contents: a title led to its page.
_LED = r"(?:\\dotfill|(?:\.[ ~]?){4,}|\\dots\s*\\dots|…\s*…)"
_ENTRY = re.compile(r"(?:%s|\\hfill)[\s~.{}$]*(?:\d{1,4}|[ivxlc]+)[\s}$\\]*$" % _LED,
                    re.M)
_HEADING = re.compile(r"\\(?:%s)\*?\s*\{[^\n]*\}" % "|".join(LEVELS))


def _spaced(heading: re.Match[str]) -> str:
    """A heading whose underline was read as underscores between its words.
    One with a space between words, or that starts as no title does, has a
    name in it that is spelled so."""
    title = re.sub(r"\\(?:underline|textbf|textit|emph)\b", "",
                   heading[0].split("{", 1)[1])
    words = re.sub(r"^[\s{]*(?:[\dIVX]+[.)]?)*\s*", "", title).strip(" {}")
    if not re.fullmatch(r"[^\W\d_][^\W\d_A-Z][^\W\d_]*(?:\\?_[^\W\d_]+)+[.:]?", words) \
            or not words[0].isupper():
        return heading[0]
    return re.sub(r"\\?_", " ", heading[0])


def _without_contents(text: str) -> str:
    """The source with a printed table of contents as the document's own,
    where the model copied it: its headings would be the document's."""
    led = len(re.findall(_LED, text))
    if len(_ENTRY.findall(text)) < (3 if led else 5):
        return text
    parts = blocks(text)
    entries = [bool(_ENTRY.search(part)) for part in parts]
    kept: list[str] = []
    placed = after = False
    for part, entry in zip(reversed(parts), reversed(entries), strict=True):
        # A heading belongs to the entries under it.
        after = entry or (after and _HEADING.fullmatch(part.strip()) is not None)
        if not after:
            kept.append(part)
        elif not placed:
            kept.append(r"\tableofcontents")
            placed = True
    return "\n\n".join(reversed(kept))


def _noted_once(text: str) -> str:
    """A footnote several marks refer to is printed once, and written once."""
    seen: set[str] = set()
    at = 0
    while match := re.compile(r"\\footnote\s*(?=\{)").search(text, at):
        end = _braced(text, match.end())
        if end < 0:
            break
        said = " ".join(text[match.end():end].split())
        at = end
        if said in seen:
            text = text[:match.start()] + text[end:]
            at = match.start()
        seen.add(said)
    return text


def _mended(text: str) -> str:
    """The source without what models write time and again that does not
    typeset here."""
    text = _RENAMING.sub(lambda match: "\\" + _RENAMED[match[1]], text)
    # The font commands of LaTeX 2.09, which hold for the group they are in.
    text = re.sub(r"\{\s*\\(rm|bf|it|cal|tt|sf)(?![A-Za-z])\s*([^{}]*)\}",
                  r"\\math\1{\2}", text)
    text = re.sub(r"\\(?:rm|bf|it|cal|tt|sf|sc|sl)(?![A-Za-z])\s*", "", text)
    text = _INDEX.sub(r"\1{\2}", text)
    text = re.sub(r"\\tag\*?\s*\{\s*\(?([^(){}]+?)\)?\s*\}", r"\\tag{\1}", text)
    # The note's printed mark, kept in front of the note itself.
    text = re.sub(r"\s?(?:\$\s*\^\s*\{?\s*\d+\s*\}?\s*\$|\\textsuperscript\s*\{\d+\}"
                  r"|\\footnotemark(?:\[\d+\])?|\\\d+)[.,]?\s*(?=\\footnote\s*\{)",
                  "", text)
    text = re.sub(r"(\\footnote\s*\{)\s*(?:\$\^\{?\d+\}?\$|\\textsuperscript\{\d+\})\s*",
                  r"\1", text)
    # The end of a proof, which the environment marks itself.
    text = re.sub(r"(?:\\(?:q?quad|hfill|hspace\{[^}]*\})\s*)*(?:\$\s*)?\\(?:Box|mdlg\w+|qed)"
                  r"(?![A-Za-z])\s*(?:\$)?(?=\.?\s*(?:\\end\{(?:%s)\*?\}\s*|\\\]\s*)?"
                  r"\\end\{proof\})" % "|".join(_DISPLAYS), "", text)
    # A list's counter, whose star was left out.
    text = re.sub(r"(\\begin\{enumerate\}\s*\[[^\]]*?\\(?:alph|Alph|arabic|roman|Roman))"
                  r"(?![*A-Za-z{])", r"\1*", text)
    # A picture's mark written as if it were text.
    text = _SPELLED_SCAN.sub(lambda match: "\\scan{%s}{%s}" % (
        re.sub(r"\s", "", match[1]), match[2]), text)
    # A digit with a stroke before it is no command.
    text = re.sub(r"(?<!\\)\\(?=\d)", "", text)
    return re.sub(r"(?<![\\$])\$([^$\n]+)\$(?!\$)", lambda match: re.sub(
        r"\\tag\s*\{([^{}]*)\}", r"\\quad (\1)", match[0]), text)


def _headed(text: str) -> str:
    """The headings on lines of their own, whole and without an underline; and
    "Chapter II" made one where it stands as a paragraph, with its title
    after it."""
    def one(match: re.Match) -> str:
        line = match[0]
        if _braced(line, match.end(1) - match.start()) < 0:
            line += "}" * max(1, len(re.findall(r"(?<!\\)\{", line))
                              - len(re.findall(r"(?<!\\)\}", line)))
        return re.sub(r"\\underline\s*\{([^{}]*)\}", r"\1", line)

    text = re.sub(r"^\s*(\\(?:%s)\*?\s*)\{.*$" % "|".join(LEVELS), one, text,
                  flags=re.M)
    # A number and no title is the number of an exercise.
    text = re.sub(r"^\\(?:(?:sub)*section|paragraph)\*?\s*\{\s*(\d+(?:\.\d+)*\s*[.)])\s*\}"
                  r"\s*", r"\1 ", text, flags=re.M)
    return re.sub(
        r"(?:(?<=\n\n)|\A)(?:\\(?:textbf|textsc|emph)\{)?\s*((?:%s)\s+(?:\d+|[IVXLC]+))"
        r"\s*[.:]?\s*\}?\s*\n\s*\n(?:\\(?:textbf|textsc|emph|underline)\{)?"
        r"([^\\\n{}$]{3,90}?)\.?\}?[ \t]*(?=\n)" % headings.KEYWORDS["chapter"],
        r"\\chapter{\1 \2}", text, count=1, flags=re.I)


def _untagged(text: str) -> str:
    """A formula's number as text where there is no displayed formula to carry
    it, and a citation as text where what it names is no number."""
    parts = re.split(r"(\\begin\{(?:%s)\*?\}.*?\\end\{(?:%s)\*?\})" % (
                         "|".join(_DISPLAYS), "|".join(_DISPLAYS)),
                     text, flags=re.S)
    text = "".join(part if at % 2 else re.sub(
                       r"\\tag\s*\{([^{}]*)\}", r"\\quad (\1)", part)
                   for at, part in enumerate(parts))
    text = re.sub(r"\\cite[a-z]+\*?(?=\s*[\[{])", r"\\cite", text)
    return re.sub(r"\\cite\s*\{([^{}]*[^\w\s,.:+\-–'{}][^{}]*)\}",
                  r"\1", text)


def without_heads(text: str, heads: Iterable[Sequence[str]]) -> str:
    """The page's source without the running head it begins with, given as the
    words of those the pages of the document share."""
    parts = blocks(text)
    if parts and not re.search(r"\\(?:chapter|title|begin)\b", parts[0]):
        words = plain_words(parts[0])
        if words and any(words == list(head) for head in heads):
            return "\n\n".join(parts[1:])
    return text


def without_unknown(text: str, near: str) -> str:
    """A paragraph with the command LaTeX does not know, which is the last in
    ``near``, as the letters it is called by: blackboard bold for a single
    capital, which is what such a command stands for."""
    found = re.search(r"\\([A-Za-z]+)\s*$", near)
    if found is None:
        return text
    name = found[1]
    letters = (r"\mathbb{%s}" if len(name) == 1 and name.isupper()
               else r"\mathrm{%s}") % name
    return re.sub(r"\\%s(?![A-Za-z])" % name,
                  lambda _match: r"\ensuremath{%s}" % letters, text)


def _floated(text: str) -> str:
    """The text with each caption in a figure or table, where the model gave
    it none."""
    if r"\caption" not in text:
        return text
    parts = blocks(text)
    for at, part in enumerate(parts):
        if r"\caption" in part and not re.search(
                r"\\begin\{(?:%s)\*?\}" % _FLOATS, part):
            name = "figure" if SCAN.search(part) else "table"
            parts[at] = "\\begin{%s}[htbp]\n\\centering\n%s\n\\end{%s}" % (
                name, part, name)
    return "\n\n".join(parts)


def _listed(text: str) -> str:
    """The text with its references in a ``thebibliography`` where the page
    began within one or the model left it out."""
    parts = re.split(r"(\\begin\{thebibliography\}.*?\\end\{thebibliography\})",
                     text, flags=re.S)
    return "".join(part if at % 2 else re.sub(
                       r"\\bibitem.*?(?=\\(?:chapter|(?:sub)*section|begin)\b|\Z)",
                       lambda match: "\\begin{thebibliography}{99}\n%s\n"
                       "\\end{thebibliography}\n" % match[0].strip(),
                       part, flags=re.S)
                   for at, part in enumerate(parts))


def _ruled(text: str) -> str:
    """The text with a table's rows in a ``tabular`` where they stand in
    none."""
    parts = re.split(r"(\\begin\{(?:tabular|tabularx|longtable|array)\*?\}.*?"
                     r"\\end\{(?:tabular|tabularx|longtable|array)\*?\})",
                     text, flags=re.S)

    def rows(match: re.Match) -> str:
        columns = 1 + max(len(re.findall(r"(?<!\\)&", line))
                          for line in match[0].split(r"\\"))
        return "\\begin{tabular}{l%s}\n%s\n\\end{tabular}" % (
            "c" * (columns - 1), match[0])

    return "".join(part if at % 2 else re.sub(
                       r"\\toprule.*?\\bottomrule", rows, part, flags=re.S)
                   for at, part in enumerate(parts))


def without_unsafe(text: str) -> str:
    """The source with every command it may not hold taken out. Again until
    none is left: what is taken out must not leave another behind."""
    while True:
        safe = _UNSAFE.sub("", text)
        if safe == text:
            return text
        text = safe


def _displays(text: str) -> str:
    """Displayed formulas unnumbered but for the number that is printed."""
    text = re.sub(r"\$\$(.+?)\$\$", r"\\begin{equation*}\1\\end{equation*}",
                  text, flags=re.S)
    text = re.sub(r"(?<!\\)\\\[(.+?)\\\]",
                  r"\\begin{equation*}\1\\end{equation*}", text, flags=re.S)

    def one(match: re.Match) -> str:
        name, body = match[1], match[2]
        name = "align" if name == "eqnarray" else name
        # A display inside a display: the inner one is what is meant, or
        # its lines where there is more around it.
        whole = re.fullmatch(r"\s*\\begin\{(%s)\*?\}(.*)\\end\{\1\*?\}\s*"
                             % "|".join(_DISPLAYS), body, re.S)
        if whole:
            name, body = whole[1], whole[2]
        else:
            body = re.sub(r"\\(begin|end)\{(align|gather)\*?\}",
                          r"\\\1{\2ed}", body)
            body = re.sub(r"\\(?:begin|end)\{equation\*?\}", "", body)
        if name == "equation" and r"\tag" not in body:
            for pattern in (_LEADING, _TRAILING):
                found = pattern.search(body)
                if found:
                    body = (pattern.sub("", body).rstrip()
                            + r" \tag{%s}" % found[1])
                    break
        body = re.sub(r"\n[ \t]*(?=\n)", "", body).strip()
        body = re.sub(r"\\(?:nonumber|notag)(?![A-Za-z])", "", body)
        body = re.sub(r"\\label\s*\{[^}]*\}", "", body)
        return "\\begin{%s*}\n%s\n\\end{%s*}" % (name, body, name)

    return re.sub(r"\\begin\{(%s)\*?\}(.*?)\\end\{\1\*?\}" % "|".join(_DISPLAYS),
                  one, text, flags=re.S)


def _closed(text: str) -> str:
    """Every environment closed, in the order they were opened: an answer cut
    short, or one that forgot."""
    out, at, stack = [], 0, []
    for mark in re.finditer(r"\\(begin|end)\s*\{([A-Za-z*]+)\}", text):
        out.append(text[at:mark.start()])
        at = mark.end()
        if mark[1] == "begin":
            stack.append(mark[2])
            out.append(mark[0])
        elif mark[2] in stack:
            while stack[-1] != mark[2]:
                out.append("\\end{%s}\n" % stack.pop())
            stack.pop()
            out.append(mark[0])
    out.append(text[at:])
    return "".join(out) + "".join("\n\\end{%s}" % name for name in reversed(stack))


def scans(text: str) -> list[Scan]:
    """The pictures a page's source places."""
    found = []
    for match in SCAN.finditer(text):
        left, top, right, bottom = (min(1000.0, float(side)) for side in
                                    match.groups()[:4])
        found.append(Scan((min(left, right), min(top, bottom),
                           max(left, right), max(top, bottom)),
                          (match[5] or "drawing").lower()))
    return found


def placed(text: str) -> list[tuple[Scan, str, str]]:
    """The pictures a page's source places, each with the number and the
    caption of the figure it stands in, "" where it has none."""
    floats = [(match.start(), match.end(), match[0]) for match in re.finditer(
        r"\\begin\{(figure|table)\*?\}.*?\\end\{\1\*?\}", text, re.S)]
    found = []
    for match, scan in zip(SCAN.finditer(text), scans(text), strict=True):
        body = next((body for start, end, body in floats
                     if start <= match.start() < end), "")
        label = re.search(r"\\label\s*\{fig\w*:\s*([^}]*)\}", body)
        caption = re.search(r"\\caption\s*(?=\{)", body)
        end = _braced(body, caption.end()) if caption else -1
        found.append((scan, re.sub(r"[^\w.]", "", label[1]) if label else "",
                      body[caption.end() + 1:end - 1].strip()
                      if caption and end > 0 else ""))
    return found


def named(text: str, at: int, name: str) -> str:
    """The source with its picture number ``at`` of those :func:`placed`
    lists marked with a name, for :func:`filled`."""
    match = list(re.finditer(SCAN.pattern + r"|\\picture\{[^}]*\}", text))[at]
    return text[:match.start()] + r"\picture{%s}" % name + text[match.end():]


def filled(text: str, pictures: Mapping[str, str]) -> str:
    """The source with what ``pictures`` gives for each name put in."""
    return re.sub(r"\\picture\{([^}]*)\}",
                  lambda match: pictures.get(match[1], ""), text)


def escaped(text: str) -> str:
    """Plain text as LaTeX prints it."""
    signs = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}",
             "^": r"\textasciicircum{}"}
    return "".join(signs.get(char) or ("\\" + char if char in "&%$#_{}" else char)
                   for char in text)


def plain_words(text: str) -> list[str]:
    """The words a page's source prints, in lower case, without its formulas'."""
    text = re.sub(r"\\begin\{(%s)\*?\}.*?\\end\{\1\*?\}" % "|".join(_DISPLAYS),
                  " ", text, flags=re.S)
    text = re.sub(r"(?<!\\)\$[^$]*\$|\\\(.*?\\\)", " ", text, flags=re.S)
    text = re.sub(r"\\(?:begin|end|label|ref|eqref|cite|bibitem|scan|picture|includegraphics"
                  r"|input|setcounter)\b(?:\[[^\]]*\])?(?:\{[^}]*\})*", " ", text)
    text = re.sub(r"\\(?:[`'^\"~=.]|[uvHcdbkrt](?![A-Za-z]))\s*\{?([A-Za-z])\}?",
                  r"\1", text)
    text = re.sub(r"\\[A-Za-z]+\*?|\\.", " ", text)
    return words_of(text)


def around_displays(text: str) -> list[tuple[list[str], int, list[str]]]:
    """The displayed formulas of a page's source, those one after the other
    together: the words before them, how many they are, and the words after."""
    parts = re.split(r"\\begin\{(?:%s)\*?\}.*?\\end\{(?:%s)\*?\}|\\\[.*?\\\]" % (
        "|".join(_DISPLAYS), "|".join(_DISPLAYS)), text, flags=re.S)
    words = [plain_words(part) for part in parts]
    found, start = [], 0
    for at in range(1, len(parts)):
        if words[at] or at == len(parts) - 1:
            found.append((words[start], at - start, words[at]))
            start = at
    return found


def words_of(text: str) -> list[str]:
    """The words in plain text worth comparing: three letters and more,
    without accents, which a transcription may hold another way."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    return [word.lower() for word in re.findall(r"[^\W\d_]{3,}", text)]


def blocks(text: str) -> list[str]:
    """The source in the pieces that can be typeset apart: paragraphs, with
    every environment whole."""
    pieces: list[str] = []
    held: list[str] = []
    depth = 0
    for part in re.split(r"(\n[ \t]*\n)", text):
        held.append(part)
        depth += (len(re.findall(r"\\begin\s*\{", part))
                  - len(re.findall(r"\\end\s*\{", part)))
        if depth <= 0 and part.strip():
            pieces.append("".join(held).strip())
            held, depth = [], 0
    rest = "".join(held).strip()
    return pieces + ([rest] if rest else [])


# --- the pages run together

def joined(pages: Sequence[str]) -> str:
    """One text of the pages'."""
    text = ""
    for page in pages:
        page = page.strip()
        if page:
            text = _run_on(text, page) if text else page
    return _one_bibliography(text) + "\n"


_FLOAT = re.compile(r"\\begin\{(%s)\*?\}.*?\\end\{\1\*?\}" % _FLOATS, re.S)
_ENDED = re.compile(r"""(?:[.!?:;…»”"'’)\]}]|\\\]|\$)\s*$""")


def _run_on(text: str, page: str) -> str:
    """``page`` put after ``text``: in the same paragraph where the last
    sentence goes on, with the figures between them after it."""
    before, after = blocks(text[-20000:]), blocks(page)
    kept = text[:-20000] if len(text) > 20000 else ""
    last, first = len(before), 0
    while last and _FLOAT.fullmatch(before[last - 1]):
        last -= 1
    while first < len(after) and _FLOAT.fullmatch(after[first]):
        first += 1
    if last and first < len(after) and _goes_on(before[last - 1], after[first]):
        end, start = before[last - 1], after[first]
        if re.search(r"[^\W\d_]-$", end) and start[:1].islower():
            whole = end[:-1] + start
        else:
            whole = end + ("\n" if not end.endswith("-") else "") + start
        order = before[:last - 1] + [whole] + before[last:] + after[:first] \
            + after[first + 1:]
        return kept + "\n\n".join(order)
    return text.rstrip() + "\n\n" + page


def _goes_on(end: str, start: str) -> bool:
    """Whether the sentence ``end`` breaks off in goes on with ``start``."""
    if re.match(r"\\(?:chapter|section|subsection|subsubsection|paragraph|title"
                r"|begin|item|bibitem|tableofcontents)\b", start):
        return False
    if re.match(r"\\(?:chapter|section|subsection|subsubsection)\b[^\n]*$", end):
        return False
    opening = re.sub(r"^(?:\\(?:emph|textbf|textit)\{|[\"'“«(`]|\s)+", "", start)
    closed = bool(_ENDED.search(end)) or bool(re.search(r"\\end\{[^}]*\}$", end))
    if re.search(r"\\end\{(?:%s)\*\}$" % "|".join(_DISPLAYS), end):
        # A formula stands inside a sentence more often than at its end.
        return opening[:1].islower()
    if re.search(r"\\end\{", end[-40:]):
        return False
    return opening[:1].islower() or (not closed and opening[:1] != "\\")


def _one_bibliography(text: str) -> str:
    """The lists of references each page opened made one, with an entry's end
    that was carried over to the next page back in it."""
    opening = r"\\begin\{thebibliography\}(?:\{[^}]*\})?"
    ending = r"\\end\{thebibliography\}"
    if len(re.findall(opening, text)) > 1:
        text = re.sub(ending + r"(\s*(?:(?!\\begin|\\(?:sub)*section|\\chapter)"
                      r"[^\\]|\\(?!begin|(?:sub)*section|chapter))*?)" + opening,
                      r"\1", text, flags=re.S)
    return re.sub(opening + r"\s*(?!\s*\\bibitem)((?:(?!\\bibitem).)*?)" + ending,
                  r"\1", text, flags=re.S)


# --- numbers

class _Heading(NamedTuple):
    """A heading in the source: where it stands, the level it was given, and
    the number printed before its title, in parts."""

    start: int
    end: int
    level: int
    title: str
    starred: bool
    number: tuple[str, ...]
    kind: tuple


def _braced(text: str, at: int) -> int:
    """The end of the group that opens at ``at``, past its brace; -1 where it
    is never closed."""
    depth = 0
    while at < len(text):
        if text[at] == "\\":
            at += 2
            continue
        depth += {"{": 1, "}": -1}.get(text[at], 0)
        at += 1
        if not depth:
            return at
    return -1


def _headings(text: str) -> list[_Heading]:
    found = []
    for match in re.finditer(r"\\(%s)(\*?)\s*(?=\{)" % "|".join(LEVELS), text):
        end = _braced(text, match.end())
        if end < 0:
            continue
        title = " ".join(text[match.end() + 1:end - 1].split())
        number: tuple[str, ...] = ()
        named = headings.KEYWORD.match(title)
        level = LEVELS.index(match[1])
        rest = title[named.end():] if named else title
        wrapped = re.match(r"\\(?:textsc|textbf|textit|emph|textrm)\{", rest)
        inner = rest[wrapped.end():] if wrapped else rest
        printed = headings.NUMBER.match(inner)
        if printed and (named or printed[1][0].isdigit() or printed[2].strip()):
            number = tuple(printed[1].split("."))
            # A year, or a sentence that begins with a figure, is no number.
            if len(number[0]) > 3 and number[0].isdigit():
                number = ()
            else:
                left = inner[printed.end():].lstrip(" .:-–—").strip()
                title = (wrapped[0] if wrapped else "") + left
                if not left:
                    title = ""
                if named:
                    level = next(at for at, group in enumerate(named.groups())
                                 if group)
        kind = (bool(named), len(number), headings.style(number[-1]) if number else "")
        found.append(_Heading(match.start(), end, level, title, bool(match[2]),
                              number, kind))
    return found


def _levels(found: Sequence[_Heading]) -> list[int]:
    """The level of each heading: for the numbered, the one most of their kind
    were given - the more parts a number in digits has, the lower."""
    chosen = headings.agreed((one.kind, one.level) for one in found if one.number)
    chapters = any(one.level == 1 for one in found)
    for kind in chosen:
        if kind[1] > 1:
            chosen[kind] = min(len(LEVELS) - 1, (1 if chapters else 2) + kind[1] - 1)
        elif not kind[0] and chosen[kind] > 2 and kind[2] == "arabic":
            # "1 Introduction" is the top where nothing is above it.
            others = [level for other, level in chosen.items()
                      if other != kind and other[1] == 1]
            if not others or min(others) >= chosen[kind]:
                chosen[kind] = 2
    levels, last = [], 0
    for one in found:
        level = chosen[one.kind] if one.number else one.level
        if not one.number and last and level > last + 1 and level < 5:
            level = last + 1
        levels.append(level)
        last = level if level < 5 else last
    return levels


def outline(text: str) -> list[tuple[str, int, bool]]:
    """The headings of a text: the words of each as printed, its level by
    :data:`LEVELS`, and whether it has a number."""
    found = _headings(text)
    return [(" ".join(_bare(text[text.index("{", one.start):one.end])), level,
             bool(one.number))
            for one, level in zip(found, _levels(found), strict=True)]


def relevelled(text: str, levels: Sequence[int]) -> str:
    """The text with its headings, in order, at ``levels``."""
    out, at = [], 0
    for one, level in zip(_headings(text), levels, strict=True):
        begins = text.index("{", one.start)
        out += [text[at:one.start], "\\", LEVELS[level], "*" if one.starred else ""]
        at = begins
    return "".join([*out, text[at:]])


def numbered(text: str) -> tuple[str, str]:
    """The text with its headings, figures and tables numbered as printed, and
    what the preamble needs for that."""
    found = _headings(text)
    levels = _levels(found)
    setup: list[str] = []
    book = any(level == 1 for level in levels)
    styles: dict[int, tuple] = {}
    for one, level in zip(found, levels, strict=True):
        if one.number and level not in styles:
            styles[level] = one.kind
    for level, (_named, parts, style) in sorted(styles.items()):
        usual = level - (1 if book else 2) + 1
        name = LEVELS[level]
        if level >= (1 if book else 2) and (
                style != "arabic" or parts not in (usual, 0)) and (
                    parts == 1 or style != "arabic"):
            setup.append(r"\renewcommand{\the%s}{\%s{%s}}" % (name, style, name))
    deepest = max((level for level in styles), default=-1)
    setup.append(r"\setcounter{secnumdepth}{%d}" % (deepest - 1 if styles else -2))
    out, at = [], 0
    counters = dict.fromkeys(range(len(LEVELS)), 0)
    for one, level in zip(found, levels, strict=True):
        out.append(text[at:one.start])
        at = one.end
        name, title = LEVELS[level], one.title
        if not one.number or styles.get(level, one.kind)[1:] != one.kind[1:]:
            if one.number:
                title = ".".join(one.number) + (" " + title if title else "")
            if level <= deepest:
                out.append("\\%s*{%s}\n\\addcontentsline{toc}{%s}{%s}" % (
                    name, title, name, title))
            else:
                out.append("\\%s{%s}" % (name, title))
            continue
        values = [_value(part) for part in one.number]
        steps = []
        for above, value in zip(range(level - len(values) + 1, level), values,
                                strict=False):
            if above >= (1 if book else 2) and counters[above] != value:
                steps.append("\\setcounter{%s}{%d}" % (LEVELS[above], value))
                counters[above] = value
        if counters[level] + 1 != values[-1]:
            steps.append("\\setcounter{%s}{%d}" % (name, values[-1] - 1))
        counters[level] = values[-1]
        for below in range(level + 1, len(LEVELS)):
            counters[below] = 0
        out.append("".join(step + "\n" for step in steps)
                   + "\\%s{%s}" % (name, title))
    out.append(text[at:])
    return _floats_numbered("".join(out), setup), "\n".join(setup)


def _value(part: str) -> int:
    if part.isdigit():
        return int(part)
    return roman_value(part.lower()) if headings.style(part) == "Roman" else ord(part) - 64


# A picture that goes with an exercise bears the exercise's number, not one
# of its own.
_EXERCISE = re.compile(r"(?:\\[a-z]+\{)?\s*(?:ex(?:erc\w*|empl\w*)?|probl?\w*|aufg\w*|oef\w*)\.?"
                       r"(?:[\s~]|\\[,; ])*\d", re.I)


def _floats_numbered(text: str, setup: list[str]) -> str:
    """Each figure and table under the number its label holds."""
    counts = {"figure": 0, "table": 0}
    setup += [r"\counterwithout{%s}{chapter}" % name for name in counts] \
        if any(r"\chapter" in line for line in (text,)) else []
    used: set[str] = set()

    def one(match: re.Match) -> str:
        name, body = match[1], match[0]
        prefix = {"figure": "fig", "table": "tab"}[name]
        label = re.search(r"\\label\s*\{(?:fig|tab)\w*:\s*([^}]*)\}", body)
        body = re.sub(r"\s*\\label\s*\{[^}]*\}", "", body)
        caption = re.search(r"\\caption\s*(?=\{)", body)
        end = _braced(body, caption.end()) if caption else -1
        if not caption or end < 0:
            return body
        number = re.sub(r"[^\w.]", "", label[1]) if label else ""
        said = re.sub(r"(?i)^(?:(?:%s)[\s~]*)?%s(?![\w])\s*[.:]?\s*" % (
                          _FIGURE_WORDS[prefix], re.escape(number)), "",
                      body[caption.end() + 1:end - 1]) if number \
            else body[caption.end() + 1:end - 1]
        if not re.match(r"[A-Z]?\.?\d|[IVXLC]+$", number) or _EXERCISE.match(said):
            return (body[:caption.start()] + r"\caption*{%s}" % said + body[end:])
        before = ""
        if number.isdigit():
            if int(number) != counts[name] + 1:
                before = r"\setcounter{%s}{%d}" % (name, int(number) - 1) + "\n"
            counts[name] = int(number)
        else:
            before = r"\renewcommand{\the%s}{%s}" % (name, number) + "\n"
            before += r"\addtocounter{%s}{-1}" % name + "\n"
        key = "%s:%s" % (prefix, number)
        mark = "" if key in used else r"\label{%s}" % key
        used.add(key)
        return (body[:caption.start()] + before + r"\caption{%s}" % said + mark
                + body[end:])

    return re.sub(r"\\begin\{(figure|table)\}.*?\\end\{\1\}", one, text, flags=re.S)


# --- references

def referenced(text: str) -> str:
    """The text with a link at each mention of a figure, table, formula or
    reference the document holds, and plain text where it does not."""
    seen: set[str] = set()

    def tag(match: re.Match) -> str:
        key = match[1].strip()
        if key in seen or not re.fullmatch(r"[\w.']+", key):
            return match[0]
        seen.add(key)
        return match[0] + r"\label{eq:%s}" % key

    text = re.sub(r"\\tag\{([^}]*)\}", tag, text)
    labels = set(re.findall(r"\\label\{((?:fig|tab):[^}]*)\}", text))

    def mentioned(prefix: str, match: re.Match) -> str:
        key = "%s:%s" % (prefix, match[2])
        return r"%s~\ref{%s}" % (match[1], key) if key in labels else match[0]

    def linked(match: re.Match) -> str:
        return r"\eqref{eq:%s}" % match[1] if match[1] in seen else match[0]

    def prose(some: str) -> str:
        for prefix, words in _FIGURE_WORDS.items():
            some = re.sub(
                r"\b(%s)(?:\s|~|\\ )+(\d+(?:\.\d+)*)(?![\d\w]|\.\d)" % words,
                partial(mentioned, prefix), some)
        return re.sub(
            r"((?:%s)(?:\s|~)+)((?:\(\d[\w.']*\)(?:\s*(?:,|and|et|und|en|y|e|or|ou"
            r"|oder|of|to|à)\s*)?)+)" % _WORDS_BEFORE,
            lambda match: match[1] + re.sub(r"\((\d[\w.']*)\)", linked, match[2]),
            some)

    text = _outside_formulas(text, prose)
    text = re.sub(r"\\eqref\{eq:([^}]*)\}", lambda match: (
        match[0] if match[1] in seen else "(%s)" % match[1]), text)
    entries: set[str] = set()

    def entry(match: re.Match) -> str:
        key = re.sub(r"[^\w.+-]", "", match[2])
        shown = match[1] or ""
        if not key or key in entries:
            key = "%s-%d" % (key or "entry", len(entries) + 1)
        if not shown and not key.isdigit():
            shown = "[%s]" % match[2].strip()
        entries.add(key)
        return r"\bibitem%s{%s}" % (shown, key)

    text = re.sub(r"\\bibitem\s*(\[[^\]]*\])?\s*\{([^}]*)\}", entry, text)

    def cited(match: re.Match) -> str:
        keys = [key.strip() for key in match[2].split(",") if key.strip()]
        if keys and all(key in entries for key in keys):
            return r"\cite%s{%s}" % (match[1] or "", ",".join(keys))
        note = ", " + match[1][1:-1] if match[1] else ""
        return "[%s%s]" % (escaped(", ".join(keys)), note)

    return re.sub(r"\\cite[a-z]*\*?\s*(\[[^\]]*\])?\s*\{([^}]*)\}", cited, text)


def _outside_formulas(text: str, change: Callable[[str], str]) -> str:
    """``text`` with its prose changed: not a formula, a heading or a label."""
    parts = re.split(
        r"(\\begin\{(?:%s)\*?\}.*?\\end\{(?:%s)\*?\}|(?<!\\)\$[^$]*\$"
        r"|\\(?:%s|addcontentsline|label|setcounter)\*?\{[^\n]*)" % (
            "|".join(_DISPLAYS), "|".join(_DISPLAYS), "|".join(LEVELS)),
        text, flags=re.S)
    return "".join(part if at % 2 else change(part)
                   for at, part in enumerate(parts))


# --- the document

def front_matter(text: str) -> tuple[str, dict[str, str]]:
    """The text without its title, authors and date, and those; the first of
    each, as every page is transcribed alone."""
    held: dict[str, str] = {}
    for name in ("title", "author", "date"):
        while True:
            match = re.search(r"\\%s\s*(?=\{)" % name, text)
            end = _braced(text, match.end()) if match else -1
            if not match or end < 0:
                break
            said = text[match.end() + 1:end - 1].strip()
            text = text[:match.start()] + text[end:]
            if said and name not in held:
                held[name] = re.sub(
                    r"\n\s*\n|\\q?quad(?![A-Za-z])" if name == "author"
                    else r"\n\s*\n", r"\\\\ ", said)
    if "title" not in held:
        # Without a title there is none to set them under.
        text = "".join("%s\n\n" % one for one in held.values()) + text
        held = {}
    elif "date" not in held:
        # LaTeX prints today's otherwise.
        held["date"] = ""
    contents = text.find(r"\tableofcontents")
    if contents >= 0:
        text = (text[:contents + 16] + text[contents + 16:].replace(
            r"\tableofcontents", ""))
        # LaTeX sets its own heading over the contents.
        text = re.sub(r"\\(?:chapter|section|subsection)\*?\{[^{}]{3,40}\}\s*"
                      r"(?=\\tableofcontents)", "", text)
    return text, held


def split_chapters(text: str) -> list[tuple[str, str]]:
    """A book's text as what is before its first chapter and its chapters,
    each with a name for its file; the whole under "" where it has none."""
    places = [match.start() for match in re.finditer(
        r"(?:\\setcounter\{chapter\}\{-?\d+\}\n)?\\chapter\*?\{", text)]
    if len(places) < 2:
        return [("", text)]
    parts = [("", text[:places[0]])]
    for at, (start, end) in enumerate(zip(places, [*places[1:], len(text)],
                                          strict=True), 1):
        title = re.search(r"\\chapter\*?\{(.*)", text[start:end])
        words = plain_words(title[1] if title else "")[:6]
        parts.append(("-".join(["%02d" % at, *words]), text[start:end]))
    return parts


def tongue(language: str) -> str:
    """babel's name for a language given by its two-letter code."""
    return _BABEL.get(language, "english")


# --- domain packages and programmatic steering

class PackageSpec(NamedTuple):
    """A curated modern LaTeX package: its name, the ``.sty`` file to check,
    the preamble lines that load and configure it, concise transcription
    guidance, and whether its markup lowers cleanly to HTML5 / EPUB 3."""

    name: str
    sty: str
    preamble: str
    prompt_hint: str
    web_portable: bool = True


PACKAGE_SPECS: dict[str, PackageSpec] = {
    "mhchem": PackageSpec(
        "mhchem", "mhchem.sty",
        r"\usepackage[version=4]{mhchem}",
        r"Chemistry: use mhchem (\ce{H2O}, \ce{2 H2 + O2 -> 2 H2O}, \ce{Fe^2+}) "
        r"for chemical formulas and reaction equations, and \pu{...} for chemistry units.",
        web_portable=True,
    ),
    "chemfig": PackageSpec(
        "chemfig", "chemfig.sty",
        r"\usepackage{chemfig}",
        r"Structural chemical diagrams: use \chemfig{...} for simple inline "
        r"structures; keep dense or multi-ring diagrams as \scan{...}{drawing}.",
        web_portable=False,
    ),
    "siunitx": PackageSpec(
        "siunitx", "siunitx.sty",
        r"\usepackage{siunitx}",
        r"SI units and numbers: use modern siunitx v3 commands "
        r"(\qty{9.8}{\meter\per\second\squared}, "
        r"\num{1.2e-5}, \unit{\kilo\gram}, \ang{45}) for physical quantities.",
        web_portable=True,
    ),
    "braket": PackageSpec(
        "braket", "braket.sty",
        r"\usepackage{braket}",
        r"Dirac / quantum notation: use \bra{\psi}, \ket{\psi}, \braket{\phi|\psi} "
        r"and \set{x | P(x)}.",
        web_portable=True,
    ),
    "cancel": PackageSpec(
        "cancel", "cancel.sty",
        r"\usepackage{cancel}",
        r"Cancelled terms in equations: use \cancel{...} or \cancelto{0}{...}.",
        web_portable=True,
    ),
    "listings": PackageSpec(
        "listings", "listings.sty",
        "\\usepackage{listings}\n"
        "\\lstset{basicstyle=\\ttfamily\\small, breaklines=true, "
        "frame=single, columns=flexible}",
        r"Source code: use \begin{lstlisting}[language=...] ... \end{lstlisting} "
        r"for code blocks and \lstinline{...} for inline code.",
        web_portable=True,
    ),
    "algpseudocode": PackageSpec(
        "algpseudocode", "algpseudocode.sty",
        "\\usepackage{algorithm}\n\\usepackage{algpseudocode}",
        r"Algorithms: use \begin{algorithm}[htbp] \caption{...} "
        r"\begin{algorithmic}[1] with \State, \If, \For, \While, \Return.",
        web_portable=True,
    ),
    "algorithm2e": PackageSpec(
        "algorithm2e", "algorithm2e.sty",
        r"\usepackage[ruled, vlined]{algorithm2e}",
        r"Algorithms: use algorithm2e (\begin{algorithm}[htbp] ... \end{algorithm}).",
        web_portable=True,
    ),
    "tcolorbox": PackageSpec(
        "tcolorbox", "tcolorbox.sty",
        r"\usepackage{tcolorbox}",
        r"Boxed callouts, sidebars or highlighted notes: use "
        r"\begin{tcolorbox}[title=...] ... \end{tcolorbox}.",
        web_portable=True,
    ),
    "csquotes": PackageSpec(
        "csquotes", "csquotes.sty",
        r"\usepackage{csquotes}",
        r"Quotations: use \enquote{...} for language-aware quotation marks.",
        web_portable=True,
    ),
    "xcolor": PackageSpec(
        "xcolor", "xcolor.sty",
        r"\usepackage{xcolor}",
        r"Color accents where meaningful: use \textcolor{...}{...} sparingly.",
        web_portable=True,
    ),
    "longtable": PackageSpec(
        "longtable", "longtable.sty",
        r"\usepackage{longtable}",
        r"Multi-page tables: use \begin{longtable} with booktabs rules.",
        web_portable=True,
    ),
    "threeparttable": PackageSpec(
        "threeparttable", "threeparttable.sty",
        r"\usepackage{threeparttable}",
        r"Tables with notes: wrap tabular in \begin{threeparttable} with "
        r"\begin{tablenotes} ... \end{tablenotes}.",
        web_portable=True,
    ),
    "linguex": PackageSpec(
        "linguex", "linguex.sty",
        r"\usepackage{linguex}",
        r"Linguistic examples and glosses: use linguex (\ex. / \a. / \b. and \gll).",
        web_portable=True,
    ),
    "tikz-cd": PackageSpec(
        "tikz-cd", "tikz-cd.sty",
        r"\usepackage{tikz-cd}",
        r"Commutative diagrams: use \begin{tikzcd} ... \end{tikzcd}.",
        web_portable=False,
    ),
    "circuitikz": PackageSpec(
        "circuitikz", "circuitikz.sty",
        r"\usepackage{circuitikz}",
        r"Simple circuit schematics: use \begin{circuitikz} ... \end{circuitikz}; "
        r"keep complex schematics as \scan{...}{drawing}.",
        web_portable=False,
    ),
    "ebproof": PackageSpec(
        "ebproof", "ebproof.sty",
        r"\usepackage{ebproof}",
        r"Formal logic proof trees: use \begin{prooftree} ... \end{prooftree}.",
        web_portable=False,
    ),
    "bussproofs": PackageSpec(
        "bussproofs", "bussproofs.sty",
        r"\usepackage{bussproofs}",
        r"Sequent calculus proof trees: use bussproofs (\AxiomC, \UnaryInfC, \BinaryInfC).",
        web_portable=False,
    ),
    "forest": PackageSpec(
        "forest", "forest.sty",
        r"\usepackage{forest}",
        r"Linguistic syntax and hierarchy trees: use \begin{forest} ... \end{forest}.",
        web_portable=False,
    ),
    "xskak": PackageSpec(
        "xskak", "xskak.sty",
        r"\usepackage{xskak}",
        r"Chess games and notation: use xskak (\mainline{...}, \chessboard).",
        web_portable=False,
    ),
    "musixtex": PackageSpec(
        "musixtex", "musixtex.sty",
        r"\usepackage{musixtex}",
        r"Musical notation snippets: use musixtex where simple; keep full "
        r"scores as \scan{...}{drawing}.",
        web_portable=False,
    ),
}

WEB_PORTABLE_PACKAGES = frozenset(
    name for name, spec in PACKAGE_SPECS.items() if spec.web_portable
)

# Packages already loaded by preamble() (or incompatible with its modern setup).
_BASE_PACKAGES = frozenset((
    "amsmath", "amssymb", "amsfonts", "amsthm", "mathtools", "babel",
    "microtype", "graphicx", "booktabs", "tabularx", "multirow", "enumitem",
    "caption", "subcaption", "alltt", "xurl", "hyperref", "bookmark",
    "fontspec", "unicode-math", "newcomputermodern", "lmodern", "geometry",
))

# Packages that execute external commands, read/write arbitrary files, or are
# obsolete/conflicting with modern LuaLaTeX + KOMA-Script + unicode-math.
_UNSAFE_PACKAGES = frozenset((
    "minted", "pythontex", "sagetex", "shellesc", "luacode",
    "luapackageloader", "catchfile", "filecontents", "pdfpages", "import",
    "subfiles", "standalone", "currfile", "filehook", "newfile", "moreverb",
    "verbatim", "bashful", "gnuplottex", "asymptote", "rtex", "knitr",
    # Obsolete or conflicting with modern KOMA-Script / unicode-math / subcaption:
    "inputenc", "fontenc", "ae", "times", "mathptmx", "epsfig", "subfigure",
    "subfig", "physics", "ucs", "babelbib", "t1enc", "a4wide", "fullpage",
    "fancyhdr", "titlesec", "tocloft",
))

_PKG_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9-]{0,39}$")


def safe_package(name: str) -> str:
    """Validate and normalize a LaTeX package name; '' when unsafe, obsolete,
    already in the base preamble, or syntactically invalid."""
    clean = name.strip().removesuffix(".sty")
    if not clean or not _PKG_NAME.fullmatch(clean):
        return ""
    low = clean.lower()
    if low in _UNSAFE_PACKAGES or low in _BASE_PACKAGES:
        return ""
    return clean


# Programmatic domain-steering patterns on OCR text.
_CHEM_FORMULA = re.compile(
    r"\b(?:H2O|CO2|NaCl|H2SO4|HCl|NaOH|NH3|CH4|C6H6|CaCO3|HNO3|KMnO4|CH3COOH"
    r"|NaHCO3|Fe2O3|MgSO4|CuSO4|AgNO3|KOH|O2|N2|H2|Cl2)\b"
    r"|\b(?:CH[23]|COOH|NH[23]|NO[23]|SO[34]|PO4|OH)-?\b")
_CHEM_TERMS = re.compile(
    r"\b(?:stoichiometr\w*|enthalpy|molarit\w*|molality|titration|catalyst"
    r"|catalytic|oxidation|reagent|isomer\w*|alkane|alkene|benzene|covalent"
    r"|electronegativ\w*|solubility|aqueous|precipitate|exothermic|endothermic"
    r"|polymeri[sz]\w*|pH\s*[=<>]\s*\d|kJ\s*/\s*mol|mol\s*/\s*L)\b", re.I)
_SI_UNIT = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:m/s2?|km/h|kHz|MHz|GHz|kPa|MPa|GPa|kJ|MJ|mV|kV"
    r"|mA|kW|MW|nm|μm|µm|mm|cm|km|kg|mg|mol|°C|Ω|Hz|Pa|eV|MeV|GeV)\b")
_CODE_LINE = re.compile(
    r"(?:^\s*(?:def\s+\w+\s*\(|class\s+\w+[:(]|#include\s*[<\"])"
    r"|\b(?:public\s+static|console\.log\s*\(|printf\s*\(|SELECT\s+.+\s+FROM)\b)",
    re.M)
_ALGO_SIGNAL = re.compile(
    r"(?:\bAlgorithm\s+\d+\b|\b(?:while\s+.+\s+do|for\s+each|end\s+while"
    r"|end\s+for|end\s+if|Procedure\s+\w+)\b)", re.I)
_QUANTUM_SIGNAL = re.compile(
    r"\b(?:Hilbert\s+space|Hamiltonian|eigenstate|wavefunction|wave\s+function"
    r"|Dirac\s+notation|bra-ket|ket\s+vector|expectation\s+value)\b", re.I)
_LING_SIGNAL = re.compile(
    r"\b(?:phoneme|morpheme|allomorph|interlinear|morphosynta\w*|agglutinat\w*"
    r"|1SG|2SG|3SG|1PL|3PL|NOM|ACC|DAT|ERG|ABS|ABL)\b")
_IPA_CHAR = re.compile(r"[\u0250-\u02af]")
_LOGIC_SIGNAL = re.compile(
    r"(?:\b(?:sequent\s+calculus|natural\s+deduction|modus\s+ponens"
    r"|inference\s+rule|proof\s+tree)\b|[⊢⊨])", re.I)
_CAT_SIGNAL = re.compile(
    r"\b(?:commutative\s+diagram|natural\s+transformation|exact\s+sequence"
    r"|covariant\s+functor|contravariant\s+functor|adjoint\s+functor)\b", re.I)
_CIRCUIT_SIGNAL = re.compile(
    r"\b(?:resistor|capacitor|inductor|transistor|MOSFET|Kirchhoff|op-amp"
    r"|schematic|diode|rectifier|impedance)\b", re.I)
_CHESS_SIGNAL = re.compile(
    r"\b(?:checkmate|castling|gambit|zugzwang|fianchetto|en\s+passant)\b", re.I)
_CHESS_MOVE = re.compile(r"\b\d+\.\s*[KQRBN]?[a-h][1-8][+#]?\b")


def detect_packages(text: str, *, web_only: bool = False) -> list[str]:
    """Programmatically suggest modern LaTeX packages from a document's OCR
    text. Requires multiple distinct or repeated domain signals so ordinary
    prose does not trigger specialized packages. When ``web_only`` is true,
    print-only diagram packages are omitted."""
    if not text or not text.strip():
        return []
    found: list[str] = []

    def add(pkg: str) -> None:
        if pkg not in found and (not web_only or pkg in WEB_PORTABLE_PACKAGES):
            found.append(pkg)

    chem_hits = len(_CHEM_FORMULA.findall(text)) + len(_CHEM_TERMS.findall(text))
    if chem_hits >= 3:
        add("mhchem")
        add("siunitx")
    if len(_SI_UNIT.findall(text)) >= 4:
        add("siunitx")
    if len(_CODE_LINE.findall(text)) >= 3:
        add("listings")
    if len(_ALGO_SIGNAL.findall(text)) >= 2:
        add("algpseudocode")
    if len(_QUANTUM_SIGNAL.findall(text)) >= 2:
        add("braket")
    if len(_IPA_CHAR.findall(text)) >= 3 or len(_LING_SIGNAL.findall(text)) >= 3:
        add("linguex")
    if len(_LOGIC_SIGNAL.findall(text)) >= 2:
        add("ebproof")
    if len(_CAT_SIGNAL.findall(text)) >= 2:
        add("tikz-cd")
    if len(_CIRCUIT_SIGNAL.findall(text)) >= 3:
        add("circuitikz")
    if len(_CHESS_SIGNAL.findall(text)) >= 2 and len(_CHESS_MOVE.findall(text)) >= 2:
        add("xskak")
    return found


def package_preamble(packages: Sequence[str], *,
                     drawings: bool = False) -> list[str]:
    """Ordered preamble lines for ``packages``, omitting any that are unsafe
    or already loaded by the base preamble."""
    cleaned_pkgs: list[str] = []
    for raw in packages:
        pkg = safe_package(raw)
        if not pkg:
            continue
        if drawings and pkg in ("tikz", "pgfplots", "adjustbox"):
            continue
        if pkg not in cleaned_pkgs:
            cleaned_pkgs.append(pkg)
    if not cleaned_pkgs:
        return []
    # Load xcolor ahead of packages that configure colors (listings, tcolorbox).
    ordered = (["xcolor"] if "xcolor" in cleaned_pkgs else []) + [
        pkg for pkg in cleaned_pkgs if pkg != "xcolor"
    ]
    lines = ["", "% Domain and document-specific packages."]
    for pkg in ordered:
        spec = PACKAGE_SPECS.get(pkg)
        lines.append(spec.preamble if spec else r"\usepackage{%s}" % pkg)
    return lines


def package_hints(packages: Sequence[str], *,
                  web_formats: bool = False) -> str:
    """Concise prompt guidance for active domain packages. When
    ``web_formats`` is true (HTML or EPUB output is also requested), reminds
    the model to keep complex diagrams as ``\\scan`` figures so all requested
    formats stay faithful and spec-compliant."""
    hints: list[str] = []
    for raw in packages:
        pkg = safe_package(raw)
        if not pkg:
            continue
        spec = PACKAGE_SPECS.get(pkg)
        if spec:
            hints.append("- " + spec.prompt_hint)
        else:
            hints.append("- Package %s is loaded; use its standard modern commands "
                         "where they fit the source." % pkg)
    if web_formats:
        hints.append(
            "- HTML/EPUB output is also requested: use semantic commands from "
            "the loaded packages (e.g. \\ce, \\qty, lstlisting, algorithmic, "
            "tcolorbox, \\enquote), but keep complex structural drawings, "
            "circuits or diagrams as \\scan{...}{drawing} figures so HTML and "
            "EPUB render cleanly.")
    return "\n".join(hints)


def preamble(*, book: bool, language: str = "", paper: str = "a4",
             title: str = "", author: str = "", setup: str = "",
             drawings: bool = False, fonts: str = "newcm",
             babel_file: bool = True, size: int = 10,
             widest: float = 1.0,
             packages: Sequence[str] = ()) -> str:
    """The document's class, packages and settings. ``language`` is a
    two-letter code; ``fonts`` are New Computer Modern ("newcm"), those
    unicode-math brings ("opentype") or the older ones of pdfLaTeX ("type1"),
    and ``babel_file`` says babel has a file of its own for the language;
    ``size`` is the text's, in points, ``widest`` the share of the text's
    width a drawing can take, and ``packages`` extra validated domain packages
    to load before ``hyperref``."""
    lines = [
        r"\documentclass[fontsize=%dpt, paper=%s, DIV=10, parskip=false%s]{%s}" % (
            size, paper, ", twoside=semi, open=any" if book else "",
            "scrbook" if book else "scrartcl"),
        "",
        "%% Type%s." % ("" if fonts == "type1" else ": OpenType fonts, so any "
                        "character can be typed as it is"),
        r"\usepackage{mathtools, amsthm}",
        _FONTS[fonts],
        r"\usepackage[%s%s]{babel}" % (tongue(language), "" if babel_file else ", provide=*"),
        r"\usepackage{microtype}",
        "",
        "% Figures, tables and lists.",
        r"\usepackage{graphicx}",
        r"\usepackage{booktabs, tabularx, multirow}",
        r"\usepackage{enumitem}",
        r"\usepackage{caption, subcaption}",
        r"\captionsetup{font=small, labelfont=bf}",
        r"\addtokomafont{pageheadfoot}{\small}",
        r"\usepackage{alltt}"]
    if drawings:
        lines += [
            r"\usepackage{tikz}",
            r"\usetikzlibrary{angles, arrows.meta, babel, calc, "
            r"decorations.markings, decorations.pathmorphing, "
            r"decorations.pathreplacing, intersections, patterns, "
            r"positioning, quotes, shapes.geometric}",
            r"\usepackage{pgfplots}",
            r"\pgfplotsset{compat=1.18}",
            r"\tikzset{>={Latex[length=2mm]}, font=\small}",
            r"\usepackage{adjustbox}",
            "% A drawing at its own size, or as large as the page holds.",
            r"\newcommand{\drawing}[1]{\begin{adjustbox}{max width=%s\linewidth, "
            % ("" if widest >= 1 else "%.2f" % widest) +
            r"max totalheight=0.8\textheight}\input{#1}\end{adjustbox}}"]
    lines += [
        "",
        "% A theorem, definition or the like under the name and number it is printed with.",
        r"\newenvironment{statement}[1]"
        r"{\par\addvspace{\medskipamount}\noindent\textbf{#1.}\enspace\itshape"
        r"\ignorespaces}{\par\addvspace{\medskipamount}}",
        "",
        # The environments papers name their results with, so that a
        # transcription writing \begin{lemma} typesets instead of staying
        # source: numbered where the paper numbers them, unnumbered beside.
        *(["% The named results, numbered as the paper prints them."]
          + [r"\newtheorem{%s}{%s}" % (name, name[:1].upper() + name[1:])
             for name in ("theorem", "lemma", "corollary", "proposition",
                          "conjecture", "axiom", "claim", "fact",
                          "definition", "problem", "exercise", "assumption",
                          "property", "remark", "example", "convention",
                          "notation")]
          + [r"\newtheorem*{%s*}{%s}" % (name, name[:1].upper() + name[1:])
             for name in ("theorem", "lemma", "corollary", "proposition",
                          "definition", "example", "remark", "assumption",
                          "conjecture", "property", "claim", "fact")]),
        "",
        "% Numbers as they are printed.",
        *(setup.splitlines() or []),
        r"\allowdisplaybreaks",
        r"\setlength{\emergencystretch}{2em}",
        *package_preamble(packages, drawings=drawings),
        "",
        r"\usepackage{xurl}",
        r"\usepackage[hidelinks]{hyperref}",
        r"\usepackage{bookmark}"]
    about = ", ".join("pdf%s={%s}" % (name, " ".join(plain)) for name, plain in (
        ("title", _bare(title)), ("author", _bare(author))) if plain)
    if about:
        lines.append(r"\hypersetup{%s}" % about)
    return "\n".join(lines) + "\n"


def _bare(text: str) -> list[str]:
    """What a title says, without its commands."""
    text = re.sub(r"\\\\.*", "", text, flags=re.S)
    text = re.sub(r"\\[A-Za-z]+\*?|[{}$^_~\\#%&,=]", " ", text)
    return text.split()


def drawn(text: str, pictures: Iterable[str]) -> str:
    """The text with the pictures it places, in their order, put in: what
    :func:`scans` listed."""
    left = iter(pictures)
    return SCAN.sub(lambda _match: next(left, ""), text)
