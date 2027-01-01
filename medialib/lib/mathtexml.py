r"""LaTeX mathematics as MathML, the way arXiv's HTML papers carry it.

:func:`convert` takes the source of one formula - what :mod:`medialib.lib.ailatex`
had a model transcribe of a page - and writes a ``<math>`` element: the
formula as a MathML tree, so that every browser, e-book reader and screen
reader holding MathML Core (all of them since 2023) shows it as mathematics,
navigable and reflowing, and never as a picture. As arXiv does, the TeX it
was made from rides along in an ``<annotation>`` inside the element, so
nothing is lost and any consumer that lives on TeX syntax can read the same
markup. A displayed formula's printed number stands in a column of its own
at the right, and the line it numbers carries that number as an ``id``, so
that a reference in the text can lead to it.

Only what the transcription prompt asks for is understood: amsmath, amssymb
and mathtools, with the names :mod:`medialib.lib.latexsource` renames to what
unicode-math calls them. What is not in the tables below stands as its
source in monoline text and is counted by the ``unknown`` callback, so a
formula is never silently mangled and never silently lost; the tables grew
with the documents recreated, and a missing name costs one run one passage
of visible TeX, which is how they are found to be incomplete.

No program is run and nothing is fetched: the tables are the work.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Sequence

__all__ = ["anchor", "column_alignments", "convert", "mhchem_html",
           "si_num_html", "si_qty_html", "si_unit_html", "split_rows"]

# A formula's printed number, wherever the model put it.
_TAG = re.compile(r"\\tag\*?\s*\{([^{}]*)\}")


def anchor(number: str) -> str:
    """The id a displayed formula's number gets, for a reference in the text
    to lead to. Shared with :mod:`medialib.lib.latexweb`, which resolves the
    references against it."""
    safe = re.sub(r"[^\w.-]", "", number)
    return "eq-" + (safe or "x")


# --- the tables -------------------------------------------------------------

# Things that stand for a name: an <mi>.
_MI = {
    # The imaginary unit and its kin, as variables.
    "i": "i", "j": "j",
    # Greek, lower case, as variables.
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ",
    "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ", "chi": "χ",
    "psi": "ψ", "omega": "ω",
    "varepsilon": "ε", "varkappa": "ϰ", "varphi": "φ", "varrho": "ϱ",
    "vartheta": "ϑ", "emptyset": "∅", "varnothing": "∅",
    # Others that read as names.
    "hbar": "ħ", "imath": "ı", "jmath": "ȷ", "ell": "ℓ",
    "aleph": "ℵ", "wp": "℘", "Re": "ℜ", "Im": "ℑ",
    "infty": "∞", "infinity": "∞", "degree": "°",
    # Music, for scores among the pages.
    "flat": "♭", "natural": "♮", "sharp": "♯",
}

# Upper-case Greek and the like, upright as TeX sets them.
_NOMI = {
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ",
    "Pi": "Π", "Sigma": "Σ", "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ",
    "Omega": "Ω",
    "varGamma": "Γ", "varDelta": "Δ", "varTheta": "ϴ", "varLambda": "Λ",
    "varXi": "Ξ", "varPi": "Π", "varSigma": "Σ", "varUpsilon": "Υ",
    "varPhi": "Φ", "varPsi": "Ψ", "varOmega": "Ω",
}

# Operations written as names: (what it says, whether its limits sit under
# and over it when they are written).
_FUNCS = {
    "log": ("log", False), "ln": ("ln", False), "lg": ("lg", False),
    "exp": ("exp", False), "sin": ("sin", False), "cos": ("cos", False),
    "tan": ("tan", False), "sec": ("sec", False), "csc": ("csc", False),
    "cot": ("cot", False), "arcsin": ("arcsin", False),
    "arccos": ("arccos", False), "arctan": ("arctan", False),
    "sinh": ("sinh", False), "cosh": ("cosh", False), "tanh": ("tanh", False),
    "coth": ("coth", False), "arg": ("arg", False), "deg": ("deg", False),
    "hom": ("hom", False), "ker": ("ker", False), "gcd": ("gcd", False),
    "lcm": ("lcm", False), "Pr": ("Pr", False),
    "lim": ("lim", True), "limsup": ("lim sup", True),
    "liminf": ("lim inf", True), "max": ("max", True), "min": ("min", True),
    "sup": ("sup", True), "inf": ("inf", True), "det": ("det", True),
    "dim": ("dim", False),
}

# Things that act on what stands beside them: an <mo>.
_MO = {
    # Binary.
    "times": "×", "div": "÷", "pm": "±", "mp": "∓", "cdot": "⋅",
    "over": "/", "vert": "∣", "Vert": "∥", "coloneq": "≔",
    "ast": "∗", "star": "⋆", "bullet": "•", "circ": "∘", "bigcirc": "◯",
    "o": "∘",
    "oplus": "⊕", "ominus": "⊖", "odot": "⊙", "otimes": "⊗",
    "oslash": "⊘", "uplus": "⊎", "sqcap": "⊓", "sqcup": "⊔",
    "vee": "∨", "wedge": "∧", "lor": "∨", "land": "∧", "cap": "∩",
    "cup": "∪", "barwedge": "⊼", "veebar": "⊻", "diamond": "⋄",
    "wr": "≀", "amalg": "⨿", "dotplus": "∔", "ltimes": "⋉",
    "rtimes": "⋊", "bowtie": "⋈", "divideontimes": "⋇",
    # Relations.
    "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "ll": "≪", "gg": "≫",
    "neq": "≠", "ne": "≠", "equiv": "≡", "sim": "∼", "simeq": "≃",
    "approx": "≈", "approxeq": "≊", "asymp": "≍", "cong": "≅",
    "doteq": "≐", "dotseq": "≑", "propto": "∝", "prec": "≺",
    "succ": "≻", "preceq": "≼", "succeq": "≽", "subset": "⊂",
    "subseteq": "⊆", "subsetneq": "⊊", "supset": "⊃", "supseteq": "⊇",
    "supsetneq": "⊋", "sqsubset": "⊏", "sqsubseteq": "⊑",
    "sqsupset": "⊐", "sqsupseteq": "⊒", "in": "∈", "notin": "∉",
    "ni": "∋", "owns": "∋", "vdash": "⊢", "dashv": "⊣", "models": "⊨",
    "perp": "⊥", "parallel": "∥", "smile": "⌣", "frown": "⌢",
    "mid": "∣", "nmid": "∤", "exists": "∃", "nexists": "∄",
    "forall": "∀", "neg": "¬", "therefore": "∴", "because": "∵",
    # Arrows.
    "to": "→", "rightarrow": "→", "leftarrow": "←", "gets": "←",
    "leftrightarrow": "↔", "mapsto": "↦", "hookrightarrow": "↪",
    "hookleftarrow": "↩", "nearrow": "↗", "searrow": "↘",
    "swarrow": "↙", "nwarrow": "↖", "uparrow": "↑", "downarrow": "↓",
    "updownarrow": "↕", "Rightarrow": "⇒", "Leftarrow": "⇐",
    "Leftrightarrow": "⇔", "implies": "⟹", "impliedby": "⟸",
    "iff": "⟺", "longleftarrow": "⟵", "longrightarrow": "⟶",
    "Longleftarrow": "⟸", "Longrightarrow": "⟹",
    "Longleftrightarrow": "⟺", "dashrightarrow": "⇢",
    "rightdasharrow": "⇢", "dashleftarrow": "⇠", "leadsto": "↬",
    "rightsquigarrow": "⇝", "twoheadrightarrow": "↠",
    "twoheadleftarrow": "↞", "upharpoonright": "↾",
    "restriction": "↾", "rightharpoonup": "⇀",
    "rightharpoondown": "⇁", "leftharpoonup": "↼",
    "leftharpoondown": "↽", "curvearrowright": "↷",
    "curvearrowleft": "↶", "circlearrowright": "↻",
    "circlearrowleft": "↺", "circledcirc": "⊚", "circledast": "⊛",
    "circleddash": "⊝",
    # Dots and punctuation.
    "dots": "…", "ldots": "…", "cdots": "⋯", "vdots": "⋮", "ddots": "⋱",
    "coloneqq": "≔", "eqqcolon": "≕", "geqslant": "⩾", "leqslant": "⩽",
    "colon": ":", "prime": "′", "backprime": "‵", "nldr": "‥",
    # What latexsource renames to, and the double brackets.
    "mdlgwhtsquare": "□", "mdlgblksquare": "■", "mdlgwhtlozenge": "◇",
    "qedsymbol": "□", "lBrack": "⟦", "rBrack": "⟧",
    "llbracket": "⟦", "rrbracket": "⟧", "ulcorner": "⌜",
    "urcorner": "⌝", "llcorner": "⌞", "lrcorner": "⌟",
    "langle": "⟨", "rangle": "⟩",
}

# The dots with the endings amsmath gives them, all as the base glyph.
for _base, _glyph in (("dots", "…"), ("ldots", "…"), ("cdots", "⋯"),
                      ("vdots", "⋮"), ("ddots", "⋱")):
    for _ending in ("b", "m", "l", "r"):
        _MO.setdefault(_base + _ending, _glyph)

# Openers and closers, where a browser stretches them about a row. The bare
# signs come through the character walk; these are the named ones.
_OPEN = {"lbrace": "{", "lbrack": "[", "langle": "⟨", "lvert": "∣",
         "lVert": "∥", "lfloor": "⌊", "lceil": "⌈", "lmoustache": "❨",
         "uparrow": "↑", "downarrow": "↓", "backslash": "∖",
         "setminus": "∖", "smallsetminus": "∖", "obrace": "⁽"}
_CLOSE = {"rbrace": "}", "rbrack": "]", "rangle": "⟩", "rvert": "∣",
          "rVert": "∥", "rfloor": "⌋", "rceil": "⌉", "rmoustache": "❩",
          "ulcorner": "⌞", "urcorner": "⌝"}

# What a \left or \right may name beyond the openers and closers above.
_DELIMS = dict(_OPEN, **_CLOSE, updownarrow="↕", vert="∣", Vert="∥")

# Accents: (the combining mark over a single letter, the glyph standing alone
# over a group, whether it goes over or under).
_ACCENTS = {
    "hat": ("\u0302", "\u0302", True),
    "widehat": ("\u0302", "\u02C6", True),
    "tilde": ("\u0303", "\u02DC", True),
    "widetilde": ("\u0303", "\u02DC", True),
    "utilde": ("\u0303", "\u02DC", True),
    "bar": ("\u0304", "\u203E", True),
    "overline": ("\u0304", "\u203E", True),
    "underline": ("\u0332", "\u0332", False),
    "vec": ("\u20D7", "\u2192", True),
    "overrightarrow": ("\u20D7", "\u2192", True),
    "underrightarrow": ("\u20D7", "\u27F6", False),
    "overleftarrow": ("\u20D7", "\u2190", True),
    "underleftarrow": ("\u20D7", "\u27F5", False),
    "dot": ("\u0307", "\u0307", True),
    "ddot": ("\u0308", "\u0308", True),
    "check": ("\u030C", "\u030C", True),
    "widecheck": ("\u030C", "\u02C7", True),
    "breve": ("\u0306", "\u0306", True),
    "mathring": ("\u030A", "\u030A", True),
    "ring": ("\u030A", "\u030A", True),
    "overbrace": ("", "\u23DE", True),
    "underbrace": ("", "\u23DF", False),
    "d": ("\u030B", "\u030B", True),
    "overparen": ("", "\u2312", True),
    "wideparen": ("", "\u2312", True),
}

# The letters blackboard bold replaces, and the fonts' variants.
_BLACKBOARD = {
    "A": "𝔸", "B": "𝔹", "C": "ℂ", "D": "𝔻", "E": "𝔼", "F": "𝔽",
    "G": "𝔾", "H": "ℍ", "I": "𝕀", "J": "𝕁", "K": "𝕂", "L": "𝕃",
    "M": "𝕄", "N": "ℕ", "O": "𝕆", "P": "ℙ", "Q": "ℚ", "R": "ℝ",
    "S": "𝕊", "T": "𝕋", "U": "𝕌", "V": "𝕍", "W": "𝕎", "X": "𝕏",
    "Y": "𝕐", "Z": "ℤ",
}
_FONTS = {"mathbf": "bold", "bm": "bold-italic", "symbf": "bold",
          "boldsymbol": "bold-italic", "symbfit": "bold-italic",
          "pmb": "bold-italic", "mathit": "italic", "mathrm": "normal",
          "mathsf": "sans-serif", "mathtt": "monospace",
          "mathcal": "script", "mathfrak": "fraktur"}

# Spaces, as mspace widths: the control symbols and the worded ones alike.
_SPACES = {"quad": "1em", "qquad": "2em", "enskip": "0.28em",
          "enspace": "0.5em", "medspace": "0.222em",
           "thickspace": "0.278em", "negthinspace": "-0.167em",
           "negmedspace": "-0.222em", " ": "0.33em", ",": "0.167em",
           ";": "0.278em", ":": "0.222em", "!": "-0.167em",
           ">": "0.278em"}

# Commands whose arguments are eaten and nothing written: the settings of the
# display, which MathML carries in the element itself.
_IGNORED = {"displaystyle", "textstyle", "scriptstyle", "scriptscriptstyle",
            "scriptsize", "footnotesize", "small", "large", "Large",
            "limits", "nolimits", "nonumber", "notag", "allowbreak",
            "global", "begindisplay", "enddisplay", "mathdisplay"}

# The sizing words placed about a delimiter or a relation: they say nothing
# here, and the sign they size follows as itself.
_BIGS = {"big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr",
         "biggr", "Biggr", "bigm", "Bigm", "biggm", "Biggm"}

# Environments that make a table of rows and cells: the name, the fences
# around it, and how its columns align ("rl" alternates, as an align's do).
_TABLES = {
    "matrix": (None, None, None),
    "pmatrix": ("(", ")", None),
    "bmatrix": ("[", "]", None),
    "Bmatrix": ("{", "}", None),
    "vmatrix": ("∣", "∣", None),
    "Vmatrix": ("∥", "∥", None),
    "smallmatrix": (None, None, None),
    "cases": ("{", None, "left"),
    "rcases": (None, "}", "right"),
    "aligned": (None, None, "rl"),
    "align": (None, None, "rl"), "align*": (None, None, "rl"),
    "alignat": (None, None, "rl"), "alignat*": (None, None, "rl"),
    "flalign": (None, None, "rl"), "flalign*": (None, None, "rl"),
    "eqnarray": (None, None, "rl"), "eqnarray*": (None, None, "rl"),
    "gather": (None, None, "center"), "gather*": (None, None, "center"),
    "gathered": (None, None, "center"),
    "multline": (None, None, "multline"),
    "multline*": (None, None, "multline"),
    "split": (None, None, "rl"),
    "equation": (None, None, "center"), "equation*": (None, None, "center"),
    "subequations": (None, None, None),
}

# The environments whose whole span a caller may hand to convert().
TABLE_ENVS = frozenset(_TABLES)

# Big operators, whose limits sit under and over: the name and the glyph.
_BIG = {"sum": "∑", "prod": "∏", "coprod": "∐", "bigcap": "⋂",
        "bigcup": "⋃", "bigvee": "⋁", "bigwedge": "⋀",
        "bigoplus": "⨁", "bigotimes": "⨂", "bigsqcup": "⨆"}

# The integrals keep their limits beside them, as TeX sets them.
_INTEGRALS = {"int": "∫", "iint": "∬", "iiint": "∭", "oint": "∮",
              "oiint": "∯", "oiiint": "∰"}

# Arrows carrying a name above and a condition below.
_XARROWS = {"xrightarrow": "⟶", "xleftarrow": "⟵",
            "xleftrightarrow": "⟷", "xmapsto": "⟼",
            "underrightarrow": "⟶", "underleftarrow": "⟵",
            "underleftrightarrow": "⟷"}

# What stands for a box drawn about its content.
_ENCLOSE = {"boxed": "box", "cancel": "updiagonalstrike",
            "bcancel": "diagonalsearchlight", "xcancel": "diagonalstrike",
            "phase": "slash"}

def _escape(text: str) -> str:
    return html.escape(text, quote=False)


# --- splitting a table's body -------------------------------------------------

def split_rows(body: str) -> list[list[str]]:
    """A table's body as its rows of cell sources: split at the ``\\\\`` and
    the ``&`` that stand in no group and no nested environment of their own.
    :mod:`medialib.lib.latexweb` cuts its HTML tables with it too."""
    rows: list[list[str]] = [[]]
    cell: list[str] = []
    depth = 0
    at = 0
    while at < len(body):
        char = body[at]
        if char == "\\":
            nxt = body[at + 1:at + 2]
            if nxt in ("\\", "*"):
                rows[-1].append("".join(cell))
                cell = []
                rows.append([])
                at += 2
                continue
            begun = re.match(r"\\begin\s*\{([A-Za-z*]+)\}", body[at:])
            if begun:
                stop = _past_env(body, at, begun[1])
                cell.append(body[at:stop])
                at = stop
                continue
            cell.append(body[at:at + 2])
            at += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        elif char == "&" and not depth:
            rows[-1].append("".join(cell))
            cell = []
            at += 1
            continue
        cell.append(char)
        at += 1
    rows[-1].append("".join(cell))
    # A last row of nothing but breaks is the one LaTeX eats at the end.
    if len(rows) > 1 and not any(one.strip() for one in rows[-1]):
        rows.pop()
    return [row or [""] for row in rows]


def _past_env(body: str, at: int, name: str) -> int:
    """Where the environment beginning at ``at`` ends, its own nestings
    counted."""
    step = re.compile(r"\\(?:begin|end)\s*\{%s\}" % re.escape(name))
    nest, cursor = 1, at + 1
    while cursor < len(body):
        hit = step.search(body, cursor)
        if not hit:
            return len(body)
        if hit[0].startswith("\\begin"):
            nest += 1
        else:
            nest -= 1
            if not nest:
                return hit.end()
        cursor = hit.end()
    return len(body)


# --- the parser --------------------------------------------------------------

class _Parser:
    """One formula's source, walked once. Every node it builds is a tuple the
    renderer below knows; anything it cannot name stands as its source."""

    def __init__(self, source: str,
                 unknown: Callable[[str], None] | None = None,
                 numbers: list | None = None) -> None:
        self.s = source
        self.i = 0
        self.unknown = unknown
        # The numbers printed on the lines of the tables within, in order.
        self.numbers: list = [] if numbers is None else numbers

    # -- the walk

    def sequence(self, stop: str = "") -> list[tuple]:
        """Nodes until ``stop`` ("}") or the end. Whitespace between tokens
        is none of TeX's either."""
        out: list[tuple] = []
        while self.i < len(self.s):
            char = self.s[self.i]
            if char in " \t\r\n":
                self.i += 1
                continue
            if stop and char == stop:
                return out
            if char == "\\":
                node = self._command(out)
            elif char == "{":
                self.i += 1
                inner = self.sequence("}")
                if self.i < len(self.s) and self.s[self.i] == "}":
                    self.i += 1
                node = ("group", inner)
            elif char in "^_":
                self._script(out, char)
                continue
            elif char == "}":
                self.i += 1
                continue
            else:
                self.i += 1
                node = self._character(char)
            if node is not None:
                out.append(node)
        return out

    def _character(self, char: str) -> tuple | None:
        if char.isdigit():
            start = self.i - 1
            while self.i < len(self.s) and (self.s[self.i].isdigit()
                                            or self.s[self.i] == "."):
                self.i += 1
            return ("mn", self.s[start:self.i])
        if char in "-+*/":
            return ("mo", "−" if char == "-" else char)
        if char == "|":
            return ("mo", "∣")
        if char in "<>=:,":
            return ("mo", char)
        if char == "'":
            return ("mo", "′")
        if char.isalpha():
            return ("mi", char)
        return ("mo", char)

    # -- commands

    def _command(self, out: list[tuple]) -> tuple | None:
        self.i += 1
        if self.i >= len(self.s):
            return ("mo", "\\")
        char = self.s[self.i]
        if not char.isalpha():
            self.i += 1
            if char in "\\&":
                # The row break belongs to the table builder, which never
                # comes through here; a stray & is none of the formula's.
                return None
            if char in "$%#_{}":
                return ("mo", char)
            if char == "~":
                return ("mspace", "0.33em")
            if char in _SPACES:
                return ("mspace", _SPACES[char])
            if char == "-":
                return ("mo", "−")
            return ("mo", char)
        start = self.i
        name = ""
        while self.i < len(self.s) and self.s[self.i].isalpha():
            name += self.s[self.i]
            self.i += 1
        return self._macro(name, out, start)

    def _macro(self, name: str, out: list[tuple], start: int) -> tuple | None:
        if name in _IGNORED:
            return None
        if name in _SPACES:
            return ("mspace", _SPACES[name])
        if name == "left":
            return self._left()
        if name == "right":
            delim = self._delimiter()
            return ("mo", delim) if delim else None
        sized = re.fullmatch(r"(?:big|Big|bigg|Bigg)([lr]?)", name)
        if sized:
            delim = self._delimiter()
            kind = "open" if sized[1] == "l" else (
                "close" if sized[1] == "r" else "mo")
            return (kind, delim)
        if name == "not":
            node = self._script_target()
            if node[0] in ("mo", "mi") and len(node[1]) <= 2:
                return (node[0], node[1] + "\u0338")
            return node
        if name == "tag":
            return ("mt", "(" + self._argument() + ")")
        if name == "label":
            # A pointer for LaTeX's cross-references; the MathML carries no
            # use of it, and its number stands in the tag column.
            self._argument()
            return None
        if name in ("left", "right") or name in _BIGS:
            # A sizing word about a delimiter or a relation: it says nothing
            # here, and the sign it sizes follows as itself.
            return None
        if name in _MI:
            return ("mi", _MI[name])
        if name in _NOMI:
            return ("nomi", _NOMI[name])
        if name in _FUNCS:
            said, limits = _FUNCS[name]
            return ("func", said, limits)
        if name in _MO:
            return ("mo", _MO[name])
        if name in _OPEN:
            return ("open", _OPEN[name])
        if name in _CLOSE:
            return ("close", _CLOSE[name])
        if name in _BIG:
            return ("big", _BIG[name], False)
        if name in _INTEGRALS:
            return ("big", _INTEGRALS[name], True)
        if name in _ACCENTS:
            return self._accent(name)
        if name in _FONTS:
            return ("font", _FONTS[name], self._worn(self._argument()))
        if name == "mathbb":
            return self._blackboard()
        if name in ("frac", "dfrac", "tfrac", "cfrac"):
            top, bottom = self._argument(), self._argument()
            thick = "" if name in ("frac", "dfrac", "cfrac") else "0"
            return ("mfrac", self._parsed(top), self._parsed(bottom), thick)
        if name in ("binom", "dbinom", "tbinom"):
            top, bottom = self._argument(), self._argument()
            return ("binom", self._parsed(top), self._parsed(bottom))
        if name == "genfrac":
            return self._genfrac()
        if name == "sqrt":
            degree = ""
            save = self.i
            if self._at("["):
                self.i += 1
                degree = self._upto("]", "[")
            else:
                self.i = save
            return ("msqrt", self._parsed(self._argument()),
                    self._parsed(degree) if degree else None)
        if name in ("text", "textrm", "textit", "textbf", "texttt",
                    "textsc", "mbox", "hbox", "textnormal"):
            return ("raw", self._text(self._argument()))
        if name == "operatorname":
            starred = False
            if self.s[self.i:self.i + 1] == "*":
                starred = True
                self.i += 1
            return ("func", self._argument(), starred)
        if name == "footnote":
            # A note printed upon a formula: its words stand here, marked
            # with the dagger such notes carry.
            return ("mt", "†" + self._argument())
        if name in ("ensuremath", "mathop", "mathbin", "mathrel",
                    "mathord", "mathinner", "mathpunct", "smash",
                    "rlap", "llap"):
            return ("group", self._parsed(self._argument()))
        if name in ("color", "pagecolor", "definecolor"):
            self._argument()
            return None
        if name == "textcolor":
            self._argument()
            return ("group", self._parsed(self._argument()))
        if name in ("phantom", "vphantom", "hphantom"):
            return ("mphantom", self._parsed(self._argument()))
        if name in _ENCLOSE:
            return ("menclose", _ENCLOSE[name],
                    self._parsed(self._argument()))
        if name == "cancelto":
            value, target = self._argument(), self._argument()
            return ("mover", ("menclose", "updiagonalstrike",
                              self._parsed(target)), self._parsed(value))
        if name in ("ce", "pu"):
            return ("raw", _mhchem_mathml(self._argument()))
        if name in ("qty", "SI"):
            self._skip_optional()
            val, unit = self._argument(), self._argument()
            return ("raw", _si_qty_mathml(val, unit))
        if name == "num":
            self._skip_optional()
            return ("raw", _si_num_mathml(self._argument()))
        if name in ("unit", "si"):
            self._skip_optional()
            return ("raw", _si_unit_mathml(self._argument()))
        if name == "ang":
            self._skip_optional()
            return ("raw", _si_ang_mathml(self._argument()))
        if name in ("bra", "Bra"):
            return ("fence", "⟨", "|", self._parsed(self._argument()))
        if name in ("ket", "Ket"):
            return ("fence", "|", "⟩", self._parsed(self._argument()))
        if name in ("braket", "Braket"):
            return ("fence", "⟨", "⟩", self._parsed(self._argument()))
        if name == "set":
            return ("fence", "{", "}", self._parsed(self._argument()))
        if name in ("overset", "stackrel"):
            above = self._argument()
            base = out.pop() if out else ("mrow", [])
            return ("mover", base, self._parsed(above))
        if name == "underset":
            below = self._argument()
            base = out.pop() if out else ("mrow", [])
            return ("munder", base, self._parsed(below))
        if name in _XARROWS:
            return self._xarrow(name)
        if name == "substack":
            rows = split_rows(self._argument())
            return ("mtable", [[self._parsed(cell) for cell in row]
                               for row in rows], None, "", "", [])
        if name == "begin":
            return self._begin()
        if name == "end":
            # An \end without its \begin: nothing here owns it.
            self._argument()
            return None
        if self.unknown:
            self.unknown("\\" + name)
        return ("mt", "\\" + name + self._raw_args())

    def _skip_optional(self) -> None:
        """Skip an optional ``[...]`` argument if present."""
        save = self.i
        while self.i < len(self.s) and self.s[self.i] in " \t\n":
            self.i += 1
        if self.i < len(self.s) and self.s[self.i] == "[":
            self.i += 1
            self._upto("]", "[")
        else:
            self.i = save

    def _left(self) -> tuple:
        """\\left … \\right: what stands between, with the delimiters about
        it. A "." delimiter is nothing at all."""
        left = self._delimiter()
        depth, at = 0, self.i
        found = -1
        while at < len(self.s):
            char = self.s[at]
            if char == "\\":
                word = re.match(r"[A-Za-z]+", self.s[at + 1:])
                name = word[0] if word else ""
                if name == "left":
                    depth += 1
                    at += 1 + len(name)
                    continue
                if name == "right" and not depth:
                    found = at
                    break
                if name == "right":
                    depth -= 1
                at += 1 + len(name)
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            at += 1
        if found < 0:
            interior, self.i = self.s[self.i:], len(self.s)
            right = ""
        else:
            interior = self.s[self.i:found]
            self.i = found + 1
            while self.i < len(self.s) and self.s[self.i].isalpha():
                self.i += 1
            right = self._delimiter()
        return ("fence", "" if left == "." else left,
                "" if right == "." else right, self._parsed(interior))

    def _delimiter(self) -> str:
        """One delimiter: a sign or a named one, after \\left, \\right or a
        sizing command."""
        while self.i < len(self.s) and self.s[self.i] in " \t":
            self.i += 1
        if self.i >= len(self.s):
            return ""
        char = self.s[self.i]
        if char == "\\":
            self.i += 1
            name = ""
            while self.i < len(self.s) and self.s[self.i].isalpha():
                name += self.s[self.i]
                self.i += 1
            if not name:
                sym = self.s[self.i - 1:self.i]
                return "∥" if sym == "|" else ""
            return _DELIMS.get(name, "\\" + name)
        self.i += 1
        if char == ".":
            return ""
        return {"|": "∣"}.get(char, char)

    def _accent(self, name: str) -> tuple:
        combining, alone, over = _ACCENTS[name]
        arg = self._argument().strip()
        if len(arg) == 1 and arg.isalnum() and combining:
            marked = arg + combining
            return ("mi", marked) if arg.isalpha() else ("mo", marked)
        inner = self._parsed(arg)
        return ("mover" if over else "munder", inner, ("mo", alone))

    def _blackboard(self) -> tuple:
        arg = self._argument().strip()
        if arg and not re.search(r"[^A-Za-z]", arg):
            return ("mi", "".join(_BLACKBOARD.get(char, char)
                                  for char in arg))
        return ("font", "double-struck", self._parsed(arg))

    def _genfrac(self) -> tuple:
        left, right = self._argument(), self._argument()
        style = self._argument()
        top, bottom = self._argument(), self._argument()
        thick = "0" if style in ("2", "3") else ""
        node = ("mfrac", self._parsed(top), self._parsed(bottom), thick)
        if left or right:
            return ("fence", left, right, [node])
        return node

    def _xarrow(self, name: str) -> tuple:
        below = self._upto_opt()
        above = self._argument()
        base = ("mo", _XARROWS[name])
        if name.startswith("under"):
            return ("munder", base, self._parsed(below or above))
        if below:
            return ("munderover", base, self._parsed(below),
                    self._parsed(above))
        return ("mover", base, self._parsed(above))

    def _begin(self) -> tuple:
        """\\begin{env} … \\end{env}: a table where the tables say one, and
        elsewhere its body taken for what it is."""
        name = self._argument()
        end = self._env_end(name)
        body = self.s[self.i:end[0]]
        self.i = end[1]
        specs: list | None = None
        base = name.rstrip("*")
        if base == "alignat":
            body = re.sub(r"^\s*\{[^{}]*\}", "", body, count=1)
        if base == "array":
            said = re.match(r"\s*\{([^{}]*)\}", body)
            body = body[said.end():] if said else body
            specs = column_alignments(said[1] if said else "") or ["center"]
        shape = _TABLES.get(name)
        if shape is None and specs is None:
            if self.unknown:
                self.unknown("\\begin{%s}" % name)
            return ("group", self._parsed(body))
        left, right, align = shape if shape else (None, None, None)
        rows = split_rows(body)
        numbered: list = []
        for row in rows:
            numbers: list = []
            kept = []
            for cell in row:
                numbers.extend(hit.strip() for hit in _TAG.findall(cell))
                kept.append(_TAG.sub("", cell))
            numbered.append(numbers)
            row[:] = kept
        self.numbers.extend(numbered)
        cells = [[self._parsed(cell) for cell in row] for row in rows]
        return ("mtable", cells, specs if specs is not None else (align or ""),
                left or "", right or "", numbered)

    def _env_end(self, name: str) -> tuple[int, int]:
        """Where the environment whose \\begin the cursor has just passed
        ends: the body's end and the cursor's landing past the \\end."""
        head = self.i
        step = re.compile(r"\\(?:begin|end)\s*\{%s\}" % re.escape(name))
        nest, cursor = 1, head
        while cursor < len(self.s):
            hit = step.search(self.s, cursor)
            if not hit:
                return len(self.s), len(self.s)
            if hit[0].startswith("\\begin"):
                nest += 1
            else:
                nest -= 1
                if not nest:
                    return hit.start(), hit.end()
            cursor = hit.end()
        return len(self.s), len(self.s)

    # -- arguments and spans

    def _at(self, char: str) -> bool:
        while self.i < len(self.s) and self.s[self.i] in " \t":
            self.i += 1
        return self.i < len(self.s) and self.s[self.i] == char

    def _argument(self) -> str:
        """The next braced or bracketed group, or the single token after the
        command; "" where there is none."""
        while self.i < len(self.s) and self.s[self.i] in " \t":
            self.i += 1
        if self.i >= len(self.s):
            return ""
        char = self.s[self.i]
        if char == "{":
            return self._upto("}", "{")
        if char == "[":
            return self._upto("]", "[")
        if char == "\\":
            start = self.i
            self.i += 1
            while self.i < len(self.s) and self.s[self.i].isalpha():
                self.i += 1
            return self.s[start:self.i]
        self.i += 1
        return char

    def _upto_opt(self) -> str:
        """An optional [...] argument, "" where there is none."""
        save = self.i
        while self.i < len(self.s) and self.s[self.i] in " \t":
            self.i += 1
        if self.i < len(self.s) and self.s[self.i] == "[":
            return self._upto("]", "[")
        self.i = save
        return ""

    def _upto(self, close: str, opening: str) -> str:
        """What the group at the cursor holds, without its outer signs; the
        cursor lands past it."""
        depth, start, at = 0, self.i + 1, self.i
        while at < len(self.s):
            char = self.s[at]
            if char == "\\":
                at += 2
                continue
            if char == opening:
                depth += 1
            elif char == close:
                depth -= 1
                if not depth:
                    self.i = at + 1
                    return self.s[start:at]
            at += 1
        self.i = len(self.s)
        return self.s[start:]

    def _raw_args(self) -> str:
        """Up to two arguments of a command nobody holds, as their source, so
        that the whole of it can stand as visible TeX."""
        out = ""
        for _ in range(2):
            save = self.i
            while self.i < len(self.s) and self.s[self.i] in " \t":
                self.i += 1
            if self.i >= len(self.s):
                self.i = save
                break
            char = self.s[self.i]
            if char == "{":
                out += "{" + self._upto("}", "{") + "}"
            elif char == "[":
                out += "[" + self._upto("]", "[") + "]"
            else:
                self.i = save
                break
        return out

    def _parsed(self, source: str) -> list[tuple]:
        """One group's source as nodes, on its own parser sharing the count
        of printed numbers, so that a nested table or script cannot mix with
        the outer one's."""
        return _Parser(source, self.unknown, self.numbers).sequence()

    def _worn(self, source: str) -> list[tuple]:
        """A font command's argument as nodes: the whole symbol where the
        tables hold one - \\mathrm{circlearrowright} is the arrow, not
        fourteen letters - and else the source parsed."""
        said = source.strip()
        if said in _MO:
            return [("mo", _MO[said])]
        if said in _MI:
            return [("mi", _MI[said])]
        if said in _NOMI:
            return [("nomi", _NOMI[said])]
        return self._parsed(source)

    def _text(self, source: str) -> str:
        """\\text{}'s content as XML: its math as <math> elements of its
        own, its escapes as the signs they print."""
        out: list[str] = []
        at, text = 0, ""
        signs = {"textbackslash": "\\", "slash": "/", "percent": "%",
                 "amp": "&", "textasciicircum": "^",
                 "textasciitilde": "~", "underscore": "_",
                 "textdollar": "$", "textquotedbl": '"'}
        letters = {"ae": "æ", "AE": "Æ", "oe": "œ", "OE": "Œ", "ss": "ß",
                   "o": "ø", "O": "Ø", "aa": "å", "AA": "Å",
                   "i": "ı", "j": "ȷ", "L": "Ł", "l": "ł"}
        while at < len(source):
            char = source[at]
            if char == "$":
                end = source.find("$", at + 1)
                if end < 0:
                    text += char
                    at += 1
                    continue
                if text:
                    out.append("<mtext>%s</mtext>" % _escape(text))
                    text = ""
                out.append(convert(source[at + 1:end], unknown=self.unknown))
                at = end + 1
                continue
            if char == "\\":
                word = re.match(r"\\([A-Za-z]+)", source[at:])
                if word:
                    name = word[1]
                    if name in signs:
                        text += signs[name]
                    elif name in ("ldots", "dots"):
                        text += "…"
                    elif name == "cdots":
                        text += "⋯"
                    elif name in letters:
                        text += letters[name]
                    elif name == "textquotedblleft":
                        text += "“"
                    elif name == "textquotedblright":
                        text += "”"
                    elif name == "guillemotleft":
                        text += "«"
                    elif name == "guillemotright":
                        text += "»"
                    elif name == "quoteleft":
                        text += "‘"
                    elif name == "quoteright":
                        text += "’"
                    else:
                        text += "\\" + name
                    at += word.end()
                    continue
                nxt = source[at + 1:at + 2]
                text += nxt
                at += 2 if nxt else 1
                continue
            if source[at:at + 3] == "---":
                text += "—"
                at += 3
                continue
            if source[at:at + 2] == "--":
                text += "–"
                at += 2
                continue
            if source[at:at + 2] == "``":
                text += "“"
                at += 2
                continue
            if source[at:at + 2] == "''":
                text += "”"
                at += 2
                continue
            text += char
            at += 1
        if text:
            out.append("<mtext>%s</mtext>" % _escape(text))
        return " ".join(part for part in out if part)

    # -- scripts

    def _script(self, out: list[tuple], kind: str) -> None:
        """A ^ or _: what follows it is raised or lowered beside, under or
        over what stands before, as the thing before decides."""
        self.i += 1
        script = self._script_target()
        base = out.pop() if out else ("mrow", [])
        head = base[0]
        if head == "msubsup":
            slots = [base[1], base[2], base[3]]
            slots[1 if kind == "_" else 2] = script
            out.append(("msubsup", *slots))
            return
        if head == "msub" and kind == "^":
            out.append(("msubsup", base[1], base[2], script))
            return
        if head == "msup" and kind == "_":
            out.append(("msubsup", base[1], script, base[2]))
            return
        if head == "munderover":
            slots = [base[1], base[2], base[3]]
            slots[1 if kind == "_" else 2] = script
            out.append(("munderover", *slots))
            return
        if head == "munder" and kind == "^":
            out.append(("munderover", base[1], base[2], script))
            return
        if head == "mover" and kind == "_":
            out.append(("munderover", base[1], script, base[2]))
            return
        if head == "big" and not base[2]:
            out.append(("munder" if kind == "_" else "mover",
                        ("big", base[1], False), script))
            return
        if head == "func" and base[2]:
            out.append(("munder" if kind == "_" else "mover",
                        ("func", base[1], True), script))
            return
        out.append(("msub", base, script) if kind == "_"
                   else ("msup", base, script))

    def _script_target(self) -> tuple:
        """One script's content: a group, one command, or one character."""
        while self.i < len(self.s) and self.s[self.i] in " \t":
            self.i += 1
        if self.i >= len(self.s):
            return ("mrow", [])
        char = self.s[self.i]
        if char == "{":
            self.i += 1
            inner = self.sequence("}")
            if self.i < len(self.s) and self.s[self.i] == "}":
                self.i += 1
            return ("group", inner)
        if char == "\\":
            start = self.i
            self.i += 1
            while self.i < len(self.s) and self.s[self.i].isalpha():
                self.i += 1
            name = self.s[start + 1:self.i]
            if not name:
                self.i += 1
                return ("mo", "\\")
            node = self._macro(name, [], start)
            if node is None or not node:
                return ("mrow", [])
            return node
        self.i += 1
        said = self._character(char)
        if said is None or not said:
            return ("mrow", [])
        return said


# --- the renderer -----------------------------------------------------------

_ALIGNMENTS = {"rl": ["right", "left"], "left": ["left"],
               "right": ["right"], "center": ["center"]}


_COL_ALIGN = {"l": "left", "c": "center", "r": "right"}


def column_alignments(spec: str) -> list[str]:
    """What an array or tabular column spec says of each column: l, c and r,
    with ``*N{...}`` expanded ``N`` times and ``@{...}`` skipped."""
    out: list[str] = []
    at = 0
    while at < len(spec):
        char = spec[at]
        if char in _COL_ALIGN:
            out.append(_COL_ALIGN[char])
            at += 1
        elif char == "*":
            said = re.match(r"\*\{?(\d+)\}?\{([^{}]*)\}", spec[at:])
            if not said:
                at += 1
                continue
            out.extend(column_alignments(said[2]) * int(said[1]))
            at += said.end()
        elif char == "@":
            at += 1
            while at < len(spec) and spec[at] in " \t":
                at += 1
            if at < len(spec) and spec[at] == "{":
                depth = 0
                while at < len(spec):
                    if spec[at] == "\\":
                        at += 2
                        continue
                    if spec[at] == "{":
                        depth += 1
                    elif spec[at] == "}":
                        depth -= 1
                        if not depth:
                            at += 1
                            break
                    at += 1
        else:
            at += 1
    return out


def _columns(align, count: int) -> list[str]:
    """How each of ``count`` columns is aligned, given what the environment
    says - or, for an array's, the columns themselves."""
    if isinstance(align, list):
        return (align * (count // len(align) + 1))[:count] if align else \
            ["center"] * count
    if count <= 0:
        return []
    if align == "multline":
        if count == 1:
            return ["center"]
        return ["left"] + ["center"] * (count - 2) + ["right"]
    base = _ALIGNMENTS.get(align, [])
    if not base:
        return ["center"] * count
    if len(base) >= count:
        return base[:count]
    return (base * (count // len(base) + 1))[:count]


def _render(nodes, font: str = "") -> str:
    """One group's nodes - a list of them, or the single node a script or an
    accent holds - as MathML."""
    if isinstance(nodes, tuple):
        nodes = [nodes]
    out = []
    for node in nodes:
        piece = _one(node, font)
        if piece:
            out.append(piece)
    if not out:
        return ""
    if len(out) == 1:
        return out[0]
    attrs = ' mathvariant="%s"' % font if font and font != "normal" else ""
    return "<mrow%s>%s</mrow>" % (attrs, "".join(out))


def _kid(nodes: Sequence[tuple], font: str = "") -> str:
    """One child of an element that must have one: nothing stands for an
    empty group."""
    return _render(nodes, font) or "<mrow/>"


def _fontattr(font: str) -> str:
    return ' mathvariant="%s"' % font if font and font != "normal" else ""


def _one(node: tuple, font: str) -> str:
    kind = node[0]
    if kind == "group":
        return _render(node[1], font)
    if kind == "mi":
        return "<mi%s>%s</mi>" % (_fontattr(font), _escape(node[1]))
    if kind == "nomi":
        return '<mi mathvariant="normal">%s</mi>' % _escape(node[1])
    if kind == "mn":
        return "<mn>%s</mn>" % node[1]
    if kind in ("mo", "open", "close"):
        return "<mo>%s</mo>" % _escape(node[1])
    if kind == "func":
        return '<mi mathvariant="normal">%s</mi>' % _escape(node[1])
    if kind == "big":
        return "<mo>%s</mo>" % node[1]
    if kind == "mspace":
        return '<mspace width="%s"/>' % node[1]
    if kind == "raw":
        return node[1]
    if kind == "mt":
        return "<mtext>%s</mtext>" % _escape(node[1])
    if kind == "mphantom":
        return "<mphantom>%s</mphantom>" % _kid(node[1], font)
    if kind == "menclose":
        return '<menclose notation="%s">%s</menclose>' % (
            node[1], _kid(node[2], font))
    if kind == "font":
        return _render(node[2], node[1])
    if kind == "fence":
        left_edge = "<mo>%s</mo>" % _escape(node[1]) if node[1] else ""
        right_edge = "<mo>%s</mo>" % _escape(node[2]) if node[2] else ""
        return "<mrow>%s%s%s</mrow>" % (left_edge, _kid(node[3], font),
                                        right_edge)
    if kind == "mfrac":
        thick = ' linethickness="%s"' % node[3] if node[3] else ""
        return "<mfrac%s>%s%s</mfrac>" % (
            thick, _kid(node[1], font), _kid(node[2], font))
    if kind == "binom":
        return ('<mrow><mo>(</mo><mfrac linethickness="0">%s%s</mfrac>'
                "<mo>)</mo></mrow>") % (_kid(node[1], font),
                                        _kid(node[2], font))
    if kind == "msqrt":
        if node[2]:
            return "<mroot>%s%s</mroot>" % (_kid(node[2], font),
                                            _kid(node[1], font))
        return "<msqrt>%s</msqrt>" % _kid(node[1], font)
    if kind in ("msup", "msub"):
        return "<%s>%s%s</%s>" % (kind, _kid(node[1], font),
                                  _kid(node[2], font), kind)
    if kind == "msubsup":
        return "<msubsup>%s%s%s</msubsup>" % (
            _kid(node[1], font), _kid(node[2], font),
            _kid(node[3], font))
    if kind in ("munder", "mover"):
        return "<%s>%s%s</%s>" % (kind, _kid(node[1], font),
                                  _kid(node[2], font), kind)
    if kind == "munderover":
        return "<munderover>%s%s%s</munderover>" % (
            _kid(node[1], font), _kid(node[2], font),
            _kid(node[3], font))
    if kind == "mtable":
        return _table(node, font)
    return "<mrow/>"


def _table(node: tuple, font: str) -> str:
    _, cells, align, left, right, numbered = node
    widest = max((len(row) for row in cells), default=0)
    specs = _columns(align, widest)
    tagged = any(numbers for numbers in numbered)
    rows = []
    for at, row in enumerate(cells):
        drawn = [_render(cell, font) for cell in row]
        numbers = numbered[at] if at < len(numbered) else []
        body = ""
        for col in range(widest):
            said = (' columnalign="%s"' % specs[col]
                    if col < len(specs) and specs[col] != "center" else "")
            piece = drawn[col] if col < len(drawn) else ""
            body += "<mtd%s>%s</mtd>" % (said, piece)
        if tagged:
            said = " ".join("(%s)" % number for number in numbers)
            body += '<mtd columnalign="right"><mtext>%s</mtext></mtd>' % \
                _escape(said)
        mark = ' id="%s"' % anchor(numbers[0]) if numbers else ""
        rows.append("<mtr%s>%s</mtr>" % (mark, body))
    inner = "<mtable>%s</mtable>" % "".join(rows)
    west = "<mo>%s</mo>" % _escape(left) if left else ""
    east = "<mo>%s</mo>" % _escape(right) if right else ""
    return "<mrow>%s%s%s</mrow>" % (west, inner, east) if west or east \
        else inner


# --- the turn ----------------------------------------------------------------

def convert(source: str, *, display: bool = False,
            unknown: Callable[[str], None] | None = None,
            tags: list | None = None) -> str:
    """One formula's LaTeX source as a ``<math>`` element: its MathML tree,
    and the TeX inside an annotation, as arXiv's HTML papers carry theirs.
    ``display`` is for a formula of its own on its line. ``unknown`` hears of
    every command the tables do not hold; ``tags``, given a list, receives
    the numbers printed on the lines of the tables within, one list per
    line, where :func:`anchor` turns the first of each into the line's id."""
    parser = _Parser(source, unknown)
    rendered = _render(parser.sequence())
    if tags is not None:
        tags.extend(parser.numbers)
    if not rendered:
        rendered = "<mrow/>"
    annotation = ('<annotation encoding="application/x-tex">%s</annotation>'
                 % _escape(source.strip()))
    block = ' display="block"' if display else ""
    # The annotation stands inside a semantics, as the specification and
    # arXiv's papers have it: a reader that knows neither still shows the
    # tree, and one that reads the TeX finds it where it is told to look.
    return '<math xmlns="http://www.w3.org/1998/Math/MathML"%s>' \
           '<semantics>%s%s</semantics></math>' % (block, rendered, annotation)


# --- domain lowering for HTML5 / EPUB 3 XHTML and MathML Core ----------------

_SI_PREFIXES = {
    "quecto": "q", "ronto": "r", "yocto": "y", "zepto": "z", "atto": "a",
    "femto": "f", "pico": "p", "nano": "n", "micro": "µ", "milli": "m",
    "centi": "c", "deci": "d", "deca": "da", "deka": "da", "hecto": "h",
    "kilo": "k", "mega": "M", "giga": "G", "tera": "T", "peta": "P",
    "exa": "E", "zetta": "Z", "yotta": "Y", "ronna": "R", "quetta": "Q",
    "kibi": "Ki", "mebi": "Mi", "gibi": "Gi", "tebi": "Ti",
}

_SI_UNITS = {
    "meter": "m", "metre": "m", "m": "m",
    "gram": "g", "g": "g", "kilogram": "kg", "kg": "kg",
    "second": "s", "s": "s", "minute": "min", "hour": "h", "day": "d",
    "ampere": "A", "A": "A", "kelvin": "K", "K": "K",
    "mole": "mol", "mol": "mol", "candela": "cd", "cd": "cd",
    "hertz": "Hz", "Hz": "Hz", "newton": "N", "N": "N",
    "pascal": "Pa", "Pa": "Pa", "joule": "J", "J": "J",
    "watt": "W", "W": "W", "coulomb": "C", "C": "C",
    "volt": "V", "V": "V", "farad": "F", "F": "F",
    "ohm": "Ω", "siemens": "S", "weber": "Wb", "tesla": "T", "T": "T",
    "henry": "H", "H": "H", "celsius": "°C", "degreeCelsius": "°C",
    "lumen": "lm", "lux": "lx", "becquerel": "Bq", "gray": "Gy",
    "sievert": "Sv", "katal": "kat",
    "liter": "L", "litre": "L", "l": "L", "L": "L",
    "bar": "bar", "tonne": "t", "dalton": "Da",
    "electronvolt": "eV", "eV": "eV", "angstrom": "Å", "AA": "Å",
    "radian": "rad", "steradian": "sr", "degree": "°",
    "arcminute": "′", "arcsecond": "″", "percent": "%",
    "bel": "B", "decibel": "dB", "dB": "dB", "neper": "Np",
    "bit": "bit", "byte": "B", "barn": "b", "hectare": "ha",
    "mm": "mm", "cm": "cm", "km": "km", "nm": "nm", "um": "µm",
    "mg": "mg", "ug": "µg", "ms": "ms", "us": "µs", "ns": "ns",
    "kHz": "kHz", "MHz": "MHz", "GHz": "GHz", "kPa": "kPa", "MPa": "MPa",
    "kJ": "kJ", "MJ": "MJ", "kW": "kW", "MW": "MW", "mV": "mV", "kV": "kV",
    "mA": "mA", "uA": "µA", "mL": "mL", "uL": "µL", "MeV": "MeV", "GeV": "GeV",
}

_CHEM_ARROWS = (
    ("<=>", "⇌"), ("<=>>", "⇌"), ("<<=>", "⇌"), ("<->", "↔"),
    ("->", "→"), ("<-", "←"), ("^", "↑"), ("v", "↓"),
)


def _split_si_number(raw: str) -> tuple[str, str]:
    """Split a siunitx numeric string like ``1.2e-5`` into (mantissa, exp)."""
    text = raw.strip().replace(",", ".")
    match = re.fullmatch(r"([+-]?\d*(?:\.\d+)?)\s*[eE]\s*([+-]?\d+)", text)
    if match:
        return match[1].replace("-", "−"), match[2].replace("-", "−")
    return text.replace("-", "−"), ""


def si_num_html(raw: str) -> str:
    """Render a siunitx ``\\num{...}`` value as valid XHTML."""
    mantissa, exp = _split_si_number(raw)
    if exp:
        lead = (_escape(mantissa) + "&#8239;×&#8239;") if mantissa else ""
        return "%s10<sup>%s</sup>" % (lead, _escape(exp))
    return _escape(mantissa)


def _si_num_mathml(raw: str) -> str:
    mantissa, exp = _split_si_number(raw)
    if exp:
        lead = ("<mn>%s</mn><mo>×</mo>" % _escape(mantissa)) if mantissa else ""
        return "<mrow>%s<msup><mn>10</mn><mn>%s</mn></msup></mrow>" % (
            lead, _escape(exp))
    return "<mn>%s</mn>" % _escape(mantissa)


def _si_unit_tokens(spec: str) -> list[tuple[str, str]]:
    """Parse a siunitx unit spec into ``(kind, value)`` tokens:
    ``text``, ``op``, ``sup``."""
    tokens: list[tuple[str, str]] = []
    at, n = 0, len(spec)
    pending_exp = ""

    def emit_unit(sym: str) -> None:
        nonlocal pending_exp
        tokens.append(("text", sym))
        if pending_exp:
            tokens.append(("sup", pending_exp.replace("-", "−")))
            pending_exp = ""

    while at < n:
        ch = spec[at]
        if ch in " \t\n":
            at += 1
            continue
        if ch == "\\":
            hit = re.match(r"\\([A-Za-z]+)", spec[at:])
            if not hit:
                at += 2
                continue
            name = hit[1]
            at += hit.end()
            if name == "per":
                tokens.append(("op", "/"))
            elif name == "squared":
                tokens.append(("sup", "2"))
            elif name == "cubed":
                tokens.append(("sup", "3"))
            elif name in ("tothe", "raiseto"):
                arg, at = _braced_arg(spec, at)
                if name == "tothe":
                    tokens.append(("sup", arg.replace("-", "−")))
                else:
                    pending_exp = arg
            elif name == "square":
                pending_exp = "2"
            elif name == "cubic":
                pending_exp = "3"
            elif name in _SI_PREFIXES:
                tokens.append(("prefix", _SI_PREFIXES[name]))
            elif name in _SI_UNITS:
                emit_unit(_SI_UNITS[name])
            else:
                emit_unit(name)
            continue
        if ch == ".":
            tokens.append(("op", "·"))
            at += 1
            continue
        if ch == "^":
            at += 1
            if at < n and spec[at] == "{":
                arg, at = _braced_arg(spec, at)
            else:
                step = 2 if spec[at:at + 1] in "+-" else 1
                arg, at = spec[at:at + step], at + step
            tokens.append(("sup", arg.replace("-", "−")))
            continue
        if ch == "/":
            tokens.append(("op", "/"))
            at += 1
            continue
        run = re.match(r"[^\\.\s^/]+", spec[at:])
        if run:
            emit_unit(run[0])
            at += run.end()
        else:
            at += 1
    return tokens


def _braced_arg(text: str, at: int) -> tuple[str, int]:
    while at < len(text) and text[at] in " \t":
        at += 1
    if at >= len(text) or text[at] != "{":
        return "", at
    depth, start = 0, at + 1
    while at < len(text):
        if text[at] == "\\":
            at += 2
            continue
        if text[at] == "{":
            depth += 1
        elif text[at] == "}":
            depth -= 1
            if not depth:
                return text[start:at], at + 1
        at += 1
    return text[start:], len(text)


def si_unit_html(spec: str) -> str:
    """Render a siunitx ``\\unit{...}`` specification as valid XHTML."""
    out: list[str] = []
    for kind, val in _si_unit_tokens(spec):
        if kind == "sup":
            out.append("<sup>%s</sup>" % _escape(val))
        else:
            out.append(_escape(val))
    return "".join(out)


def _si_unit_mathml(spec: str) -> str:
    parts: list[str] = []
    tokens = _si_unit_tokens(spec)
    at = 0
    while at < len(tokens):
        kind, val = tokens[at]
        if kind == "prefix" and at + 1 < len(tokens) and tokens[at + 1][0] == "text":
            val = val + tokens[at + 1][1]
            kind = "text"
            at += 2
        else:
            at += 1
        if kind == "op":
            parts.append("<mo>%s</mo>" % _escape(val))
        elif kind == "sup":
            if parts:
                parts[-1] = "<msup>%s<mn>%s</mn></msup>" % (
                    parts[-1], _escape(val))
            else:
                parts.append("<mn>%s</mn>" % _escape(val))
        else:
            node = '<mi mathvariant="normal">%s</mi>' % _escape(val)
            if at < len(tokens) and tokens[at][0] == "sup":
                node = "<msup>%s<mn>%s</mn></msup>" % (
                    node, _escape(tokens[at][1]))
                at += 1
            parts.append(node)
    return "<mrow>%s</mrow>" % "".join(parts) if len(parts) != 1 else parts[0]


def si_qty_html(value: str, unit: str) -> str:
    """Render a siunitx ``\\qty{value}{unit}`` as valid XHTML with thin space."""
    return "%s&#8239;%s" % (si_num_html(value), si_unit_html(unit))


def _si_qty_mathml(value: str, unit: str) -> str:
    return '<mrow>%s<mspace width="0.167em"/>%s</mrow>' % (
        _si_num_mathml(value), _si_unit_mathml(unit))


def _si_ang_mathml(raw: str) -> str:
    parts = [p.strip() for p in raw.split(";")]
    marks = ("°", "′", "″")
    out = []
    for part, mark in zip(parts, marks, strict=False):
        if part:
            out.append("<mn>%s</mn><mo>%s</mo>" % (
                _escape(part.replace("-", "−")), mark))
    return "<mrow>%s</mrow>" % "".join(out) if out else "<mrow/>"


def _chem_tokens(expr: str) -> list[tuple[str, str]]:
    """Tokenize an ``mhchem`` ``\\ce{...}`` expression into ``(kind, value)``
    where kind is ``text``, ``sub``, ``sup``, ``op``, or ``space``."""
    tokens: list[tuple[str, str]] = []
    at, n = 0, len(expr)
    while at < n:
        ch = expr[at]
        if ch in " \t\n":
            while at < n and expr[at] in " \t\n":
                at += 1
            tokens.append(("space", " "))
            continue
        # Reaction arrows (longest match first).
        arrow = next((sym for src, sym in _CHEM_ARROWS[:6]
                      if expr.startswith(src, at)), None)
        if arrow is not None:
            src = next(s for s, sym in _CHEM_ARROWS[:6] if expr.startswith(s, at))
            tokens.append(("op", arrow))
            at += len(src)
            continue
        if ch == "*" and (at == 0 or expr[at - 1] in " \t" or expr[at:at + 2] == "*"):
            tokens.append(("op", "·"))
            at += 1
            continue
        if ch == "^":
            at += 1
            if at < n and expr[at] == "{":
                arg, at = _braced_arg(expr, at)
            else:
                m = re.match(r"[0-9]*[+-]|[+-]?[0-9]+|[A-Za-z0-9+-]+", expr[at:])
                arg = m[0] if m else ""
                at += len(arg)
            tokens.append(("sup", arg.replace("-", "−")))
            continue
        if ch == "_":
            at += 1
            if at < n and expr[at] == "{":
                arg, at = _braced_arg(expr, at)
            else:
                m = re.match(r"[A-Za-z0-9]+", expr[at:])
                arg = m[0] if m else ""
                at += len(arg)
            tokens.append(("sub", arg))
            continue
        # Standalone '+' or '-' between species is an operator; attached after
        # a formula (like H+ or Fe2+ or OH-) is a charge superscript.
        if ch in "+-":
            prev_space = not tokens or tokens[-1][0] in ("space", "op")
            next_space = at + 1 >= n or expr[at + 1] in " \t\n"
            if prev_space and next_space:
                tokens.append(("op", "−" if ch == "-" else "+"))
                at += 1
                continue
            if not prev_space and (next_space or expr[at + 1] in "),;"):
                tokens.append(("sup", "−" if ch == "-" else "+"))
                at += 1
                continue
            tokens.append(("op", "−" if ch == "-" else "+"))
            at += 1
            continue
        # Digits after an element letter or closing bracket are subscripts
        # (e.g. H2O, Ca(OH)2); leading digits are stoichiometric coefficients.
        if ch.isdigit():
            m = re.match(r"\d+(?:\.\d+)?", expr[at:])
            num = m[0] if m else ch
            at += len(num)
            if tokens and tokens[-1][0] == "text" and tokens[-1][1][-1:] not in "( [":
                # Check if followed immediately by + or - charge (e.g. Fe2+).
                if at < n and expr[at] in "+-" and (
                        at + 1 >= n or expr[at + 1] in " \t\n),;"):
                    charge = "−" if expr[at] == "-" else "+"
                    at += 1
                    tokens.append(("sup", num + charge))
                else:
                    tokens.append(("sub", num))
            else:
                tokens.append(("text", num))
            continue
        if ch in "{}":
            at += 1
            continue
        if ch == "\\":
            m = re.match(r"\\([A-Za-z]+)", expr[at:])
            if m:
                at += m.end()
                tokens.append(("text", _MI.get(m[1], _NOMI.get(m[1], m[1]))))
                continue
            at += 2
            continue
        # Element symbols or parenthesized groups / states.
        m = re.match(r"[A-Za-z]+|[()\[\],;.]", expr[at:])
        if m:
            tokens.append(("text", m[0]))
            at += m.end()
        else:
            tokens.append(("text", ch))
            at += 1
    return tokens


def mhchem_html(expr: str) -> str:
    """Render an ``mhchem`` ``\\ce{...}`` expression as valid XHTML."""
    out: list[str] = []
    for kind, val in _chem_tokens(expr):
        if kind == "sub":
            out.append("<sub>%s</sub>" % _escape(val))
        elif kind == "sup":
            out.append("<sup>%s</sup>" % _escape(val))
        elif kind == "op":
            out.append(" %s " % _escape(val) if val in "→←↔⇌" else _escape(val))
        else:
            out.append(_escape(val))
    return re.sub(r" {2,}", " ", "".join(out)).strip()


def _mhchem_mathml(expr: str) -> str:
    parts: list[str] = []
    for kind, val in _chem_tokens(expr):
        if kind == "space":
            parts.append('<mspace width="0.167em"/>')
        elif kind == "op":
            parts.append("<mo>%s</mo>" % _escape(val))
        elif kind == "sub":
            base = parts.pop() if parts else "<mrow/>"
            parts.append("<msub>%s<mn>%s</mn></msub>" % (base, _escape(val)))
        elif kind == "sup":
            base = parts.pop() if parts else "<mrow/>"
            parts.append("<msup>%s<mo>%s</mo></msup>" % (base, _escape(val)))
        else:
            if val.isdigit():
                parts.append("<mn>%s</mn>" % _escape(val))
            else:
                parts.append('<mi mathvariant="normal">%s</mi>' % _escape(val))
    return "<mrow>%s</mrow>" % "".join(parts) if parts else "<mrow/>"