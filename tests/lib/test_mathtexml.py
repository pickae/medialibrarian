r"""LaTeX mathematics as MathML - medialib.lib.mathtexml."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from medialib.lib import mathtexml

pytestmark = pytest.mark.pure

# A spread of what the transcription prompt asks a model to write, enough
# that every one of them comes out well-formed XML with its TeX inside.
CORPUS = [
    r"\frac{a}{b}", r"x^2 + y^2 = z^2", r"e^{i\pi} + 1 = 0",
    r"\sum_{i=1}^{n} i = \frac{n(n+1)}{2}",
    r"\int_0^\infty e^{-x}\,dx = 1", r"\sqrt[3]{x}",
    r"\left( \frac{a}{b} \right)",
    r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}",
    r"\begin{cases} x & \text{if } x>0 \\ 0 & \text{otherwise} \end{cases}",
    r"\begin{align*} a &= b + c \tag{12} \\ d &= e \tag{13} \end{align*}",
    r"\mathbb{R}^n", r"\vec{F} = m\vec{a}", r"\hat{x}", r"\bar{A}",
    r"\mathcal{L}", r"\boldsymbol{\alpha}", r"\mathrm{d}x",
    r"A \subseteq B \cup C", r"f: X \to Y", r"a \times b = c",
    r"\sin^2 x + \cos^2 x = 1", r"\lim_{x \to 0} \frac{\sin x}{x} = 1",
    r"\alpha + \beta + \gamma = \pi", r"\Gamma(n) = (n-1)!",
    r"\|v\|", r"\langle v, w \rangle", r"\{x \in S : P(x)\}",
    r"x_{1}, x^{2}, y_{i}^{j}", r"\binom{n}{k}",
    r"\underbrace{a + b}_{\text{sum}}", r"\overline{AB}", r"\dot{x}",
    r"\text{where } \$5 > \$3", r"50\%",
    r"\mathbf{v} \cdot \mathbf{w}", r"\nabla \times \vec{B}",
    r"P \iff Q", r"A \implies B", r"x \mapsto x^2",
    r"\begin{array}{lcr} 1 & 2 & 3 \\ 4 & 5 & 6 \end{array}",
    r"\xrightarrow[\lambda]{f} A", r"\boxed{X}", r"\cancel{y}",
    r"\phi: \mathbb{Z} \to \mathbb{Z}/n\mathbb{Z}",
    r"\partial_\mu F^{\mu\nu}", r"\dots \vdots \ddots",
    r"\deg(f)", r"\supp(f)", r"\lBrack a \rBrack", r"\mdlgwhtsquare",
    r"\symbfit{v}", r"u \not\subset v",
    r"\begin{gather*} a = b \\ c = d \end{gather*}",
    r"\begin{multline*} a + b \\ &= c \\ &= d \end{multline*}",
    r"E = \sum_{k=1}^{\infty} \frac{1}{k^2} = \frac{\pi^2}{6}",
    r"T_n = \frac{n(n+1)}{2} \quad \forall n \in \mathbb{N}",
    r"\left| \frac{a}{b} \right|", r"G \cong \mathbb{Z}_4",
    r"\mathbf{x} = \begin{pmatrix} x_1 \\ x_2 \end{pmatrix}",
    r"v(t) = v_0 + at - \tfrac{1}{2}gt^2",
]


class TestTheTurn:
    @pytest.mark.parametrize("source", CORPUS)
    def test_every_formula_comes_out_well_formed_with_its_tex(self, source):
        said = mathtexml.convert(source, display=True)
        assert said.startswith("<math")
        root = ET.fromstring(said)
        ns = "{http://www.w3.org/1998/Math/MathML}"
        # As arXiv's papers carry theirs: the TeX stands in an annotation
        # inside a semantics, where readers are told to look for it.
        annotation = root.find(ns + "semantics/" + ns + "annotation")
        assert annotation is not None
        assert annotation.get("encoding") == "application/x-tex"
        assert annotation.text and source.strip()[:20] in annotation.text

    @pytest.mark.parametrize("source", CORPUS)
    def test_nothing_falls_through_to_a_question_mark(self, source):
        assert "<mo>?</mo>" not in mathtexml.convert(source)

    def test_an_empty_formula_is_an_empty_row(self):
        assert mathtexml.convert("") == (
            '<math xmlns="http://www.w3.org/1998/Math/MathML"><semantics>'
            '<mrow/><annotation encoding="application/x-tex"></annotation>'
            '</semantics></math>')

    def test_the_annotation_stands_inside_a_semantics(self):
        said = mathtexml.convert("x=1")
        assert "<semantics>" in said and "</semantics></math>" in said
        assert said.index("<semantics>") < said.index("<annotation")

    def test_the_dots_and_the_slanted_relations(self):
        said = mathtexml.convert(r"a \dots b \coloneqq c \geqslant d")
        assert "…" in said and "≔" in said and "⩾" in said
        heard: list[str] = []
        mathtexml.convert(r"\dots \leqslant", unknown=heard.append)
        assert heard == []

    def test_the_sizing_words_say_nothing_and_skip(self):
        said = mathtexml.convert(r"\left| x \right| \bigm| y \Bigl( z")
        heard: list[str] = []
        mathtexml.convert(r"\left( x \right)", unknown=heard.append)
        assert heard == []
        assert "<mtext>" not in said.split("<annotation")[0]

    def test_the_operators_stand_upright(self):
        assert '<mi mathvariant="normal">dim</mi>' in \
            mathtexml.convert(r"\dim V")

    def test_the_settings_of_a_script_are_eaten(self):
        heard: list[str] = []
        mathtexml.convert(r"\scriptscriptstyle x", unknown=heard.append)
        assert heard == []

    def test_the_table_environments_are_named_for_callers(self):
        assert "smallmatrix" in mathtexml.TABLE_ENVS
        assert "cases" in mathtexml.TABLE_ENVS

    def test_the_over_and_the_spaces_of_a_kernel(self):
        assert "<mo>/</mo>" in mathtexml.convert(r"a \over b")
        assert "<mo>∘</mo>" in mathtexml.convert(r"\o x")
        assert "<mi>i</mi>" in mathtexml.convert(r"\i^2 = -1")
        heard: list[str] = []
        mathtexml.convert(r"x \enskip y \enspace z", unknown=heard.append)
        assert heard == []

    def test_display_says_so_and_inline_does_not(self):
        assert mathtexml.convert("x=1", display=True).startswith(
            '<math xmlns="http://www.w3.org/1998/Math/MathML" '
            'display="block">')
        assert mathtexml.convert("x=1").startswith(
            '<math xmlns="http://www.w3.org/1998/Math/MathML">')

    def test_the_unknown_are_counted_and_stand_as_their_source(self):
        heard: list[str] = []
        said = mathtexml.convert(r"\nonexistentcmd{5}{x}", unknown=heard.append)
        assert heard == ["\\nonexistentcmd"]
        assert "<mtext>\\nonexistentcmd{5}{x}</mtext>" in said

    def test_domain_package_macros_lower_to_mathml(self):
        heard: list[str] = []
        chem = mathtexml.convert(r"\ce{H2O + CO2 -> H2CO3}",
                                 unknown=heard.append)
        assert "<msub>" in chem and "→" in chem
        si = mathtexml.convert(r"\qty{9.81}{\m\per\s\squared}",
                               unknown=heard.append)
        assert "<mn>9.81</mn>" in si and "<msup>" in si
        bra = mathtexml.convert(r"\bra{\psi}\ket{\phi}", unknown=heard.append)
        assert "⟨" in bra and "⟩" in bra
        canc = mathtexml.convert(r"\cancelto{0}{x}", unknown=heard.append)
        assert "updiagonalstrike" in canc
        assert heard == []


class TestTheShapes:
    def test_a_fraction_is_a_fraction(self):
        said = mathtexml.convert(r"\frac{a}{b}")
        assert "<mfrac>" in said and "<mi>a</mi>" in said

    def test_a_root_without_a_degree_and_with_one(self):
        assert "<msqrt>" in mathtexml.convert(r"\sqrt{x}")
        assert "<mroot>" in mathtexml.convert(r"\sqrt[3]{x}")

    def test_scripts_beside_and_under(self):
        assert "<msup><mi>x</mi><mn>2</mn></msup>" in \
            mathtexml.convert("x^2")
        both = mathtexml.convert("y_i^j")
        assert "<msubsup>" in both
        assert both.index("<mi>i</mi>") < both.index("<mi>j</mi>")
        turned = mathtexml.convert("y^j_i")
        assert turned.index("<mi>i</mi>") < turned.index("<mi>j</mi>")

    def test_a_sum_wears_its_limits_under_and_over(self):
        said = mathtexml.convert(r"\sum_{i=1}^{n} i")
        assert "<munderover>" in said and "<mo>∑</mo>" in said

    def test_an_integral_keeps_its_limits_beside(self):
        said = mathtexml.convert(r"\int_0^1 f")
        assert "<msubsup>" in said and "<mo>∫</mo>" in said

    def test_a_limit_takes_its_under(self):
        assert "<munder>" in mathtexml.convert(r"\lim_{x \to 0} f(x)")

    def test_a_matrix_is_a_table_between_fences(self):
        said = mathtexml.convert(
            r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}")
        assert "<mo>(</mo>" in said and "<mo>)</mo>" in said
        assert said.count("<mtr>") == 2 and said.count("<mtd>") == 4

    def test_cases_keep_their_brace(self):
        said = mathtexml.convert(
            r"\begin{cases} x & \text{if } x>0 \end{cases}")
        assert "<mo>{</mo>" in said and "<mtable>" in said

    def test_an_align_numbers_each_line_and_ids_them(self):
        tags: list = []
        said = mathtexml.convert(
            r"\begin{align*} a &= b \tag{12} \\ c &= d \tag{13}"
            r"\end{align*}", display=True, tags=tags)
        assert tags == [["12"], ["13"]]
        assert 'id="eq-12"' in said and 'id="eq-13"' in said
        assert "(12)" in said and "(13)" in said
        ET.fromstring(said)

    def test_a_single_number_stands_in_its_column(self):
        tags: list = []
        said = mathtexml.convert(
            r"\begin{equation*} E = mc^2 \tag{7} \end{equation*}",
            display=True, tags=tags)
        assert tags == [["7"]]
        assert 'id="eq-7"' in said
        assert said.count("<mtd") == 2

    def test_a_label_in_a_formula_is_none_of_its_business(self):
        said = mathtexml.convert(r"x = y \label{eq:3}")
        assert "\\label" not in said.split("<annotation")[0]
        ET.fromstring(said)

    def test_left_and_right_hold_what_is_between(self):
        said = mathtexml.convert(r"\left( a + b \right)")
        assert said.index("<mo>(</mo>") < said.index("<mi>a</mi>")
        assert said.index("<mi>b</mi>") < said.index("<mo>)</mo>")

    def test_text_wears_as_text_and_its_math_as_math(self):
        said = mathtexml.convert(r"\text{where $n$ counts}")
        assert "<mtext>where </mtext>" in said
        assert "<mi>n</mi>" in said
        assert "<mtext> counts</mtext>" in said

    def test_accents_go_over_a_letter_as_one_mark(self):
        assert "\u20d7" in mathtexml.convert(r"\vec{v}")
        assert "\u0302" in mathtexml.convert(r"\hat{x}")

    def test_blackboard_bold_replaces_the_letters(self):
        assert "ℝ" in mathtexml.convert(r"\mathbb{R}")

    def test_a_font_asks_of_its_children(self):
        assert 'mathvariant="bold"' in mathtexml.convert(r"\mathbf{x}")

    def test_spaces_are_spaces(self):
        assert '<mspace width="1em"/>' in mathtexml.convert(r"a \quad b")

    def test_a_struck_relation_strikes(self):
        assert "\u0338" in mathtexml.convert(r"a \not= b")

    def test_ensuremath_leaves_nothing_empty(self):
        said = mathtexml.convert(
            r"\ensuremath{\ensuremath{\mathrm{circlearrowright}}}")
        assert "\u21bb" in said
        assert "<mtext>" not in said.split("<annotation")[0]

    def test_a_font_wears_a_whole_symbol_not_fourteen_letters(self):
        said = mathtexml.convert(r"\mathrm{circlearrowright}")
        assert "<mo>\u21bb</mo>" in said
        assert "<mi>c</mi>" not in said

    def test_an_operator_name_is_upright_and_can_take_its_limits(self):
        assert '<mi mathvariant="normal">vol</mi>' in \
            mathtexml.convert(r"\operatorname{vol}(x)")
        assert "<munder>" in mathtexml.convert(r"\operatorname*{diag}_{N} x")

    def test_the_circled_operators(self):
        assert "⊚" in mathtexml.convert(r"\circledcirc")
        assert "⊛" in mathtexml.convert(r"\circledast")

    def test_an_overlap_stands_as_its_content(self):
        heard: list[str] = []
        said = mathtexml.convert(r"\rlap{+}x", unknown=heard.append)
        assert heard == []
        assert "<mo>+</mo>" in said and "<mtext>" not in said

    def test_symbf_is_bold(self):
        assert 'mathvariant="bold"' in mathtexml.convert(r"\symbf{x}")

    def test_a_footnote_on_a_formula_keeps_its_words(self):
        said = mathtexml.convert(r"x \footnote{See below} y")
        assert "<mtext>†See below</mtext>" in said

    def test_the_double_accent(self):
        assert "\u030b" in mathtexml.convert(r"\d{o}")

    def test_a_phantom_of_either_kind_is_phantom(self):
        assert "<mphantom>" in mathtexml.convert(r"\vphantom{x}")
        assert "<mphantom>" in mathtexml.convert(r"\hphantom{xy}")


class TestSplitRows:
    def test_rows_and_cells(self):
        assert mathtexml.split_rows("a & b \\\\ c & d") == \
            [["a ", " b "], [" c ", " d"]]

    def test_a_nested_environment_is_one_cell(self):
        rows = mathtexml.split_rows(
            r"a & \begin{aligned} p \\ q \end{aligned} \\ c & d")
        assert len(rows) == 2
        assert r"\begin{aligned}" in rows[0][1]

    def test_an_escaped_sign_is_no_separator(self):
        assert mathtexml.split_rows(r"a \& b \\ c") == [[r"a \& b "],
                                                        [" c"]]

    def test_the_break_at_the_end_is_eaten(self):
        assert mathtexml.split_rows("a \\\\ ") == [["a "]]

    def test_forced_breaks_too(self):
        assert len(mathtexml.split_rows("a \\* b")) == 2


class TestTheAnchor:
    def test_a_number_becomes_an_id_that_can_be(self):
        assert mathtexml.anchor("12") == "eq-12"
        # An XML id holds no apostrophe or bracket, so none gets in.
        assert mathtexml.anchor("a'b.2") == "eq-ab.2"
        assert mathtexml.anchor("") == "eq-x"
        assert mathtexml.anchor("3 (iv)") == "eq-3iv"


class TestColumnAlignments:
    def test_repeat_spec_expands_n_times(self):
        assert mathtexml.column_alignments("l*{3}{r}") == [
            "left", "right", "right", "right"]

    def test_at_expression_is_skipped_without_hanging(self):
        assert mathtexml.column_alignments(r"l@{ }c@{\extracolsep{\fill}}r") == [
            "left", "center", "right"]