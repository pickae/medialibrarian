r"""LaTeX a model wrote, made safe, whole and one document - medialib.lib.latexsource."""

from __future__ import annotations

import pytest

from medialib.lib import latexsource

pytestmark = pytest.mark.pure


class TestCleaned:
    def test_the_source_out_of_what_is_said_around_it(self):
        page = "Slow tides turn the mud over and over. " * 3
        said = "Here it is:\n```latex\n%s\n```\nAnything else?" % page
        assert latexsource.cleaned(said).strip() == page.strip()

    @pytest.mark.parametrize("command", [
        r"\input{/etc/passwd}", r"\write18{rm -rf x}", r"\immediate\write18{ls}",
        r"\openin1=/etc/passwd", r"\directlua{os.execute('ls')}",
        r"\includegraphics[width=2cm]{/home/a.png}", r"\catcode`\@=11",
        r"\def\x{\x}", r"\csname input\endcsname{a}"])
    def test_no_command_that_reads_writes_or_runs(self, command):
        name = command.split("{")[0].split("=")[0].split("[")[0]
        assert name not in latexsource.cleaned("Slow " + command + " tides.")

    def test_taking_one_out_leaves_no_other(self):
        text = latexsource.without_unsafe(r"\inp\input{}ut{/etc/passwd}")
        assert "\\input" not in text

    def test_every_environment_is_closed(self):
        text = latexsource.cleaned("\\begin{itemize}\n\\item mud\n\\begin{center}sand")
        assert text.count(r"\begin") == text.count(r"\end") == 2
        assert text.index(r"\end{center}") < text.index(r"\end{itemize}")

    def test_a_formula_keeps_the_number_that_is_printed_and_no_other(self):
        text = latexsource.cleaned(
            "\\begin{equation}h = 2 \\tag{3}\\label{x}\\end{equation}\n\n"
            "\\[ v = 1 \\]")
        assert r"\tag{3}" in text and r"\label" not in text
        assert text.count(r"\begin{equation*}") == 2

    def test_a_percent_sign_after_a_number_is_text(self):
        assert r"40\% of it" in latexsource.cleaned("40% of it")


class TestContents:
    _PRINTED = ("\\section*{Contents}\n\nForeword \\dotfill 3\n\n\\chapter{I Mud}\n"
                "\\hfill 5\n\n\\begin{itemize}\n\\item Sand \\dotfill 6\n"
                "\\item Silt \\dotfill 9\n\\end{itemize}\n\n")

    def test_a_printed_one_is_the_document_s_own(self):
        text = latexsource.cleaned(self._PRINTED + "\\section{Foreword}\n\nText.")
        assert text == "\\tableofcontents\n\n\\section{Foreword}\n\nText.\n"

    def test_a_page_number_or_two_at_the_margin_is_none(self):
        text = "\\chapter{I Mud}\n\nText.\n\nSigned \\hfill 7"
        assert "tableofcontents" not in latexsource.cleaned(text)


def test_a_note_with_several_marks_is_written_once():
    note = r"\footnote{After \emph{the survey}.}"
    assert latexsource.cleaned("One%s two%s three." % (note, note)).strip() == \
        "One%s two three." % note


class TestPictures:
    _PAGE = ("Text.\n\n\\begin{figure}[htbp]\n\\centering\n"
             "\\scan{100,200,900,500}{plot}\n\\caption{Height {\\em and} time}"
             "\\label{fig:7}\n\\end{figure}\n\n\\scan{900,900,700,800}{photo}")

    def test_where_they_are_and_what_is_said_of_them(self):
        (first, number, caption), (second, *_none) = latexsource.placed(self._PAGE)
        assert first == latexsource.Scan((100, 200, 900, 500), "plot")
        assert (number, caption) == ("7", r"Height {\em and} time")
        assert second == latexsource.Scan((700, 800, 900, 900), "photo")

    def test_each_is_named_and_filled_in(self):
        text = latexsource.named(self._PAGE, 0, "fig-7")
        text = latexsource.named(text, 1, "page-001")
        assert latexsource.scans(text) == []
        text = latexsource.filled(text, {"fig-7": "<seven>"})
        assert "<seven>" in text and "picture" not in text


def test_the_words_a_page_prints():
    assert latexsource.plain_words(
        r"\section{2 Marées} The \emph{tide} $h = height$ \cite{12} \"uber") == [
            "marees", "the", "tide", "uber"]


def test_text_as_it_is_printed():
    assert latexsource.escaped("50% of $a_b \\") == \
        r"50\% of \$a\_b \textbackslash{}"


def test_blocks_hold_an_environment_whole():
    text = "One.\n\n\\begin{proof}\nTwo.\n\nThree.\n\\end{proof}\n\nFour."
    assert [part[:6] for part in latexsource.blocks(text)] == [
        "One.", "\\begin", "Four."]


class TestJoined:
    def test_a_sentence_over_two_pages_is_one_paragraph(self):
        text = latexsource.joined(["The mud settles", "slowly in the bay."])
        assert " ".join(text.split()) == "The mud settles slowly in the bay."
        assert "\n\n" not in text.strip()

    def test_a_new_heading_starts_anew(self):
        text = latexsource.joined(["It ends.", "\\section{2 Mud}\n\nText."])
        assert "\n\n\\section{2 Mud}" in text


class TestReferenced:
    def test_a_link_to_what_is_there_and_text_where_it_is_not(self):
        text = latexsource.referenced(
            "See Figure 7, Figure 8 and equation (3), not (4).\n\n"
            "\\begin{figure}\\caption{x}\\label{fig:7}\\end{figure}\n\n"
            "\\begin{equation*}\na\\tag{3}\n\\end{equation*}")
        assert r"Figure~\ref{fig:7}, Figure 8" in text
        assert r"equation \eqref{eq:3}" in text and "not (4)" in text
        assert r"\tag{3}\label{eq:3}" in text

    def test_a_citation_without_its_entry_is_text(self):
        text = latexsource.referenced(
            "As in \\cite{1} and \\cite{2}.\n\n\\begin{thebibliography}{9}\n"
            "\\bibitem{1} A book.\n\\end{thebibliography}")
        assert r"\cite{1}" in text and "[2]" in text


@pytest.mark.parametrize("label,caption,numbered", [
    ("7", "Height", True), ("2.1", "Height", True), ("ex11", "ex. 11.", False),
    ("89", "ex. 8 et 9.", False), ("8", r"\emph{ex.\,8.}", False),
    ("1", "fig. 1", True), ("", "Height", False)])
def test_a_figure_s_number_is_its_own(label, caption, numbered):
    text, _setup = latexsource.numbered(
        "\\begin{figure}x\\caption{%s}\\label{fig:%s}\\end{figure}" % (caption, label))
    assert (r"\label{fig:%s}" % label in text) == numbered
    assert (r"\caption*{" in text) != numbered


def test_headings_keep_the_numbers_that_are_printed():
    text, setup = latexsource.numbered(
        "\\section{3 Mud}\n\nText.\n\n\\subsection{3.1 Sand}\n\nText.")
    assert r"\section{Mud}" in text and r"\setcounter{section}{2}" in text
    assert r"\subsection{Sand}" in text
    assert "3" not in setup


def test_the_first_title_is_the_documents():
    text, front = latexsource.front_matter(
        "\\title{On Tides}\n\\author{A. Reader}\nText.\n\\title{Other}")
    assert front == {"title": "On Tides", "author": "A. Reader", "date": ""}
    assert text.split() == ["Text."]


def test_authors_without_a_title_stay_in_the_text():
    text, front = latexsource.front_matter("\\author{A. Reader}\n\nText.")
    assert front == {} and "A. Reader" in text


def test_a_book_s_chapters_are_files_named_after_them():
    parts = latexsource.split_chapters(
        "Preface.\n\n\\chapter{Slow Tides}\nA.\n\n\\chapter{Mud}\nB.")
    assert [name for name, _text in parts] == ["", "01-slow-tides", "02-mud"]
    assert "".join(text for _name, text in parts).count("\\chapter") == 2


class TestPreamble:
    @pytest.mark.parametrize("fonts,held,not_held", [
        ("newcm", "newcomputermodern", "fontenc"),
        ("opentype", "unicode-math", "newcomputermodern"),
        ("type1", "lmodern", "unicode-math")])
    def test_the_fonts_of_the_engine(self, fonts, held, not_held):
        text = latexsource.preamble(book=False, fonts=fonts)
        assert held in text and not_held not in text

    def test_what_the_document_is(self):
        text = latexsource.preamble(book=True, language="fr", drawings=True,
                                    title=r"On \emph{Tides} \& Mud")
        assert "{scrbook}" in text and "[french]{babel}" in text
        assert r"\usepackage{tikz}" in text and "pdftitle={On Tides Mud}" in text
        plain = latexsource.preamble(book=False)
        assert "{scrartcl}" in plain and "tikz" not in plain


@pytest.mark.pure
def test_a_counter_without_its_star_and_a_mark_written_as_text():
    assert r"[label=\alph*)]" in latexsource.cleaned(
        "\\begin{enumerate}[label=\\alph)]\n\\item a\n\\end{enumerate}")
    assert r"\scan{20,61,768,243}{drawing}" in latexsource.cleaned(
        r"As shown $\backslash$ scan $\{ 2 0 , 6 1 , 7 6 8 , 2 4 3 \} \{$ drawing $\}$.")


@pytest.mark.pure
def test_the_words_around_the_formulas():
    assert latexsource.around_displays(
        "One two:\n\\begin{align}a\\end{align}\n\\[b\\]\nthen three \\caption{four}") == [
            (["one", "two"], 2, ["then", "three", "four"])]


@pytest.mark.pure
@pytest.mark.parametrize("widest,width", [(1.2, r"max width=\linewidth"),
                                          (0.7, r"max width=0.70\linewidth")])
def test_how_wide_a_drawing_can_be(widest, width):
    assert width in latexsource.preamble(book=False, drawings=True, widest=widest)


@pytest.mark.pure
@pytest.mark.parametrize("told,heading", [
    (r"\section{2.1 Study\_of\_waves}", r"\section{2.1 Study of waves}"),
    (r"\section{\underline{Étude\_des\_ondes}}", r"\section{Étude des ondes}"),
    (r"\section{The read\_file function}", r"\section{The read\_file function}"),
    (r"\section{read\_file}", r"\section{read\_file}"),
    (r"\section{MAX\_SIZE}", r"\section{MAX\_SIZE}")])
def test_an_underline_read_as_underscores(told, heading):
    assert heading in latexsource.cleaned(told + "\n\nText.")


@pytest.mark.pure
def test_the_preamble_defines_the_environments_papers_name():
    text = latexsource.preamble(book=False)
    assert r"\newenvironment{statement}" in text
    assert r"\newtheorem{lemma}{Lemma}" in text
    assert r"\newtheorem{corollary}{Corollary}" in text
    assert r"\newtheorem*{lemma*}{Lemma}" in text
    assert r"\newtheorem*{proposition*}{Proposition}" in text


@pytest.mark.pure
def test_headings_change_their_level_and_nothing_else():
    text = "\\chapter{1 Mud}\nText.\n\\section*{\\textbf{Slow} Tides}\nMore.\n"
    assert latexsource.outline(text) == [("1 Mud", 1, True), ("Slow Tides", 2, False)]
    assert latexsource.relevelled(text, [1, 2]) == text
    assert latexsource.relevelled(text, [1, 1]) == text.replace("section", "chapter")


@pytest.mark.pure
def test_package_safety_detection_and_preamble():
    # Unsafe and obsolete packages are rejected; safe modern packages pass.
    assert not latexsource.safe_package("minted")
    assert not latexsource.safe_package("pythontex")
    assert not latexsource.safe_package("physics")
    assert not latexsource.safe_package("subfigure")
    assert latexsource.safe_package("mhchem")
    assert latexsource.safe_package("siunitx")

    # Programmatic detection picks up clear chemistry and SI unit signals.
    chem_text = ("Reaction: H2SO4 + 2 NaOH -> Na2SO4 + 2 H2O at pH 7.4 "
                 "with 25 mL and 1.2 kJ/mol at 300 K.")
    detected = latexsource.detect_packages(chem_text)
    assert "mhchem" in detected
    assert "siunitx" in detected

    # Preamble emits the requested domain packages cleanly.
    head = latexsource.preamble(book=False, packages=("mhchem", "siunitx", "minted"))
    assert r"\usepackage[version=4]{mhchem}" in head
    assert r"\usepackage{siunitx}" in head
    assert "minted" not in head


@pytest.mark.pure
def test_cleaned_preserves_lstlisting_comments_and_hashes():
    src = ("Intro.\n\n"
           "\\begin{lstlisting}[language=Python]\n"
           "# a comment with 50% ratio\n"
           "x = 1\n"
           "\\end{lstlisting}\n")
    out = latexsource.cleaned(src)
    assert "# a comment with 50% ratio" in out
    assert r"\#" not in out

