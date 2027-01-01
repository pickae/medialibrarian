r"""A recreated document as HTML and EPUB 3 - medialib.lib.latexweb."""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
import zipfile

import pytest

from medialib.lib import latexsource, latexweb

pytestmark = pytest.mark.fs

# A document in the shape the pipeline hands over: levelled, referenced and
# filled, with its front matter taken off.
TEXT = r"""\title{Mécanique}
\author{Auteur Un \\ Another Two}
\date{Mai 2026}

\tableofcontents

\chapter{1 Les bases}

\section{2.1 Vitesse}

La vitesse $\vec{v}$ est un vecteur de $\mathbb{R}^3$. Comme on voit en
équation \eqref{eq:12}, la force totale [7] s'écrit autrement, et la
Figure~\ref{fig:3} le montre.

\begin{equation*}
m \frac{\mathrm{d}^2 \vec{r}}{\mathrm{d}t^2} = \sum_{k=1}^{n} \vec{F}_k
\tag{12}\label{eq:12}
\end{equation*}

Une note\footnote{Tirée de Partout, 2026.} ici.

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.62\linewidth, height=0.8\textheight,
  keepaspectratio]{figures/fig-3.png}
  \caption{Le pendule simple.}\label{fig:3}
\end{figure}

\begin{itemize}
  \item premier point
  \item second avec $\alpha+\beta$
\end{itemize}

\begin{enumerate}[label=(\alph*)]
  \item alpha
  \item beta
\end{enumerate}

\begin{description}
  \item[Force] pousse les corps.
\end{description}

\begin{statement}{Theorem 3.2}
Si $f$ est continue alors elle est intégrable.
\end{statement}

\begin{proof}
 Clair, car $f$ est bornée.
\end{proof}

\begin{table}[htbp]
  \centering
  \caption{Les valeurs.}\label{tab:3}
  \begin{tabular}{lcr}
    \toprule
    Grandeur & Valeur & Unité \\
    \midrule
    masse & 3 & kg \\
    longueur & 12 & m \\
    \bottomrule
  \end{tabular}
\end{table}

\begin{tabular}{ll}
  \hline
  \multicolumn{2}{c}{En-tête} \\
  \hline
  \multirow{2}{*}{portée} & suite \\
  & encore \\
\end{tabular}

\section*{Remarque}
Du texte avec -- des tirets -- et ``des guillemets'' et 100\% nets.
\commandeInconnue{arg} et un renvoi \ref{fig:9} vers ce qui n'existe pas.

\chapter{2 Les applications}

\begin{figure}[htbp]
  \centering
  \drawing{figures/fig-9}
  \caption{La photographique.}\label{fig:9}
\end{figure}

\begin{thebibliography}{99}
  \bibitem[7]{cle26} Auto, C., Revue: dynamique, 2026.
  \bibitem{12} Auto, B., Mécanique, 2025.
\end{thebibliography}

Une autre note\footnote{Encore une.} et \cite{cle26, 12, introuvable}.
"""


@pytest.fixture
def book(tmp_path):
    """The document above, written into a folder of its own."""
    figures = tmp_path / "figures"
    figures.mkdir()
    (figures / "fig-3.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    (figures / "fig-9.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    text, front = latexsource.front_matter(TEXT.strip() + "\n")
    parts = latexsource.split_chapters(text)
    said: list[str] = []
    latexweb.write(str(tmp_path), parts, front=front, title="Mécanique",
                   language="fr", figures=str(figures), html=True,
                   epub=True, epub_name="b", log=said.append)
    return tmp_path, said


def _read(folder, name):
    with open(os.path.join(str(folder), name), encoding="utf-8") as handle:
        return handle.read()


class TestThePage:
    def test_it_is_written_and_well_formed(self, book):
        folder, _said = book
        page = _read(folder, "index.html")
        assert page.startswith("<!DOCTYPE html>")
        assert '<html lang="fr">' in page
        root = ET.fromstring(page)
        assert root.tag == "html"
        assert "<style>" in page and "body{" in page

    def test_the_title_page_leads(self, book):
        folder, _said = book
        page = _read(folder, "index.html")
        assert '<header class="titlepage"><h1>Mécanique</h1>' in page
        assert "Auteur Un" in page and "Another Two" in page
        assert "Mai 2026" in page

    def test_headings_carry_their_numbers_and_ids(self, book):
        folder, _said = book
        page = _read(folder, "index.html")
        assert '<h1 id="h-1" class="h-chapter">1 Les bases</h1>' in page
        assert '<h2 id="h-2" class="h-section">2.1 Vitesse</h2>' in page
        assert '<h2 id="h-4" class="h-section">2 Les applications</h2>' \
            not in page
        assert 'class="h-chapter">2 Les applications' in page

    def test_the_contents_stand_where_they_were_printed(self, book):
        folder, _said = book
        page = _read(folder, "index.html")
        i = page.index("Table des matières")
        assert '<nav class="toc">' in page[:i + 200]
        assert 'href="#h-1"' in page and 'href="#h-2"' in page

    def test_formulas_are_mathml_with_their_tex(self, book):
        folder, _said = book
        page = _read(folder, "index.html")
        assert "$\\vec{v}$" not in page
        assert "<mi>v\u20d7</mi>" in page or "\u20d7" in page
        assert '<div class="disp"><math' in page
        assert 'id="eq-12"' in page and "(12)" in page
        assert 'encoding="application/x-tex"' in page

    def test_figures_lead_to_the_scans_at_their_width(self, book):
        folder, _said = book
        page = _read(folder, "index.html")
        # The page carries its pictures inside itself, so the one file
        # opens anywhere; their width and their names still stand.
        assert 'src="data:image/png;base64,' in page
        assert 'alt="Figure 3' in page or "fig-3" not in page
        assert 'style="width:62%"' in page
        assert '<span class="fno">Figure 3. </span>' in page
        assert "Le pendule simple." in page
        assert page.count('src="data:image/png;base64,') >= 2

    def test_a_rule_stands_as_a_line(self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "Sol.: \\rule{238pt}{0.4pt} here.\n")],
                       front={}, title="", language="", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert 'class="rule"' in page and "width:238pt" in page
        assert "border-top:0.4pt" in page and "<code>" not in page

    def test_the_sizing_words_and_the_glue_vanish(self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "Soit $S$ avec \\left( et \\Bigl( puis "
                                  "\\bigm| \\allowbreak \\textstyle ici.\n")],
                       front={}, title="", language="", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        for word in ("left", "Bigl", "bigm", "allowbreak", "textstyle"):
            assert ("<code>\\%s</code>" % word) not in page

    def test_a_monospace_group_keeps_its_words(self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "Voir {\\ttfamily main.tex} et \\ttfamily.\n")],
                       front={}, title="", language="", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        # A font switch says nothing of its own; the words keep standing.
        assert "main.tex" in page
        assert "<code>\\ttfamily</code>" not in page and "\\ttfamily" not in page

    def test_the_doubles_of_the_real_numbers_are_forms(self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "On a a \\approx b et \\mathbb{R} ici.\n")],
                       front={}, title="", language="", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert "≈" in page and "ℝ" in page
        assert "<code>" not in page

    def test_a_small_matrix_is_a_formula_not_a_dump(self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "Soit S=\n"
                                  "\\begin{smallmatrix} a & b \\\\ "
                                  "c & d \\end{smallmatrix}\nici.\n")],
                       front={}, title="", language="", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert "<mtable" in page
        assert "env-smallmatrix" not in page
        # No cell marks left raw in the tree the reader sees; the TeX held
        # aside for them may carry its ampersands escaped.
        assert "&amp;" not in page.split("<annotation")[0]

    def test_a_paragraph_that_stayed_source_shows_as_written(self, tmp_path):
        part = ("{\\small\\ttfamily\\raggedright %% This could not be "
                "typeset.\nLa distance $s$ de O à P est positive."
                "\\\\\nElle peut être négative \\& non.\\par}")
        latexweb.write(str(tmp_path), [("front", part)], front={},
                       title="", language="", figures="", html=True,
                       epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert '<pre class="untyped">' in page
        assert "La distance" in page and "négative &amp; non." in page
        assert "This could not be typeset" not in page

    def test_a_caption_outside_its_float_and_a_box_about_words(
            self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "Voir \\caption{le pendule} et \\fbox{arrêté},"
                                  " puis \\caption*{suite}.\n")],
                       front={}, title="", language="", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert '<span class="cap">le pendule</span>' in page
        assert '<span class="cap">suite</span>' in page
        assert '<span class="fbox">arrêté</span>' in page
        assert "<code>" not in page

    def test_a_right_flung_block_and_a_note_worn_as_words(
            self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "\\begin{flushright}\nÀ demain\\end{flushright}"
                                   "\nEt \\footnotetext{la note} ici \\textunderscore"
                                   "\\endgraf\n")],
                       front={}, title="", language="", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert '<div class="flush-right">' in page and "À demain" in page
        assert "la note" in page and "_" in page
        assert "<code>" not in page

    def test_the_degree_and_the_letter_below_the_line(self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "À 20 \\textdegree{} et H\\textsubscript{2}O\n")],
                       front={}, title="", language="", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert "20 °" in page and "<sub>2</sub>" in page
        assert "<code>" not in page

    def test_the_spaces_of_a_kernel_leave_no_mark(self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "Un \\enskip texte\\enspace ici.\n")],
                       front={}, title="", language="", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert "Un" in page and "texte" in page and "ici." in page
        assert "<code>" not in page

    def test_the_last_of_the_stragglers(self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "Voir \\parbox{3cm}{la figure} et la ligne "
                                  "\\hrulefill\\labelsep, puis \\sqrt {x}.\n")],
                       front={}, title="", language="", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert "la figure" in page and "<code>" not in page
        assert "√" in page or "<msqrt" in page

    def test_the_end_of_a_proof_wears_its_mark(self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "CQFD \\qedhere \\QED\n")],
                       front={}, title="", language="", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert "∎" in page

    def test_a_picture_that_is_not_there_is_left_out_and_said(
            self, tmp_path):
        figures = tmp_path / "figures"
        figures.mkdir()
        text = ("\\begin{figure}\n\\centering\n"
                "\\includegraphics{figures/nope.png}\n"
                "\\caption{Perdu.}\\label{fig:1}\n\\end{figure}\n")
        said: list[str] = []
        latexweb.write(str(tmp_path), [("front", text)], front={},
                       title="", language="", figures=str(figures),
                       html=True, epub=False, log=said.append)
        page = _read(tmp_path, "index.html")
        assert "<img" not in page
        assert "Perdu." in page
        assert any("nope.png" in line for line in said)

    def test_tables_keep_their_rules_and_spans(self, book):
        folder, _said = book
        page = _read(folder, "index.html")
        assert '<table class="booktabs rt rb">' in page
        assert re.search(r"<th[^>]*>Grandeur</th>", page)
        assert re.search(r"<td[^>]*>masse</td>", page)
        assert 'colspan="2"' in page and "En-tête" in page
        assert 'rowspan="2"' in page and "portée" in page
        assert page.count("suite") == 1 and page.count("encore") == 1
        # The table without the booktabs rules wears no framing.
        assert '<table class="booktabs">' in page

    def test_lists_wear_their_marks(self, book):
        folder, _said = book
        page = _read(folder, "index.html")
        assert "<ul" in page and "premier point" in page
        assert 'list-style-type:lower-alpha' in page
        assert "<dt>Force</dt>" in page and "pousse les corps." in page

    def test_statements_and_proofs(self, book):
        folder, _said = book
        page = _read(folder, "index.html")
        assert '<strong>Theorem 3.2.</strong>' in page
        assert "Preuve." in page and "bornée" in page

    def test_notes_are_numbered_across_the_book(self, book):
        folder, _said = book
        page = _read(folder, "index.html")
        assert '<sup class="fnref" id="fnref-1"><a href="#fn-1">1</a></sup>' \
            in page
        assert 'id="fn-2"' in page and "Encore une." in page
        assert "Tirée de Partout, 2026." in page

    def test_references_lead_within_and_across(self, book):
        folder, _said = book
        page = _read(folder, "index.html")
        assert '<a href="#eq-12">(12)</a>' in page
        assert '<a href="#fig-3">Figure 3</a>' in page
        # On the one page, the figure of the second chapter leads here too.
        assert '<a href="#fig-9">Figure 9</a>' in page

    def test_a_reference_to_nothing_stays_as_its_words(self, book):
        folder, _said = book
        page = _read(folder, "index.html")
        assert "Figure 77" not in page  # nothing mentions it
        # An unresolved reference stands as what it would have said.
        text = "Voici \\ref{fig:77} et \\ref{tab:88}.\n"
        said: list[str] = []
        latexweb.write(str(folder), [("x", text)], front={}, title="",
                       language="fr", figures="", html=True, epub=False,
                       log=said.append)
        page = _read(folder, "index.html")
        assert "Figure 77" in page and "Tableau 88" in page

    def test_citations_lead_to_the_list(self, book):
        folder, _said = book
        page = _read(folder, "index.html")
        assert '<ol class="bibl">' in page
        assert '<li id="bib-cle26">' in page
        assert '<a href="#bib-cle26">[7]</a>' in page
        assert '<a href="#bib-12">[12]</a>' in page
        assert "[introuvable]" in page

    def test_the_unknown_stand_as_their_source_and_are_counted(self, book):
        folder, said = book
        page = _read(folder, "index.html")
        assert "<code>\\commandeInconnue{arg}</code>" in page
        assert any("\\commandeInconnue" in line for line in said)

    def test_signs_and_quotes_are_worn(self, book):
        folder, _said = book
        page = _read(folder, "index.html")
        assert "– des tirets –" in page
        assert "“des guillemets”" in page
        assert "100% nets" in page

    @pytest.mark.parametrize("written,worn", [
        (r"M\'ecanique", "Mécanique"),
        (r"\c{c}esar et \c{C}esar", "çesar et Çesar"),
        (r"\`a \^e \~n \"u \=o", "à ê ñ ü ō"),
        (r"\u{a}gramme", "ăgramme"),
        (r"\v{s}ilence", "šilence"),
    ])
    def test_accents_wear_on_their_letters(self, tmp_path, written, worn):
        said: list[str] = []
        latexweb.write(str(tmp_path), [("front", written + "\n")],
                       front={}, title="", language="", figures="",
                       html=True, epub=False, log=said.append)
        page = _read(tmp_path, "index.html")
        assert worn in page, page

    def test_a_reference_in_a_caption_stays_out_of_the_attribute(
            self, tmp_path):
        figures = tmp_path / "figures"
        figures.mkdir()
        (figures / "x.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 8)
        text = ("\\begin{figure}\n\\centering\n"
                "\\includegraphics{figures/x.png}\n"
                "\\caption{As \\ref{fig:1} shows.}\\label{fig:1}\n"
                "\\end{figure}\n")
        latexweb.write(str(tmp_path), [("front", text)], front={},
                       title="", language="fr", figures=str(figures),
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        ET.fromstring(page)  # the attribute holds no markup to break it
        alt = re.search(r'alt="([^"]*)"', page)[1]
        assert "<" not in alt and "@" not in alt
        assert "As" in alt and "shows." in alt
        assert '<a href="#fig-1">Figure 1</a>' in page

    def test_a_bare_item_wears_a_bullet(self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "\\item Trouver les vitesses.\n")],
                       front={}, title="", language="fr", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert "&#8226;" in page and "Trouver les vitesses." in page
        assert "<code>" not in page

    def test_greek_among_the_words(self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "On a donc s = r\\theta, et \\alpha.\n")],
                       front={}, title="", language="fr", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert "rθ" in page and "α" in page
        assert "<code>" not in page

    def test_unicode_escapes_are_read(self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "D\\u00e9rivant la relation.\n")],
                       front={}, title="", language="fr", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert "Dérivant" in page
        assert "<code>" not in page

    def test_ensuremath_among_the_words_is_a_formula(self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "Soit \\ensuremath{x+y} ici.\n")],
                       front={}, title="", language="fr", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert "<mi>x</mi>" in page and "<mo>+</mo>" in page
        assert "<code>" not in page

    def test_glue_says_nothing(self, tmp_path):
        latexweb.write(str(tmp_path),
                       [("front", "Sol.: \\quad v=1 \\hfill 0.4\\textwidth\n")],
                       front={}, title="", language="fr", figures="",
                       html=True, epub=False, log=lambda *_: None)
        page = _read(tmp_path, "index.html")
        assert "Sol.:" in page and "0.4" in page
        assert "<code>" not in page

    def test_domain_packages_tone_down_to_valid_xhtml_and_epub(self, tmp_path):
        body = (
            "Water is \\ce{H2O} at \\qty{25}{\\celsius} and "
            "\\qtyrange{1}{5}{\\km\\per\\s}, \\enquote{pure}.\n\n"
            "\\textcolor{red}{Important note} and \\hl{highlight}.\n\n"
            "\\begin{lstlisting}[language=Python]\n"
            "def f(x): return x + 1\n"
            "\\end{lstlisting}\n\n"
            "\\begin{tcolorbox}[title=Tip]\n"
            "Keep \\num{1.2e-5} in mind.\n"
            "\\end{tcolorbox}\n\n"
            "\\begin{algorithmic}\n"
            "\\Require $n > 0$\n"
            "\\State $s \\gets 0$\n"
            "\\Return $s$\n"
            "\\end{algorithmic}\n"
        )
        said: list[str] = []
        latexweb.write(str(tmp_path), [("ch1", body)],
                       front={}, title="Chem & Code", language="en",
                       figures="", html=True, epub=True, log=said.append)
        page = _read(tmp_path, "index.html")
        ET.fromstring(page)
        assert "H<sub>2</sub>O" in page
        assert "25&#8239;°C" in page or "25\u202f°C" in page
        assert "“pure”" in page
        assert "Important note" in page and "color:red" not in page
        assert "<mark>highlight</mark>" in page
        assert '<pre class="code"><code>def f(x): return x + 1</code></pre>' in page
        assert '<aside class="callout">' in page and "Tip" in page
        assert '<pre class="algorithm">' in page and "<strong>return</strong>" in page
        assert not any("unknown" in line.lower() for line in said)
        epubs = list(tmp_path.glob("*.epub"))
        assert len(epubs) == 1
        with zipfile.ZipFile(epubs[0]) as archive:
            for name in archive.namelist():
                if name.endswith((".xhtml", ".opf", ".xml")):
                    ET.fromstring(archive.read(name))



class TestTheBook:
    def _zip(self, book):
        folder, _said = book
        return zipfile.ZipFile(os.path.join(str(folder), "b.epub"))

    def test_it_is_a_zip_with_the_mimetype_first(self, book):
        with self._zip(book) as archive:
            names = archive.namelist()
            assert names[0] == "mimetype"
            assert archive.getinfo("mimetype").compress_type == \
                zipfile.ZIP_STORED
            assert archive.read("mimetype") == b"application/epub+zip"
            assert "META-INF/container.xml" in names
            assert "OEBPS/content.opf" in names
            assert "OEBPS/nav.xhtml" in names
            assert "OEBPS/style.css" in names

    def test_every_member_is_well_formed(self, book):
        with self._zip(book) as archive:
            for name in archive.namelist():
                if name.endswith((".xhtml", ".opf", ".xml")):
                    ET.fromstring(archive.read(name))

    def test_the_package_says_what_the_book_is(self, book):
        with self._zip(book) as archive:
            opf = archive.read("OEBPS/content.opf").decode()
        assert "urn:uuid:" in opf
        assert "<dc:title>Mécanique</dc:title>" in opf
        assert "<dc:creator>Auteur Un</dc:creator>" in opf
        assert "<dc:language>fr</dc:language>" in opf
        assert 'property="dcterms:modified"' in opf
        assert 'properties="nav"' in opf
        assert 'media-type="image/png"' in opf

    def test_the_titles_wear_their_accents_in_the_package(self, tmp_path):
        said: list[str] = []
        latexweb.write(str(tmp_path), [("front", "\\section*{Un}\n")],
                       front={"title": "M\\'ecanique",
                              "author": "A Un \\\\ \\emph{Ingénieur}"},
                       title="", language="fr", figures="", html=True,
                       epub=True, epub_name="m", log=said.append)
        with zipfile.ZipFile(os.path.join(str(tmp_path), "m.epub")) as a:
            opf = a.read("OEBPS/content.opf").decode()
            nav = a.read("OEBPS/nav.xhtml").decode()
        assert "<dc:title>Mécanique</dc:title>" in opf
        assert "<dc:creator>Ingénieur</dc:creator>" in opf
        page = _read(tmp_path, "index.html")
        assert "<title>Mécanique</title>" in page
        assert "Un" in nav

    def test_the_spine_reads_in_order(self, book):
        with self._zip(book) as archive:
            opf = archive.read("OEBPS/content.opf").decode()
            refs = re.findall(r'idref="(f\d+)"', opf)
            items = dict(re.findall(r'<item id="(f\d+)" href="([^"]+)"',
                                    opf))
        assert [items[one] for one in refs] == [
            "front.xhtml", "01-les-bases.xhtml", "02-les-applications.xhtml"]

    def test_the_navigation_leads_to_each_chapter(self, book):
        with self._zip(book) as archive:
            nav = archive.read("OEBPS/nav.xhtml").decode()
        assert 'epub:type="toc"' in nav
        assert "Table des matières" in nav
        assert 'href="01-les-bases.xhtml#h-1"' in nav
        assert 'href="02-les-applications.xhtml#' in nav

    def test_the_equations_stay_equations_in_the_book(self, book):
        with self._zip(book) as archive:
            chapter = archive.read(
                "OEBPS/01-les-bases.xhtml").decode()
        assert "<math" in chapter and "\u20d7" in chapter
        assert 'id="eq-12"' in chapter
        assert 'src="figures/fig-3.png"' in chapter
        assert '<link rel="stylesheet" type="text/css" href="style.css"/>' \
            in chapter

    def test_a_lead_to_another_chapter_names_its_file(self, book):
        with self._zip(book) as archive:
            chapter = archive.read(
                "OEBPS/01-les-bases.xhtml").decode()
        assert ('<a href="02-les-applications.xhtml#fig-9">Figure 9</a>'
                in chapter)

    def test_the_pictures_travel_with_it(self, book):
        with self._zip(book) as archive:
            names = archive.namelist()
            assert "OEBPS/figures/fig-3.png" in names
            assert "OEBPS/figures/fig-9.png" in names
            assert archive.read("OEBPS/figures/fig-3.png")[:4] == b"\x89PNG"

    def test_a_file_goes_by_a_name_that_can_be(self, tmp_path):
        said: list[str] = []
        latexweb.write(str(tmp_path),
                       [("Chapí tre ün", "Texte."), ("", "Avant.")],
                       front={"title": "X"}, title="", language="",
                       figures="", html=False, epub=True,
                       epub_name="n", log=said.append)
        with zipfile.ZipFile(os.path.join(str(tmp_path), "n.epub")) as a:
            names = a.namelist()
            pages = [name for name in names if name.endswith(".xhtml")]
            assert len(pages) == 3  # the navigation among them
            for name in pages:
                assert re.fullmatch(r"OEBPS/[a-z0-9.-]+\.xhtml", name), name
                ET.fromstring(a.read(name))
            opf = a.read("OEBPS/content.opf").decode()
            for href in re.findall(r'href="([^"]+\.xhtml)"', opf):
                assert "OEBPS/" + href in names


class TestWithoutAFrenchBook:
    def test_english_wears_the_default_words(self, tmp_path):
        said: list[str] = []
        text = ("\\tableofcontents\n\n\\section{One}\n\nText.\n"
                "\\begin{proof} Well. \\end{proof}\n")
        latexweb.write(str(tmp_path), [("front", text)], front={},
                       title="", language="", figures="", html=True,
                       epub=False, log=said.append)
        page = _read(tmp_path, "index.html")
        assert "Contents" in page and "Proof." in page
        assert '<html lang="und">' in page

    def test_nested_list_keeps_following_outer_items(self, tmp_path):
        said: list[str] = []
        text = (
            "\\begin{itemize}\n"
            "\\item First\n"
            "\\begin{itemize}\n"
            "\\item Inner\n"
            "\\end{itemize}\n"
            "\\item Second\n"
            "\\end{itemize}\n"
        )
        latexweb.write(str(tmp_path), [("front", text)], front={},
                       title="", language="", figures="", html=True,
                       epub=False, log=said.append)
        page = _read(tmp_path, "index.html")
        assert "First" in page and "Inner" in page and "Second" in page

    def test_sqrt_in_prose_consumes_its_argument(self, tmp_path):
        said: list[str] = []
        latexweb.write(str(tmp_path), [("front", r"Value \sqrt{2} done.")],
                       front={}, title="", language="", figures="",
                       html=True, epub=False, log=said.append)
        page = _read(tmp_path, "index.html")
        assert "<msqrt>" in page
        assert "</math> 2" not in page and "</math>2" not in page