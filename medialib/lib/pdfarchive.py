"""Declaring a PDF to keep to PDF/A-2b, the form archives ask for, and to
PDF/UA-1, the one for accessible documents - where it does.

A declaration is a claim others rely on, so it is made only of a file that
``veraPDF`` finds no fault with, and where it is not installed none is made.
PDF/UA has rules no program can check, as whether a description fits its
picture: the claim is that the file passes those one can.
"""

from __future__ import annotations

import re
import struct
import subprocess
from collections.abc import Collection
from xml.sax.saxutils import escape

from medialib.lib import pdfobjects, toolcapture, tooldeps

__all__ = ["claims", "declare", "describe", "keeps_to", "named", "passes",
           "withdraw"]

_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
# PDF/A wants a property it does not know explained in the file.
_UA_EXPLAINED = (
    '<rdf:Description rdf:about="" '
    'xmlns:pdfaExtension="http://www.aiim.org/pdfa/ns/extension/" '
    'xmlns:pdfaSchema="http://www.aiim.org/pdfa/ns/schema#" '
    'xmlns:pdfaProperty="http://www.aiim.org/pdfa/ns/property#">'
    '<pdfaExtension:schemas><rdf:Bag><rdf:li rdf:parseType="Resource">'
    "<pdfaSchema:schema>PDF/UA identification</pdfaSchema:schema>"
    "<pdfaSchema:namespaceURI>http://www.aiim.org/pdfua/ns/id/"
    "</pdfaSchema:namespaceURI><pdfaSchema:prefix>pdfuaid</pdfaSchema:prefix>"
    '<pdfaSchema:property><rdf:Seq><rdf:li rdf:parseType="Resource">'
    "<pdfaProperty:name>part</pdfaProperty:name>"
    "<pdfaProperty:valueType>Integer</pdfaProperty:valueType>"
    "<pdfaProperty:category>internal</pdfaProperty:category>"
    "<pdfaProperty:description>Part of ISO 14289 the file keeps to"
    "</pdfaProperty:description></rdf:li></rdf:Seq></pdfaSchema:property>"
    "</rdf:li></rdf:Bag></pdfaExtension:schemas></rdf:Description>")


def describe(document: pdfobjects.Document, *parts: str) -> None:
    """Put the document's title in its XMP metadata where that lacks one,
    and ``parts``, each an ``rdf:Description``."""
    held = _held(document)
    title = str(document.resolved(document.information().get("/Title")) or "")
    added = "".join(parts)
    if title[2:].strip() and "dc:title" not in held:
        added = (
            '<rdf:Description rdf:about="" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title><rdf:Alt>'
            '<rdf:li xml:lang="x-default">%s</rdf:li></rdf:Alt></dc:title>'
            "</rdf:Description>" % escape(title[2:].strip())) + added
    if not added:
        return
    closing = list(re.finditer(r"</rdf:RDF>", held))
    if closing:
        at = closing[-1].start()
        whole = held[:at] + added + held[at:]
    else:
        whole = ('<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
                 '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="%s">%s'
                 '</rdf:RDF></x:xmpmeta>\n<?xpacket end="w"?>' % (_RDF, added))
    _describe_as(document, whole)


def _describe_as(document: pdfobjects.Document, whole: str) -> None:
    document.update(document.root, {"/Metadata": document.add_stream(
        whole.encode("utf-8"), {"/Type": "/Metadata", "/Subtype": "/XML"})})


def _held(document: pdfobjects.Document) -> str:
    """The XMP metadata the document has."""
    ref = document.catalogue().get("/Metadata")
    data = document.stored(ref) if isinstance(ref, str) else None
    try:
        return data.decode("utf-8") if data else ""
    except UnicodeDecodeError:
        return ""


def declare(document: pdfobjects.Document, accessible: bool) -> bool:
    """Put in what PDF/A asks for and say that the file keeps to it, and to
    PDF/UA where it is ``accessible``. To be checked with :func:`passes`.
    False where there is nothing to check it with."""
    if not tooldeps.tool_present("verapdf"):
        return False
    parts = ['<rdf:Description rdf:about="" '
             'xmlns:pdfaid="http://www.aiim.org/pdfa/ns/id/">'
             "<pdfaid:part>2</pdfaid:part>"
             "<pdfaid:conformance>B</pdfaid:conformance></rdf:Description>"]
    if accessible:
        parts += ['<rdf:Description rdf:about="" '
                  'xmlns:pdfuaid="http://www.aiim.org/pdfua/ns/id/">'
                  "<pdfuaid:part>1</pdfuaid:part></rdf:Description>",
                  _UA_EXPLAINED]
    describe(document, *parts)
    if not document.catalogue().get("/OutputIntents"):
        profile = _srgb()
        document.update(document.root, {"/OutputIntents": [document.add({
            "/Type": "/OutputIntent", "/S": "/GTS_PDFA1",
            "/OutputConditionIdentifier": pdfobjects.text("sRGB"),
            "/Info": pdfobjects.text("sRGB"),
            "/DestOutputProfile": document.add_stream(profile, {"/N": 3})})]})
    return True


def passes(path: str, accessible: bool) -> bool:
    """Whether veraPDF finds that the file keeps to what it declares."""
    return all(keeps_to(path, form)
               for form in (("2b", "ua1") if accessible else ("2b",)))


def keeps_to(path: str, form: str) -> bool:
    """Whether veraPDF finds that the file keeps to ``form``, by veraPDF's name
    for it: ``2b`` is PDF/A-2b, ``ua1`` is PDF/UA-1. False where it is not
    installed."""
    if not tooldeps.tool_present("verapdf"):
        return False
    try:
        done = toolcapture.watched(
            ["verapdf", "--format", "text", "-f", form, path],
            announce=False, ok=(0, 1), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE)
    except OSError:
        return False
    return done.returncode == 0 and done.stdout.startswith(b"PASS")


def claims(document: pdfobjects.Document) -> list[str]:
    """The forms the document says it keeps to, by veraPDF's names for them."""
    held = _held(document)

    def said(name: str) -> str:
        found = re.search(r"\b%s\s*(?:=\s*[\"']|>)\s*(\w+)" % name, held)
        return found[1].lower() if found else ""

    archive, accessible = said("pdfaid:part"), said("pdfuaid:part")
    return ([archive + said("pdfaid:conformance")] if archive else []) \
        + (["ua" + accessible] if accessible else [])


def named(form: str) -> str:
    """What people call the form veraPDF names ``form``."""
    return "PDF/UA-" + form[2:] if form.startswith("ua") else "PDF/A-" + form


def withdraw(document: pdfobjects.Document, forms: Collection[str]) -> None:
    """Take out that the document keeps to ``forms``, which :func:`claims`
    gave. The rest of what it says about itself stays."""
    held = _held(document)
    for form in forms:
        prefix = "pdfuaid" if form.startswith("ua") else "pdfaid"
        held = re.sub(r"<(%s:\w+)\b[^>]*>[^<]*</\1\s*>|\s%s:\w+\s*=\s*"
                      r"(?:\"[^\"]*\"|'[^']*')" % (prefix, prefix), "", held)
    _describe_as(document, held)


def _srgb() -> bytes:
    """A small ICC profile of the sRGB colours."""
    def fixed(*values: float) -> bytes:
        return b"".join(struct.pack(">i", round(v * 65536)) for v in values)

    def xyz(*values: float) -> bytes:
        return b"XYZ \0\0\0\0" + fixed(*values)

    name = b"sRGB\0"
    curve = b"curv\0\0\0\0" + struct.pack(">LH", 1, round(2.2 * 256)) + b"\0\0"
    tags = {
        b"desc": b"desc\0\0\0\0" + struct.pack(">L", len(name)) + name
        + b"\0" * 78, b"cprt": b"text\0\0\0\0No copyright\0",
        b"wtpt": xyz(0.9642, 1.0, 0.8249),
        b"rXYZ": xyz(0.4361, 0.2225, 0.0139),
        b"gXYZ": xyz(0.3851, 0.7169, 0.0971),
        b"bXYZ": xyz(0.1431, 0.0606, 0.7141),
        b"rTRC": curve, b"gTRC": curve, b"bTRC": curve}
    table, body = struct.pack(">L", len(tags)), b""
    start = 128 + 4 + 12 * len(tags)
    for tag, data in tags.items():
        table += tag + struct.pack(">LL", start + len(body), len(data))
        body += data + b"\0" * (-len(data) % 4)
    header = (struct.pack(">L4sL", start + len(body), b"\0\0\0\0", 0x02100000)
              + b"mntrRGB XYZ " + struct.pack(">6H", 2026, 1, 1, 0, 0, 0)
              + b"acsp" + b"\0" * 28 + fixed(0.9642, 1.0, 0.8249))
    return header + b"\0" * (128 - len(header)) + table + body
