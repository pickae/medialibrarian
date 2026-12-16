"""A Zotero library changed in its database - medialib.lib.zoterosql."""

from __future__ import annotations

import os
import sqlite3

import pytest

from medialib.lib import zoterosql
from medialib.lib.papers import Creator
from medialib.lib.zotero import ZoteroError
from tests.zoterofixture import Zotero

pytestmark = pytest.mark.fs

VOSS = ("Ilse", "Voss", "author")


@pytest.fixture
def zotero(tmp_path):
    return Zotero(tmp_path / "Zotero")


@pytest.fixture
def store(zotero):
    return zoterosql.Database(str(zotero.folder), lambda _line: None)


def _state(zotero, key):
    return zotero.ask("SELECT version, synced FROM items WHERE key = ?",
                      key)[0]


class TestReading:
    def test_an_item_with_all_it_has(self, zotero, store):
        item = zotero.add("AAAA2222", title="Slow Tides", date="2021-07-00 "
                          "2021-07", DOI="10.1234/Tide", creators=[
                              ("Rui", "Tam", "editor"), VOSS])
        zotero.add_pdf("PDFF2222", "a.pdf", item, annotated=True)
        found, = store.load().items
        assert (found.title, found.date, found.doi) == (
            "Slow Tides", "2021-07", "10.1234/tide")
        assert found.creators == [Creator("Ilse", "Voss")]
        assert not found.only_authors
        assert found.pdfs[0].annotated
        assert store.path_of(found.pdfs[0]).endswith(
            os.path.join("PDFF2222", "a.pdf"))

    def test_the_trash_is_not_in_the_library(self, zotero, store):
        zotero.add("AAAA2222", title="Slow Tides")
        store.trash(store.load().items[0])
        assert store.load().items == []

    def test_a_pdf_on_its_own_is_loose(self, zotero, store):
        zotero.add_pdf("PDFF2222", "a.pdf")
        library = store.load()
        assert not library.items
        assert [one.key for one in library.loose] == ["PDFF2222"]

    def test_nested_collections_are_loaded_with_their_paths(self, zotero, store):
        ocean = zotero.add_collection("COLL1111", "Oceanography")
        tides = zotero.add_collection("COLL2222", "Tides", parent=ocean)
        item = zotero.add("AAAA2222", title="Slow Tides")
        zotero.file_in(item, tides)
        library = store.load()
        assert library.collection_paths() == {
            "COLL1111": "Oceanography",
            "COLL2222": "Oceanography / Tides",
        }
        assert library.items[0].collections == ["COLL2222"]


class TestRefusing:
    def test_a_version_it_does_not_know(self, tmp_path):
        Zotero(tmp_path / "Z", version=999)
        store = zoterosql.Database(str(tmp_path / "Z"), print)
        with pytest.raises(ZoteroError, match="version 999"):
            store.load()

    def test_a_database_zotero_holds(self, zotero, store):
        item = zotero.add("AAAA2222", title="Slow Tides")
        assert item
        library = store.load()
        holder = sqlite3.connect(zotero.path, isolation_level=None)
        holder.execute("BEGIN EXCLUSIVE")
        try:
            assert "close it first" in store.writable()
            with pytest.raises(ZoteroError, match="close it first"):
                store.update(library.items[0], {"date": "2021"})
        finally:
            holder.close()
        assert store.writable() == ""


class TestChanging:
    def test_the_database_is_kept_once_a_run(self, zotero, store):
        zotero.add("AAAA2222", title="Slow Tides")
        before = zotero.path.read_bytes()
        item = store.load().items[0]
        store.update(item, {"date": "2021"})
        store.update(item, {"date": "2022"})
        copy, = zotero.folder.glob("zotero.sqlite.pre-ingest-papers-*")
        assert copy.read_bytes() == before

    def test_a_new_item_is_one_zotero_would_sync(self, zotero, store):
        item = store.create(
            "journalArticle", {"title": "Slow Tides", "date": "2021-07",
                               "repository": "not a field of this type"},
            [Creator("Ilse", "Voss"), Creator("", "Tide Group")], "Moons")
        assert _state(zotero, item.key) == (0, 0)
        found, = store.load().items
        assert found.fields == {"title": "Slow Tides", "date": "2021-07"}
        assert found.creators == item.creators
        assert ("2021-07-00 2021-07",) in zotero.ask(
            "SELECT value FROM itemDataValues")
        assert zotero.ask("SELECT fieldMode FROM creators WHERE lastName = "
                          "'Tide Group'") == [(1,)]
        assert zotero.ask("SELECT collectionName FROM collections JOIN "
                          "collectionItems USING (collectionID)") == [
                              ("Moons",)]

    def test_a_change_keeps_the_version_and_asks_for_a_sync(self, zotero,
                                                           store):
        zotero.add("AAAA2222", title="Slow Tides", url="http://x")
        store.update(store.load().items[0], {"date": "2021", "url": ""})
        assert _state(zotero, "AAAA2222") == (5, 0)
        assert store.load().items[0].fields == {"title": "Slow Tides",
                                                "date": "2021"}

    def test_filing_adds_collections_without_dropping_existing_ones(
            self, zotero, store):
        ocean = zotero.add_collection("COLL1111", "Oceanography")
        zotero.add_collection("COLL2222", "Tides", ocean)
        item_id = zotero.add("AAAA2222", title="Slow Tides")
        zotero.file_in(item_id, ocean)
        item, = store.load().items
        store.file(item, ["COLL2222"])
        assert item.collections == ["COLL1111", "COLL2222"]
        assert sorted(store.load().items[0].collections) == [
            "COLL1111", "COLL2222"]
        assert _state(zotero, "AAAA2222") == (5, 0)

    def test_tagging_adds_new_tags_and_skips_existing(self, zotero, store):
        item_id = zotero.add("AAAA2222", title="Slow Tides")
        with zotero.open() as db:
            db.execute("INSERT INTO tags VALUES (1, 'moon')")
            db.execute("INSERT INTO itemTags VALUES (?, 1, 0)", (item_id,))
        item, = store.load().items
        store.tag(item, [("moon", 1), ("tide", 0), ("auto", 1), ("tide", 1)])
        assert item.tags == [("moon", 0), ("tide", 0), ("auto", 1)]
        assert sorted(store.load().items[0].tags) == [
            ("auto", 1), ("moon", 0), ("tide", 0)]
        assert _state(zotero, "AAAA2222") == (5, 0)
        with zotero.open() as db:
            db.execute("UPDATE items SET synced = 1 WHERE key = 'AAAA2222'")
        store.tag(item, [("moon", 0), ("tide", 0)])
        assert _state(zotero, "AAAA2222") == (5, 1)

    def test_a_new_type_drops_the_fields_it_has_not(self, zotero, store):
        zotero.add("AAAA2222", "preprint", title="Slow Tides",
                   repository="arXiv", extra="arXiv:2101.00001")
        store.update(store.load().items[0], {"publicationTitle": "Tides"},
                     None, "journalArticle")
        found, = store.load().items
        assert found.item_type == "journalArticle"
        assert found.fields == {"title": "Slow Tides", "publicationTitle":
                                "Tides", "extra": "arXiv:2101.00001"}

    def test_a_pdf_is_stored_under_its_item(self, zotero, store, tmp_path):
        zotero.add("AAAA2222", title="Slow Tides")
        (tmp_path / "in.pdf").write_bytes(b"%PDF-new")
        store.attach(store.load().items[0], str(tmp_path / "in.pdf"),
                     "Voss - Slow Tides.pdf")
        pdf, = store.load().items[0].pdfs
        with open(store.path_of(pdf), "rb") as handle:
            assert handle.read() == b"%PDF-new"
        assert (tmp_path / "in.pdf").exists()

    def test_a_pdf_that_cannot_be_read_leaves_nothing(self, zotero, store,
                                                     tmp_path):
        zotero.add("AAAA2222", title="Slow Tides")
        with pytest.raises(ZoteroError):
            store.attach(store.load().items[0], str(tmp_path / "gone.pdf"),
                         "x.pdf")
        assert not store.load().items[0].attachments
        assert list((zotero.folder / "storage").iterdir()) == []

    def test_a_rename_moves_the_file_and_the_row(self, zotero, store):
        item = zotero.add("AAAA2222", title="Slow Tides")
        old = zotero.add_pdf("PDFF2222", "a.pdf", item)
        store.rename(store.load().items[0].pdfs[0], "b.pdf")
        assert not old.exists() and old.with_name("b.pdf").exists()
        assert store.load().items[0].pdfs[0].filename == "b.pdf"

    def test_a_rename_never_takes_another_files_name(self, zotero, store):
        item = zotero.add("AAAA2222", title="Slow Tides")
        old = zotero.add_pdf("PDFF2222", "a.pdf", item)
        old.with_name("b.pdf").write_bytes(b"somebody's")
        with pytest.raises(ZoteroError, match="already there"):
            store.rename(store.load().items[0].pdfs[0], "b.pdf")
        assert old.exists()
        assert old.with_name("b.pdf").read_bytes() == b"somebody's"

    def test_a_merge_moves_everything_and_leaves_a_trail(self, zotero, store):
        one = zotero.add("AAAA2222", title="Slow Tides")
        two = zotero.add("BBBB2222", title="Slow Tides")
        zotero.add_pdf("PDFF2222", "a.pdf", two)
        note = zotero.add("NNNN2222", "note")
        with zotero.open() as db:
            db.execute("INSERT INTO itemNotes VALUES (?, ?, 'n', 'n')",
                       (note, two))
            db.execute("INSERT INTO tags VALUES (1, 'moon')")
            db.execute("INSERT INTO itemTags VALUES (?, 1, 0)", (two,))
        library = store.load()
        survivor, twin = sorted(library.items, key=lambda item: item.key)
        store.merge(survivor, twin)
        left, = store.load().items
        assert left.key == "AAAA2222" and one
        assert [pdf.key for pdf in left.pdfs] == ["PDFF2222"]
        assert left.notes == ["NNNN2222"] and left.tags == [("moon", 0)]
        assert zotero.trashed() == {"BBBB2222"}
        # by which a document that cites the twin finds the survivor
        assert zotero.ask("SELECT predicate, object FROM itemRelations JOIN "
                          "relationPredicates USING (predicateID)") == [
            ("dc:replaces", "http://zotero.org/users/77/items/BBBB2222")]
