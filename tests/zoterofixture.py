"""A Zotero database small enough to make for a test: the tables, constraints
and rows medialib.lib.zoterosql reads and writes, as Zotero 7 has them."""

from __future__ import annotations

import sqlite3
from pathlib import Path

_SCHEMA = """
CREATE TABLE version (schema TEXT PRIMARY KEY, version INT NOT NULL);
CREATE TABLE settings (setting TEXT, key TEXT, value, PRIMARY KEY (setting, key));
CREATE TABLE libraries (libraryID INTEGER PRIMARY KEY, type TEXT NOT NULL);
CREATE TABLE itemTypes (itemTypeID INTEGER PRIMARY KEY, typeName TEXT);
CREATE TABLE fields (fieldID INTEGER PRIMARY KEY, fieldName TEXT);
CREATE TABLE itemTypeFields (itemTypeID INT, fieldID INT);
CREATE TABLE creatorTypes (creatorTypeID INTEGER PRIMARY KEY, creatorType TEXT);
CREATE TABLE items (itemID INTEGER PRIMARY KEY, itemTypeID INT NOT NULL,
  dateAdded TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  dateModified TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  clientDateModified TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  libraryID INT NOT NULL REFERENCES libraries(libraryID), key TEXT NOT NULL,
  version INT NOT NULL DEFAULT 0, synced INT NOT NULL DEFAULT 0,
  UNIQUE (libraryID, key));
CREATE TABLE itemDataValues (valueID INTEGER PRIMARY KEY, value UNIQUE);
CREATE TABLE itemData (itemID INT REFERENCES items(itemID), fieldID INT,
  valueID REFERENCES itemDataValues(valueID), PRIMARY KEY (itemID, fieldID));
CREATE TABLE creators (creatorID INTEGER PRIMARY KEY, firstName TEXT,
  lastName TEXT, fieldMode INT, UNIQUE (lastName, firstName, fieldMode));
CREATE TABLE itemCreators (itemID INT NOT NULL REFERENCES items(itemID),
  creatorID INT NOT NULL REFERENCES creators(creatorID),
  creatorTypeID INT NOT NULL DEFAULT 1, orderIndex INT NOT NULL DEFAULT 0,
  UNIQUE (itemID, orderIndex));
CREATE TABLE collections (collectionID INTEGER PRIMARY KEY,
  collectionName TEXT NOT NULL, parentCollectionID INT DEFAULT NULL,
  clientDateModified TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  libraryID INT NOT NULL, key TEXT NOT NULL, version INT NOT NULL DEFAULT 0,
  synced INT NOT NULL DEFAULT 0);
CREATE TABLE collectionItems (collectionID INT NOT NULL, itemID INT NOT NULL,
  orderIndex INT NOT NULL DEFAULT 0, PRIMARY KEY (collectionID, itemID));
CREATE TABLE tags (tagID INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE itemTags (itemID INT NOT NULL, tagID INT NOT NULL,
  type INT NOT NULL, PRIMARY KEY (itemID, tagID));
CREATE TABLE itemNotes (itemID INTEGER PRIMARY KEY, parentItemID INT,
  note TEXT, title TEXT);
CREATE TABLE itemAttachments (itemID INTEGER PRIMARY KEY, parentItemID INT,
  linkMode INT, contentType TEXT, charsetID INT, path TEXT,
  syncState INT DEFAULT 0, storageModTime INT, storageHash TEXT);
CREATE TABLE itemAnnotations (itemID INTEGER PRIMARY KEY,
  parentItemID INT NOT NULL);
CREATE TABLE deletedItems (itemID INTEGER PRIMARY KEY,
  dateDeleted DEFAULT CURRENT_TIMESTAMP NOT NULL);
CREATE TABLE relationPredicates (predicateID INTEGER PRIMARY KEY,
  predicate TEXT UNIQUE);
CREATE TABLE itemRelations (itemID INT NOT NULL, predicateID INT NOT NULL,
  object TEXT NOT NULL, PRIMARY KEY (itemID, predicateID, object));
INSERT INTO libraries VALUES (1, 'user');
INSERT INTO settings VALUES ('account', 'userID', 77);
"""

_COMMON = ("title", "date", "abstractNote", "url", "language", "shortTitle",
           "extra", "accessDate", "libraryCatalog")
TYPES = {
    "journalArticle": (*_COMMON, "DOI", "publicationTitle", "volume", "pages"),
    "preprint": (*_COMMON, "DOI", "repository", "archiveID"),
    "conferencePaper": (*_COMMON, "DOI", "proceedingsTitle"),
    "document": (*_COMMON, "publisher"),
    "attachment": (), "note": (), "annotation": ()}


class Zotero:
    """A data folder with a database in it, filled by hand."""

    def __init__(self, folder: Path, version: int = 123) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "zotero.sqlite"
        with self.open() as db:
            db.executescript(_SCHEMA)
            db.execute("INSERT INTO version VALUES ('userdata', ?)", (version,))
            names = sorted({name for names in TYPES.values()
                            for name in names})
            db.executemany("INSERT INTO fields (fieldName) VALUES (?)",
                           [(name,) for name in names])
            for kind, taken in TYPES.items():
                db.execute("INSERT INTO itemTypes (typeName) VALUES (?)",
                           (kind,))
                db.executemany(
                    "INSERT INTO itemTypeFields SELECT itemTypeID, fieldID "
                    "FROM itemTypes, fields WHERE typeName = ? AND "
                    "fieldName = ?", [(kind, name) for name in taken])
            db.executemany("INSERT INTO creatorTypes (creatorType) VALUES (?)",
                           [("author",), ("editor",)])

    def open(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def ask(self, sql: str, *values) -> list:
        db = self.open()
        try:
            return db.execute(sql, values).fetchall()
        finally:
            db.close()

    def add(self, key: str, kind: str = "journalArticle", creators=(),
            **fields) -> int:
        """An item, synced and at version 5, as one Zotero made would be."""
        with self.open() as db:
            item = db.execute(
                "INSERT INTO items (itemTypeID, libraryID, key, version, "
                "synced) SELECT itemTypeID, 1, ?, 5, 1 FROM itemTypes WHERE "
                "typeName = ?", (key, kind)).lastrowid
            for name, value in fields.items():
                db.execute("INSERT OR IGNORE INTO itemDataValues (value) "
                           "VALUES (?)", (value,))
                db.execute(
                    "INSERT INTO itemData SELECT ?, fieldID, valueID FROM "
                    "fields, itemDataValues WHERE fieldName = ? AND value = ?",
                    (item, name, value))
            for order, (first, last, role) in enumerate(creators):
                db.execute("INSERT OR IGNORE INTO creators (firstName, "
                           "lastName, fieldMode) VALUES (?, ?, 0)",
                           (first, last))
                db.execute(
                    "INSERT INTO itemCreators SELECT ?, creatorID, "
                    "creatorTypeID, ? FROM creators, creatorTypes WHERE "
                    "firstName = ? AND lastName = ? AND creatorType = ?",
                    (item, order, first, last, role))
        return int(item or 0)

    def add_pdf(self, key: str, name: str, parent: int | None = None,
                content: bytes = b"%PDF-old", annotated: bool = False) -> Path:
        item = self.add(key, "attachment")
        with self.open() as db:
            db.execute("INSERT INTO itemAttachments (itemID, parentItemID, "
                       "linkMode, contentType, path) VALUES "
                       "(?, ?, 0, 'application/pdf', ?)",
                       (item, parent, "storage:" + name))
        if annotated:
            mark = self.add(key[:-1] + "Z", "annotation")
            with self.open() as db:
                db.execute("INSERT INTO itemAnnotations VALUES (?, ?)",
                           (mark, item))
        path = self.folder / "storage" / key / name
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
        return path

    def trashed(self) -> set[str]:
        return {row[0] for row in self.ask(
            "SELECT key FROM deletedItems JOIN items USING (itemID)")}

    def add_collection(self, key: str, name: str,
                       parent: int | None = None) -> int:
        with self.open() as db:
            return int(db.execute(
                "INSERT INTO collections (collectionName, parentCollectionID, "
                "libraryID, key) VALUES (?, ?, 1, ?)",
                (name, parent, key)).lastrowid or 0)

    def file_in(self, item_id: int, collection_id: int) -> None:
        with self.open() as db:
            db.execute("INSERT OR IGNORE INTO collectionItems "
                       "(collectionID, itemID) VALUES (?, ?)",
                       (collection_id, item_id))
