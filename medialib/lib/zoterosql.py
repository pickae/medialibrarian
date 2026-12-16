"""A Zotero library changed in its database, while Zotero is closed.

Zotero does not support this: it keeps its own bookkeeping in the same tables,
and a change it did not make itself is right only if every row it would have
written is there. So the rules here are narrow:

* only the database version these statements were written against is opened
  (:data:`KNOWN_VERSIONS`); any other is refused;
* the database is copied beside itself before the first change of a run;
* every change is one transaction, taken with the database locked, so a
  running Zotero - which holds that lock for as long as it runs - refuses it;
* a changed row is marked unsynced and keeps its version, which is how
  Zotero's own edits reach its sync;
* a file is in place before the row that names it is committed.
"""

from __future__ import annotations

import datetime
import os
import re
import shutil
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager

from medialib.lib import papers, safety
from medialib.lib.papers import Creator
from medialib.lib.zotero import (
    REPLACES,
    Attachment,
    Collection,
    Item,
    Library,
    ZoteroError,
    new_key,
)

__all__ = ["KNOWN_VERSIONS", "Database"]

# The "userdata" schema these statements fit: Zotero 7's.
KNOWN_VERSIONS = frozenset({123})

_STORED_FILE = 0


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime(
        "%Y-%m-%d %H:%M:%S")


def _multipart(date: str) -> str:
    """A date as Zotero stores one: sortable, then as it was written."""
    iso = papers.iso_date(date)
    if iso:
        return "%s %s" % ((iso + "-00-00")[:10], date)
    year = papers.year_of(date)
    return "%s-00-00 %s" % (year, date) if year else date


def _shown(date: str) -> str:
    return re.sub(r"^\d{4}-\d\d-\d\d (?=.)", "", date)


class Database:
    """``zotero.sqlite`` in ``directory``, opened for as long as a call
    takes."""

    name = "the Zotero database (Zotero is closed)"

    def __init__(self, directory: str, log: Callable[[str], None]) -> None:
        self.directory = directory
        self.path = os.path.join(directory, "zotero.sqlite")
        self.log = log
        self._saved = False

    # --- opening

    @contextmanager
    def _open(self, write: bool) -> Iterator[sqlite3.Connection]:
        try:
            db = sqlite3.connect("file:%s?mode=%s" % (
                _uri_path(self.path), "rw" if write else "ro"), uri=True,
                timeout=2, isolation_level=None)
        except sqlite3.Error as error:
            raise ZoteroError("%s cannot be opened: %s" % (
                self.path, error)) from error
        try:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            row = db.execute("SELECT version FROM version WHERE "
                             "schema = 'userdata'").fetchone()
            if row is None or row[0] not in KNOWN_VERSIONS:
                raise ZoteroError(
                    "this Zotero database is version %s, and only %s is known "
                    "here: start Zotero and let the run talk to it instead" % (
                        row[0] if row else "unknown",
                        ", ".join(map(str, sorted(KNOWN_VERSIONS)))))
            yield db
            db.execute("COMMIT")
        except sqlite3.OperationalError as error:
            if "locked" in str(error):
                raise ZoteroError("Zotero is running and holds its database: "
                                  "close it first") from error
            raise ZoteroError("the Zotero database: %s" % error) from error
        except sqlite3.Error as error:
            raise ZoteroError("the Zotero database: %s" % error) from error
        finally:
            if db.in_transaction:
                db.execute("ROLLBACK")
            db.close()

    @contextmanager
    def _changing(self) -> Iterator[sqlite3.Connection]:
        """A change: the database saved first, and the stop key held off until
        the change is whole."""
        with safety.interrupts_held():
            if not self._saved:
                self._save()
            with self._open(write=True) as db:
                yield db

    def _save(self) -> None:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        copy = "%s.pre-ingest-papers-%s" % (self.path, stamp)
        # Taken under the write lock: a copy of a database another process is
        # writing is no copy.
        with self._open(write=True):
            try:
                shutil.copy2(self.path, copy)
            except OSError as error:
                raise ZoteroError("the database could not be copied before "
                                  "changing it: %s" % error) from error
        self._saved = True
        self.log("The database as it was is kept as %s" % copy)

    def writable(self) -> str:
        try:
            with self._open(write=True):
                return ""
        except ZoteroError as error:
            return str(error)

    def close(self) -> None:
        """Nothing is held between calls."""

    # --- reading

    def path_of(self, attachment: Attachment) -> str:
        return os.path.join(self.directory, "storage", attachment.key,
                            attachment.filename)

    def load(self) -> Library:
        with self._open(write=False) as db:
            library = "(SELECT libraryID FROM libraries WHERE type = 'user')"
            here = ("libraryID = %s AND itemID NOT IN "
                    "(SELECT itemID FROM deletedItems)" % library)
            keys = dict(db.execute("SELECT itemID, key FROM items"))
            items = {
                row[0]: Item(row[1], row[2], version=row[3], added=row[4])
                for row in db.execute(
                    "SELECT itemID, key, typeName, version, dateAdded FROM "
                    "items JOIN itemTypes USING (itemTypeID) WHERE %s AND "
                    "typeName NOT IN ('attachment', 'note', 'annotation')"
                    % here)}
            for item_id, name, value in db.execute(
                    "SELECT itemID, fieldName, value FROM itemData JOIN fields "
                    "USING (fieldID) JOIN itemDataValues USING (valueID)"):
                if item_id in items:
                    items[item_id].fields[name] = (
                        _shown(str(value)) if name == "date" else str(value))
            credited: dict[int, list[tuple[Creator, str]]] = {}
            for item_id, first, last, kind in db.execute(
                    "SELECT itemID, firstName, lastName, creatorType FROM "
                    "itemCreators JOIN creators USING (creatorID) JOIN "
                    "creatorTypes USING (creatorTypeID) "
                    "ORDER BY itemID, orderIndex"):
                credited.setdefault(item_id, []).append(
                    (Creator(first or "", last or ""), kind))
            for item_id, item in items.items():
                item.credit(credited.get(item_id, []))
            raw_collections = db.execute(
                "SELECT collectionID, key, collectionName, parentCollectionID "
                "FROM collections WHERE libraryID = %s" % library).fetchall()
            collections = {cid: key for cid, key, _name, _parent
                           in raw_collections}
            tree = [Collection(key, name, collections.get(parent, ""))
                    for _cid, key, name, parent in raw_collections]
            filed: dict[int, list[str]] = {}
            for collection, item_id in db.execute(
                    "SELECT collectionID, itemID FROM collectionItems"):
                if collection in collections:
                    filed.setdefault(item_id, []).append(
                        collections[collection])
            for item_id, tag, kind in db.execute(
                    "SELECT itemID, name, type FROM itemTags JOIN tags "
                    "USING (tagID)"):
                if item_id in items:
                    items[item_id].tags.append((tag, kind))
            for item_id, parent in db.execute(
                    "SELECT itemID, parentItemID FROM itemNotes"):
                if parent in items:
                    items[parent].notes.append(keys[item_id])
            annotated = {row[0] for row in db.execute(
                "SELECT DISTINCT parentItemID FROM itemAnnotations")}
            loose = []
            for item_id, parent, kind, path, md5, version in db.execute(
                    "SELECT itemID, parentItemID, contentType, path, "
                    "storageHash, version FROM itemAttachments JOIN items "
                    "USING (itemID) WHERE %s AND linkMode IN (0, 1)" % here):
                if not str(path or "").startswith("storage:"):
                    continue
                attachment = Attachment(
                    keys[item_id], keys.get(parent, ""), path[8:], kind or "",
                    md5 or "", item_id in annotated, version,
                    filed.get(item_id, []))
                if parent in items:
                    items[parent].attachments.append(attachment)
                elif parent is None:
                    loose.append(attachment)
            for item_id, item in items.items():
                item.collections = filed.get(item_id, [])
            return Library(items.values(), loose, tree)

    # --- changing

    @staticmethod
    def _id(db: sqlite3.Connection, key: str) -> int:
        row = db.execute("SELECT itemID FROM items JOIN libraries USING "
                         "(libraryID) WHERE key = ? AND type = 'user'",
                         (key,)).fetchone()
        if row is None:
            raise ZoteroError("item %s is no longer in the library" % key)
        return int(row[0])

    @staticmethod
    def _touch(db: sqlite3.Connection, item_id: int) -> None:
        now = _now()
        db.execute("UPDATE items SET dateModified = ?, clientDateModified = ?, "
                   "synced = 0 WHERE itemID = ?", (now, now, item_id))

    @staticmethod
    def _insert_item(db: sqlite3.Connection, item_type: str) -> tuple[int, str]:
        key, now = new_key(), _now()
        done = db.execute(
            "INSERT INTO items (itemTypeID, dateAdded, dateModified, "
            "clientDateModified, libraryID, key) SELECT itemTypeID, ?, ?, ?, "
            "libraryID, ? FROM itemTypes, libraries WHERE typeName = ? AND "
            "type = 'user'", (now, now, now, key, item_type))
        if done.rowcount != 1:
            raise ZoteroError("Zotero has no item type %r" % item_type)
        return int(done.lastrowid or 0), key

    @staticmethod
    def _set_fields(db: sqlite3.Connection, item_id: int, item_type: str,
                    fields: dict[str, str]) -> None:
        takes = dict(db.execute(
            "SELECT fieldName, fieldID FROM itemTypeFields JOIN itemTypes "
            "USING (itemTypeID) JOIN fields USING (fieldID) "
            "WHERE typeName = ?", (item_type,)))
        if item_type == "attachment":
            takes["title"] = db.execute("SELECT fieldID FROM fields WHERE "
                                        "fieldName = 'title'").fetchone()[0]
        for name, value in fields.items():
            if name not in takes:
                continue
            if not value:
                db.execute("DELETE FROM itemData WHERE itemID = ? AND "
                           "fieldID = ?", (item_id, takes[name]))
                continue
            stored = _multipart(value) if name == "date" else value
            db.execute("INSERT OR IGNORE INTO itemDataValues (value) "
                       "VALUES (?)", (stored,))
            db.execute(
                "INSERT OR REPLACE INTO itemData (itemID, fieldID, valueID) "
                "SELECT ?, ?, valueID FROM itemDataValues WHERE value = ?",
                (item_id, takes[name], stored))

    @staticmethod
    def _set_creators(db: sqlite3.Connection, item_id: int,
                      creators: list[Creator]) -> None:
        db.execute("DELETE FROM itemCreators WHERE itemID = ?", (item_id,))
        for order, creator in enumerate(
                one for one in creators if one.first or one.last):
            # One name alone is an institution's, which Zotero marks.
            person = (creator.first, creator.last, 0) if creator.first else (
                "", creator.last, 1)
            row = db.execute("SELECT creatorID FROM creators WHERE firstName "
                             "= ? AND lastName = ? AND fieldMode = ?",
                             person).fetchone()
            creator_id = row[0] if row else db.execute(
                "INSERT INTO creators (firstName, lastName, fieldMode) "
                "VALUES (?, ?, ?)", person).lastrowid
            db.execute(
                "INSERT INTO itemCreators (itemID, creatorID, creatorTypeID, "
                "orderIndex) SELECT ?, ?, creatorTypeID, ? FROM creatorTypes "
                "WHERE creatorType = 'author'", (item_id, creator_id, order))

    @staticmethod
    def _collection(db: sqlite3.Connection, name: str) -> int:
        row = db.execute(
            "SELECT collectionID FROM collections JOIN libraries USING "
            "(libraryID) WHERE collectionName = ? AND type = 'user' ORDER BY "
            "parentCollectionID IS NOT NULL, collectionID", (name,)).fetchone()
        if row:
            return int(row[0])
        return int(db.execute(
            "INSERT INTO collections (collectionName, clientDateModified, "
            "libraryID, key) SELECT ?, ?, libraryID, ? FROM libraries "
            "WHERE type = 'user'", (name, _now(), new_key())).lastrowid or 0)

    @staticmethod
    def _file_under(db: sqlite3.Connection, item_id: int,
                    keys: Iterable[str]) -> None:
        for key in keys:
            db.execute("INSERT OR IGNORE INTO collectionItems (collectionID, "
                       "itemID) SELECT collectionID, ? FROM collections "
                       "WHERE key = ?", (item_id, key))

    def create(self, item_type: str, fields: dict[str, str],
               creators: list[Creator], collection: str = "",
               collections: Iterable[str] = ()) -> Item:
        with self._changing() as db:
            item_id, key = self._insert_item(db, item_type)
            self._set_fields(db, item_id, item_type, fields)
            self._set_creators(db, item_id, creators)
            self._file_under(db, item_id, collections)
            if collection:
                db.execute("INSERT OR IGNORE INTO collectionItems "
                           "(collectionID, itemID) VALUES (?, ?)",
                           (self._collection(db, collection), item_id))
        return Item(key, item_type, dict(fields), list(creators),
                    collections=list(collections))

    def update(self, item: Item, fields: dict[str, str],
               creators: list[Creator] | None = None,
               item_type: str = "") -> None:
        with self._changing() as db:
            item_id = self._id(db, item.key)
            if item_type and item_type != item.item_type:
                db.execute("UPDATE items SET itemTypeID = (SELECT itemTypeID "
                           "FROM itemTypes WHERE typeName = ?) WHERE "
                           "itemID = ?", (item_type, item_id))
                db.execute(
                    "DELETE FROM itemData WHERE itemID = ? AND fieldID NOT IN "
                    "(SELECT fieldID FROM itemTypeFields JOIN itemTypes USING "
                    "(itemTypeID) WHERE typeName = ?)", (item_id, item_type))
            self._set_fields(db, item_id, item_type or item.item_type, fields)
            if creators is not None:
                self._set_creators(db, item_id, creators)
            self._touch(db, item_id)
        item.item_type = item_type or item.item_type
        item.fields.update(fields)
        if creators is not None:
            item.creators = list(creators)

    def file(self, item: Item, collections: Iterable[str]) -> None:
        keys = [key for key in collections if key not in item.collections]
        if not keys:
            return
        with self._changing() as db:
            item_id = self._id(db, item.key)
            self._file_under(db, item_id, keys)
            self._touch(db, item_id)
        item.collections = sorted({*item.collections, *keys})

    def tag(self, item: Item, tags: Iterable[tuple[str, int]]) -> None:
        known = {name for name, _kind in item.tags}
        added: list[tuple[str, int]] = []
        for name, kind in tags:
            if name and name not in known:
                known.add(name)
                added.append((name, kind))
        if not added:
            return
        with self._changing() as db:
            item_id = self._id(db, item.key)
            for name, kind in added:
                db.execute("INSERT OR IGNORE INTO tags (name) VALUES (?)",
                           (name,))
                db.execute(
                    "INSERT OR IGNORE INTO itemTags (itemID, tagID, type) "
                    "SELECT ?, tagID, ? FROM tags WHERE name = ?",
                    (item_id, kind, name))
            self._touch(db, item_id)
        item.tags = [*item.tags, *added]

    def attach(self, item: Item, source: str, filename: str) -> Attachment:
        folder = ""
        try:
            with self._changing() as db:
                parent = self._id(db, item.key)
                item_id, key = self._insert_item(db, "attachment")
                folder = os.path.join(self.directory, "storage", key)
                os.makedirs(folder)
                shutil.copyfile(source, os.path.join(folder, filename))
                db.execute(
                    "INSERT INTO itemAttachments (itemID, parentItemID, "
                    "linkMode, contentType, path, syncState) VALUES "
                    "(?, ?, ?, 'application/pdf', ?, 0)",
                    (item_id, parent, _STORED_FILE, "storage:" + filename))
                self._set_fields(db, item_id, "attachment", {"title": "PDF"})
        except (OSError, ZoteroError) as error:
            if folder:
                shutil.rmtree(folder, ignore_errors=True)
            if isinstance(error, ZoteroError):
                raise
            raise ZoteroError("the PDF could not be stored: %s"
                              % error) from error
        attachment = Attachment(key, item.key, filename, "application/pdf")
        item.attachments.append(attachment)
        return attachment

    def rename(self, attachment: Attachment, filename: str) -> None:
        old = self.path_of(attachment)
        new = os.path.join(os.path.dirname(old), filename)
        if os.path.lexists(new) and not _same_file(old, new):
            raise ZoteroError("%s is already there" % new)
        moved = False
        try:
            with self._changing() as db:
                item_id = self._id(db, attachment.key)
                db.execute("UPDATE itemAttachments SET path = ? WHERE "
                           "itemID = ?", ("storage:" + filename, item_id))
                self._touch(db, item_id)
                os.rename(old, new)
                moved = True
        except (OSError, ZoteroError) as error:
            if moved:
                os.rename(new, old)
            if isinstance(error, ZoteroError):
                raise
            raise ZoteroError("%s could not be renamed: %s" % (
                old, error)) from error
        attachment.filename = filename

    def adopt(self, item: Item, attachment: Attachment) -> None:
        with self._changing() as db:
            child = self._id(db, attachment.key)
            # A trigger takes a file that gets a parent out of its collections.
            db.execute("UPDATE itemAttachments SET parentItemID = ? WHERE "
                       "itemID = ?", (self._id(db, item.key), child))
            self._touch(db, child)
        attachment.parent = item.key
        item.attachments.append(attachment)

    def trash(self, thing: Item | Attachment) -> None:
        with self._changing() as db:
            self._trash(db, self._id(db, thing.key))

    def _trash(self, db: sqlite3.Connection, item_id: int) -> None:
        db.execute("INSERT OR IGNORE INTO deletedItems (itemID, dateDeleted) "
                   "VALUES (?, ?)", (item_id, _now()))
        self._touch(db, item_id)

    def merge(self, survivor: Item, twin: Item) -> None:
        with self._changing() as db:
            kept, gone = self._id(db, survivor.key), self._id(db, twin.key)
            for table in ("itemAttachments", "itemNotes"):
                children = [row[0] for row in db.execute(
                    "SELECT itemID FROM %s WHERE parentItemID = ?" % table,
                    (gone,))]
                for child in children:
                    db.execute("UPDATE %s SET parentItemID = ? WHERE itemID = "
                               "?" % table, (kept, child))
                    self._touch(db, child)
            db.execute("INSERT OR IGNORE INTO collectionItems (collectionID, "
                       "itemID) SELECT collectionID, ? FROM collectionItems "
                       "WHERE itemID = ?", (kept, gone))
            db.execute("INSERT OR IGNORE INTO itemTags (itemID, tagID, type) "
                       "SELECT ?, tagID, type FROM itemTags WHERE itemID = ?",
                       (kept, gone))
            # What the twin once replaced, the survivor replaces now.
            db.execute("INSERT OR IGNORE INTO itemRelations (itemID, "
                       "predicateID, object) SELECT ?, predicateID, object "
                       "FROM itemRelations WHERE itemID = ?", (kept, gone))
            db.execute("INSERT OR IGNORE INTO relationPredicates (predicate) "
                       "VALUES (?)", (REPLACES,))
            db.execute("INSERT OR IGNORE INTO itemRelations (itemID, "
                       "predicateID, object) SELECT ?, predicateID, ? FROM "
                       "relationPredicates WHERE predicate = ?",
                       (kept, self._uri(db, twin.key), REPLACES))
            self._touch(db, kept)
            self._trash(db, gone)
        for attachment in twin.attachments:
            attachment.parent = survivor.key
        survivor.attachments += twin.attachments
        survivor.notes += twin.notes
        twin.attachments, twin.notes = [], []

    @staticmethod
    def _uri(db: sqlite3.Connection, key: str) -> str:
        """What Zotero calls an item in a relation: by the account it syncs to,
        else by the library's own local name."""
        found = {name: value for name, value in db.execute(
            "SELECT key, value FROM settings WHERE setting = 'account'")}
        user = found.get("userID") or "local/%s" % found.get("localUserKey", "")
        return "http://zotero.org/users/%s/items/%s" % (user, key)


def _uri_path(path: str) -> str:
    return path.replace("%", "%25").replace("?", "%3f").replace("#", "%23")


def _same_file(one: str, other: str) -> bool:
    try:
        return os.path.samefile(one, other)
    except OSError:
        return False
