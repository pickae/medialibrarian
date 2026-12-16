"""A Zotero library read and changed through a running Zotero's local API.

The API is Zotero's web API answered by the program itself, on this machine and
without the network. Reading it needs "Allow other applications on this
computer to communicate with Zotero" in Zotero's settings. Writing needs Zotero
10, and a key Zotero hands out once its user has said yes in a dialog: "Always
Allow", because a key given for once is spent by the first change. The key is
kept in a file of its own beside the settings, readable by the user alone.

Changing a stored file's name through the API changes what Zotero calls it and
not the file, so :meth:`Api.rename` sees to the file itself: it is there under
both names until Zotero has taken the new one.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from typing import NamedTuple

from medialib.lib import paperpdf, settings
from medialib.lib.papers import Creator
from medialib.lib.zotero import (
    REPLACES,
    URL_VARIABLE,
    Attachment,
    Collection,
    Item,
    Library,
    ZoteroError,
)

__all__ = ["KEY_VARIABLE", "WRITES_SINCE", "Api", "Running", "running"]

KEY_VARIABLE = "zoteroApiKey"

# The first Zotero whose local API takes changes.
WRITES_SINCE = 10

_LIBRARY = "/api/users/0"
_APP = "ingest-papers"

# How long Zotero may take over a request, and over one that waits for its
# user to answer a dialog.
_SECONDS = 120
_DIALOG_SECONDS = 600


class Running(NamedTuple):
    """A Zotero that answered: where, and its version, "" where it did not
    say."""
    url: str
    version: str

    @property
    def major(self) -> int:
        head = self.version.split(".")[0]
        return int(head) if head.isdigit() else 0


class _Reply(NamedTuple):
    status: int
    headers: dict[str, str]
    body: bytes


# Never through a proxy the environment names: this is the machine itself.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _send(method: str, url: str, headers: dict[str, str],
          body: bytes | None, seconds: float) -> _Reply:
    request = urllib.request.Request(url, data=body, headers=headers,
                                     method=method)
    try:
        with _OPENER.open(request, timeout=seconds) as reply:
            return _Reply(reply.status, {name.lower(): value for name, value
                                         in reply.headers.items()},
                          reply.read())
    except urllib.error.HTTPError as error:
        return _Reply(error.code, {name.lower(): value for name, value
                                   in error.headers.items()}, error.read())
    except OSError as error:
        raise ZoteroError("Zotero at %s does not answer: %s" % (
            url, getattr(error, "reason", error))) from error


def running(send: Callable = _send) -> Running | None:
    """The Zotero running on this machine, or at the address the setting
    names."""
    url = settings.value(URL_VARIABLE).strip().rstrip("/")
    if not url:
        return None
    try:
        reply = send("GET", url + "/connector/ping", {}, None, 5)
    except ZoteroError:
        return None
    if reply.status != 200 or b"Zotero" not in reply.body:
        return None
    return Running(url, reply.headers.get("x-zotero-version", ""))


def key_file() -> str:
    return os.path.join(settings.config_home(), "zotero-local-key")


class Api:
    """The library of a running Zotero."""

    def __init__(self, zotero: Running, directory: str,
                 log: Callable[[str], None], send: Callable = _send) -> None:
        self.zotero = zotero
        self.name = "Zotero %s at %s" % (zotero.version or "(version unknown)",
                                         zotero.url)
        self.directory = directory
        self.log = log
        self.send = send
        self._server = ""
        self._key = ""
        self._user = ""

    # --- asking

    def _ask(self, method: str, path: str, body: object = None,
             headers: dict[str, str] | None = None,
             fine: Iterable[int] = (200, 201, 204)) -> _Reply:
        sent = {"Zotero-API-Version": "3", **(headers or {})}
        data: bytes | None = None
        if isinstance(body, bytes):
            data = body
        elif isinstance(body, str):
            data = body.encode("ascii")
            sent["Content-Type"] = "application/x-www-form-urlencoded"
        elif body is not None:
            data = json.dumps(body).encode("utf-8")
            sent["Content-Type"] = "application/json"
        if method != "GET" and self._server:
            sent["Zotero-Server-ID"] = self._server
            if self._key:
                sent["Zotero-API-Key"] = self._key
        seconds = _DIALOG_SECONDS if path.endswith("/authorize") else _SECONDS
        reply = self.send(method, self.zotero.url + path, sent, data, seconds)
        self._server = reply.headers.get("zotero-server-id", self._server)
        if reply.status not in fine:
            said = reply.body.decode("utf-8", "replace").strip()[:200]
            if reply.status == 403 and method == "GET":
                said = ("turn on \"Allow other applications on this computer "
                        "to communicate with Zotero\" in Zotero's settings, "
                        "under Advanced")
            raise ZoteroError("Zotero refused a change or a question (%d): %s"
                              % (reply.status, said))
        return reply

    def _json(self, path: str) -> object:
        try:
            return json.loads(self._ask("GET", path).body)
        except ValueError as error:
            raise ZoteroError("Zotero's answer cannot be read") from error

    def _json_all(self, path: str, page_size: int = 100) -> list:
        """Every page of a list endpoint."""
        reply = self._ask("GET", path)
        try:
            page = json.loads(reply.body)
        except ValueError as error:
            raise ZoteroError("Zotero's answer cannot be read") from error
        if not isinstance(page, list):
            raise ZoteroError("Zotero's answer cannot be read")
        collected = list(page)
        total_header = reply.headers.get("total-results", "")
        total = int(total_header) if total_header.isdigit() else None
        sep = "&" if "?" in path else "?"
        while (len(collected) < total if total is not None
               else len(page) >= page_size):
            if not page:
                break
            next_path = "%s%sstart=%d&limit=%d" % (
                path, sep, len(collected), page_size)
            reply = self._ask("GET", next_path)
            try:
                page = json.loads(reply.body)
            except ValueError as error:
                raise ZoteroError("Zotero's answer cannot be read") from error
            if not isinstance(page, list):
                raise ZoteroError("Zotero's answer cannot be read")
            if not page:
                break
            collected.extend(page)
        return collected

    def writable(self) -> str:
        if self.zotero.major < WRITES_SINCE:
            return ("Zotero %s is running, and its local API cannot be written "
                    "to before Zotero %d: close Zotero and the run changes its "
                    "database instead, or update it" % (
                        self.zotero.version or "(version unknown)",
                        WRITES_SINCE))
        try:
            self._authorize()
        except ZoteroError as error:
            return str(error)
        return ""

    def _authorize(self) -> None:
        """Have a key: the setting's, the one kept from an earlier run, or a
        new one from Zotero's dialog."""
        if self._key:
            return
        self._ask("GET", "/api/")             # learns the server's id
        self._key = settings.value(KEY_VARIABLE).strip()
        if self._key:
            return
        try:
            with open(key_file(), encoding="utf-8") as handle:
                server, _, key = handle.read().strip().partition(" ")
            # A key is one Zotero's: another profile has never heard of it.
            if server == self._server and key:
                self._key = key
                return
        except OSError:
            pass
        self.log("Zotero is asking whether to allow changes: choose \"Always "
                 "Allow\" in its window")
        reply = self._ask("POST", "/api/local/authorize", {"appName": _APP},
                          fine=(200, 403, 429))
        if reply.status == 429:
            raise ZoteroError("Zotero was asked for permission too often: try "
                              "again in %s seconds"
                              % reply.headers.get("retry-after", "a few"))
        if reply.status == 403:
            raise ZoteroError("Zotero was told not to allow changes")
        answer = json.loads(reply.body)
        if not answer.get("remember"):
            raise ZoteroError("Zotero allowed one change only, and a run makes "
                              "more: run it again and choose \"Always Allow\"")
        self._key = str(answer["key"])
        os.makedirs(settings.config_home(), exist_ok=True)
        handle_no = os.open(key_file(), os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                            0o600)
        with os.fdopen(handle_no, "w", encoding="utf-8") as out:
            os.chmod(key_file(), 0o600)
            out.write("%s %s\n" % (self._server, self._key))

    def close(self) -> None:
        """Nothing is held between requests."""

    # --- reading

    def path_of(self, attachment: Attachment) -> str:
        if self.directory:
            return os.path.join(self.directory, "storage", attachment.key,
                                attachment.filename)
        reply = self._ask("GET", "%s/items/%s/file/view/url"
                          % (_LIBRARY, attachment.key))
        address = urllib.parse.urlsplit(reply.body.decode("utf-8").strip())
        return urllib.request.url2pathname(address.path)

    def load(self) -> Library:
        listed = self._json_all(_LIBRARY + "/items?include=data")
        records = [one.get("data") or {} for one in listed]
        for one in listed:
            owner = one.get("library") or {}
            if owner.get("id"):
                self._user = str(owner["id"])
                break
        annotated = {data.get("parentItem") for data in records
                     if data.get("itemType") == "annotation"}
        items: dict[str, Item] = {}
        for data in records:
            kind = data.get("itemType", "")
            if kind in ("attachment", "note", "annotation", ""):
                continue
            items[data["key"]] = Item(
                data["key"], kind,
                {name: value for name, value in data.items()
                 if isinstance(value, str) and value and name not in (
                     "key", "itemType", "dateAdded", "dateModified")},
                collections=list(data.get("collections") or []),
                tags=[(tag["tag"], int(tag.get("type", 0)))
                      for tag in data.get("tags") or []],
                relations={name: [value] if isinstance(value, str)
                           else list(value) for name, value in
                           (data.get("relations") or {}).items()},
                version=int(data.get("version") or 0),
                added=str(data.get("dateAdded") or ""))
            items[data["key"]].credit(
                (Creator(one.get("firstName", ""), one.get("lastName", "")
                         or one.get("name", "")), one.get("creatorType", ""))
                for one in data.get("creators") or [])
        loose = []
        for data in records:
            parent = data.get("parentItem") or ""
            if data.get("itemType") == "note" and parent in items:
                items[parent].notes.append(data["key"])
            if data.get("itemType") != "attachment" or data.get(
                    "linkMode") not in ("imported_file", "imported_url"):
                continue
            attachment = Attachment(
                data["key"], parent, data.get("filename") or "",
                data.get("contentType") or "", data.get("md5") or "",
                data["key"] in annotated, int(data.get("version") or 0),
                list(data.get("collections") or []))
            if parent in items:
                items[parent].attachments.append(attachment)
            elif not parent:
                loose.append(attachment)
        listed_collections = self._json_all(_LIBRARY + "/collections")
        collections = []
        for one in listed_collections:
            data = one.get("data") or {}
            key, name = data.get("key") or "", data.get("name") or ""
            if not key or not name:
                continue
            parent = data.get("parentCollection")
            collections.append(Collection(
                key, name, parent if isinstance(parent, str) else ""))
        return Library(items.values(), loose, collections)

    # --- changing

    def _patch(self, key: str, change: dict) -> None:
        """Change one item as it is now: the version is asked for right before,
        so Zotero refuses only an edit that came in between."""
        current = self._json("%s/items/%s" % (_LIBRARY, key))
        version = current.get("version") if isinstance(current, dict) else None
        self._ask("PATCH", "%s/items/%s" % (_LIBRARY, key), change,
                  {"If-Unmodified-Since-Version": str(version or 0)})

    def _post(self, what: str, record: dict) -> str:
        reply = json.loads(self._ask("POST", "%s/%s" % (_LIBRARY, what),
                                     [record]).body)
        made = (reply.get("successful") or {}).get("0")
        if made:
            return str(made["key"])
        key = (reply.get("success") or {}).get("0")
        if key:
            return str(key)
        failed = (reply.get("failed") or {}).get("0") or {}
        raise ZoteroError("Zotero did not take the new record: %s"
                          % failed.get("message", "no reason given"))

    def _collection(self, name: str) -> str:
        listed = self._json_all(_LIBRARY + "/collections")
        named = [one["data"] for one in listed if one["data"]["name"] == name]
        named.sort(key=lambda one: bool(one.get("parentCollection")))
        return named[0]["key"] if named else self._post("collections",
                                                        {"name": name})

    def _fields(self, item_type: str, fields: dict[str, str]) -> dict[str, str]:
        """Those of ``fields`` a type has: Zotero refuses a record with a field
        its type does not take."""
        listed = self._json("/api/itemTypeFields?itemType=" + item_type)
        takes = {one["field"] for one in listed} if isinstance(listed, list) \
            else set()
        return {name: value for name, value in fields.items()
                if name in takes}

    @staticmethod
    def _creators(creators: list[Creator]) -> list[dict[str, str]]:
        return [{"creatorType": "author", "firstName": one.first,
                 "lastName": one.last} if one.first
                else {"creatorType": "author", "name": one.last}
                for one in creators if one.first or one.last]

    def create(self, item_type: str, fields: dict[str, str],
               creators: list[Creator], collection: str = "",
               collections: Iterable[str] = ()) -> Item:
        filed = list(collections)
        if collection:
            filed.append(self._collection(collection))
        key = self._post("items", {
            "itemType": item_type, **self._fields(item_type, fields),
            "creators": self._creators(creators),
            "collections": sorted(set(filed)), "tags": [], "relations": {}})
        return Item(key, item_type, dict(fields), list(creators),
                    collections=filed)

    def update(self, item: Item, fields: dict[str, str],
               creators: list[Creator] | None = None,
               item_type: str = "") -> None:
        kind = item_type or item.item_type
        change: dict = dict(self._fields(kind, fields))
        if kind != item.item_type:
            change["itemType"] = kind
        if creators is not None:
            change["creators"] = self._creators(creators)
        self._patch(item.key, change)
        item.item_type = kind
        item.fields.update(fields)
        if creators is not None:
            item.creators = list(creators)

    def file(self, item: Item, collections: Iterable[str]) -> None:
        merged = sorted({*item.collections, *collections})
        if merged == sorted(item.collections):
            return
        self._patch(item.key, {"collections": merged})
        item.collections = merged

    def tag(self, item: Item, tags: Iterable[tuple[str, int]]) -> None:
        known = {name for name, _kind in item.tags}
        added: list[tuple[str, int]] = []
        for name, kind in tags:
            if name and name not in known:
                known.add(name)
                added.append((name, kind))
        if not added:
            return
        merged = [*item.tags, *added]
        self._patch(item.key, {
            "tags": [{"tag": name, "type": kind} for name, kind in merged]})
        item.tags = merged

    def attach(self, item: Item, source: str, filename: str) -> Attachment:
        key = self._post("items", {
            "itemType": "attachment", "linkMode": "imported_file",
            "parentItem": item.key, "title": "PDF", "filename": filename,
            "contentType": "application/pdf", "tags": [], "relations": {}})
        attachment = Attachment(key, item.key, filename, "application/pdf")
        try:
            self._upload(attachment, source)
        except (OSError, ValueError, KeyError, ZoteroError) as error:
            # An attachment without its file is worse than none.
            self.trash(attachment)
            raise ZoteroError("the PDF could not be stored: %s"
                              % error) from error
        item.attachments.append(attachment)
        return attachment

    def _upload(self, attachment: Attachment, source: str) -> None:
        with open(source, "rb") as handle:
            data = handle.read()
        path = "%s/items/%s/file" % (_LIBRARY, attachment.key)
        new = {"If-None-Match": "*"}
        told = json.loads(self._ask("POST", path, urllib.parse.urlencode({
            "md5": paperpdf.md5_of(source), "filename": attachment.filename,
            "filesize": len(data),
            "mtime": int(os.path.getmtime(source) * 1000)}), new).body)
        if told.get("exists"):
            return
        where = urllib.parse.urlsplit(str(told["url"])).path
        self._ask("POST", where, told.get("prefix", "").encode("latin-1")
                  + data + told.get("suffix", "").encode("latin-1"),
                  {"Content-Type": told.get("contentType")
                   or "application/octet-stream"})
        self._ask("POST", path, urllib.parse.urlencode(
            {"upload": told["uploadKey"]}), new)

    def rename(self, attachment: Attachment, filename: str) -> None:
        old = self.path_of(attachment)
        new = os.path.join(os.path.dirname(old), filename)
        try:
            # A second name for the file, which refuses one already taken.
            os.link(old, new)
        except OSError as error:
            raise ZoteroError("%s could not be renamed: %s" % (
                old, error)) from error
        try:
            self._patch(attachment.key, {"filename": filename})
        except ZoteroError:
            os.remove(new)
            raise
        if os.path.lexists(old):
            os.remove(old)
        attachment.filename = filename

    def adopt(self, item: Item, attachment: Attachment) -> None:
        self._patch(attachment.key, {"parentItem": item.key,
                                     "collections": []})
        attachment.parent = item.key
        item.attachments.append(attachment)

    def trash(self, thing: Item | Attachment) -> None:
        self._patch(thing.key, {"deleted": 1})

    def merge(self, survivor: Item, twin: Item) -> None:
        # The children first: a run cut short leaves two items and no orphan.
        for attachment in twin.attachments:
            self._patch(attachment.key, {"parentItem": survivor.key})
            attachment.parent = survivor.key
        for note in twin.notes:
            self._patch(note, {"parentItem": survivor.key})
        replaced = [*survivor.relations.get(REPLACES, []),
                    *twin.relations.get(REPLACES, []),
                    "http://zotero.org/users/%s/items/%s" % (
                        self._user or "0", twin.key)]
        survivor.relations[REPLACES] = list(dict.fromkeys(replaced))
        survivor.collections = sorted({*survivor.collections,
                                       *twin.collections})
        known = {tag for tag, _kind in survivor.tags}
        survivor.tags += [one for one in twin.tags if one[0] not in known]
        self._patch(survivor.key, {
            "collections": survivor.collections,
            "tags": [{"tag": tag, "type": kind}
                     for tag, kind in survivor.tags],
            "relations": survivor.relations})
        self.trash(twin)
        survivor.attachments += twin.attachments
        survivor.notes += twin.notes
        twin.attachments, twin.notes = [], []

