"""A running Zotero read and changed over its local API - medialib.lib.zoteroapi,
with Zotero stood in for by what its documentation says it answers."""

from __future__ import annotations

import json
import os
import stat
import urllib.parse

import pytest

from medialib.lib import zotero, zoteroapi
from medialib.lib.papers import Creator
from medialib.lib.zotero import ZoteroError

pytestmark = pytest.mark.fs

KEY = "k" * 32


class Server:
    """Zotero 10's local API, as far as it is used."""

    def __init__(self, version="10.0.10", remember=True, allow=True,
                 page_size=None, send_total=False):
        self.version = version
        self.remember = remember
        self.allow = allow
        self.page_size = page_size
        self.send_total = send_total
        self.items = {}
        self.collections = []
        self.calls = []
        self.files = {}
        self.refuse = ""

    def add(self, key, kind="journalArticle", **data):
        self.items[key] = {"key": key, "version": 3, "itemType": kind, **data}

    def add_collection(self, key, name, parent=False):
        self.collections.append({
            "data": {"key": key, "name": name, "parentCollection": parent}})

    def _slice(self, rows, query):
        if self.page_size is None:
            return rows, {}
        start = int(query.get("start", ["0"])[0])
        end = start + self.page_size
        extra = {"total-results": str(len(rows))} if self.send_total else {}
        return rows[start:end], extra

    def __call__(self, method, url, headers, body, _seconds):
        parts = urllib.parse.urlsplit(url)
        path = parts.path
        query = urllib.parse.parse_qs(parts.query)
        self.calls.append((method, path, headers, body))
        status, answer, extra = self.answer(method, path, headers, body, query)
        return zoteroapi._Reply(
            status, {"zotero-server-id": "server1",
                     "x-zotero-version": self.version, **extra},
            answer if isinstance(answer, bytes)
            else json.dumps(answer).encode())

    def answer(self, method, path, headers, body, query=None):
        query = query or {}
        if path in ("/connector/ping", "/api/"):
            return 200, b"Zotero is running", {}
        if path == "/api/local/authorize":
            return (200, {"key": KEY, "remember": self.remember}, {}
                    ) if self.allow else (403, {"denied": True}, {})
        if path.startswith("/api/local/uploads/"):
            self.files[path.rsplit("/", 1)[1]] = body
            return 201, b"", {}
        if method != "GET" and (headers.get("Zotero-API-Key") != KEY or
                                headers.get("Zotero-Server-ID") != "server1"):
            return 401, b"API key required", {}
        if method != "GET" and self.refuse and self.refuse in path + str(body):
            return 400, b"no", {}
        if path == "/api/itemTypeFields":
            return 200, [{"field": name} for name in ("title", "date", "DOI")], {}
        what = path.removeprefix("/api/users/0/")
        if what == "items" and method == "GET":
            rows = [{"data": item, "library": {"id": 77}}
                    for item in self.items.values()]
            page, extra = self._slice(rows, query)
            return 200, page, extra
        if what == "items":
            record, = json.loads(body)
            key = "NEW%05d" % len(self.items)
            self.items[key] = {"key": key, "version": 1, **record}
            return 200, {"successful": {"0": {"key": key}}}, {}
        if what == "collections":
            if method == "GET":
                page, extra = self._slice(self.collections, query)
                return 200, page, extra
            return 200, {"successful": {"0": {"key": "COLL2222"}}}, {}
        if what.endswith("/file"):
            if b"upload=" in body:
                return 204, b"", {}
            return 200, {"url": "http://127.0.0.1:23119/api/local/uploads/u1",
                         "uploadKey": "u1", "prefix": "", "suffix": "",
                         "contentType": "application/octet-stream"}, {}
        item = self.items[what.split("/")[1]]
        if method == "PATCH":
            assert headers["If-Unmodified-Since-Version"] == str(
                item["version"])
            item.update(json.loads(body), version=item["version"] + 1)
            return 204, b"", {}
        return 200, item, {}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return tmp_path


def _api(server, home):
    found = zoteroapi.running(server)
    return zoteroapi.Api(found, str(home), lambda _line: None, server)


class TestFinding:
    def test_the_one_that_answers(self):
        assert zoteroapi.running(Server()).major == 10

    def test_none(self):
        assert zoteroapi.running() is None

    def test_one_too_old_to_write_to_says_so(self, home):
        why = _api(Server("7.0.30"), home).writable()
        assert "close Zotero" in why

    def test_an_old_one_can_still_be_read(self, home, monkeypatch):
        server = Server("7.0.30")
        monkeypatch.setattr(zoteroapi, "running",
                            lambda: zoteroapi.Running("http://z", "7.0.30"))
        assert zotero.connect(print, writing=False).name.startswith("Zotero 7")
        with pytest.raises(ZoteroError, match="close Zotero"):
            zotero.connect(print, writing=True)
        assert not server.calls

    def test_windows_appdata_profile_discovery(self, home, monkeypatch):
        monkeypatch.delenv(zotero.DATA_DIR_VARIABLE, raising=False)
        fake_home = home / "user"
        fake_home.mkdir()
        monkeypatch.setattr(os.path, "expanduser", lambda p: (
            str(fake_home) + p[1:] if p.startswith("~") else p))
        appdata = home / "appdata"
        zotero_ini_dir = appdata / "Zotero" / "Zotero"
        rel_profile = zotero_ini_dir / "Profiles" / "rel.default"
        abs_profile = home / "abs-profile"
        rel_profile.mkdir(parents=True)
        abs_profile.mkdir(parents=True)
        data = home / "custom-data"
        data.mkdir()
        (data / "zotero.sqlite").write_bytes(b"")
        escaped = str(data).replace("\\", "\\\\")
        (abs_profile / "prefs.js").write_text(
            'user_pref("extensions.zotero.dataDir", "%s");\n' % escaped,
            encoding="utf-8")
        (zotero_ini_dir / "profiles.ini").write_text(
            "[Profile0]\nName=other\nIsRelative=1\nPath=Profiles/rel.default\n"
            "[Profile1]\nName=default\nIsRelative=0\nPath=%s\nDefault=1\n"
            % abs_profile, encoding="utf-8")
        monkeypatch.setenv("APPDATA", str(appdata))
        assert zotero._profile_dirs() == [
            str(abs_profile),
            os.path.join(str(zotero_ini_dir), "Profiles/rel.default"),
        ]
        assert zotero.data_dir() == str(data)


class TestThePermission:
    def test_the_key_is_asked_for_once_and_kept_privately(self, home):
        server = Server()
        assert _api(server, home).writable() == ""
        assert _api(server, home).writable() == ""
        asked = [call for call in server.calls if "authorize" in call[1]]
        assert len(asked) == 1
        assert json.loads(asked[0][3]) == {"appName": "ingest-papers"}
        if os.name == "posix":
            mode = os.stat(zoteroapi.key_file()).st_mode
            assert stat.S_IMODE(mode) == 0o600

    def test_a_key_for_one_change_is_not_enough(self, home):
        assert "Always Allow" in _api(Server(remember=False), home).writable()
        assert not os.path.exists(zoteroapi.key_file())

    def test_a_no_is_a_no(self, home):
        assert "not to allow" in _api(Server(allow=False), home).writable()


class TestReading:
    def test_an_item_with_its_children(self, home):
        server = Server()
        server.add("AAAA2222", title="Slow Tides", date="2021",
                   creators=[{"creatorType": "author", "firstName": "Ilse",
                              "lastName": "Voss"},
                             {"creatorType": "editor", "name": "Tides Ltd"}])
        server.add("PDFF2222", "attachment", parentItem="AAAA2222",
                   linkMode="imported_file", filename="a.pdf",
                   contentType="application/pdf")
        server.add("MARK2222", "annotation", parentItem="PDFF2222")
        server.add("NOTE2222", "note", parentItem="AAAA2222")
        item, = _api(server, home).load().items
        assert item.creators == [Creator("Ilse", "Voss")]
        assert not item.only_authors
        assert item.pdfs[0].annotated and item.notes == ["NOTE2222"]

    def test_collections_are_loaded_with_their_hierarchy(self, home):
        server = Server()
        server.add_collection("C1", "Oceanography", parent=False)
        server.add_collection("C2", "Tides", parent="C1")
        library = _api(server, home).load()
        assert library.collection_paths() == {
            "C1": "Oceanography",
            "C2": "Oceanography / Tides",
        }

    def test_load_paginates_items_and_collections_with_total_results(
            self, home):
        server = Server(page_size=2, send_total=True)
        for i in range(5):
            server.add("ITEM%04d" % i, title="Paper %d" % i)
        for i in range(3):
            server.add_collection("COLL%04d" % i, "Folder %d" % i)
        library = _api(server, home).load()
        assert len(library.items) == 5
        assert len(library.collections) == 3
        item_gets = [c for c in server.calls
                     if c[0] == "GET" and c[1].endswith("/items")]
        coll_gets = [c for c in server.calls
                     if c[0] == "GET" and c[1].endswith("/collections")]
        assert len(item_gets) == 3
        assert len(coll_gets) == 2

    def test_load_paginates_without_total_results_header(self, home):
        server = Server(page_size=100, send_total=False)
        for i in range(105):
            server.add("ITEM%04d" % i, title="Paper %d" % i)
        library = _api(server, home).load()
        assert len(library.items) == 105
        item_gets = [c for c in server.calls
                     if c[0] == "GET" and c[1].endswith("/items")]
        assert len(item_gets) == 2


class TestChanging:
    @pytest.fixture
    def server(self):
        server = Server()
        server.add("AAAA2222", title="Slow Tides", collections=["C1"])
        return server

    @pytest.fixture
    def api(self, server, home):
        api = _api(server, home)
        assert api.writable() == ""
        return api

    def test_a_new_item_has_only_the_fields_of_its_type(self, server, api):
        item = api.create("journalArticle", {"title": "T", "volume": "3"},
                          [Creator("", "Tide Group")], "Moons")
        made = server.items[item.key]
        assert made["title"] == "T" and "volume" not in made
        assert made["creators"] == [{"creatorType": "author",
                                     "name": "Tide Group"}]
        assert made["collections"] == ["COLL2222"]

    def test_a_pdf_goes_up_in_three_steps(self, server, api, tmp_path):
        (tmp_path / "in.pdf").write_bytes(b"%PDF-new")
        item, = api.load().items
        attachment = api.attach(item, str(tmp_path / "in.pdf"), "b.pdf")
        assert server.files == {"u1": b"%PDF-new"}
        assert server.items[attachment.key]["parentItem"] == "AAAA2222"
        assert server.calls[-1][3] == b"upload=u1"

    def test_a_record_whose_pdf_did_not_go_up_is_trashed(self, server, api,
                                                        tmp_path):
        (tmp_path / "in.pdf").write_bytes(b"%PDF-new")
        item, = api.load().items
        server.refuse = "/file"
        with pytest.raises(ZoteroError):
            api.attach(item, str(tmp_path / "in.pdf"), "b.pdf")
        assert not item.attachments
        assert [one["deleted"] for one in server.items.values()
                if one["itemType"] == "attachment"] == [1]

    def _stored(self, server, home):
        server.add("PDFF2222", "attachment", parentItem="AAAA2222",
                   linkMode="imported_file", filename="a.pdf")
        path = home / "storage" / "PDFF2222" / "a.pdf"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"%PDF")
        return path

    def test_a_rename_is_the_file_and_the_record(self, server, api, home):
        path = self._stored(server, home)
        api.rename(api.load().items[0].pdfs[0], "b.pdf")
        assert [one.name for one in path.parent.iterdir()] == ["b.pdf"]
        assert server.items["PDFF2222"]["filename"] == "b.pdf"

    def test_a_rename_zotero_refuses_leaves_the_file(self, server, api, home):
        path = self._stored(server, home)
        server.refuse = "filename"
        with pytest.raises(ZoteroError):
            api.rename(api.load().items[0].pdfs[0], "b.pdf")
        assert [one.name for one in path.parent.iterdir()] == ["a.pdf"]

    def test_a_merge(self, server, api):
        server.add("BBBB2222", title="Slow Tides", collections=["C2"],
                   tags=[{"tag": "moon"}])
        server.add("NOTE2222", "note", parentItem="BBBB2222")
        one, two = api.load().items
        api.merge(one, two)
        left = server.items["AAAA2222"]
        assert left["collections"] == ["C1", "C2"]
        assert left["tags"] == [{"tag": "moon", "type": 0}]
        assert left["relations"] == {
            "dc:replaces": ["http://zotero.org/users/77/items/BBBB2222"]}
        assert server.items["NOTE2222"]["parentItem"] == "AAAA2222"
        assert server.items["BBBB2222"]["deleted"] == 1

    def test_filing_adds_collections_without_dropping_existing_ones(
            self, server, api):
        item, = api.load().items
        api.file(item, ["C2"])
        assert item.collections == ["C1", "C2"]
        assert server.items["AAAA2222"]["collections"] == ["C1", "C2"]

    def test_tagging_adds_new_tags_and_skips_existing(self, server, api):
        server.items["AAAA2222"]["tags"] = [{"tag": "moon", "type": 0}]
        item, = api.load().items
        api.tag(item, [("moon", 1), ("tide", 0), ("auto", 1), ("tide", 1)])
        assert item.tags == [("moon", 0), ("tide", 0), ("auto", 1)]
        assert server.items["AAAA2222"]["tags"] == [
            {"tag": "moon", "type": 0},
            {"tag": "tide", "type": 0},
            {"tag": "auto", "type": 1},
        ]
        calls_before = len(server.calls)
        api.tag(item, [("moon", 0), ("tide", 0)])
        assert len(server.calls) == calls_before
