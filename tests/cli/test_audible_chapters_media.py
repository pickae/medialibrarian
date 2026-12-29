"""Every command that hands a recording's chapters on names them from Audible's
list, with -A or without: real files, and a stand-in for the site."""

from __future__ import annotations

import http.server
import json
import os
import shutil
import subprocess
import sys
import threading

import pytest

from medialib import commands
from medialib.lib import chapters, runcontext

pytestmark = [pytest.mark.media, pytest.mark.skipif(
    not shutil.which("ffmpeg"), reason="needs ffmpeg")]

NUMBER = "B0TESTBOOK"
NAMES = ["Opening Credits", "The Ferry", "The Lighthouse"]


@pytest.fixture
def site():
    asked = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            asked.append(self.path)
            payload = json.dumps({"runtimeLengthMs": 6000, "chapters": [
                {"startOffsetMs": at * 2000, "title": name}
                for at, name in enumerate(NAMES)]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield "http://127.0.0.1:%d" % server.server_port, asked
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("command, options", [
    ("convert-audio", ()), ("concat-audio", ()), ("convert-and-concat", ()),
    ("concat-audio", ("-O", "improve-chapters")),
    ("generate-chapters", ("-O", "improve-chapters", "-w"))])
def test_the_names_are_the_same_everywhere(tmp_path, site, command, options):
    url, asked = site
    folder = tmp_path / "in" / "Book"
    folder.mkdir(parents=True)
    book = folder / "book.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                    "anoisesrc=d=6:r=48000", "-b:a", "192k", "-metadata",
                    "audible_asin=" + NUMBER, str(book)], check=True)
    rows = [row for at in (1, 2, 3) for row in (
        "CHAPTER%02d=00:00:%02d.000" % (at, (at - 1) * 2),
        "CHAPTER%02dNAME=Chapter %d" % (at, at))]
    assert chapters.write_chapters(str(book), rows, str(tmp_path)) == 0
    environment = dict(os.environ, audibleChaptersSite=url)
    environment.pop(runcontext.AI_VARIABLE, None)
    done = subprocess.run(
        [sys.executable, "-m", commands.module_for(command), *options, "-x",
         "coverSearch=off", str(tmp_path / "in"), str(tmp_path / "out")],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, env=environment)
    said = done.stdout + done.stderr
    assert done.returncode == 0, said
    made = [book] if "-w" in options else [
        path for path in (tmp_path / "out").rglob("*") if path.is_file()]
    assert len(made) == 1, said
    assert [title for _start, title in chapters._row_chapters(
        chapters.rows_of(str(made[0])))] == NAMES, said
    assert asked == ["/books/%s/chapters?region=us" % NUMBER]
