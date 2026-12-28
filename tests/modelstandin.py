"""A stand-in for a model switcher on a machine with one GPU, for the cases
about who has the card.

It loads the model a request names, says on ``/health`` which it holds, and
lets it go on ``POST /unload`` unless another program's request is running on
it. What it holds is written to a file, the CARD, which the stand-in
``nvidia-smi`` and whisper of :func:`card_tools` read: the one reports the
memory that leaves, the other runs out of memory while the model is there, as
the real one does - status 0 and no transcript.

Run as a script, it is a server a command can start: ``modelstandin.py PORT
CARD``.
"""

from __future__ import annotations

import http.server
import json
import sys
import threading
import time
from pathlib import Path

__all__ = ["MODEL", "Switcher", "card_tools"]

MODEL = "vision-35b"

_ANSWER = json.dumps({"speakers": [
    {"label": "SPEAKER_00", "name": "Jane Doe", "confidence": "high"},
    {"label": "SPEAKER_01", "name": "John Roe", "confidence": "high"}]})


class Switcher:
    """The server, listening on ``port`` (0 for any) once :meth:`start` ran."""

    def __init__(self, holds: str | None = None, card: Path | None = None,
                 port: int = 0) -> None:
        self.card = card
        # How many more times it is asked to unload while somebody else's
        # request runs on it.
        self.busy = 0
        self.unloads = 0
        self.loads = 0
        # How long a load takes; /health names no model meanwhile, and an
        # unload is answered after it.
        self.load_seconds = 0.0
        # Called with each request before it is answered.
        self.on_request = lambda: None
        # What it answers every request with.
        self.answer = _ANSWER
        self._switching = threading.Lock()
        self.current = holds
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _say(self, answer):
                payload = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                self._say({"status": "ok", "current": outer.current}
                          if self.path == "/health"
                          else {"data": [{"id": MODEL}]})

            def do_POST(self):
                length = int(self.headers["Content-Length"])
                asked = json.loads(self.rfile.read(length))
                if self.path != "/unload":
                    with outer._switching:
                        if outer.current is None:
                            outer.loads += 1
                            time.sleep(outer.load_seconds)
                        outer.current = asked["model"]
                    outer.on_request()
                    self._say({"choices": [{"message": {"content": outer.answer},
                                            "finish_reason": "stop"}]})
                    return
                with outer._switching:
                    if outer.current is None:
                        status = "not-loaded"
                    elif outer.busy:
                        outer.busy -= 1
                        status = "pending"
                    else:
                        outer.unloads += 1
                        outer.current = None
                        status = "unloaded"
                self._say({"status": status})

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", port),
                                                       Handler)
        self.url = "http://127.0.0.1:%d" % self._server.server_address[1]

    @property
    def current(self) -> str | None:
        return self._current

    @current.setter
    def current(self, model: str | None) -> None:
        self._current = model
        if self.card is not None:
            self.card.write_text(model or "", encoding="utf-8")

    def start(self) -> Switcher:
        threading.Thread(target=self._server.serve_forever,
                         daemon=True).start()
        return self

    def serve(self) -> None:
        self._server.serve_forever()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def card_tools(sandbox, card: Path, log: Path) -> None:
    """``nvidia-smi`` and ``pipx`` in ``sandbox`` for a 32 GB card that
    ``card`` says the model holds. Each whisper run is a line in ``log``: the
    device, the model, and "full" where the model was on the card."""
    sandbox.with_tool("nvidia-smi", r"""
case "$*" in
    -L) echo "GPU 0: a card" ;;
    *memory.total*) echo 32607 ;;
    *memory.free*) if [[ -s "%(card)s" ]]; then echo 1100; else echo 31000; fi ;;
esac
""" % {"card": card})
    sandbox.with_tool("pipx", r"""
[[ "$*" == *" --installed" ]] && exit 0
inputs=(); helper=""
for a in "$@"; do
    if [[ -z "$helper" ]]; then [[ "$a" == *.py ]] && helper="$a"; continue; fi
    [[ "$a" == --* ]] && break; inputs+=("$a")
done
prev=""
for a in "$@"; do
    case "$prev" in
        --output_dir) out="$a" ;; --output_format) fmt="$a" ;;
        --device) device="$a" ;; --model) model="$a" ;;
    esac
    prev="$a"
done
sleep 0.3
if [[ "$device" == cuda && -s "%(card)s" ]]; then
    echo "$device $model full" >> "%(log)s"
    echo "error: CUDA failed with error out of memory"; exit 0
fi
echo "$device $model" >> "%(log)s"
for input in "${inputs[@]}"; do
    base="${input##*/}"
    {
        printf '1\n00:00:00,000 --> 00:00:02,000\n[SPEAKER_00]: Hello.\n\n'
        printf '2\n00:00:02,000 --> 00:00:04,000\n[SPEAKER_01]: Hi.\n'
    } > "$out/${base%%.*}.${fmt:-txt}"
done
""" % {"card": card, "log": log})


if __name__ == "__main__":
    Switcher(port=int(sys.argv[1]), card=Path(sys.argv[2])).serve()
