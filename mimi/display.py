"""Live display for the laptop or projector: MIMI's captions, the three staffs in brick colors, the build
timer and a playhead while MIMI plays. A tiny web server on this laptop (standard library only) serves
mimi/web/index.html and pushes every change to it as Server-Sent Events.

    python run_mimi.py ...                 # opens http://localhost:8765 in the browser
    python run_mimi.py ... --no-display    # without it

The game only calls the small methods below; if the server cannot start (port taken), the game runs on
without a display. The page reconnects by itself and always gets the full current state first.
"""

import json
import os
import queue
import socket
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import config as C

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "index.html")
# Screen colors for the bricks (LEGO-like), by lane color name
BRICK_HEX = {"red": "#C91A09", "orange": "#FE8A18", "yellow": "#F2CD37", "light green": "#A5CA18",
             "dark green": "#237841", "light blue": "#36AEBF", "dark blue": "#0055BF", "black": "#1B2A34"}


def _notes(notes):
    return [[n.start, n.lane, n.beats] for n in sorted(notes)]


class _Server(ThreadingHTTPServer):
    """One game per port. Python's default lets a second server share the port on Windows, and the page
    then gets updates from either game at random; ask for the port exclusively instead, so a second game
    falls back to the next free port."""
    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"

    def server_bind(self):
        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class Display:
    def __init__(self, port=8765, enabled=True, open_browser=True):
        self.enabled = enabled
        self.url = None
        self._clients = []
        self._lock = threading.Lock()
        self.state = {
            "config": {"pitches": C.PITCHES, "words": C.PITCH_WORDS, "colors": C.LANE_COLORS,
                       "hex": [BRICK_HEX.get(c, "#888") for c in C.LANE_COLORS], "staffs": C.STAFFS,
                       "beats_per_staff": C.BEATS_PER_STAFF, "beats_per_measure": C.BEATS_PER_MEASURE,
                       "seats": C.SEATS, "tempo": C.TEMPO_BPM},
            "caption": "", "caption_at": 0, "phase": "Welcome", "active": None,
            "staffs": [[] for _ in range(C.STAFFS)], "timer": None, "playing": None,
        }
        if not enabled:
            return
        display = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the game's terminal clean
                pass

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    with open(PAGE, "rb") as f:
                        body = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/events":
                    display._stream(self)
                else:
                    self.send_error(404)

        for port_try in range(port, port + 10):
            try:
                self._server = _Server(("127.0.0.1", port_try), Handler)
                break
            except OSError:
                continue
        else:
            print(f"(display: no free port from {port}; running without it)")
            self.enabled = False
            return
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://localhost:{self._server.server_address[1]}"
        print(f"Display: {self.url}  (open it full-screen on the laptop or projector)")
        if open_browser:
            webbrowser.open(self.url)

    # ------------------------------------------------------------ what the game calls

    def say(self, text):
        self._update(caption=text, caption_at=time.time())

    def phase(self, text, active=None):
        self._update(phase=text, active=active)

    def staff(self, staff, notes):
        staffs = list(self.state["staffs"])
        staffs[staff] = _notes(notes)
        if staffs != self.state["staffs"]:
            self._update(staffs=staffs)

    def timer(self, seconds):
        """Show a build countdown of `seconds` from now; None hides it."""
        self._update(timer=None if seconds is None else {"ends_at": time.time() + seconds, "total": seconds})

    def play(self, first_beat, total_beats, tempo=C.TEMPO_BPM):
        self._update(playing={"started_at": time.time(), "first_beat": first_beat, "total_beats": total_beats,
                              "tempo": tempo})

    def stop_play(self):
        self._update(playing=None)

    def close(self):
        if self.enabled:
            self._server.shutdown()

    # ------------------------------------------------------------ server side

    def _update(self, **changes):
        with self._lock:
            self.state.update(changes)
            message = self._message()
            for q in self._clients:
                q.put(message)

    def _message(self):
        return json.dumps({"now": time.time(), "state": self.state})

    def _stream(self, handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-cache")
        handler.end_headers()
        q = queue.Queue()
        with self._lock:
            self._clients.append(q)
            q.put(self._message())
        try:
            while True:
                try:
                    data = q.get(timeout=15)
                    handler.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                except queue.Empty:
                    handler.wfile.write(b": keep-alive\n\n")
                handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            with self._lock:
                if q in self._clients:
                    self._clients.remove(q)
