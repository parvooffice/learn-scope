"""ASGI entrypoint for Vercel (works with any ASGI server: `uvicorn learnscope.vercel:app`).

Vercel runs the app as a function with Fluid compute. What that changes compared to `python -m learnscope`:
  * only /tmp is writable, so NiceGUI's storage goes there;
  * there is no shared memory, so NiceGUI's process pool (unused here) cannot be created;
  * a websocket is cut after 300 s, so runs pause a bit earlier and a page may rejoin for 30 s;
  * Socket.IO must use a real websocket: long-polling requests could land on different instances.
"""

from __future__ import annotations

import logging
import os
import secrets
import sys
import tempfile

# both must be set before NiceGUI is imported / a run starts
os.environ.setdefault("NICEGUI_STORAGE_PATH", os.path.join(tempfile.gettempdir(), ".nicegui"))
os.environ.setdefault("LEARNSCOPE_MAX_TRAIN_SECONDS", "240")

from fastapi import FastAPI  # noqa: E402
from nicegui import app as nicegui_app  # noqa: E402
from nicegui import run as nicegui_run  # noqa: E402
from nicegui import ui  # noqa: E402

from . import app as _pages  # noqa: E402, F401  (importing registers the routes)

_setup_process_pool = nicegui_run.setup


def _setup_process_pool_if_possible() -> None:
    """NiceGUI creates a process pool at start-up (for run.cpu_bound, which LearnScope does not use) and only
    tolerates NotImplementedError. Without /dev/shm it raises OSError and the whole app fails to start."""
    try:
        _setup_process_pool()
    except OSError as error:
        logging.getLogger(__name__).warning("no process pool on this host: %s", error)


nicegui_run.setup = _setup_process_pool_if_possible
sys.setswitchinterval(0.001)
nicegui_app.config.socket_io_js_transports = ["websocket"]

app = FastAPI()
ui.run_with(
    app,
    title="LearnScope: watch a neural network learn",
    favicon="🧠",
    dark=True,
    reconnect_timeout=30.0,
    storage_secret=os.environ.get("LEARNSCOPE_SECRET") or secrets.token_hex(16),
    show_welcome_message=False,
)
