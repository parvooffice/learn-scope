"""TEMPORARY diagnostic entrypoint (standard library only). Reverted right after."""

import importlib
import os
import sys
import traceback


async def _probe():
    """Build the real app and drive its startup by hand, reporting each step."""
    import asyncio
    import io
    import logging

    out, log = [], io.StringIO()
    logging.getLogger().addHandler(logging.StreamHandler(log))
    try:
        from fastapi import FastAPI
        from nicegui import ui

        real = FastAPI()
        ui.run_with(real, title="LearnScope", storage_secret=os.urandom(16).hex(), show_welcome_message=False)
        out.append("ok   run_with")
        inbox, sent = asyncio.Queue(), asyncio.Queue()
        await inbox.put({"type": "lifespan.startup"})
        task = asyncio.create_task(real({"type": "lifespan", "asgi": {"version": "3.0"}, "state": {}}, inbox.get, sent.put))
        message = await asyncio.wait_for(sent.get(), 20)
        out.append(f"lifespan -> {message['type']} {str(message.get('message', ''))[-2500:]}")

        replies = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def collect(m):
            replies.append(m)

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "https", "path": "/about",
                 "raw_path": b"/about", "query_string": b"", "root_path": "", "headers": [(b"host", b"x")], "client": ("1.1.1.1", 1), "server": ("x", 443), "state": {}}
        await asyncio.wait_for(real(scope, receive, collect), 30)
        out.append(f"GET /about -> {replies[0].get('status')} ({sum(len(m.get('body', b'')) for m in replies)} bytes)")
        task.cancel()
    except BaseException:
        out.append(traceback.format_exc()[-3000:])
    out.append("log:
" + log.getvalue()[-2500:])
    return out


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            await send({"type": message["type"] + ".complete"})
            if message["type"] == "lifespan.shutdown":
                return
    lines = [f"python {sys.version}", f"cwd {os.getcwd()}", f"file {__file__}", f"name {__name__}"]
    if scope.get("path") in ("/__diag", "/__start"):
        os.environ.setdefault("NICEGUI_STORAGE_PATH", "/tmp/.nicegui")
        for name in ("numpy", "plotly", "fastapi", "nicegui", "learnscope", "learnscope.app"):
            try:
                module = importlib.import_module(name)
                lines.append(f"ok   {name} {getattr(module, '__version__', '')}")
            except BaseException:
                lines.append(f"FAIL {name}\n{traceback.format_exc()[-2000:]}")
    if scope.get("path") == "/__start":
        lines += await _probe()
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
    await send({"type": "http.response.body", "body": "\n".join(lines).encode()})
