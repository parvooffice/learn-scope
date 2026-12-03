"""TEMPORARY diagnostic entrypoint (standard library only). Reverted right after."""

import importlib
import os
import sys
import traceback


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            await send({"type": message["type"] + ".complete"})
            if message["type"] == "lifespan.shutdown":
                return
    lines = [f"python {sys.version}", f"cwd {os.getcwd()}", f"file {__file__}", f"name {__name__}"]
    if scope.get("path") == "/__diag":
        os.environ.setdefault("NICEGUI_STORAGE_PATH", "/tmp/.nicegui")
        for name in ("numpy", "plotly", "fastapi", "nicegui", "learnscope", "learnscope.app"):
            try:
                module = importlib.import_module(name)
                lines.append(f"ok   {name} {getattr(module, '__version__', '')}")
            except BaseException:
                lines.append(f"FAIL {name}\n{traceback.format_exc()[-2000:]}")
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
    await send({"type": "http.response.body", "body": "\n".join(lines).encode()})
