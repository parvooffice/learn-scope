"""TEMPORARY diagnostic entrypoint: shows why the app fails to start on Vercel. Reverted right after."""

import traceback

_errors: list[str] = []
_real = None
try:
    import os
    import sys
    import tempfile

    os.environ.setdefault("NICEGUI_STORAGE_PATH", os.path.join(tempfile.gettempdir(), ".nicegui"))
    from fastapi import FastAPI
    from nicegui import ui

    from learnscope import app as _pages  # noqa: F401

    _real = FastAPI()
    ui.run_with(_real, title="LearnScope", storage_secret=os.urandom(16).hex(), show_welcome_message=False)
    _errors.append(f"import ok, python {sys.version}")
except BaseException:
    _errors.append(traceback.format_exc()[-4000:])


async def app(scope, receive, send):
    if scope["type"] == "http" and scope["path"] == "/__diag":
        body = "\n---\n".join(_errors).encode()
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": body})
        return
    try:
        await _real(scope, receive, send)
    except BaseException:
        _errors.append(f"{scope['type']} {scope.get('path')}\n" + traceback.format_exc()[-3000:])
        raise
