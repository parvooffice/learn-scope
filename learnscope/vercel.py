"""TEMPORARY diagnostic entrypoint. Reverted right after."""

import asyncio
import importlib
import os
import sys
import traceback

os.environ.setdefault("NICEGUI_STORAGE_PATH", "/tmp/.nicegui")


async def _step(name: str) -> list[str]:
    out = []
    try:
        if name == "pool":
            from concurrent.futures import ProcessPoolExecutor

            ProcessPoolExecutor()
            out.append("ok ProcessPoolExecutor")
        elif name == "urls":
            from nicegui import welcome

            await asyncio.wait_for(welcome.collect_urls(), 10)
            out.append("ok collect_urls")
        elif name == "fastapi":
            importlib.import_module("fastapi").FastAPI()
            out.append("ok FastAPI()")
        else:
            from fastapi import FastAPI
            from nicegui import ui

            real = FastAPI()
            ui.run_with(real, title="x", storage_secret="probe", show_welcome_message=False)
            out.append("ok run_with")
            if name == "start":
                from nicegui import nicegui as ng

                await asyncio.wait_for(ng._startup(), 20)
                out.append("ok _startup")
    except BaseException:
        out.append(traceback.format_exc()[-3000:])
    return out


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            await send({"type": message["type"] + ".complete"})
            if message["type"] == "lifespan.shutdown":
                return
    path = scope.get("path", "")
    lines = [f"python {sys.version.split()[0]} path {path}"]
    if path.startswith("/__"):
        lines += await _step(path[3:])
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
    await send({"type": "http.response.body", "body": "\n".join(lines).encode()})
