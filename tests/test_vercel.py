import subprocess
import sys

# Runs in its own process: importing the entrypoint configures NiceGUI globally.
SCRIPT = """
import concurrent.futures

def no_shared_memory(*args, **kwargs):  # what Vercel does: multiprocessing semaphores cannot be created
    raise FileNotFoundError(2, "No such file or directory")

concurrent.futures.ProcessPoolExecutor = no_shared_memory

from starlette.testclient import TestClient
from learnscope.vercel import app
from nicegui import dependencies

def registered():
    names = ("js_components", "vue_components", "libraries", "esm_modules", "resources")
    return {(name, key) for name in names for key in getattr(dependencies, name, {})}

at_start = registered()
with TestClient(app) as client:  # entering runs the ASGI start-up
    for path in ("/", "/playground", "/compare", "/backprop", "/mnist", "/about"):
        assert client.get(path).status_code == 200, path
# another instance, which never built a page, must still be able to serve every file a page refers to
late = registered() - at_start
assert not late, f"registered only while building pages: {late}"
print("served")
"""


def test_asgi_app_starts_and_serves_every_page_without_a_process_pool():
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=180)
    assert done.returncode == 0 and "served" in done.stdout, done.stderr[-3000:]
