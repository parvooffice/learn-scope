import time

from learnscope.limits import max_train_seconds, refresh_seconds
from learnscope.runner import Run


def test_limits_are_off_by_default_and_ignore_nonsense(monkeypatch):
    for value in (None, "", "abc", "-5", "0"):
        for name in ("LEARNSCOPE_MAX_TRAIN_SECONDS", "LEARNSCOPE_UI_SLOWDOWN"):
            monkeypatch.delenv(name, raising=False) if value is None else monkeypatch.setenv(name, value)
        assert max_train_seconds() == float("inf")
        assert refresh_seconds(0.25) == 0.25


def test_a_run_pauses_itself_after_the_time_limit_and_can_be_resumed(monkeypatch):
    monkeypatch.setenv("LEARNSCOPE_MAX_TRAIN_SECONDS", "0.3")
    run = Run()
    try:
        for _ in range(2):  # pressing Play again gives a fresh allowance
            before = run.view_snapshot().step
            run.start()
            deadline = time.monotonic() + 10
            while run.running and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not run.running
            assert run.view_snapshot().step > before
    finally:
        run.close()
