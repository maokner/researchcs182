import argparse
import importlib.util
from pathlib import Path

path = Path(__file__).parent.parent / "scripts" / "runpod_ctl.py"
spec = importlib.util.spec_from_file_location("runpod_ctl", path)
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


class FakeClient:
    """Pod status answers in order; True means the API is unreachable for that poll."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.deleted = False

    def pod(self, pod_id):
        if self.deleted:
            return None
        answer = self.answers.pop(0) if self.answers else {"status": "RUNNING", "cost": 3600.0}
        if answer is True:
            raise R.TransientError("unreachable")
        return answer

    def request(self, method, path, body=None):
        assert method == "DELETE"
        self.deleted = True


def args(tmp_path, **kw):
    base = dict(
        pod_id="p",
        log=str(tmp_path / "wd.log"),
        max_hours=100.0,
        max_usd=1e9,
        already_hours=0.0,
        already_usd=0.0,
        storage_usd_per_hour=0.0,
        fallback_usd_per_hour=1.0,
        interval=0.0,
    )
    return argparse.Namespace(**{**base, **kw})


def test_watchdog_survives_outage_and_terminates_on_cost(tmp_path, monkeypatch):
    clock = iter(range(0, 10**6, 10))  # 10 s per call to time.time()
    monkeypatch.setattr(R.time, "time", lambda: next(clock))
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    # 3600 $/h = 1 $/s; three outages in a row must not stop the watchdog or reset the rate.
    c = FakeClient([{"status": "RUNNING", "cost": 3600.0}, True, True, True])
    R.cmd_watchdog(c, args(tmp_path, max_usd=100.0))
    assert c.deleted
    text = (tmp_path / "wd.log").read_text()
    assert text.count("API unreachable") == 3
    assert "LIMIT REACHED" in text


def test_watchdog_exits_when_pod_gone(tmp_path, monkeypatch):
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    c = FakeClient([True, None])
    R.cmd_watchdog(c, args(tmp_path))
    assert not c.deleted
    assert "pod gone" in (tmp_path / "wd.log").read_text()
