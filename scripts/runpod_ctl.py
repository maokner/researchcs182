"""Minimal RunPod REST v2 client for renting one GPU pod, with a hard time and cost watchdog.

The API key is read from the file named by --key-file or from $RUNPOD_API_KEY; it is never printed.

Examples:
    python scripts/runpod_ctl.py --key-file KEY create --name exp4 --gpu "NVIDIA A40" --pubkey ~/.ssh/runpod_exp4.pub
    python scripts/runpod_ctl.py --key-file KEY ssh POD_ID          # prints "host port" for ssh/rsync
    python scripts/runpod_ctl.py --key-file KEY watchdog POD_ID --max-hours 9 --max-usd 6
    python scripts/runpod_ctl.py --key-file KEY terminate POD_ID
    python scripts/runpod_ctl.py --key-file KEY list
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.runpod.io/v2"
DEFAULT_IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"


class TransientError(RuntimeError):
    """The API stayed unreachable through every retry."""


class Client:
    def __init__(self, key: str) -> None:
        self.key = key

    def _send(self, req: urllib.request.Request, missing_ok: bool = False) -> dict | list | None:
        """Send with retries on transient failures (network, DNS, 429, 5xx); 404 gives None if missing_ok."""
        req.add_header("Authorization", f"Bearer {self.key}")
        req.add_header("Content-Type", "application/json")
        error: Exception | None = None
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = resp.read()
                    return json.loads(raw) if raw else None
            except urllib.error.HTTPError as e:
                if e.code == 404 and missing_ok:
                    return None
                if e.code != 429 and e.code < 500:
                    detail = e.read().decode(errors="replace")[:2000]
                    raise SystemExit(f"{req.get_method()} {req.full_url}: HTTP {e.code}: {detail}") from e
                error = e
                time.sleep(float(e.headers.get("Retry-After", 2**attempt)))
            except (OSError, http.client.HTTPException) as e:  # URLError, DNS, timeouts, resets
                error = e
                time.sleep(2**attempt)
        raise TransientError(f"{req.get_method()} {req.full_url}: gave up after retries: {error}")

    def request(self, method: str, path: str, body: dict | None = None) -> dict | list | None:
        data = json.dumps(body).encode() if body is not None else None
        return self._send(urllib.request.Request(API + path, data=data, method=method))

    def pod(self, pod_id: str) -> dict | None:
        return self._send(urllib.request.Request(f"{API}/pods/{pod_id}", method="GET"), missing_ok=True)


def summary(pod: dict) -> dict:
    keep = ("id", "name", "status", "cost", "cloud", "dataCenterId", "cudaVersion", "gpu", "ssh", "createdAt")
    return {k: pod.get(k) for k in keep}


def ssh_endpoint(pod: dict) -> tuple[str, int] | None:
    direct = (pod.get("ssh") or {}).get("direct")
    if direct:
        return direct["host"], int(direct["port"])
    for p in (pod.get("runtime") or {}).get("ports") or []:
        if p.get("private") == 22 and p.get("ip") and p.get("public"):
            return p["ip"], int(p["public"])
    return None


def cmd_create(c: Client, a: argparse.Namespace) -> None:
    pubkey = Path(a.pubkey).expanduser().read_text().strip()
    gpu = {"id": a.gpu, "count": 1}
    if a.min_cuda:
        gpu["minCudaVersion"] = a.min_cuda
    if a.min_vcpu:
        gpu["minVcpuCountPerGpu"] = a.min_vcpu
    body = {
        "name": a.name,
        "image": a.image,
        "cloud": a.cloud,
        "gpu": gpu,
        "disk": a.disk,
        "ports": ["22/tcp"],
        "env": {"PUBLIC_KEY": pubkey, "SSH_PUBLIC_KEY": pubkey},
    }
    pod = c.request("POST", "/pods", body)
    print(json.dumps(summary(pod), indent=2))


def cmd_ssh(c: Client, a: argparse.Namespace) -> None:
    deadline = time.time() + a.wait
    while True:
        pod = c.pod(a.pod_id)
        if pod is None:
            raise SystemExit("pod not found")
        ep = ssh_endpoint(pod) if pod.get("status") == "RUNNING" else None
        if ep:
            print(f"{ep[0]} {ep[1]}")
            return
        if time.time() > deadline:
            raise SystemExit(f"no SSH endpoint yet (status {pod.get('status')})")
        time.sleep(10)


def cmd_terminate(c: Client, a: argparse.Namespace) -> None:
    if c.pod(a.pod_id) is None:
        print("already gone")
        return
    c.request("DELETE", f"/pods/{a.pod_id}")
    for _ in range(30):
        pod = c.pod(a.pod_id)
        if pod is None or pod.get("status") == "TERMINATED":
            print("terminated")
            return
        time.sleep(5)
    raise SystemExit("terminate requested but the pod still exists; check the console")


def cmd_list(c: Client, a: argparse.Namespace) -> None:
    pods = c.request("GET", "/pods") or []
    if isinstance(pods, dict):
        pods = pods.get("data") or pods.get("pods") or []
    print(json.dumps([summary(p) for p in pods], indent=2))


def cmd_get(c: Client, a: argparse.Namespace) -> None:
    pod = c.pod(a.pod_id)
    print(json.dumps(summary(pod) if pod else None, indent=2))


def cmd_watchdog(c: Client, a: argparse.Namespace) -> None:
    """Terminate the pod when either the wall-clock or the cost limit is reached, whatever it is doing.

    Network or API outages never stop the watchdog: while the API is unreachable, cost keeps accruing at the last
    known rate, and a termination is retried until it succeeds.
    """
    log = Path(a.log).expanduser() if a.log else None

    def note(msg: str) -> None:
        print(msg, flush=True)
        if log:
            with log.open("a") as f:
                f.write(f"{time.strftime('%F %T')} {msg}\n")

    start = time.time() - a.already_hours * 3600
    spent = a.already_usd
    last = time.time()
    rate = a.fallback_usd_per_hour
    while True:
        try:
            pod = c.pod(a.pod_id)
        except (TransientError, OSError, http.client.HTTPException) as e:
            pod = {"status": "UNREACHABLE"}
            note(f"API unreachable ({e}); counting cost at the last known rate")
        if pod is None or pod.get("status") == "TERMINATED":
            note("pod gone; watchdog exiting")
            return
        now = time.time()
        if "cost" in pod:
            rate = float(pod.get("cost") or 0) + a.storage_usd_per_hour
        spent += rate * (now - last) / 3600
        last = now
        hours = (now - start) / 3600
        line = f"status={pod.get('status')} hours={hours:.2f} usd={spent:.2f} rate={rate:.3f}"
        note(line)
        if hours >= a.max_hours or spent >= a.max_usd:
            note(f"LIMIT REACHED ({line}); terminating")
            while True:
                try:
                    cmd_terminate(c, a)
                    return
                except (TransientError, OSError, http.client.HTTPException, SystemExit) as e:
                    note(f"terminate failed ({e}); retrying in 30 s")
                    time.sleep(30)
        time.sleep(a.interval)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--key-file", default="")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("create")
    p.add_argument("--name", required=True)
    p.add_argument("--gpu", default="NVIDIA A40")
    p.add_argument("--cloud", default="SECURE", choices=["SECURE", "COMMUNITY"])
    p.add_argument("--image", default=DEFAULT_IMAGE)
    p.add_argument("--disk", type=int, default=60)
    p.add_argument("--min-cuda", default="13.0")
    p.add_argument("--min-vcpu", type=int, default=0)
    p.add_argument("--pubkey", required=True)
    for name in ("get", "ssh", "terminate", "watchdog"):
        q = sub.add_parser(name)
        q.add_argument("pod_id")
        if name == "ssh":
            q.add_argument("--wait", type=float, default=900)
        if name == "watchdog":
            q.add_argument("--max-hours", type=float, required=True)
            q.add_argument("--max-usd", type=float, required=True)
            q.add_argument("--storage-usd-per-hour", type=float, default=0.01)
            q.add_argument("--already-hours", type=float, default=0.0, help="time used before this watchdog started")
            q.add_argument("--already-usd", type=float, default=0.0, help="money spent before this watchdog started")
            q.add_argument(
                "--fallback-usd-per-hour", type=float, default=1.0, help="cost rate assumed until the API first answers"
            )
            q.add_argument("--interval", type=float, default=60)
            q.add_argument("--log", default="")
    sub.add_parser("list")
    a = parser.parse_args()

    key = Path(a.key_file).expanduser().read_text().strip() if a.key_file else os.environ.get("RUNPOD_API_KEY", "")
    if not key:
        sys.exit("no API key: pass --key-file or set RUNPOD_API_KEY")
    c = Client(key)
    {
        "create": cmd_create,
        "get": cmd_get,
        "ssh": cmd_ssh,
        "terminate": cmd_terminate,
        "list": cmd_list,
        "watchdog": cmd_watchdog,
    }[a.cmd](c, a)


if __name__ == "__main__":
    main()
