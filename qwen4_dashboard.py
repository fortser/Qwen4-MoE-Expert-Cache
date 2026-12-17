"""Local, read-only dashboard for a Qwen4 Pi session."""

from collections import Counter, deque
from contextlib import contextmanager
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from threading import Event, Thread
from time import monotonic
import webbrowser

import qwen4_expert_cache as qwen


PAGE = Path(__file__).with_suffix(".html")
TIMING = re.compile(
    r"^\d+(?:\.\d+){3}\s+I slot print_timing:\s+id\s+\d+\s+\|\s+task\s+(\d+)\s+\|\s+"
    r"(prompt eval|eval) time\s*=\s*([\d.]+) ms /\s*(\d+) tokens"
    r"\s*\([^,]+,\s*([\d.]+) tokens per second\)"
)
MOE_METRIC = re.compile(r"^llamacpp:moe_cache_(hits|misses|uploaded_bytes)_total\s+(\S+)", re.M)
READ_ERRORS = (OSError, ValueError, HTTPException)


def last_sample(path):
    if not path.exists():
        return {}
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - 4096))
        for raw in reversed(stream.read().splitlines()):
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if "used" in row:
                return {key: row.get(key) for key in ("used", "total", "gpu_pct", "temperature", "ram_free")}
    return {}


class Dashboard:
    def __init__(self, folder, port, audit):
        self.folder = folder
        self.port = port
        self.history = deque(maxlen=24)
        self.live_samples = deque()
        self.pending_prefill = None
        self.log_position = 0
        self.next_metrics = 0
        self.moe = {}
        self.latest = {"state": "waiting", "history": [], "gpu": {}, "moe": {}}

        if audit is None:
            self.profile = dict(run=folder.parent.name, dynamic=True)
            return
        layers = {layer: [] for _, layer, _, _, _ in audit["geometry"]}
        for layer, expert in audit["resident"]:
            layers[layer].append(expert)
        layers_per_group = Counter(row[0] for row in audit["geometry"])
        quotas = {layer: slots // layers_per_group[group] for group, layer, _, slots, _ in audit["geometry"]}
        self.profile = dict(run=folder.parent.name, name=audit["profile"], sha=audit["sha"],
                            layers=layers, quotas=quotas, count=len(audit["resident"]),
                            expertCount=audit["geometry"][0][4],
                            checked=int(audit["checked"][0][0]) if audit["checked"] else None)

    def read_timings(self):
        with (self.folder / "engine.log").open("rb") as stream:
            stream.seek(self.log_position)
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    break
                self.log_position = stream.tell()
                match = TIMING.search(line.decode("utf-8", errors="replace"))
                if not match:
                    continue
                task, stage, milliseconds, tokens, rate = match.groups()
                timing = dict(tokens=int(tokens), ms=float(milliseconds), rate=float(rate))
                if stage == "prompt eval":
                    self.pending_prefill = (task, timing)
                else:
                    prefill = self.pending_prefill[1] if self.pending_prefill and self.pending_prefill[0] == task else None
                    self.history.appendleft(dict(task=int(task), prefill=prefill, decode=timing))
                    self.pending_prefill = None

    def read_slot(self):
        slots = qwen.request(self.port, "/slots", timeout=2.5)
        slot = slots[0] if slots else {}
        if not slot.get("is_processing"):
            self.live_samples.clear()
            return {"state": "idle"}

        decoded = (slot.get("next_token") or [{}])[0].get("n_decoded", 0)
        phase = "decode" if decoded else "prefill"
        tokens = decoded if decoded else slot.get("n_prompt_tokens_processed", 0)
        task = slot.get("id_task")
        now = monotonic()
        if self.live_samples:
            prev_task, prev_phase, prev_tokens, _ = self.live_samples[-1]
            if (task, phase) != (prev_task, prev_phase) or tokens < prev_tokens:
                self.live_samples.clear()
        self.live_samples.append((task, phase, tokens, now))
        while len(self.live_samples) > 2 and self.live_samples[1][3] <= now - 3:
            self.live_samples.popleft()
        _, _, first_count, first_time = self.live_samples[0]
        interval = now - first_time
        rate = (tokens - first_count) / interval if 0 < interval <= 6 else None
        return dict(state=phase, task=task, tokens=tokens, rate=rate,
                    cached=slot.get("n_prompt_tokens_cache", 0))

    def sample(self, stop):
        while not stop.is_set():
            try:
                self.read_timings()
                gpu = last_sample(self.folder / "resources.jsonl")
            except OSError:
                gpu = {}
            try:
                live = self.read_slot()
            except READ_ERRORS:
                self.live_samples.clear()
                live = {"state": "waiting"}
            if live["state"] != "waiting" and monotonic() >= self.next_metrics:
                self.next_metrics = monotonic() + 4
                try:
                    raw = qwen.request(self.port, "/metrics", timeout=1.5)
                    self.moe = {key: float(value) for key, value in MOE_METRIC.findall(raw)}
                except READ_ERRORS:
                    pass
            self.latest = dict(**live, gpu=gpu, moe=self.moe, history=list(self.history))
            stop.wait(1)


@contextmanager
def serve_dashboard(folder, port, audit, open_browser=True):
    page = PAGE.read_bytes()
    dashboard = Dashboard(folder, port, audit)
    profile = json.dumps(dashboard.profile, ensure_ascii=False).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.send_error(403)
                return
            if self.path == "/":
                data, content_type = page, "text/html"
            elif self.path == "/profile":
                data, content_type = profile, "application/json"
            elif self.path == "/status":
                data = json.dumps(dashboard.latest).encode("utf-8")
                content_type = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        stop = Event()
        sampler = Thread(target=dashboard.sample, args=(stop,), daemon=True)
        http = Thread(target=server.serve_forever, daemon=True)
        sampler.start()
        http.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/"
            qwen.say(f"Панель Qwen4: {url}")
            if open_browser:
                webbrowser.open(url)
            yield url
        finally:
            stop.set()
            server.shutdown()
            sampler.join(timeout=5)
            http.join()


def current_run(results):
    pids = qwen.server_pids()
    for load in sorted(results.glob("pi-run-*/server/load.json"), key=lambda path: path.stat().st_mtime, reverse=True):
        meta = json.loads(load.read_text(encoding="utf-8"))
        audit = load.parents[1] / "audit.jsonl"
        dynamic = (meta.get("actual", {}).get("cache_mib", 0) > 0 and "profile_sha" in meta
                   and meta["profile_sha"] is None and meta.get("env", {}).get("LLAMA_MOE_CACHE_WARM") == "0")
        if "exit" not in meta and meta.get("pid") in pids and (dynamic or audit.is_file()):
            argv = meta["argv"]
            port = int(argv[argv.index("--port") + 1])
            if qwen.request(port, "/health", timeout=3).get("status") == "ok":
                if dynamic:
                    return load.parent, port, None
                record = json.loads(audit.read_text(encoding="utf-8").splitlines()[-1])
                qwen.require(not record["missing"] and not record["extra"] and record["checked"],
                             "У запущенного сервера нет успешного аудита предзагрузки")
                return load.parent, port, record
    raise ValueError("Активный сервер Pi не найден. Сначала запустите start_qwen4_pi.bat")
