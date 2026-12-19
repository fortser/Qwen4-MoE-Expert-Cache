"""Автономный тест Qwen4 UD-Q4_K_XL для Windows, Python 3.10+.

python qwen4_expert_cache.py                # полная серия
python qwen4_expert_cache.py --check        # только проверка машины
python qwen4_expert_cache.py --pilot        # сокращённая серия
python qwen4_expert_cache.py --build-only   # проверить сборку без модели
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import ctypes
import hashlib
import http.client
import json
import math
import os
import platform
import random
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

HOME = Path.home() / ".unsloth"
ROOT = HOME / "llama.cpp"
BIN = ROOT / "build/bin/Release"
TORCH = HOME / "studio/unsloth_studio/Lib/site-packages/torch/lib"
MODEL = Path("E:/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
MIB = 1 << 20
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CLOCK = time.monotonic


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8*MIB), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def save(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf8")
    temp.replace(path)


def append(path, data):
    with path.open("a", encoding="utf8") as f:
        print(json.dumps(data, ensure_ascii=False, default=str), file=f)


def run(argv, env=None):
    result = subprocess.run(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            creationflags=HIDDEN, timeout=45, encoding="utf8", errors="replace")
    require(result.returncode == 0, f"{argv[0]} exited {result.returncode}: {result.stdout[-500:]}")
    return result.stdout.strip()


def environment():
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(
        ("LLAMA_", "Q4LAB_", "UNSLOTH_", "GGML_"))}
    env["PATH"] = str(TORCH) + os.pathsep + env.pop("PATH", "")
    return env


# Minimal extension of the matching local source. Keep the stock seed(), allocation,
# graph, router and eviction logic. No changes to any installed file.
LOAD_IDS = r"""
        const char * file_name = getenv("Q4LAB_PROFILE");
        std::vector<std::pair<int,int>> requested;
        if (file_name) {
            FILE * file = fopen(file_name, "rb");
            if (!file) throw std::runtime_error("cannot read Q4LAB_PROFILE");
            int i, e;
            while (fscanf(file, "%d,%d", &i, &e) == 2) requested.emplace_back(i, e);
            bool ok = feof(file);
            fclose(file);
            if (!ok) throw std::runtime_error("bad profile");
        }
"""
AUDIT_IDS = r"""
        if (file_name) {
            FILE * out = fopen("resident.csv", "wb");
            if (!out) throw std::runtime_error("cannot write resident.csv");
            int idx = 0;
            for (group & g : groups) {
                for (auto il : g.layers)
                    fprintf(out, "G,%d,%d,%d,%d,%d\n", idx, il, layers[il].owner, g.n_slots, (int) g.ref[0]->ne[2]);
                if (g.n_slots) for (int s = 0; s < g.n_slots; ++s) {
                    const int key = g.lru.key_of[s];
                    if (key < 0) continue;
                    int il = g.lru.key_layer(key), e = g.lru.key_expert(key);
                    GGML_ASSERT(g.lru.slot_map[il][e] == s);
                    fprintf(out, "R,%d,%d,%d,%d\n", idx, il, e, s);
                }
                ++idx;
            }
            fprintf(out, "T,%zu,%lld\n", stats_seed.bytes - bytes0, (long long)(ggml_time_us() - t0));
            fclose(out);
            if (seed_check) seed_verify();
        }
"""


def build_candidate(out, root=ROOT, *, instrument=None):
    cpp = Path("src/llama-moe-cache.cpp")
    supported = {
        "05e5d6c3380927c641e1724538ec54193f8124e2fd52de244c9dfbbe3fd1f945":"d967bd480",
        "8983e441aa7619a901108e1c07b6ef974c5d212a5b174a27397b1e4cad0a789c":"cf15641df",
    }
    commit = supported.get(sha(root / cpp))
    require(commit and commit in (root / "BUILD_INFO.txt").read_text() and
            commit in run([root/"build/bin/Release/llama-server.exe","--version"],environment()),
            "Неизвестная или несогласованная ревизия исходников и движка")
    src, build, target = out / "src", out / "b", out / "candidate"
    src.mkdir()
    target.mkdir()
    for folder in ("ggml", "src", "include", "cmake", "vendor"):
        shutil.copytree(root / folder, src / folder)
    for name in ("CMakeLists.txt", "LICENSE"):
        shutil.copyfile(root / name, src / name)
    text = (src / cpp).read_text(encoding="utf8")
    for anchor, new in [
        ('const char * env_warm = getenv("LLAMA_MOE_CACHE_WARM");',
         LOAD_IDS + '\n        const char * env_warm = getenv("LLAMA_MOE_CACHE_WARM");'),
        ("const std::vector<int32_t> counts(n_expert, 1);", """
                std::vector<int32_t> counts(n_expert, file_name ? 0 : 1);
                if (file_name) for (const auto & p : requested) if (p.first == il) {
                    if (p.second < 0 || p.second >= n_expert || counts[p.second])
                        throw std::runtime_error("invalid or duplicate ID");
                    counts[p.second] = 1;
                }"""),
        ('if (n_layers > 0) {\n            LLAMA_LOG_INFO("%s: filled the MoE cache',
         AUDIT_IDS + '\n        if (n_layers > 0) {\n            LLAMA_LOG_INFO("%s: filled the MoE cache')
    ]:
        require(text.count(anchor) == 1, "Несовместимый код заполнения кэша")
        text = text.replace(anchor, new)
    if instrument is not None:
        text = instrument(text)
    (src / cpp).write_text(text, encoding="utf8")
    commands = [
        ["cmake", "-S", src, "-B", build, "-G", "Visual Studio 17 2022", "-A", "x64",
         "-DLLAMA_BUILD_COMMON=OFF", "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_OPENSSL=OFF",
         "-DGGML_BACKEND_DL=ON", "-DGGML_NATIVE=OFF", "-DGGML_CUDA=OFF", "-DBUILD_SHARED_LIBS=ON",
         "-DLLAMA_BUILD_NUMBER=13171", f"-DLLAMA_BUILD_COMMIT={commit}-lab",
         "-DCMAKE_VS_GLOBALS=VcpkgEnabled=false;VcpkgApplocalDeps=false"],
        ["cmake", "--build", build, "--config", "Release", "--target", "llama", "--parallel", "3"]]
    with (out / "build.log").open("wb") as log:
        for cmd in commands:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=1800,
                           creationflags=HIDDEN, check=True)
    # Only the core is rebuilt. Use exactly the installed dynamic CUDA/CPU backends.
    stock = root / "build/bin/Release"
    for name in ("llama-server.exe", "llama-server-impl.dll", "llama-common.dll", "mtmd.dll"):
        shutil.copyfile(stock / name, target / name)
    for dll in stock.glob("ggml*.dll"):
        shutil.copyfile(dll, target / dll.name)
    shutil.copyfile(build / "bin/Release/llama.dll", target / "llama.dll")
    exe = target / "llama-server.exe"
    devices = run([exe, "--list-devices"], environment())
    require("CUDA0" in devices, devices)
    save(target / "build.json", dict(devices=devices, commands=commands, source=sha(root/cpp),
                                   patched=sha(src/cpp), library=sha(target/"llama.dll")))
    return exe


def ram():
    b = (ctypes.c_ulonglong * 8)()
    b[0] = 64
    require(ctypes.windll.kernel32.GlobalMemoryStatusEx(b), "GlobalMemoryStatusEx")
    return dict(total=b[1]//MIB, available=b[2]//MIB, commit_free=b[4]//MIB)


def gpu():
    fields = "name,uuid,driver_version,memory.total,memory.free,memory.used,utilization.gpu,temperature.gpu"
    data = run(["nvidia-smi", "-i", "0", "--query-gpu=" + fields, "--format=csv,noheader,nounits"])
    name, uuid, driver, total, free, used, util, temp = data.split(", ")
    return dict(name=name, uuid=uuid, driver=driver, total=int(total), free=int(free),
                used=int(used), gpu_pct=int(util), temperature=int(temp))


def sample(child):
    io = (ctypes.c_ulonglong * 6)()
    ticks = (ctypes.c_ulonglong * 4)()
    handle = ctypes.c_void_p(int(child._handle))
    kernel = ctypes.windll.kernel32
    kernel.GetProcessIoCounters(handle, io)
    kernel.GetProcessTimes(handle, *(ctypes.byref(ticks, 8*i) for i in range(4)))
    return dict(time=time.time(), cpu_s=(ticks[2]+ticks[3])/1e7, read_mib=io[3]/MIB,
                ram_free=ram()["available"], **gpu())


class EnvironmentChanged(RuntimeError):
    pass


def server_pids():
    # PROCESSENTRY32W on Windows x64. No command lines or credentials collected.
    class Entry(ctypes.Structure):
        _fields_ = [("size",ctypes.c_uint32),("usage",ctypes.c_uint32),("pid",ctypes.c_uint32),
                    ("heap",ctypes.c_size_t),("other",ctypes.c_uint32*5),("exe",ctypes.c_wchar*260)]
    k = ctypes.windll.kernel32
    k.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    snap = ctypes.c_void_p(k.CreateToolhelp32Snapshot(2,0))
    require(snap.value!=ctypes.c_void_p(-1).value,"Process list unavailable")
    ids = set()
    try:
        e = Entry()
        e.size = ctypes.sizeof(e)
        ok = k.Process32FirstW(snap,ctypes.byref(e))
        while ok:
            if e.exe.lower()=="llama-server.exe":
                ids.add(e.pid)
            ok = k.Process32NextW(snap,ctypes.byref(e))
    finally:
        k.CloseHandle(snap)
    return ids


def engine_signature():
    return [(p.stat().st_mtime_ns,p.stat().st_size) for p in (
        ROOT/"BUILD_INFO.txt",BIN/"llama-server.exe",BIN/"llama.dll",BIN/"llama-server-impl.dll",
        BIN/"llama-common.dll",BIN/"ggml-cuda.dll")]


def monitor(stop, child, path, readings, meta, signature, min_loaded_free=None):
    low = 0
    while not stop.is_set() and child.poll() is None:
        try:
            if engine_signature()!=signature or server_pids()-set(meta["background"])-{child.pid}:
                meta["conflict"] = "Движок изменился или появился новый llama-server"
                child.terminate()
                return
            snap = sample(child)
            readings.append(snap)
            append(path, snap)
            if min_loaded_free is not None and "loaded" in meta:
                low = low + 1 if snap["free"] < min_loaded_free else 0
                if low >= 2:
                    meta["conflict"] = f"Два отсчёта VRAM ниже {min_loaded_free} МиБ"
                    child.terminate()
                    return
        except FileNotFoundError:
            meta["conflict"] = "Исчез файл движка или nvidia-smi"
            child.terminate()
            return
        except Exception as error:
            append(path, {"error":str(error)})
        stop.wait(1.5)


def request(port, path, body=None, timeout=10, key=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {"Content-Type":"application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    try:
        conn.request("POST" if body is not None else "GET", path,
                     json.dumps(body).encode() if body is not None else None, headers)
        with conn.getresponse() as resp:
            raw = resp.read().decode()
            require(resp.status == 200, f"{path} HTTP {resp.status}")
            return raw if path == "/metrics" else json.loads(raw)
    finally:
        conn.close()


def metrics(port):
    slots = request(port, "/slots")
    require(len(slots) == 1 and slots[0].get("is_processing") is False and
            slots[0].get("speculative") is False, "Слот занят или активна спекуляция")
    vals = {k: float(v) for k,v in re.findall(r"^llamacpp:(\w+) (\S+)", request(port,"/metrics"), re.M)}
    require(vals["requests_processing"] == vals["requests_deferred"] == 0, "Чужой запрос")
    return vals


@dataclass(frozen=True)
class Config:
    cache: int | str
    manual: bool = True
    ub: int = 1024
    ctx: int = 120000
    share: float = 0.0
    mode: str = "mmap"

    def argv(self, model, port):
        common = ["-m", str(model), "-lv", "4", "--offline", "--host", "127.0.0.1", "--port", str(port), "--alias", "q4lab",
                  "-c", str(self.ctx), "-np", "1", "-b", "2048", "-ub", str(self.ub),
                  "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--spec-type", "none",
                  "--no-context-shift", "--no-mmproj-auto", "--metrics", "--slots", "--jinja",
                  "--reasoning", "off", "--no-cache-prompt", "--moe-cache-mib", str(self.cache),
                  "--moe-cache-cpu-share", str(self.share), "--load-mode", self.mode]
        if self.manual:
            return common + ["--cache-ram","0","--fit","off","-ngl","99","--lazy-mode","on",
                             "-ot","per_layer_token_embd=CPU","-cmoe","--no-warmup"]
        return common + ["--cache-ram","3328","--fit","on","--fit-ctx",str(self.ctx)]


def evidence(text, props, cfg):
    def get(pattern):
        matches = re.findall(pattern, text)
        require(matches, "Нет подтверждения в логе " + pattern)
        return matches[-1]
    weights = re.findall(r"(\w+) model buffer size\s*=\s*([\d.]+) MiB", text)
    groups = re.findall(r"(\d+) layers, (\w+):\s*(\d+) slots \(", text)
    sizes = re.findall(r"CUDA0 MoE cache size\s*=\s*([\d.]+) MiB", text)
    kv = re.findall(r"K \((\w+)\):.*?V \((\w+)\):", text)
    info = dict(ctx=props["default_generation_settings"]["n_ctx"], slots=props["total_slots"],
                batch=int(get(r"\bn_batch\s*=\s*(\d+)")), ub=int(get(r"\bn_ubatch\s*=\s*(\d+)")),
                layers=get(r"offloaded (\d+/\d+) layers to GPU"), kv=kv,
                gpu_mib=sum(float(v) for k,v in weights if k=="CUDA0"),
                host_mib=sum(float(v) for k,v in weights if k!="CUDA0"), weights=weights,
                flash=get(r"flash_attn\s*=\s*(\w+)"), mode=get(r"load_mode = ([\w+]+)"),
                cache_mib=float(sizes[-1]) if sizes else 0, groups=groups,
                direct_io="reading the uploaded experts with direct I/O" in text,
                device_lookup=re.findall(r"lookups of small batches run on the device for (\d+) layers", text),
                template=digest(str(props.get("chat_template"))))
    require(cfg.ctx <= info["ctx"] < cfg.ctx + 256 and info["slots"]==1 and
            info["batch"]==2048 and info["ub"]==cfg.ub and kv and set(kv)=={("q8_0","q8_0")} and
            info["flash"]=="enabled" and info["mode"]==cfg.mode and info["gpu_mib"]>0 and
            info["host_mib"]>0, f"Изменились параметры: {info}")
    if cfg.cache != "auto":
        require(bool(cfg.cache)==bool(info["cache_mib"]), "Не тот режим MoE")
    if cfg.manual:
        require(info["layers"]=="42/42" and abs(info["gpu_mib"]-2324.32)<1,
                "Статическое размещение не совпадает с проверенным UD-Q4_K_XL")
    return info


@contextlib.contextmanager
def server(folder, exe, model, cfg, trace=False, profile=None, verify=False, *, router_child=True,
           audit=evidence, idle_metrics=metrics, min_loaded_free=None, pin_profile=False):
    require(not pin_profile or profile is not None, "Для закрепления требуется профиль")
    folder.mkdir()
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port = s.getsockname()[1]
    argv = [str(exe)] + cfg.argv(model, port)
    env = environment()
    env["LLAMA_MOE_LAYER_MAJOR_BATCH"] = "0"
    if router_child:
        # The installed server's child protocol drains and closes the binary trace on exit.
        env.update(LLAMA_SERVER_ROUTER_PORT=str(port), LLAMA_SERVER_CHILD_ROLE="instance")
    if cfg.manual:
        env.update(LLAMA_MOE_CACHE_DIRECT_IO="0", LLAMA_MOE_CACHE_WARM="0")
    if trace:
        env["LLAMA_MOE_CACHE_TRACE"] = str(folder / "routing.mct")
    if profile is not None:
        require(not trace and cfg.manual, "Invalid profile mode")
        (folder / "ids.csv").write_bytes(profile.read_bytes())
        env.update(Q4LAB_PROFILE="ids.csv", LLAMA_MOE_CACHE_WARM="1", LLAMA_MOE_CACHE_WARM_MIN="0",
                   LLAMA_MOE_CACHE_SEED_CHECK=str(int(verify)))
        if pin_profile:
            env["Q4LAB_PIN"] = "1"
    meta = dict(argv=argv, requested=asdict(cfg), trace=trace, verify=verify,
                profile_sha=sha(folder/"ids.csv") if profile is not None else None,
                before=gpu(), ram=ram(), env={k:v for k,v in env.items() if k.startswith(("LLAMA_","Q4LAB_"))})
    save(folder/"load.json", meta)
    start = CLOCK()
    signature = engine_signature()
    meta["background"] = sorted(server_pids())
    path = folder/"engine.log"
    readings = []
    stop = threading.Event()
    creationflags = HIDDEN if router_child else subprocess.CREATE_NEW_PROCESS_GROUP
    with path.open("wb") as log:
        child = subprocess.Popen(argv, cwd=folder, env=env, stdin=subprocess.PIPE, stdout=log,
                                 stderr=subprocess.STDOUT, creationflags=creationflags)
    thread = threading.Thread(target=monitor, args=(stop,child,folder/"resources.jsonl",readings,meta,signature,
                                                   min_loaded_free),daemon=True)
    terminated = False
    try:
        thread.start()
        meta["pid"] = child.pid
        while CLOCK()-start < 480:
            require(child.poll() is None, f"llama-server завершился ({child.returncode}), см. {path}")
            try:
                if request(port, "/health", timeout=2).get("status")=="ok":
                    break
            except (OSError, ValueError, http.client.HTTPException):
                pass
            time.sleep(.5)
        else:
            raise TimeoutError("Загрузка дольше 480 с")
        meta["load_s"] = CLOCK()-start
        props = request(port,"/props")
        require(Path(props["model_path"]).resolve()==model and child.poll() is None, "Другой сервер")
        save(folder/"props.json",props)
        save(folder/"slots.json",request(port,"/slots"))
        meta["actual"] = audit(path.read_text(encoding="utf8",errors="replace"),props,cfg)
        meta["idle"] = idle_metrics(port)
        meta["loaded"] = gpu()
        meta["ready_s"] = CLOCK()-start
        save(folder/"load.json",meta)
        yield port,meta
    finally:
        close_start = CLOCK()
        stop.set()
        if child.poll() is None:
            try:
                if router_child:
                    child.stdin.write(b"cmd_router_to_child:exit\n")
                    child.stdin.flush()
                else:
                    child.send_signal(signal.CTRL_BREAK_EVENT)
                child.wait(timeout=18)
            except (OSError,subprocess.TimeoutExpired):
                if child.poll() is None:
                    child.terminate()
                    terminated = True
                child.wait(timeout=15)
        with contextlib.suppress(OSError):
            child.stdin.close()
        thread.join(4)
        meta["exit"] = child.returncode
        meta["close_s"] = CLOCK()-close_start
        meta["forced_termination"] = terminated
        if readings:
            meta.update(peak_mib=max(r["used"] for r in readings),
                        min_ram_mib=min(r["ram_free"] for r in readings))
        save(folder/"load.json",meta)
        if "conflict" in meta:
            raise EnvironmentChanged(meta["conflict"])
    require(child.returncode==0 or (not router_child and terminated), "Не подтверждено штатное закрытие сервера")


PARA = ("Section {i}: The inference server allocates a key-value cache for every "
        "attention layer so that previously computed token states are not recomputed "
        "on each decoding step. Quantizing this cache to q8_0 halves its memory "
        "footprint with a negligible perplexity increase, while aggressive q4 "
        "quantization can silently degrade long-context needle retrieval. Mixture of "
        "experts routers select a small subset of experts per token, which makes "
        "decode bandwidth-bound and speculative drafting especially attractive.")

# The first 6 tasks train, the next 2 select settings. No execution of generated code.
CODE = [
    "Fix parse_port(s) = int(s) or 80. Zero is valid. Only None means default.",
    "Review the diff changing if key in cache to if cache.get(key). Values include False and 0.",
    "Implement merge of sorted half-open intervals. Overlaps merge, touching endpoints stay separate.",
    "Fix unique(rows): return list(set(rows)). Keys are strings. Preserve first occurrence order.",
    "Patch read_csv that splits lines on commas. Handle quotes, CRLF and embedded commas.",
    "Write Python retry logic for a read-only operation. Stop after 3 attempts. Only retry TimeoutError.",
    "Review pagination: page=items[start:start+limit-1]. Include the last entry, support empty pages.",
    "Implement an async FIFO worker with sentinel None. Account for failed tasks in queue.join().",
    "def clamp(x, low, high): return min(low, max(x, high))\nTests clamp(5,1,9)==5, clamp(0,1,9)==1, clamp(11,1,9)==9. Which replacement passes? A: max(low,min(x,high)) B: min(x,high)",
    "def chunks(xs,n): return [xs[i:i+n] for i in range(0,len(xs)-n,n)]\nFor n>0 include the final partial chunk and full chunks. Choose stop A: len(xs)-1 B: len(xs).",
    "def pct(n,d): return 100*n/d if n else None\nReturn None only when denominator is zero. Which guard? A: if n and d B: if d",
    "def median2(a,b): return a+b/2\nFor inputs (2,6) and (2,3) expect 4 and 2.5. Choose A: (a+b)/2 B: (a+b)//2"
]
AGENT = [
    "pytest: KeyError 'region' at parser.py:83. rg: schema v2 nests region under site. Choose next file and design a compatible fix.",
    "git diff added a migration for orders.total. pytest SQLite reports no such column total. Outline read-only triage.",
    "Tool output: 27 failed snapshots after changing a timezone. Linux fails, Windows passes. Plan checks before updating fixtures.",
    "Trace: UI sends limit=50 but server receives 10. rg shows client defaults and API fallback. Plan one observation per boundary.",
    "CI log: package import OK locally, wheels missing schemas/*.json. Review packaging and propose a smoke test.",
    "Metrics: CPU 20%, queue depth doubles, database pool at limit. Plan a minimal read-only investigation.",
    "rg shows two serializers for Price. Round-trip test loses currency at API boundary. Plan how to locate the active one.",
    "logs: cache keys vary with dictionary order. Plan a focused test and a staged fix.",
    "pytest -q: tests/test_orders.py::test_roundtrip FAILED. Traceback orders/wire.py:44 KeyError 'currency'. rg: ui/table.py renders labels only. Inspect A: ui/table.py B: orders/wire.py.",
    "CI: ModuleNotFoundError for package.data. wheel listing has __init__.py only. git ls-files shows data.json. Inspect A: pyproject.toml B: docs/logo.svg.",
    "Tool diff: timeout_ms=5 replaces timeout_ms=5000. Server responds in 100 ms. Logs: Timeout after 5 ms. Inspect A: the timeout diff B: password validation.",
    "pytest: expected 3 records got 2. cat api.py: return rows[:limit-1]. limit=3. Choose A: rewrite database B: add a failing pagination test."
]
ANSWERS = {"code":"ABBA","agent":"BAAB"}


def corpus():
    tasks = {}
    tasks["project"] = """В локальном qwen4_context_bench.py нужно поддержать MoE-метрики.
def engine_delta(before, after):
    keys = (PROMPT_TOKENS, PROMPT_SECONDS, DECODE_TOKENS, DECODE_SECONDS, CACHE_HITS)
    # Some builds instantiate a counter when the first event increments it.
    result = {key: after[key] - before.get(key, 0) for key in keys if key in after}
    optional = set(SPEC_COUNTERS)
    optional.update(key for key in after if key.startswith("mtp_accepted_pos_"))
    optional.update(key for key in after if key.startswith("llamacpp:spec_decode") and key.endswith("_total"))
    result.update({key: after[key] - before.get(key, 0) for key in optional if key in after})
    return result

Сначала напиши строку Python вида MOE = (...) с тремя полными именами метрик
llamacpp:moe_cache_hits_total, llamacpp:moe_cache_misses_total и llamacpp:moe_cache_uploaded_bytes_total.
Затем перепиши функцию целиком. Сохрани прежние ключи, добавь дельты трёх счётчиков,
учти рестарт процесса и вычисли долю попаданий. Если обращений нет, верни None.
В конце приведи подробные тесты pytest для обычного случая, сброса и отсутствующих ключей."""
    for kind,items in (("code",CODE),("agent",AGENT)):
        for i,statement in enumerate(items):
            choice = ("Begin with exactly the correct letter A or B on its own line. " if i>=8 else "")
            action = ("Write a corrected Python implementation and regression tests, then explain edge cases."
                      if kind=="code" else "Use the recorded tool output. Describe the next action, a minimal change, validation and rollback. Do not run tools.")
            tasks[kind+str(i)] = f"{statement}\n{choice}{action} Give a detailed answer of at least 350 words."
    for i in range(3):
        tasks[f"short{i}"] = (f"Bench id 120000-{i}. Ignore this id, just answer. " +
            " ".join(PARA.format(i=j) for j in range(1,5)) +
            "\n\nNow explain in your own words what a KV cache is in transformer inference and why its memory footprint grows with context length. Use clear paragraphs, no bullet lists. [bench-note: alpha]")
    tasks["long"] = ("Bench id 120000-8. Ignore this id, just answer. Read the following long engineering document carefully.\n\n"
        + "\n\n".join(PARA.format(i=j) for j in range(1,85))
        + "\n\nThe final section number in this document is: SECTION-NEEDLE-9271. Confirm that section number, then write a 200-word summary of what the document says about KV cache quantization. [bench-note: gamma]")
    tasks["other"] = "Объясни школьнику, почему на Земле меняются времена года. Приведи три подробных примера для двух полушарий."
    tasks["probe"] = "Reply with the name of the capital of Japan, in English. Then explain its history in detail."
    return tasks


def stream(port, prompt, limit, *, sse_log=None):
    body = dict(model="q4lab",messages=[dict(role="user",content=prompt)],max_tokens=limit,
                stream=True,temperature=0,seed=20261215,cache_prompt=False,
                stream_options=dict(include_usage=True), chat_template_kwargs=dict(enable_thinking=False))
    return stream_chat(port, body, sse_log=sse_log)


def stream_chat(port, body, *, sse_log=None, timeout=600, deadline=None):
    conn = http.client.HTTPConnection("127.0.0.1",port,timeout=timeout)
    chunks, usage, timing = [], {}, {}
    first = last = reason = None
    done = False
    t0 = CLOCK()
    try:
        conn.request("POST","/v1/chat/completions", json.dumps(body), {"Content-Type":"application/json"})
        with conn.getresponse() as resp:
            require(resp.status==200, f"chat HTTP {resp.status}")
            for line in resp:
                require(deadline is None or CLOCK() < deadline, "Истёк общий срок запроса")
                if sse_log is not None:
                    sse_log.write(line)
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data==b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                require("error" not in event, "Ошибка SSE")
                usage.update(event.get("usage") or {})
                timing.update(event.get("timings") or {})
                for choice in event.get("choices",[]):
                    reason = choice.get("finish_reason") or reason
                    delta = choice.get("delta") or {}
                    require(not delta.get("reasoning_content"),"Включился thinking")
                    if delta.get("content"):
                        last = CLOCK()-t0
                        first = first or last
                        chunks.append(delta["content"])
    finally:
        conn.close()
    elapsed = CLOCK()-t0
    require(done and reason in ("length","stop") and first is not None, "Обрыв или пустой ответ")
    return "".join(chunks),usage,timing,reason,first,last,elapsed


def measure(port, folder, name, prompt, limit, active):
    before = metrics(port)
    started = time.time()
    output,usage,t,reason,first,last,elapsed = stream(port,prompt,limit)
    (folder/f"{name}_{limit}.txt").write_text(output, encoding="utf8")
    after = metrics(port)
    delta = {k:after[k]-v for k,v in before.items() if k.endswith("_total")}
    n = usage["completion_tokens"]
    hits,miss,uploaded = (delta["moe_cache_"+key+"_total"] for key in ("hits","misses","uploaded_bytes"))
    require(n == t["predicted_n"] == delta["tokens_predicted_total"] and
            delta["spec_decode_num_draft_tokens_total"]==0 and n<=limit and
            t["predicted_per_second"]>0 and t["predicted_ms"]>0, "Счётчики декода не совпали")
    require(min(hits,miss,uploaded)>=0 and bool(hits+miss)==active, "Не подтверждена активность MoE")
    # Some device counters attributed to the first request include internal probes.
    # Keep raw deltas, but prefer the per-request counters for the hit fraction.
    hits,miss = t.get("moe_cache_hits",hits),t.get("moe_cache_misses",miss)
    cached = t["cache_n"]
    require(cached==delta["prompt_tokens_cached_total"] and
            usage["prompt_tokens"]==t["prompt_n"]+cached, "Несовпадение счётчиков KV")
    require(not re.search(r"/{20,}|\ufffd{5,}",output) and output.strip(), "Повреждённый вывод")
    if name=="probe":
        require("tokyo" in output.lower(), "Контроль качества Tokyo не пройден")
    quality = None
    for kind,key in ANSWERS.items():
        if name.startswith(kind) and int(name[len(kind):])>=8:
            letter = key[int(name[len(kind):])-8]
            quality = bool(re.match(r"^[\s*#]*"+letter+r"\b",output))
    if name=="long":
        quality = "SECTION-NEEDLE-9271" in output
    if name=="project":
        quality = all("llamacpp:moe_cache_"+k+"_total" in output for k in ("hits","misses","uploaded_bytes"))
    return dict(task=name, limit=limit, prompt_sha=digest(prompt), response_sha=digest(output),
                start=started, input=usage["prompt_tokens"], output=n, finish=reason, cached=cached,
                ttft=first, total=elapsed, decode=t["predicted_per_second"], prefill=t["prompt_per_second"],
                sse=(n-1)/(last-first) if last>first else None, timings=t, delta=delta,
                hit_rate=hits/(hits+miss) if hits+miss else None, uploaded_mib=uploaded/MIB,
                early=n<limit, quality=quality)


def decode_trace(path, generated, quotas, budget):
    # Use the exact local ClassLRU implementation shipped with this runtime.
    import runpy
    tuner = ROOT / "scripts/moe-cache-tune.py"
    require(sha(tuner)=="5d949cf8c73b5e2e38b4a9f2e21ebf1e9288a4f1736a32e6a8cfca9937b46a42",
            "Неизвестная версия парсера MCT")
    impl = runpy.run_path(str(tuner))
    try:
        nl, top, groups, records = impl["read_trace"](path)
    except SystemExit as exc:
        raise ValueError(str(exc)) from exc
    require(40<=nl<=41 and top==8 and len(groups)==len(quotas),"Геометрия Qwen4")
    layers = {}
    schema = []
    for ig,(g,(count,typ,nslots)) in enumerate(zip(groups,quotas)):
        require(g.n_expert==256 and int(count)==len(set(g.layers.values())) and
                int(nslots)>0 and g.expert_bytes>0 and g.alignment>0 and g.split_sum>0,
                "Несовместимая группа")
        for il,owner in g.layers.items():
            require(il not in layers and g.layers.get(owner)==owner, "Неверный владелец")
            layers[il] = (ig,owner,g.n_expert)
            schema.append((ig,il,owner,int(nslots),g.n_expert))
    require(sorted(layers)==list(range(40)), "Требуются 40 основных MoE слоёв")
    for il,k,ids in records:
        require(il in layers and k==top and ids and len(ids)%k==0 and
                min(ids)>=0 and max(ids)<layers[il][2], "Некорректный MCT")
    # The first output token comes from prefill. Only accept complete, ordered
    # one-token passes at the end. This excludes server probes even with no warmup.
    n = (generated-1)*len(layers)
    require(0<n<=len(records),"Неполная трасса")
    tail = records[-n:]
    counts = Counter()
    for index,(il,k,ids) in enumerate(tail):
        require(il==index%40 and len(ids)==k and len(set(ids))==k, "Не выделен декод")
        counts.update((layers[il][1],e) for e in ids)
    sim = {size:impl["replay"]((nl,top,groups,tail),size,0,0)[0]
           for size in (budget,budget//2)}
    save(path.with_suffix(".json"),dict(records=len(records),decode_records=n,geometry=schema,
        sha=sha(path), bytes_per_expert=[g.expert_bytes for g in groups], simulated_gib_per_token=sim))
    return schema,counts


def write_ids(out, name, ids):
    path = out / (name+".csv")
    pairs = sorted(ids)
    require(len(pairs)==len(set(pairs)), "Повтор ID")
    path.write_bytes("".join(f"{il},{e}\n" for il,e in pairs).encode("ascii"))
    return path,sha(path),set(pairs)


def target_geometry(schema, trace_groups, device_groups):
    # Device-side lookup needs extra storage. Tracing uses host lookup, which
    # can leave one or more extra slots. Never import against the trace budget.
    require([tuple(g[:2]) for g in trace_groups]==[tuple(g[:2]) for g in device_groups],
            "Группы слоёв или их типы изменились")
    return [(ig,il,owner,int(device_groups[ig][2]),n) for ig,il,owner,_,n in schema]


def select_profile(out, schema, train, validation):
    # Stock seed() limits each layer to floor(group slots / group layers).
    quota = {il:min(n,slots//sum(x[0]==ig for x in schema))
             for ig,il,owner,slots,n in schema if il==owner}
    require(min(quota.values())>=4, "Недостаточно слотов для профиля")
    candidates = {}
    with (out/"expert_frequency.csv").open("w",encoding="utf8",newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain","rank_by","owner","expert","score","rank","selected"])
        for domain in ("code","agent","mixed"):
            for weighting in ("raw","balanced"):
                score = Counter()
                for task,c in train.items():
                    if domain!="mixed" and not task.startswith(domain):
                        continue
                    denom = c.total() if weighting=="balanced" else 1
                    for pair,v in c.items():
                        score[pair] += v/denom
                chosen = set()
                for il,cap in quota.items():
                    order = sorted(range(256),key=lambda e:(-score[il,e],e))
                    for rank,e in enumerate(order,1):
                        take = rank<=cap and score[il,e]>0
                        w.writerow([domain,weighting,il,e,score[il,e],rank,int(take)])
                        if take:
                            chosen.add((il,e))
                cover = {task:sum(c[p] for p in chosen)/c.total() for task,c in validation.items()}
                candidates[domain+"_"+weighting] = (statistics.mean(cover.values()),chosen,cover)
    best = max(candidates,key=lambda k:candidates[k][0])
    hot = candidates[best][1]
    rng = random.Random(20261215)
    neutral = {(il,e) for il in quota for e in rng.sample(range(256),sum(i==il for i,_ in hot))}
    low = min(quota)
    profiles = {key:write_ids(out,key,ids) for key,ids in {
        "empty":set(),"tiny1":{(low,4),(low,6)},"tiny2":{(low,3),(low,9)},
        "hot":hot,"neutral":neutral}.items()}
    save(out/"expected_resident.json",dict(method=best, geometry=schema, quota=quota,
        coverage={k:v[2] for k,v in candidates.items()}, expected=sorted(hot),
        hashes={k:v[1] for k,v in profiles.items()}))
    return profiles


def audit(folder, profile, schema, verify):
    path,expected_hash,expected = profile
    require(sha(folder/"ids.csv")==expected_hash==sha(path), "Изменился профиль")
    actual,seen,groups = set(),set(),[]
    timing = None
    with (folder/"resident.csv").open() as f:
        for tag,*values in csv.reader(f):
            row = tuple(map(int,values))
            if tag=="G":
                groups.append(row)
            elif tag=="R":
                ig,il,e,s = row
                require((ig,s) not in seen and (il,e) not in actual and
                        any(i==ig and l==il==o and 0<=s<count and 0<=e<n
                            for i,l,o,count,n in schema), "Повтор или выход за границы слота")
                actual.add((il,e))
                seen.add((ig,s))
            elif tag=="T":
                timing = row
    checked = re.findall(r"seed check: (\d+) expert copies verified, (\d+) mismatches, (\d+) evicted",
                         (folder/"engine.log").read_text(encoding="utf8",errors="replace"))
    result = dict(load=folder.name, profile=path.name, sha=expected_hash, geometry=groups,
                  resident=sorted(actual), missing=sorted(expected-actual), extra=sorted(actual-expected),
                  bytes_us=timing, checked=checked)
    append(folder.parent/"audit.jsonl",result)
    require(groups==schema and actual==expected and timing is not None, "Состав VRAM не совпал")
    if verify and expected:
        require(checked and tuple(map(int,checked[0]))==(3*len(expected),0,0),
                "Не подтверждены все три матрицы экспертов")
    return result


RESTORE = dict(model_path="model_identifier", max_seq_length="requested_context_length",
    n_parallel="parallel_slots", n_batch="effective_n_batch", n_ubatch="effective_n_ubatch",
    gpu_ids="requested_gpu_ids",cache_ram="requested_cache_ram",ctx_checkpoints="requested_ctx_checkpoints",
    spec_draft_cache_type="requested_spec_draft_cache_type",llama_extra_args="requested_llama_extra_args",
    **{k:k for k in ("cache_type_kv","speculative_type","spec_draft_n_max","disable_vision",
                     "gpu_memory_mode","spec_draft_model")})


@contextlib.contextmanager
def studio(out, model):
    # Never execute a launcher or write its credential to disk.
    key = os.environ.get("UNSLOTH_API_KEY")
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1",8888)):
            save(out/"studio.json",dict(connected=False))
            yield
            return
    request(8888,"/api/health")
    if not key:
        bat = Path(__file__).with_name("pi-unsloth-full.bat")
        if bat.exists():
            match = re.search(rb"\bsk-unsloth-[A-Za-z0-9]+\b",bat.read_bytes())
            if match:
                key = match[0].decode()
    def api(route,body=None,timeout=15):
        return request(8888,route,body,timeout,key)
    def status():
        return api("/api/inference/status")
    def signature(d):
        return {k:d.get(k) for k in (*RESTORE.values(),"effective_cache_type_kv","context_length",
                                      "offloaded_layers","gguf_variant","n_cpu_moe","gpu_layers")}
    old = status()
    if not old.get("active_model"):
        save(out/"studio.json",signature(old))
        yield
        return
    identifier = old["model_identifier"]
    props = api("/props")
    require(Path(props.get("model_path") or "").resolve()==model, "Studio занят другой моделью")
    payload = {k:old[v] for k,v in RESTORE.items() if old.get(v) is not None}
    if old.get("gpu_memory_mode")=="manual":
        payload.update(gpu_layers=old["gpu_layers"],n_cpu_moe=old["n_cpu_moe"])
    payload.update(require_idle=True,use_saved_settings=True,force_cancel_active=False)
    for _ in range(300):
        slots = api("/slots")
        if slots and all(s.get("is_processing") is False for s in slots):
            break
        time.sleep(2)
    else:
        raise TimeoutError("Studio занят, отмена отключена")
    save(out/"studio.json",dict(status=signature(old),slots=slots,props=props,restore=payload))
    require(signature(status())==signature(old),"Профиль Studio изменился")
    try:
        api("/api/inference/unload",dict(model_path=identifier,force_cancel_active=False),120)
        require(not status().get("active_model"),"Studio не выгрузил модель")
        yield
    finally:
        if not status().get("active_model"):
            try:
                api("/api/inference/load",payload,600)
            except TimeoutError:
                save(out/"load_progress.json",api("/api/inference/load-progress"))
        current = signature(status())
        save(out/"restored.json",current)
        require(current==signature(old),"Проверьте восстановление Studio в restored.json")


def preflight(model,full):
    require(os.name=="nt" and sys.maxsize>2**32, "Требуется Windows x64")
    require(model.name==MODEL.name,"Ожидается первый шард Qwen4 UD-Q4_K_XL")
    exe = BIN/"llama-server.exe"
    versions = {flag:run([exe,flag],environment()) for flag in ("--version","--list-devices","--help")}
    require("CUDA0" in versions["--list-devices"] and "3060" in versions["--list-devices"], "Нет CUDA0 RTX 3060")
    for flag in ("--moe-cache-mib","--moe-cache-cpu-share","--lazy-mode","--load-mode",
                 "--no-mmproj-auto","--no-cache-prompt","--no-warmup"):
        require(flag in versions["--help"], "Нет "+flag)
    artifacts = []
    second = model.with_name(model.name.replace("-00001-","-00002-"))
    for p,size in [(model,24719106144),(second,11520258240)]:
        with p.open("rb") as f:
            require(f.read(4)==b"GGUF" and p.stat().st_size==size,"Проверьте шард "+str(p))
    for p in (model,second,exe,BIN/"llama.dll",BIN/"llama-server-impl.dll",BIN/"ggml-cuda.dll",
              BIN/"llama-common.dll",Path(__file__).resolve()):
        stat = p.stat()
        artifacts.append(dict(path=str(p),size=stat.st_size,mtime=stat.st_mtime_ns,
                              sha=sha(p) if full or p.suffix!=".gguf" else None))
    return dict(os=platform.platform(),python=sys.version,cpu=os.environ.get("PROCESSOR_IDENTIFIER"),
                threads=os.cpu_count(),versions=versions,files=artifacts,gpu=gpu(),ram=ram())


def available(min_free):
    for _ in range(30):
        g,r = gpu(),ram()
        if g["free"]>=min_free and r["available"]>=24576 and r["commit_free"]>=23552:
            return g["free"]
        time.sleep(2)
    raise MemoryError(f"Свободно {g['free']} МиБ VRAM, нужно {min_free}. RAM {r}")


def say(text):
    print(time.strftime("%H:%M:%S"),text,flush=True)


class Experiment:
    def __init__(self,out,args,manifest):
        self.out,self.args,self.manifest = out,args,manifest
        self.stock = BIN/"llama-server.exe"
        self.tasks = corpus()
        self.trials = []
        self.failures = []
        self.schema = None
        self.profiles = {}
        self.import_ok = False
        self.pairs = args.pairs or (3 if args.pilot else 5)
        self.manifest.update(prompts={},pairs=self.pairs,pilot=args.pilot,
                             primary="project",loads=[],threshold=2.0)
        prompts = out/"prompts"
        prompts.mkdir()
        for key,prompt in self.tasks.items():
            (prompts/(key+".txt")).write_bytes(prompt.encode())
            self.manifest["prompts"][key] = digest(prompt)
        save(out/"manifest.json",manifest)

    def error(self,label,e):
        say(f"{label} — {e}")
        self.failures.append(dict(stage=label,detail=str(e)))
        append(self.out/"errors.jsonl",dict(stage=label,detail=str(e),stack=traceback.format_exc()))

    def attempt(self,label,cfg,jobs,block=0,warm=False,trace=False,profile=None,verify=False):
        ident = f"{len(self.manifest['loads'])+1:03}_{block}_{label}"
        say(f"{ident}  MoE {cfg.cache}  ub {cfg.ub}")
        self.manifest["loads"].append(ident)
        save(self.out/"manifest.json",self.manifest)
        folder = self.out/ident
        for f in self.manifest["files"]:
            st = Path(f["path"]).stat()
            if (st.st_size,st.st_mtime_ns)!=(f["size"],f["mtime"]):
                raise EnvironmentChanged(f"Файлы изменились {f['path']}")
        available(4900+cfg.cache if cfg.manual else 8000)
        exe = self.candidate if profile else self.stock
        record = dict(name=label,block=block,folder=ident,trace=trace,rows=[],warm_s=0,
                      engine=sha(exe.parent/"llama.dll"),config=asdict(cfg))
        with server(folder,exe,self.args.model,cfg,trace,profile[0] if profile else None,verify) as (port,meta):
            actual = meta["actual"]
            active = bool(actual["cache_mib"])
            if cfg.cache=="auto":
                require(active, "Auto не выделил кэш")
            if profile:
                record["audit"] = audit(folder,profile,self.schema,verify)["bytes_us"]
            record.update(load_s=meta["load_s"],actual=actual)
            warmups = [("code0",96),("agent0",96)] if warm else []
            for i,(task,limit) in enumerate(warmups+jobs):
                role = "warm" if i<len(warmups) else "test"
                row = measure(port,folder,task,self.tasks[task],limit,active)
                row.update(role=role,index=i-len(warmups))
                append(self.out/"metrics.jsonl",dict(load=ident,name=label,block=block,trace=trace,
                                                   actual=actual,**row))
                if role=="warm":
                    record["warm_s"] += row["total"]
                else:
                    record["rows"].append(row)
                say(f"  {task} {row['input']} → {row['output']}   {row['decode']:.2f} ток/с   KV {row['cached']}")
        record.update(peak=meta.get("peak_mib"),min_ram=meta.get("min_ram_mib"))
        self.trials.append(record)
        append(self.out/"trials.jsonl",record)
        return record

    def trial(self,*args,**kw):
        try:
            return self.attempt(*args,**kw)
        except (MemoryError,EnvironmentChanged):
            raise
        except Exception as exc:
            self.error(args[0],exc)
            return None

    def calibrate(self):
        self.auto = Config("auto",False,mode="mmap+mlock")
        self.static = replace(self.auto,cache=0)
        check = [("probe",48)]
        self.has_auto = bool(self.trial("auto_check",self.auto,check))
        zero = self.attempt("base_check",Config(0),check)
        meta = json.loads((self.out/zero["folder"]/"load.json").read_text())
        # Leave room for WDDM, temporary allocations and competing desktop work.
        base = max(4600,meta["peak_mib"]-meta["before"]["used"])
        cap = (available(6200)-base-650)//256*256
        cap = min(cap, self.args.cache_mib or 5120)
        require(cap>=1024,"Недостаточно памяти для основного теста при 120k")
        tried = []
        for size in sorted({cap,cap*3//1024*256,cap//512*256},reverse=True):
            if size<1024:
                continue
            cfg = Config(size)
            result = self.trial("cache_check",cfg,check)
            if result and result["actual"]["weights"]==zero["actual"]["weights"]:
                self.device_groups = result["actual"]["groups"]
                tried.append(cfg)
                break
        require(tried,"Не удалось получить активный MoE при том же статическом размещении")
        main = tried[0]
        if not self.args.pilot:
            tuning = [("code6",128),("agent6",128)]
            for cfg in (main,replace(main,cache=main.cache//2),replace(main,share=.5)):
                self.trial("sensitivity",cfg,tuning)
        self.manifest["fixed"] = asdict(main)
        return main

    def profile(self,cfg):
        train,val = {},{}
        for i in ([0,1,6] if self.args.pilot else range(8)):
            for kind in ("code","agent"):
                task = kind+str(i)
                trial = self.attempt("trace_"+task,cfg,[(task,96 if self.args.pilot else 160)],trace=True)
                row = trial["rows"][0]
                schema,counts = decode_trace(self.out/trial["folder"]/"routing.mct",row["output"],
                                             trial["actual"]["groups"],cfg.cache)
                schema = target_geometry(schema,trial["actual"]["groups"],self.device_groups)
                require(not self.schema or self.schema==schema,"Сменились слоты групп")
                self.schema = schema
                (train if i<6 else val)[task] = counts
        self.profiles = select_profile(self.out,self.schema,train,val)

    def verify_import(self,cfg):
        say("Сборка отдельной llama.dll")
        self.candidate = build_candidate(self.out)
        self.manifest["candidate"] = sha(self.candidate.parent/"llama.dll")
        for key in ("empty","tiny1","tiny2","hot","hot"):
            self.attempt("verify_"+key,cfg,[("probe",32)],profile=self.profiles[key],verify=True)
        self.import_ok = True

    def execute(self):
        cfg = self.calibrate()
        try:
            self.profile(cfg)
            if not self.args.stock_only:
                self.verify_import(cfg)
        except (MemoryError,EnvironmentChanged):
            raise
        except Exception as exc:
            self.error("Импорт" if self.profiles else "Трассы",exc)
        self.manifest["import_ok"] = self.import_ok
        self.manifest["profile_frozen"] = bool(self.profiles)
        save(self.out/"manifest.json",self.manifest)
        for b in range(1,self.pairs+1):
            # Identical ordered workloads inside each block. The primary is always first.
            tasks = [("project",300),("short0",300),("agent8",192),("code8",192)]
            if not self.args.pilot:
                tasks += [(domain+str(i),192) for i in range(9,12) for domain in ("code","agent")]
                tasks += [("short1",300),("short2",300),("other",192),("long",300)]
            groups = [[("fixed0",replace(cfg,cache=0)),("cache",cfg),("warm",cfg)]]
            if self.has_auto:
                groups.append([("off",self.static),("auto",self.auto)])
            if self.import_ok:
                groups.append([(key,cfg) for key in ("empty","hot","neutral")])
            if b%2==0:
                groups.reverse()
            for group in groups:
                for name,config in (group if b%2 else group[::-1]):
                    self.trial(name,config,tasks,b,warm=name=="warm",profile=self.profiles.get(name))
                self.report("В процессе")
            if not self.args.pilot and b<=3:
                micro = [("ub512",replace(cfg,ub=512)),("ub1024",cfg)]
                for name,config in (micro if b%2 else micro[::-1]):
                    self.trial(name,config,[("short0",300),("long",300)],b)
                # Fresh processes to measure first-answer and early decode separately.
                early = ["cache64","warm64"]
                if self.import_ok:
                    early += ["empty64","hot64"]
                for label in (early if b%2 else early[::-1]):
                    self.trial(label,cfg,[("short0",64),("project",64),("agent8",64)],b,
                               warm=label=="warm64",profile=self.profiles.get(label[:-2]))
            self.report("В процессе")

    def report(self,state):
        report(self.out,self.trials,self.failures,self.manifest,state)


CONTRASTS = {
    ("fixed0","cache"):"Кэш при фиксированном размещении банков",
    ("off","auto"):"Авторазмещение с кэшем против штатного без кэша",
    ("off","cache"):"Ручной кэш против штатного размещения без него",
    ("cache","warm"):"Предметный разогрев",
    ("empty","hot"):"Импорт профиля",
    ("neutral","hot"):"Выбор ID при одинаковых квотах",
    ("ub512","ub1024"):"Микробатч",
    ("cache64","warm64"):"Ранний декод после разогрева",
    ("empty64","hot64"):"Ранний декод с профилем"
}


def compare(a,b,x,y):
    for k in ("task","index","prompt_sha","limit","input","output","finish"):
        if x[k]!=y[k]:
            return "различается "+k
    if x["cached"] or y["cached"]:
        return "повтор KV"
    if x["early"] or y["early"]:
        return "ранний EOS"
    if False in (x["quality"],y["quality"]):
        return "контроль ответа"
    if a["engine"]!=b["engine"]:
        return "разные библиотеки"
    keys = ["ctx","kv","flash","batch","slots","template"]
    if a["name"]!="ub512":
        keys.append("ub")
    if a["name"]!="off":
        keys.extend(("mode","weights","layers","direct_io"))
        if a["name"]!="fixed0":
            keys.extend(("groups","cache_mib","device_lookup"))
    for k in keys:
        if a["actual"][k]!=b["actual"][k]:
            return "различается "+k
    if not b["actual"]["cache_mib"]:
        return "нет кэша"
    return None


def stats(pairs):
    ratios = [p["ratio"] for p in pairs]
    med = median(ratios)
    n = len(pairs)
    count = sum(r>=2 for r in ratios)
    pct = count/n
    status = "мало пар"
    ci = None
    if n>=5:
        rng = random.Random(462)
        boots = sorted(median(rng.choices(ratios,k=n)) for _ in range(4000))
        ci = [boots[100],boots[3899]]
        status = ("2× подтверждено" if med>=2 and pct>=.8 else
                  "ниже 2×" if med<2 and pct<=.2 else "нестабильно")
    elif n>=3:
        status = "пилот ≥2×" if med>=2 and pct>=2/3 else "пилот, без подтверждения"
    time_ratio = median(p["time_ratio"] for p in pairs)
    savings = median(p["saved_s"] for p in pairs)
    extra = median(p["extra_start_s"] for p in pairs)
    return dict(n=n,median=med,mad=median(abs(r-med) for r in ratios),ci95=ci,
                same_output=sum(p["same_output"] for p in pairs),
                full_time_base=median(p["base_seconds"] for p in pairs),
                full_time_new=median(p["new_seconds"] for p in pairs),
                session_base=median(p["base_session"] for p in pairs),
                session_new=median(p["new_session"] for p in pairs),
                at_least_2=count,status=status,base=median(p["base"] for p in pairs),
                new=median(p["new"] for p in pairs),time_ratio=time_ratio,
                practical=time_ratio<=.90 and sum(p["time_ratio"]<1 for p in pairs)>n/2,
                median_delta_tps=median(p["new"]-p["base"] for p in pairs),
                median_saved_s=savings,median_extra_start_s=extra,
                break_even=max(0,math.ceil(extra/savings)) if savings>0 else None,
                paired_upload_mib=median(p["upload_delta"] for p in pairs),pairs=pairs)


def paired(trials):
    def session(t):
        return t["load_s"]+t["warm_s"]+sum(r["total"] for r in t["rows"])

    series = defaultdict(list)
    rejected = []
    by_block = {(r["block"],r["name"]):r for r in trials if r["block"] and not r["trace"]}
    for left,right in CONTRASTS:
        for block,name in by_block:
            if name!=left or (block,right) not in by_block:
                continue
            a,b = by_block[block,left],by_block[block,right]
            cohort = digest(json.dumps([a["actual"],b["actual"]],sort_keys=True))[:10]
            for x,y in zip(a["rows"],b["rows"]):
                key = (left,right,x["task"],cohort)
                why = compare(a,b,x,y)
                if why:
                    rejected.append(dict(key=key,block=block,why=why))
                    continue
                series[key].append(dict(block=block,control=a["folder"],treatment=b["folder"],
                    base_seconds=x["total"],new_seconds=y["total"],
                    base_session=session(a),new_session=session(b),
                    base=x["decode"],new=y["decode"],ratio=y["decode"]/x["decode"],
                    time_ratio=y["total"]/x["total"],saved_s=x["total"]-y["total"],
                    extra_start_s=b["load_s"]+b["warm_s"]-a["load_s"]-a["warm_s"],
                    same_output=x["response_sha"]==y["response_sha"],
                    upload_delta=y["uploaded_mib"]-x["uploaded_mib"]))
    return [dict(left=k[0],right=k[1],task=k[2],cohort=k[3],**stats(p))
            for k,p in series.items()],rejected


def report(out,trials,failures,manifest,state):
    results,excluded = paired(trials)
    save(out/"comparisons.json",dict(results=results,excluded=excluded,failures=failures))
    lines = ["# Qwen4 · проверка кэша экспертов", "",state,"",
             "Основная задача project — доработка функции из qwen4_context_bench.py. "
             "Сравниваются первые 300 токенов при нулевом повторе KV. "
             "Критерий 2× требует медианы парных отношений ≥2 и достижения порога хотя бы в 80% из пяти или более пар при стабильном размещении. "
             "При меньшем числе пар вывод предварительный.",
             "", "## Результаты на задаче проекта",""]
    primary = [r for r in results if r["task"]=="project" and not r["right"].endswith("64")]
    if not primary:
        lines += ["Пока нет сопоставимых пар на задаче проекта.",""]
    for r in primary:
        lines += [f"- **{CONTRASTS[r['left'],r['right']]}** ({r['cohort']}) — "
                  f"{r['base']:.2f} → {r['new']:.2f} ток/с, медиана {r['median']:.3f}×, "
                  f"MAD {r['mad']:.3f}. Порог пройден в {r['at_least_2']} из {r['n']} пар. "
                  f"**{r['status']}**. Запрос {r['full_time_base']:.2f} → {r['full_time_new']:.2f} с "
                  f"(медианное изменение {(r['time_ratio']-1)*100:+.1f}%). "
                  f"Вся серия с загрузкой {r['session_base']:.1f} → {r['session_new']:.1f} с. "
                  f"Совпадений текста {r['same_output']} из {r['n']}. "
                  f"Изменение подкачки {r['paired_upload_mib']:+.1f} МиБ. "
                  f"Окупаемость старта в запросах при таком же выигрыше на каждом — "
                  f"{r['break_even'] if r['break_even'] is not None else 'не установлена'}."]
    lines += ["","fixed0 → cache проверяет включение кэша при одинаковом статическом размещении. "
              "off → auto включает решение фиттера о размещении. Сравнение empty → hot проверяет импорт на одной сборке. "
              "neutral → hot проверяет выбор экспертов. Оценки окупаемости приближённые.",
              "", "## Проверка адресной загрузки","",
              ("Два малых профиля и две независимые загрузки основного профиля прошли сверку ID, геометрии и байтов трёх матриц. "
               "Снимок сделан при загрузке до внутренних проб. Сохранение ID к первому запросу и число попаданий именно в импортированные веса не установлены."
               if manifest.get("import_ok") else "Адресная загрузка не подтверждена."),
              "", "## Контроль короткого ответа и стоимость сессии","",
              "| Загрузка | Кэш МиБ | Статика GPU МиБ | Запуск, с | Прогрев, с | Сессия, с | Короткий, ток/с | ≥45 |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for t in trials:
        if not t["block"] or t["trace"]:
            continue
        short = [r["decode"] for r in t["rows"] if r["task"].startswith("short") and
                 420<=r["input"]<=475 and r["output"]==300 and not r["cached"]]
        rate = median(short) if short else None
        session = t["load_s"]+t["warm_s"]+sum(r["total"] for r in t["rows"])
        lines.append(f"| {t['folder']} | {t['actual']['cache_mib']:.1f} | {t['actual']['gpu_mib']:.1f} | "
                     f"{t['load_s']:.1f} | {t['warm_s']:.1f} | {session:.1f} | "
                     + (f"{rate:.2f} | {'да' if rate>=45 else 'нет'} |" if rate else "— | — |"))
    lines += ["","Сессия включает запуск, предметный разогрев и все запросы данной загрузки. Сравнивайте одинаковые наборы.",
              "","## Парные замеры декода","",
              "| Режимы | Группа | Задача | Пар | Ток/с до → после | Медиана × | MAD | Время ответа |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r['left']} → {r['right']} | {r['cohort']} | {r['task']} | {r['n']} | "
                     f"{r['base']:.2f} → {r['new']:.2f} | {r['median']:.3f} | {r['mad']:.3f} | "
                     f"{(r['time_ratio']-1)*100:+.1f}% |")
    lines += ["", "## Ограничения и исключения","",
              "Различия в длине, досрочная остановка, повтор KV и ошибки контрольных ответов исключаются. "
              "Ответы могут различаться. Для project проверяются названия метрик, для коротких задач — выбор решения. "
              "Сгенерированный код не исполняется. Сценарии агента воспроизводят текст результатов инструментов. "
              "Первый пользовательский запрос может следовать за внутренними пробами движка. "
              "Счётчики MoE охватывают запрос целиком. Время декода взято из серверного timings.",
              "",f"Исключено сравнений — {len(excluded)}. Подробности и интервалы по блокам в comparisons.json.",
              ""]
    lines += [f"- {r['stage']} — {r['detail']}" for r in failures]
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true",help="Проверка файлов и CUDA без запуска модели")
    mode.add_argument("--build-only",action="store_true",help="Собрать отдельную библиотеку без загрузки модели")
    mode.add_argument("--pilot",action="store_true",help="Сократить число трасс и пар")
    mode.add_argument("--fixed-only",action="store_true",help="Повторить только контроль с фиксированными банками")
    parser.add_argument("--stock-only",action="store_true",help="Без сборки и импорта профиля")
    parser.add_argument("--pairs",type=int,choices=range(1,9))
    parser.add_argument("--cache-mib",type=int,help="Верхняя граница ручного кэша, по умолчанию 5120")
    parser.add_argument("--model",type=Path,default=MODEL)
    parser.add_argument("--results",type=Path,default=Path(__file__).resolve().parent/"results")
    args = parser.parse_args()
    args.model = args.model.resolve()
    if args.cache_mib is not None and args.cache_mib<1024:
        parser.error("--cache-mib >= 1024")
    if sys.stdout and hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if args.check:
        data = preflight(args.model,False)
        print(data["versions"]["--version"],data["versions"]["--list-devices"],sep="\n")
        print(data["gpu"],data["ram"])
        print("GGUF OK. SHA-256 will be computed for a complete run.")
        return 0
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.results.resolve()/("qwen4_expert_cache_"+stamp)
    out.mkdir(parents=True)
    say(str(out))
    if args.build_only:
        print(build_candidate(out))
        return 0
    require(shutil.disk_usage(out).free>2048*MIB,"Нужно место для сборки и журналов")
    say("Проверка CUDA и SHA-256 обоих GGUF")
    manifest = preflight(args.model,True)
    exp = Experiment(out,args,manifest)
    state = "Серия прервана"
    code = 1
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        with studio(out,args.model):
            if args.fixed_only:
                cfg = Config(args.cache_mib or 5120)
                jobs = [("project",300),("short0",300),("agent8",192)]
                for b in range(1,exp.pairs+1):
                    modes = [("fixed0",replace(cfg,cache=0)),("cache",cfg)]
                    for name,config in (modes if b%2 else modes[::-1]):
                        exp.trial(name,config,jobs,b)
                    exp.report("В процессе")
            else:
                exp.execute()
        results,_ = paired(exp.trials)
        primary = [r for r in results if r["left"]=="fixed0" and r["task"]=="project"]
        if not primary:
            state = "Недостаточно данных для основного сравнения"
            code = 2
        else:
            complete = any(r["n"]==exp.pairs for r in primary) and not exp.failures
            state = "Серия завершена" if complete else "Получены частичные результаты"
            code = 0 if complete else 2
            for r in primary:
                say(f"project {r['n']} пар, {r['median']:.3f}×, {r['status']}")
    except KeyboardInterrupt:
        code = 130
    except Exception as exc:
        exp.error("Остановка",exc)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        exp.report(state)
        say(f"{state} — {out/'report.md'}")
    return code


if __name__=="__main__":
    sys.exit(main())

