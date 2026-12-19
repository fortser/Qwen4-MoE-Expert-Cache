"""Run a project-local Pi session backed by Qwen4 on Windows."""

import argparse
import contextlib
from http.client import HTTPException
import json
import msvcrt
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from time import sleep

import qwen4_dashboard as dashboard
import qwen4_expert_cache as qwen


PROJECT = Path(__file__).resolve().parent
RESULTS = PROJECT / "results"
AGENT = RESULTS / "pi-agent"
DEFAULT_PROFILE = PROJECT / "report-data/import/check2/smoke_profile.csv"
CACHE_MIB = 5120
PROVIDER = "q4-local"
MODEL_ID = "q4lab"


class AgentConfig(qwen.Config):
    def argv(self, model, port):
        argv = super().argv(model, port)
        argv[argv.index("--no-cache-prompt")] = "--cache-prompt"
        return argv + ["--cors-origins", "localhost"]


def read_profile(path, schema):
    digest = qwen.sha(path)
    quotas = {}
    for group, layer, owner, slots, count in schema:
        if layer == owner:
            group_layers = sum(row[0] == group for row in schema)
            quotas[layer] = (slots // group_layers, count)

    pairs = set()
    per_layer = {}
    with path.open(encoding="ascii") as source:
        for number, line in enumerate(source, 1):
            row = re.fullmatch(r"(\d+),(\d+)", line.rstrip("\n"))
            qwen.require(row,
                         f"Строка {number}: ожидается слой,ID без заголовка")
            layer, expert = map(int, row.groups())
            qwen.require(layer in quotas and 0 <= expert < quotas[layer][1],
                         f"Строка {number}: слой или ID вне диапазона")
            qwen.require((layer, expert) not in pairs, f"Строка {number}: повтор пары {layer},{expert}")
            per_layer[layer] = per_layer.get(layer, 0) + 1
            qwen.require(per_layer[layer] <= quotas[layer][0],
                         f"Строка {number}: для слоя {layer} максимум {quotas[layer][0]} ID при {CACHE_MIB} МиБ")
            pairs.add((layer, expert))
    qwen.require(pairs and qwen.sha(path) == digest, "Профиль пуст или изменился при чтении")
    return path, digest, pairs


def check_candidate(folder, revision):
    server = folder / "llama-server.exe"
    metadata = json.loads((folder / "build.json").read_text(encoding="utf-8"))
    build_commands = metadata["commands"]
    built_for_revision = any(f"-DLLAMA_BUILD_COMMIT={revision}-lab" in command for command in build_commands)
    qwen.require(built_for_revision and qwen.sha(folder / "llama.dll") == metadata["library"],
                 f"DLL или параметры сборки не совпадают с установленной ревизией {revision}: {folder}")
    qwen.require("CUDA0" in qwen.run([server, "--list-devices"], qwen.environment()),
                 f"Отдельная сборка не видит CUDA0: {folder}")
    return server


def find_candidate(revision, folder):
    if folder is not None:
        return check_candidate(folder, revision)
    for metadata in sorted(RESULTS.glob("*/candidate/build.json"), reverse=True):
        if metadata.with_name("pin-build.json").exists() or metadata.parent.parent.name == "pin-lab":
            continue
        try:
            return check_candidate(metadata.parent, revision)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            qwen.say(f"Пропущена сборка {metadata.parent.parent.name}. {error}")
    return None


@contextlib.contextmanager
def project_lock():
    AGENT.mkdir(parents=True, exist_ok=True)
    with (AGENT / "launcher.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("В этом проекте уже работает один запуск Qwen4 и Pi") from error
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def launch_pi(pi, port, context_window, smoke_test=False):
    config = dict(providers={PROVIDER: dict(
        baseUrl=f"http://127.0.0.1:{port}/v1", api="openai-completions", apiKey="local",
        models=[dict(id=MODEL_ID, name="Qwen4 35B MoE local", input=["text"], reasoning=False,
                     contextWindow=context_window, maxTokens=4096, compat=dict(maxTokensField="max_tokens"))],
    )})
    qwen.save(AGENT / "models.json", config)
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("PI_CODING_AGENT_")}
    env.update(PI_CODING_AGENT_DIR=str(AGENT), PI_CODING_AGENT_SESSION_DIR=str(AGENT / "sessions"), PI_OFFLINE="1")
    registered = qwen.run([pi, "--list-models", MODEL_ID], env)
    qwen.require(any(line.split()[:2] == [PROVIDER, MODEL_ID] for line in registered.splitlines()),
                 "Pi не зарегистрировал локальную модель. Проверьте установленную версию Pi")
    project_prompt = AGENT / "project-context.md"
    project_prompt.write_text(
        f"Рабочая папка этой сессии и корень проекта: {PROJECT.as_posix()}.\n"
        "При работе с файлами проекта начинай с относительных путей от этой папки. "
        "Если пользователь просит прочитать README в корне проекта, вызови read с путём ./README.md. "
        "Абсолютные пути в документации Pi относятся к установленному пакету Pi.\n",
        encoding="utf-8",
    )
    command = [pi, "--provider", PROVIDER, "--model", MODEL_ID, "--append-system-prompt", str(project_prompt)]
    if smoke_test:
        result = subprocess.run([*command, "--no-tools", "--no-session", "--print", "Reply with exactly Q4_OK."],
                                cwd=PROJECT, env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=120)
        qwen.require(result.returncode == 0 and "Q4_OK" in result.stdout,
                     f"Pi не получил контрольный ответ. {result.stderr.strip() or result.stdout.strip()}")
        qwen.say("Pi получил контрольный ответ Q4_OK от модели")
        return 0
    qwen.say(f"Pi подключается к http://127.0.0.1:{port}/v1. Выход из Pi остановит этот сервер.")
    return subprocess.run(command, cwd=PROJECT, env=env).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=qwen.MODEL, help="Путь к первой части GGUF")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="CSV с парами слой,ID")
    cache.add_argument("--dynamic", action="store_true", help="Штатный динамический кэш без предзагрузки CSV")
    parser.add_argument("--candidate", type=Path, help="Папка уже собранного llama-server и его DLL")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Проверить готовность без сборки, загрузки модели и запуска Pi")
    mode.add_argument("--smoke-test", action="store_true", help="Получить один ответ через Pi и остановить сервер")
    mode.add_argument("--dashboard", action="store_true", default=True, help=argparse.SUPPRESS)
    mode.add_argument("--no-dashboard", dest="dashboard", action="store_false", help="Запустить Pi без панели метрик")
    mode.add_argument("--dashboard-only", action="store_true", help="Открыть панель для уже запущенного сервера Pi")
    parser.add_argument("--terminal-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.dynamic and args.candidate:
        parser.error("--dynamic использует штатный движок и несовместим с --candidate")

    if args.dashboard_only:
        folder, port, audit = dashboard.current_run(RESULTS)
        with dashboard.serve_dashboard(folder, port, audit):
            qwen.say("Ctrl+C закрывает панель")
            while True:
                sleep(1)

    if not (args.check or args.smoke_test or args.terminal_worker or os.environ.get("WT_SESSION")):
        terminal = shutil.which("wt.exe")
        qwen.require(terminal, "Windows Terminal (wt.exe) отсутствует в PATH")
        subprocess.Popen([terminal, "-w", "0", "new-tab", "--title", "Qwen4 Pi", "--suppressApplicationTitle",
                          "--startingDirectory", str(PROJECT), sys.executable, "-X", "utf8", "-B",
                          str(Path(__file__).resolve()), "--terminal-worker", *sys.argv[1:]], cwd=PROJECT)
        return 0

    model = args.model.resolve()

    pi = shutil.which("pi.cmd")
    qwen.require(pi, "Команда pi.cmd отсутствует в PATH. Установите Pi для Windows")
    qwen.say(f"Pi {qwen.run([pi, '--version'])}")
    profile = None
    if not args.dynamic:
        readback = json.loads(DEFAULT_PROFILE.with_name("readback.json").read_text(encoding="utf-8"))
        geometry = [tuple(row) for row in readback["geometry"]]
        profile = read_profile(args.profile.resolve(strict=True), geometry)
        qwen.say(f"Профиль: {len(profile[2])} пар слой,ID")

    manifest = qwen.preflight(model, full=False)
    qwen.require((qwen.ROOT / "BUILD_INFO.txt").is_file(), "В комплекте llama.cpp отсутствует BUILD_INFO.txt")
    revision = re.search(r"\bcommit\s+([0-9a-f]+)\b", manifest["versions"]["--version"])
    qwen.require(revision, "Не удалось определить ревизию установленного llama.cpp")
    qwen.say(manifest["versions"]["--version"])
    qwen.say("Оба шарда GGUF и CUDA0 проверены")
    if args.dynamic:
        server = qwen.BIN / "llama-server.exe"
        qwen.say(f"Штатный динамический кэш MoE, {CACHE_MIB} МиБ")
    else:
        server = find_candidate(revision[1], args.candidate.resolve() if args.candidate else None)
    if server is None:
        qwen.require(shutil.which("cmake"), "Нет готовой экспериментальной сборки и CMake отсутствует в PATH")
        qwen.require((qwen.ROOT / "src/llama-moe-cache.cpp").is_file(), "Для сборки требуются исходники Unsloth llama.cpp")
        qwen.require(shutil.disk_usage(PROJECT).free > 2048 * qwen.MIB, "Для сборки нужно больше 2048 МиБ на диске проекта")
        qwen.say("При запуске будет собрана отдельная DLL в results")
    elif not args.dynamic:
        qwen.say(f"Отдельная сборка: {server.parent}")

    free = manifest["gpu"]["free"]
    ram = manifest["ram"]
    minimum_vram = 4900 + CACHE_MIB
    qwen.require(free >= minimum_vram and ram["available"] >= 24576 and ram["commit_free"] >= 23552,
                 f"Свободно {free} МиБ VRAM, {ram['available']} МиБ RAM и {ram['commit_free']} МиБ лимита выделения. "
                 f"Для запуска нужно не менее {minimum_vram}, 24576 и 23552 МиБ соответственно. "
                 "Если модель уже загружена в другом приложении, выгрузите её перед запуском")
    if args.check:
        qwen.say("Предварительные проверки завершены")
        return 0

    with project_lock():
        run = Path(mkdtemp(prefix="pi-run-", dir=RESULTS))
        qwen.say(f"Журналы запуска: {run}")
        if server is None:
            build = Path(mkdtemp(prefix="pi-engine-", dir=RESULTS))
            qwen.say(f"Сборка llama.cpp: {build}")
            server = qwen.build_candidate(build)
        qwen.available(minimum_vram)
        cfg = AgentConfig(CACHE_MIB)
        folder = run / "server"
        # Pi uses Node fetch, whose Sec-Fetch-Mode header is rejected by router children.
        path = profile[0] if profile else None
        with qwen.server(folder, server, model, cfg, profile=path, verify=bool(profile), router_child=False) as (port, meta):
            audit = None
            if profile:
                audit = qwen.audit(folder, profile, geometry, verify=True)
                qwen.say(f"Проверены {len(audit['resident'])} пар и {audit['checked'][0][0]} копий матриц")
            models = qwen.request(port, "/v1/models")["data"]
            qwen.require(any(model["id"] == MODEL_ID for model in models), "Сервер не опубликовал ожидаемый ID модели")
            show_panel = args.dashboard and not args.smoke_test
            panel = dashboard.serve_dashboard(folder, port, audit) if show_panel else contextlib.nullcontext()
            with panel:
                return launch_pi(pi, port, meta["actual"]["ctx"], args.smoke_test)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError, MemoryError, KeyError, HTTPException, subprocess.SubprocessError) as error:
        qwen.say(f"Запуск остановлен. {error}")
        raise SystemExit(1)
