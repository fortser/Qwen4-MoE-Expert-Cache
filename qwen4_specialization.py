"""Offline checks for the Qwen4 specialization study (plan 38, E0–E1)."""
import argparse
import hashlib
import json
import math
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from qwen4_expert_cache import require, sha

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "specialization"
EVIDENCE = ROOT / "report-data" / "import"
LAYERS = 40
TOP = 8
EXPERTS = 256


@dataclass
class Trace:
    version: str
    layers: dict[int, tuple[int, int]]  # logical layer -> group, owner
    expert_bytes: list[int]
    records: list[tuple[int, tuple[int, ...]]]


def parse_mct(data: bytes) -> Trace:
    """cf15641df, Qwen4 top-8, one GPU. Never run the external tuner."""
    offset = 0

    def take(fmt):
        nonlocal offset
        size = struct.calcsize("<" + fmt)
        require(offset + size <= len(data), f"Усечённый MCT, байт {offset}")
        values = struct.unpack_from("<" + fmt, data, offset)
        offset += size
        return values

    magic, total, top, groups = take("4s3I")
    require(magic in (b"MCT1", b"MCT2"), "Неизвестный формат MCT")
    require(total in (40, 41) and top == TOP and 1 <= groups <= LAYERS, "Геометрия Qwen4")
    layers = {}
    sizes = []
    for group in range(groups):
        device, experts, count = take("3I")
        require(device == 0 and experts == EXPERTS and 1 <= count <= LAYERS, "Группа MCT")
        for _ in range(count):
            layer, = take("I")
            owner = take("I")[0] if magic == b"MCT2" else layer
            require(layer < LAYERS and layer not in layers, f"Неверный или повторный слой {layer}")
            layers[layer] = (group, owner)
        split, split_sum, host, device_host, alignment, tensors = take("2d3QI")
        require(0 < split <= split_sum and math.isfinite(split_sum) and 0 < host <= device_host
                and alignment > 0 and tensors == 3, f"Параметры группы {group}")
        sizes_per_tensor = take("3Q")
        require(min(sizes_per_tensor) > 0, f"Пустая матрица группы {group}")
        sizes.append(sum(sizes_per_tensor))
    require(len(layers) == LAYERS, "Неполный набор слоёв")
    for group, owner in layers.values():
        require(layers.get(owner) == (group, owner), f"Неверный владелец {owner}")

    records = []
    while offset < len(data):
        start = offset
        layer, used, count = take("3i")
        require(layer in layers and used == top and 0 < count <= (len(data) - offset) // 4
                and count % top == 0, f"Неверная или усечённая запись MCT, байт {start}")
        ids = take(f"{count}i")
        require(min(ids) >= 0 and max(ids) < EXPERTS, f"ID вне диапазона, байт {start}")
        for index in range(0, count, top):
            require(len(set(ids[index:index + top])) == top, f"Повтор ID в top-8, байт {start}")
        records.append((layer, ids))
    return Trace(magic.decode(), layers, sizes, records)


def decode_window(trace, *, start_record, generated):
    """Require an independent zero-based boundary and a single length-limited request."""
    require(generated >= 1 and start_record >= 0, "Некорректная граница декода")
    expected = (generated - 1) * LAYERS
    require(len(trace.records) == start_record + expected, "Пропуск или лишний проход декода")
    records = trace.records[start_record:]
    for i, (layer, ids) in enumerate(records):
        require(layer == i % LAYERS and len(ids) == TOP, f"Неверный шаг декода, запись {start_record+i}")
    return records


def frequencies(records):
    return Counter((layer, expert) for layer, ids in records for expert in ids)


def select_ids(counts, quotas, *, tie_by_id):
    selected = set()
    for layer, quota in quotas.items():
        pairs = [pair for pair in counts if pair[0] == layer]
        # Stable sorting preserves first appearance for the historical import.
        pairs.sort(key=lambda p: (-counts[p], p[1] if tie_by_id else 0))
        selected.update(pairs[:quota])
    return selected


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_code0(evidence=EVIDENCE):
    reference = read_json(STUDY / "manifest.json")["code0"]
    folder = evidence / "check2"
    path = folder / "001_0_trace_code0" / "routing.mct"
    metadata = read_json(path.with_suffix(".json"))
    data = path.read_bytes()
    trace = parse_mct(data)
    records = decode_window(trace, start_record=reference["start_record"], generated=reference["output"])
    require(trace.version == "MCT1" and hashlib.sha256(data).hexdigest() == metadata["sha"]
            == reference["trace_sha256"], "Версия или SHA-256 трассы code0")
    require(len(trace.records) == metadata["records"] and len(records) == metadata["decode_records"],
            "Счётчики routing.json")
    require(trace.expert_bytes == metadata["bytes_per_expert"] == reference["expert_bytes"],
            "Размеры экспертов")
    require([trace.layers[i] for i in range(LAYERS)] ==
            [(0 if i < 16 else 1 if i < 24 else 2, i) for i in range(LAYERS)], "Группы code0")

    def geometry(slots):
        return [[group, layer, owner, slots[group], EXPERTS]
                for layer, (group, owner) in sorted(trace.layers.items())]

    require(metadata["geometry"] == geometry(reference["trace_slots"]), "Геометрия трассы")
    device = geometry(reference["device_slots"])
    group_sizes = Counter(row[0] for row in device)
    quotas = {layer: slots // group_sizes[group] for group, layer, _, slots, _ in device}
    require(set(quotas.values()) == {64}, "Квоты начального профиля")
    cut = 23 * LAYERS
    first = frequencies(records[:cut])
    rest = frequencies(records[cut:])
    selected = select_ids(first, quotas, tie_by_id=True)
    full = frequencies(records)
    imported = select_ids(full, quotas, tie_by_id=False)
    csv_path = folder / "smoke_profile.csv"
    require(sha(csv_path) == reference["profile_sha256"], "SHA-256 профиля")
    require(csv_path.read_text(encoding="ascii").splitlines() ==
            [f"{layer},{expert}" for layer, expert in sorted(imported)], "Состав профиля")
    for audit in (read_json(folder / "readback.json"), read_json(evidence / "repeat" / "audit.jsonl")):
        require(audit["geometry"] == device and audit["sha"] == reference["profile_sha256"],
                "Геометрия или профиль аудита")
        require(sorted(tuple(pair) for pair in audit["resident"]) == sorted(imported)
                and audit["checked"] == [[str(3 * len(imported)), "0", "0"]], "Сверка матриц")
    result = dict(records=len(trace.records), decode_records=len(records), steps=len(records) // LAYERS,
                  choices=full.total(), unique_pairs=len(full), prefix_pairs=len(selected),
                  prefix_covered=sum(first[p] for p in selected), prefix_total=first.total(),
                  continuation_covered=sum(rest[p] for p in selected), continuation_total=rest.total(),
                  profile_pairs=len(imported))
    require(result == reference["expected"], f"Расхождение с отчётом №37 — {result}")
    return result


def verify_protocol(manifest, registry):
    require(registry["study"] == manifest["study"], "Версия закрытой выборки")
    require(set(manifest["hypotheses"]) == {f"H{i}" for i in range(1, 8)}, "Гипотезы H1–H7")
    primary = manifest["primary"]
    require(len(primary) == len({tuple(item["pair"]) for item in primary}) == 7, "Первичные пары")
    for item in primary:
        layer, expert = item["pair"]
        start, end = item["steps"]
        require(0 <= layer < LAYERS and 0 <= expert < EXPERTS and 1 <= start <= end
                and item["alternative"] in ("greater", "two-sided") and item["a"] != item["b"],
                "Некорректное сравнение")
    pilot = manifest["pilot"]
    scenarios = {f"{f}/{v}" for f in pilot["families"] for v in pilot["variants"]}
    repeats = pilot["repeat_twice"]
    require(len(scenarios) == 24 and len(repeats) == len(set(repeats)) == 4
            and set(repeats) <= scenarios, "План пилота")
    classes = set(manifest["classes"])
    families = Counter()
    extras = Counter()
    hashes = []
    for row in registry["families"].values():
        category = row["category"]
        variants = row["variants"]
        require(category in classes and set(variants) in ({"base"}, {"base", "format"}),
                "Категория или вариант")
        families[category] += 1
        extras[category] += len(variants) - 1
        hashes.extend(variants.values())
    closed = manifest["per_class"]["closed"]
    require(len(classes) == 10 and all(families[c] == closed["families"] == 6 and
            extras[c] == closed["extra_scenarios"] == 2 for c in classes), "Баланс выборки")
    require(len(set(hashes)) == 80, "Дубликаты в закрытой выборке")
    for digest in [registry["sha256"], *hashes, *manifest["target"]["sha256"].values()]:
        require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), "SHA-256")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-closed", action="store_true",
                        help="Дополнительно сверить SHA-256 локального файла без разбора заданий")
    args = parser.parse_args()
    manifest = read_json(STUDY / "manifest.json")
    registry = read_json(STUDY / "closed.json")
    verify_protocol(manifest, registry)
    if args.check_closed:
        path = ROOT / "results/qwen4_specialization_v1/closed/corpus.jsonl"
        require(sha(path) == registry["sha256"], "SHA-256 закрытого набора")
    print(json.dumps(dict(study=manifest["study"], closed_file_verified=args.check_closed,
                          code0=verify_code0()), indent=2))


if __name__ == "__main__":
    main()
