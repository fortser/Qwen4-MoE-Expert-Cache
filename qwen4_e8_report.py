"""Verify saved E8 evidence and summarize completed blocks."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import qwen4_e8 as e8
import qwen4_expert_cache as q


def accepted(run, verify):
    reserve = e8.read(run/"plan.json")["loaded_reserve_mib"]
    accepted_blocks = {}
    for block in e8.rows(run/"blocks.jsonl"):
        if block["state"] == "accepted":
            q.require(block["block"] not in accepted_blocks, f"Двойная приёмка {block['block']}")
            accepted_blocks[block["block"]] = block
    block_attempts = {b["attempt"]: b for b in accepted_blocks.values()}
    requests = defaultdict(list)
    seen = set()
    for row in e8.rows(run/"metrics.jsonl"):
        if row["attempt"] not in block_attempts:
            continue
        key = row["load"], row["request"]
        q.require(key not in seen, f"Повтор измерения {key}")
        seen.add(key)
        if verify:
            folder = run/"loads"/row["load"]/f"request-{row['request']}"
            stored = e8.read(folder/"request.json")
            q.require(all(row[k] == v for k, v in stored.items()), f"Запись журнала расходится: {key}")
            q.require(row["response_sha"] == q.sha(folder/"response.txt") and
                      row["stream_sha"] == q.sha(folder/"stream.sse"), f"Повреждён ответ или SSE: {key}")
        requests[row["load"]].append(row)

    for block in accepted_blocks.values():
        variants = []
        for variant in block["variants"]:
            load = variant["load"]
            load_folder = run/"loads"/load
            saved = e8.read(load_folder/"load.json")
            q.require(saved["exit"] == 0 and not saved.get("conflict"), f"Сбой после ответа: {load}")
            ordered = sorted(requests[load], key=lambda r: r["request"])
            q.require(ordered and all(r["attempt"] == block["attempt"] for r in ordered), f"Чужой запрос: {load}")
            measured = [r["free"] for r in e8.rows(load_folder/"resources.jsonl") if "free" in r]
            measured.append(saved["loaded"]["free"])
            minimum = min(measured)
            variants.append(dict(variant, actual=saved["actual"], requests=ordered,
                                 min_free_mib=minimum, memory_admitted=minimum >= reserve))
        signatures = [[(r["kind"], r["tokens_sha"], r["rendered_sha"], r["limit"]) for r in v["requests"]]
                      for v in variants]
        q.require(all(s == signatures[0] for s in signatures), f"Входы различаются: {block['block']}")
        yield dict(block, variants=variants)


def summary(values):
    med = median(values)
    return dict(n=len(values), median=med, min=min(values), max=max(values),
                mad=median(abs(v-med) for v in values), values=values)


def aggregate(blocks):
    t = defaultdict(list)
    ratios = {}
    for block in blocks:
        for variant in block["variants"]:
            for r in variant["requests"]:
                if block["stage"] == "context":
                    key = (r["kind"], r["target"], variant["actual"]["ctx"], variant["name"])
                    t[key].append(dict(input=r["input"], output=r["output"], decode=r["decode"],
                                       ttft_s=r["ttft_s"], prefill=r["prefill"], prefill_s=r["prefill_s"],
                                       total_s=r["total_s"], min_free_mib=variant["min_free_mib"],
                                       load_s=variant["load_s"], fixed_length=variant["fixed_length"],
                                       block=block["block"]))
                    if r["kind"] == "code" and variant["actual"]["ctx"] == 120064 and variant["fixed_length"]:
                        circle = next(p for p in block["block"].split("-") if p[0] == "r" and p[1:].isdigit())
                        ratios.setdefault(circle, {})[r["target"]] = r["decode"]
    result = []
    for (name, target, ctx, variant), records in sorted(t.items()):
        selected = [r for r in records if r["fixed_length"]]
        result.append(dict(kind=name, target=target, ctx=ctx, variant=variant, points=records,
                           admitted=len(selected), statistics={k: summary([r[k] for r in selected])
                               for k in ("input", "output", "decode", "ttft_s", "prefill", "prefill_s", "total_s",
                                         "min_free_mib", "load_s")} if selected else {}))
    return result, {key: {n: v/points[8192] for n, v in points.items()}
                    for key, points in ratios.items() if 8192 in points}


def graph_html(context):
    points = [r for r in context if r["kind"] == "code" and r["statistics"]]
    payload = json.dumps([dict(input=r["statistics"]["input"]["median"], ctx=r["ctx"],
                               decode=r["statistics"]["decode"]["median"],
                               ttft=r["statistics"]["ttft_s"]["median"], n=r["admitted"]) for r in points])
    return """<!doctype html>
<html lang="ru"><meta charset="utf-8"><title>Qwen4 E8 · контекст</title>
<style>
body { margin: 2rem auto; max-width: 64rem; padding: 0 1rem; font: 1rem system-ui; color: #172840; }
canvas { display:block; width:100%; max-width: 960px; height:auto; margin:1.5rem 0; }
</style>
<h1>Qwen4 E8 · длина входа</h1>
<p>Медианы ответов на 300 токенов. Синим показано штатное окно, оранжевым расширенное.</p>
<canvas width="960" height="340" id="decode" aria-label="Декод по длине входа"></canvas>
<canvas width="960" height="340" id="ttft" aria-label="TTFT по длине входа"></canvas>
<script>
const rows = """+payload+""";
for (const [key, label] of [['decode', 'Декод, ток/с'], ['ttft', 'TTFT, с']]) {
  const ctx = document.getElementById(key).getContext('2d');
  const top = 52, bottom = 288, left = 62, right = 918;
  const ymax = Math.max(1, ...rows.map(r => r[key])) * 1.15;
  const x = n => left + (right-left) * n/122880;
  const y = n => bottom - (bottom-top)*n/ymax;
  ctx.fillStyle = '#172840';
  ctx.font = '19px system-ui';
  ctx.fillText(label, left, 29);
  ctx.font = '14px system-ui';
  for (let i=0; i<=4; i++) {
    const value = ymax*i/4;
    ctx.fillStyle = '#172840';
    ctx.fillText(value.toFixed(1), 9, y(value)+5);
    ctx.strokeStyle = '#d6deeb';
    ctx.beginPath(); ctx.moveTo(left, y(value)); ctx.lineTo(right, y(value)); ctx.stroke();
  }
  for (const n of [8192, 16384, 32768, 65536, 98304, 120000]) {
    ctx.fillStyle = '#172840';
    ctx.fillText(String(n), x(n)-20, 315);
  }
  for (const [stock, color] of [[true, '#1d62bc'], [false, '#ae4f12']]) {
    const group = rows.filter(r => (r.ctx === 120064) === stock);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    group.forEach((r, i) => i ? ctx.lineTo(x(r.input), y(r[key])) : ctx.moveTo(x(r.input), y(r[key])));
    ctx.stroke();
    ctx.fillStyle = color;
    for (const r of group) {
      ctx.beginPath(); ctx.arc(x(r.input), y(r[key]), 5, 0, 2*Math.PI); ctx.fill();
    }
  }
}
</script></html>
"""


def additional_graphs(run, records, pi):
    panels = []
    cache = defaultdict(list)
    for row in records:
        if row["stage"] == "cache" and row["target"] in (8192, 65536):
            cache[(row["variant"], row["target"])].append(row)
    if cache:
        for field, title, scale in (("hit_rate", "Попадания MoE, %", 100), ("uploaded_mib", "Трафик MoE, МиБ", 1)):
            panels.append(dict(title=title, points=[
                dict(label=f"{name} · {target}", value=median(r[field]*scale for r in group if r[field] is not None))
                for (name, target), group in sorted(cache.items()) if any(r[field] is not None for r in group)]))
    mtp = defaultdict(list)
    time_off = {(r["block"], r["kind"], r["limit"]): r["total_s"] for r in records
                if r["stage"] == "mtp" and r["variant"] == "0"}
    for r in records:
        key = r["block"], r["kind"], r["limit"]
        if r["stage"] == "mtp" and r["variant"] != "0" and key in time_off:
            label = r["kind"], r["limit"], r["variant"]
            mtp[label].append((1-r["total_s"]/time_off[key])*100)
    if mtp:
        panels.append(dict(title="Экономия времени MTP, %", points=[
            dict(label=f"{kind} {limit} · D={depth}", value=median(values))
            for (kind, limit, depth), values in sorted(mtp.items())]))
    for session in pi:
        series = list(e8.rows(run/"loads"/session["load"]/"turns.jsonl"))
        for title, extractor in (("декод, ток/с", lambda r: r["decode"]), ("свободная VRAM, МиБ",
                                  lambda r: r["gpu"]["free"])):
            panels.append(dict(title=f"Pi {session['target']} · {title}", line=True,
                               points=[dict(label=str(r["turn"]), value=extractor(r)) for r in series]))
    if not panels:
        return False
    payload = json.dumps(panels, ensure_ascii=False).replace("<", "\\u003c")
    html = """<!doctype html>
<html lang="ru"><meta charset="utf-8"><title>Qwen4 E8 · сравнения</title>
<style>
body { margin:2rem auto; max-width:64rem; padding:0 1rem; font:1rem system-ui; color:#172840; }
canvas { width:100%; max-width:960px; height:auto; }
</style>
<h1>Qwen4 E8 · сравнения</h1><main></main>
<script>
const panels = """+payload+""";
const main = document.querySelector('main');
for (const panel of panels) {
  const points = panel.points.filter(p => Number.isFinite(p.value));
  if (!points.length) continue;
  const h = main.appendChild(document.createElement('h2'));
  h.textContent = panel.title;
  const canvas = main.appendChild(document.createElement('canvas'));
  canvas.width = 960;
  canvas.height = panel.line ? 300 : Math.max(100, points.length*30+40);
  canvas.setAttribute('aria-label', panel.title);
  const g = canvas.getContext('2d');
  const values = points.map(p => p.value), max = Math.max(1, ...values)*1.1;
  const min = Math.min(0, ...values)*1.1;
  const x = v => 238 + (v-min)/(max-min)*624;
  g.font = '15px system-ui';
  if (panel.line) {
    const xpos = i => 58 + 868*i/Math.max(1, points.length-1);
    const ypos = value => 260 - (value-min)/(max-min)*220;
    g.strokeStyle = '#1d62bc';
    g.lineWidth = 2;
    g.beginPath();
    points.forEach((p,i) => i ? g.lineTo(xpos(i), ypos(p.value)) : g.moveTo(xpos(i), ypos(p.value)));
    g.stroke();
    g.fillStyle = '#172840';
    g.fillText(max.toFixed(1), 9, 42);
    g.fillText(min.toFixed(1), 9, 260);
    points.forEach((p,i) => {
      if (i===0 || i===points.length-1 || i%Math.ceil(points.length/12)===0) {
        g.fillText(p.label, xpos(i), 282);
      }
    });
  } else {
    points.forEach((p,i) => {
      const y = 16+i*30;
      const start = Math.min(x(0), x(p.value));
      g.fillStyle = p.value < 0 ? '#ae4f12' : '#1d62bc';
      g.fillRect(start, y, Math.max(1, Math.abs(x(p.value)-x(0))), 16);
      g.fillStyle = '#172840';
      g.fillText(p.label, 8, y+13);
      g.fillText(p.value.toFixed(2), Math.max(x(0), x(p.value))+8, y+13);
    });
  }
}
</script></html>
"""
    (run/"experiments.html").write_text(html, encoding="utf8")
    return True


def generate(run, verify):
    blocks = list(accepted(run, verify))
    plan = e8.read(run/"plan.json")
    if verify:
        manifest = e8.read(run/"manifest.json")
        q.require(q.sha(run/"plan.json") == manifest["plan_sha"], "Повреждён план")
        q.require(e8.read(run/"schedule.json") == e8.schedule(plan), "Расписание отличается от плана")
        for name, digest in manifest["files"].items():
            q.require(q.sha(run/"sources"/Path(name).name) == digest, f"Повреждён снимок {name}")
        if (run/"calibration.json").exists():
            q.require(e8.read(run/"calibration.json")["corpus_sha"] == q.sha(run/"corpus.jsonl"),
                      "Повреждён корпус калибровки")
    context, ratios = aggregate(blocks)
    stock = [r for r in context if r["kind"] == "code" and r["ctx"] == 120064 and r["statistics"]]
    complete_curve = len(stock) == 6 and all(r["admitted"] >= 3 for r in stock)
    thresholds = dict(complete=complete_curve, decode_under_30_at=next(
        (r["target"] for r in stock if r["statistics"]["decode"]["median"] < 30), None),
        ttft_over_60_at=next((r["target"] for r in stock if r["statistics"]["ttft_s"]["median"] > 60), None))
    exclusions = [r for r in e8.rows(run/"blocks.jsonl") if r["state"] == "excluded"]
    baseline = e8.read(run/"baseline.json") if (run/"baseline.json").exists() else None
    selection = {stage: e8.read(run/f"selection-{stage}.json")
                 for stage in ("cache", "ubatch", "mtp", "reuse") if (run/f"selection-{stage}.json").exists()}
    decision = e8.read(run/"decision.json") if (run/"decision.json").exists() else None
    pi = [e8.read(run/f"pi-{i}.json") for i in range(1, 4) if (run/f"pi-{i}.json").exists()]
    request_rows = []
    for b in blocks:
        if b["stage"] in ("baseline", "context"):
            continue
        for v in b["variants"]:
            selected_keys = ("kind", "input", "output", "target", "limit", "decode", "prefill", "ttft_s",
                             "total_s", "hit_rate", "uploaded_mib", "draft", "accepted", "cached", "finish")
            for r in v["requests"]:
                request_rows.append(dict(stage=b["stage"], block=b["block"], variant=v["name"],
                                         min_free_mib=v["min_free_mib"],
                                         **{k: r[k] for k in selected_keys}))
    e8.atomic(run/"comparisons.json", dict(study=plan["study"], baseline=baseline, context=context,
                                          decode_ratios=ratios, thresholds=thresholds, exclusions=exclusions,
                                          selection=selection, requests=request_rows, decision=decision, pi=pi))
    lines = ["# №46. Измерения Qwen4 E8", "", f"Серия `{run.name}`.", "",
             f"Принято блоков {len(blocks)}. Прервано попыток {len(exclusions)}.", ""]
    if baseline:
        lines += ["## Короткая опорная пара", "", "| Задача | Вход | Выход | Кэш, МиБ | Декод, ток/с | TTFT, с | Ответ, с |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for r in baseline["current"]:
            lines.append(f"| {r['kind']} | {r['input']} | {r['output']} | {r['variant']} | "
                         f"{r['decode']:.2f} | {r['ttft_s']:.2f} | {r['total_s']:.2f} |")
        lines += ["", "Короткая пара допущена." if baseline["admitted"] else "Короткая пара требует повторного допуска.", ""]
        if baseline.get("followup"):
            lines += ["### Пять новых пар", "", "| Задание | 0 МиБ, ток/с | 5120 МиБ, ток/с | Ускорение | Пар ≥2× |",
                      "|---|---:|---:|---:|---:|"]
            for name, r in baseline["followup"].items():
                lines.append(f"| {name} | {r['speed0']:.2f} | {r['speed5120']:.2f} | "
                             f"{r['median_ratio']:.2f}× | {r['at_least_2']}/{len(r['ratios'])} |")
            lines.append("")
    if context:
        lines += ["## Занятая история", "", "[Графики декода и TTFT](context.html)", "",
                  "| Нагрузка | Цель входа | Медиана входа | Факт. окно | Повторы | Декод, ток/с | TTFT, с | Ответ, с | Мин. резерв, МиБ |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in context:
            s = r["statistics"]
            values = [f"{s[k]['median']:.2f}" for k in ("decode", "ttft_s", "total_s")] if s else ["—"] * 3
            reserve = min(p["min_free_mib"] for p in r["points"])
            details = " | ".join(values)
            n_input = f"{s['input']['median']:g}" if s else "—"
            lines.append(f"| {r['kind']} | {r['target']} | {n_input} | {r['ctx']} | {r['admitted']}/{len(r['points'])} | "
                         f"{details} | {reserve} |")
        lines.append("")
        if thresholds["ttft_over_60_at"] is not None:
            lines.append(f"Первая измеренная точка с TTFT свыше 60 с — {thresholds['ttft_over_60_at']} токенов по цели.")
        if thresholds["decode_under_30_at"] is not None:
            lines.append(f"Первая измеренная точка с декодом ниже 30 ток/с — {thresholds['decode_under_30_at']} токенов по цели.")
        if not complete_curve:
            lines.append("Продолжается сбор трёх повторов в каждой точке штатного окна.")
        lines.append("")
        (run/"context.html").write_text(graph_html(context), encoding="utf8")
    if request_rows:
        lines += ["## Сравнения конфигураций", "",
                  "| Этап | Загрузка | Вариант | Запрос | Вход | Декод, ток/с | TTFT, с | Ответ, с | Попадания | Трафик, МиБ | Резерв, МиБ |",
                  "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in request_rows:
            hit = f"{r['hit_rate']:.1%}" if r["hit_rate"] is not None else "—"
            lines.append(f"| {r['stage']} | {r['block']} | {r['variant']} | {r['kind']} | {r['input']} | "
                         f"{r['decode']:.2f} | {r['ttft_s']:.2f} | {r['total_s']:.2f} | {hit} | "
                         f"{r['uploaded_mib']:.1f} | {r['min_free_mib']} |")
        lines.append("")
    if additional_graphs(run, request_rows, pi):
        lines += ["[Графики MoE, MTP и Pi по доступным измерениям](experiments.html)", ""]
    if pi:
        lines += ["## Pi", "", "| Сессия | Минуты | Ходы | Макс. вход | Корректные ответы |",
                  "|---|---:|---:|---:|---:|"]
        for r in pi:
            lines.append(f"| {r['load']} | {r['session_s']/60:.1f} | {r['turns']} | "
                         f"{r['max_input']} | {r['correct']} |")
        lines.append("")
    if exclusions:
        lines += ["## Прерванные попытки", ""]
        lines.extend(f"- `{r['block']}`. {r['reason']}" for r in exclusions)
    (run/"report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return run/"report.md"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(generate(args.run, args.verify))
