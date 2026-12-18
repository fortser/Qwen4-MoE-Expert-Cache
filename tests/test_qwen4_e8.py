from contextlib import contextmanager
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import qwen4_e8 as e8
import qwen4_e8_confirm as confirm
import qwen4_e8_pi as pi
import qwen4_e8_pipeline as pipeline
from qwen4_e8_followup import auto_boundary_memory_stop, run_mtp
import qwen4_e8_report as report
import qwen4_e8_selection as selection
import qwen4_expert_cache as q


class E8Tests(unittest.TestCase):
    def test_recovery_preserves_completed_blocks_and_closes_partial_pair_once(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            q.append(run/"blocks.jsonl", dict(stage="reuse", block="a", attempt="1", state="accepted"))
            q.append(run/"blocks.jsonl", dict(stage="reuse", block="b", attempt="2", state="running"))
            q.append(run/"attempts.jsonl", dict(attempt="2", load="off", state="verified"))
            q.append(run/"attempts.jsonl", dict(attempt="2", load="on", state="running"))
            for _ in range(2):
                pipeline.close_interrupted(run, "reuse")
            blocks = list(e8.rows(run/"blocks.jsonl"))
            self.assertEqual([r["state"] for r in blocks], ["accepted", "running", "excluded"])
            self.assertEqual(blocks[-1]["attempt"], "2")
            self.assertEqual([r["load"] for r in e8.rows(run/"attempts.jsonl") if r["state"] == "excluded"],
                             ["off", "on"])

    def test_pi_archive_contains_only_records_and_fits_turn_budget(self):
        with patch.object(pi, "tokenize", side_effect=lambda port, s: s.split()):
            data = pi.archive_for_turn(1234, 1, 0, 16384, 500, 115712)
            self.assertIn("Archive", data)
            self.assertNotIn("PowerShell", data)
            self.assertNotIn("quay-planner", data)
            self.assertLessEqual(len(data.split()), (16384-4800)//5-500-350)
            self.assertIsNone(pi.archive_for_turn(1234, 1, 7, 16384, 14000, 115712))
            self.assertIsNone(pi.archive_for_turn(1234, 3, 8, 98304, 115500, 115712))

    def test_mtp_memory_stop_moves_to_paired_diagnostics(self):
        plan = e8.read(e8.PLAN)
        cfg = e8.Config(5120, ub=2048)
        off = dict(name="0", memory_admitted=True, fixed_length=True)
        parts = []

        def perform(matrix, part, **kwargs):
            parts.append(part)
            if part.startswith("fallback"):
                for b in matrix:
                    self.assertEqual([v["config"]["cache"] for v in b["variants"]], [4096, 4096])
                return [dict(block=matrix[0]["id"], variants=[off, dict(off, name="1")])]
            self.assertEqual(matrix[0]["variants"][0]["config"]["cache"], 4096)
            return []

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            q.save(out/"selection-ubatch.json", {"config": vars(cfg)})
            q.append(out/"blocks.jsonl", dict(block="mtp-probe-1", state="excluded",
                                              reason="Два отсчёта VRAM ниже 256 МиБ"))
            with patch("qwen4_e8_followup.selected_blocks", return_value=[dict(variants=[off])]):
                record = run_mtp(out, plan, perform)
            self.assertEqual(parts, ["fallback-4096-ub2048", "fallback-4096-ub512", "screen"])
            self.assertEqual(record["config"], vars(cfg))
            self.assertEqual(record["diagnostic_admitted"], [0, 1])

    def test_mtp_draft_evidence_requires_requested_depth_and_both_buffers(self):
        log = ("adding speculative implementation 'draft-mtp'\n"
               "n_max=2, n_min=0, p_min=0.00, n_embd=8192, backend_sampling=1\n"
               "speculative decoding context initialized\n")
        buffer = "CUDA0 KV buffer size = 234.50 MiB\nK (f16): 117.25 MiB, V (f16): 117.25 MiB\n"
        self.assertEqual(e8.draft_evidence(log+buffer*2, 2)["depth"], 2)
        with self.assertRaises(ValueError):
            e8.draft_evidence(log+buffer*2, 3)
        with self.assertRaises(ValueError):
            e8.draft_evidence(log+buffer, 2)

    def test_confirmation_projects_have_distinct_defects_and_balanced_pairs(self):
        blocks = confirm.matrix(e8.Config(5120, ub=2048))
        self.assertEqual(len(blocks), 15)
        cases = confirm.SCENARIOS
        self.assertEqual(len({c.function for c in cases}), 15)
        self.assertEqual(len({c.module for c in cases}), 15)
        for n in (8192, 32768, 65536):
            pairs = [(b["project"], b["variants"][0]["name"]) for b in blocks if b["target"] == n]
            self.assertEqual(len(pairs), 4)
            self.assertEqual(len(set(pairs)), 4)
        for i, block in enumerate(blocks):
            self.assertEqual(block["project"], cases[i].project)
            self.assertIn(cases[i].module+".py", confirm.project_snapshot(i))
            self.assertEqual(block["seed"], 45201+i)
            self.assertTrue(all(j["target"]+j["limit"]+256+4 <= 120064 for j in block["jobs"]))

    def test_stock_and_mtp_options(self):
        stock = e8.Config(5120).argv(q.MODEL, 1234)
        self.assertEqual(stock, q.Config(5120).argv(q.MODEL, 1234))
        auto = e8.Config("auto", manual=False, mode="mmap+mlock", ctx=122880).argv(q.MODEL, 1234)
        self.assertEqual(auto[-4:], ["--fit", "on", "--fit-ctx", "122880"])
        self.assertNotIn("-cmoe", auto)
        for depth in range(1, 5):
            args = e8.Config(4096, depth=depth, reuse=True).argv(q.MODEL, 1234)
            self.assertEqual(args[args.index("--spec-type")+1], "draft-mtp")
            self.assertEqual(args[args.index("--spec-draft-n-max")+1], str(depth))
            self.assertIn("--cache-prompt", args)
            self.assertNotIn("--no-cache-prompt", args)
            self.assertNotIn("--spec-draft-model", args)

    def test_schedule(self):
        plan = e8.read(e8.PLAN)
        blocks = e8.schedule(plan)
        context = [b for b in blocks if b["stage"] == "context"]
        self.assertEqual(len(context), 36)
        self.assertEqual([b["jobs"][0]["target"] for b in context[:8]], [p[0] for p in plan["contexts"]])
        self.assertEqual([b["jobs"][0]["target"] for b in context[8:16]],
                         [p[0] for p in reversed(plan["contexts"])])
        self.assertEqual(len({b["id"] for b in blocks}), len(blocks))

    def test_dry_run_offline(self):
        with patch("sys.argv", ["qwen4_e8.py", "--dry-run"]), patch("builtins.print"), \
                patch.object(q, "preflight", side_effect=AssertionError("preflight used")):
            self.assertEqual(e8.main(), 0)

    def test_off_on_reuse_counters(self):
        item = e8.job("copy", 256)
        ident = dict(input=8192)
        usage = dict(prompt_tokens=8192, completion_tokens=250)
        t = dict(cache_n=0, prompt_n=8192, predicted_n=250, predicted_ms=10, predicted_per_second=10)
        delta = dict(tokens_predicted_total=250, prompt_tokens_cached_total=0)
        off = e8.verify_request(item, e8.Config(5120), ident, usage, t, delta, "stop")
        self.assertIsNone(off["acceptance"])
        with self.assertRaisesRegex(ValueError, "Счётчик лимита"):
            e8.verify_request(item, e8.Config(5120), ident, usage, t, delta, "length")
        delta.update(spec_decode_num_draft_tokens_total=30, spec_decode_num_drafts_total=10)
        with self.assertRaisesRegex(ValueError, "MTP"):
            e8.verify_request(item, e8.Config(5120), ident, usage, t, delta, "stop")
        cfg = e8.Config(5120, depth=3, reuse=True)
        t.update(cache_n=8000, prompt_n=192)
        delta["prompt_tokens_cached_total"] = 8000
        on = e8.verify_request(item, cfg, ident, usage, t, delta, "stop")
        self.assertEqual(on["acceptance"], 0)
        self.assertEqual(on["output_per_draft"], 25)

    def test_torn_journal_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"runs.jsonl"
            path.write_bytes(b'{"state":"accepted"}\n{"st')
            self.assertEqual(list(e8.rows(path)), [{"state": "accepted"}])

    def test_selection_matrices(self):
        plan = e8.read(e8.PLAN)
        cache = selection.cache_matrix(plan)
        self.assertEqual(sum(len(b["variants"]) for b in cache), 18)
        self.assertEqual(sum(len(b["variants"])*len(b["jobs"]) for b in cache), 54)
        self.assertEqual(len(selection.mtp_probe(plan, selection.STOCK)), 5)
        mtp = selection.mtp_matrix(plan, selection.STOCK, {0, 2, 4})
        self.assertEqual([[v["name"] for v in b["variants"]] for b in mtp],
                         [["0", "2", "4"], ["4", "2", "0"], ["2", "4", "0"]])

    def test_boundary_fits_requested_output_and_reserve(self):
        plan = e8.read(e8.PLAN)
        cache = selection.cache_boundary(plan, e8.Config(4096))
        agent = cache[0]["jobs"][-1]
        self.assertEqual(agent["limit"], 320)
        self.assertEqual(agent["target"]+agent["limit"]+plan["history_reserve"], 120064)
        self.assertEqual(selection.cache_jobs(65536, 45001)[-1]["limit"], 384)
        for depth in range(1, 5):
            mtp = selection.mtp_transfer(plan, selection.STOCK, depth)
            agent = mtp[-1]["jobs"][-1]
            self.assertEqual(agent["target"]+agent["limit"]+plan["history_reserve"]+depth, 120064)

    def test_auto_boundary_stop_requires_alternate_vram_guard(self):
        plan = e8.read(e8.PLAN)
        matrix = selection.cache_boundary(plan, e8.Config("auto", manual=False, mode="mmap+mlock"))
        reason = f"Два отсчёта VRAM ниже {plan['loaded_stop_mib']} МиБ"
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            event = dict(block=matrix[0]["id"], attempt="pair", state="excluded", reason=reason)
            q.append(out/"blocks.jsonl", event)
            q.append(out/"attempts.jsonl", dict(event, variant="control", load="stock"))
            self.assertIsNone(auto_boundary_memory_stop(out, matrix, plan))
            q.append(out/"attempts.jsonl", dict(event, variant="alternate", load="auto"))
            self.assertEqual(auto_boundary_memory_stop(out, matrix, plan)["load"], "auto")

    def test_selection_requires_all_pairs_and_memory(self):
        plan = e8.read(e8.PLAN)

        def variant(name, target, seconds):
            return dict(name=name, min_free_mib=550, memory_admitted=True, fixed_length=True,
                        session_s=seconds, requests=[{"target": target}])

        blocks = [{"variants": [variant("A", n, 100), variant("B", n, 92)]}
                  for n in (8192, 65536) for i in range(3)]
        score = lambda v: v["session_s"]
        self.assertEqual(selection.select(blocks, "A", ["B"], plan, score, (8192, 65536))["selected"], "B")
        blocks[0]["variants"][1]["memory_admitted"] = False
        self.assertEqual(selection.select(blocks, "A", ["B"], plan, score, (8192, 65536))["selected"], "A")

    def test_incomplete_sse_excluded(self):
        class Response(BytesIO):
            status = 200

        event = {"choices": [{"delta": {"content": "text"}, "finish_reason": "stop"}]}
        response = Response(b"data: "+json.dumps(event).encode()+b"\n\n")
        with patch.object(q.http.client, "HTTPConnection") as conn:
            conn.return_value.getresponse.return_value = response
            with self.assertRaisesRegex(ValueError, "Обрыв"):
                q.stream_chat(42, {})

    def test_window_includes_template_output_and_draft(self):
        item = e8.job("code", 300, 120000, 45001, True)
        corpus = dict(messages=[], identity=dict(input=120000))
        with tempfile.TemporaryDirectory() as directory, patch.object(e8, "identify", return_value=corpus["identity"]):
            with self.assertRaisesRegex(ValueError, "120560"):
                e8.collect(42, Path(directory)/"request", item, corpus, e8.Config(5120, depth=4),
                           e8.read(e8.PLAN), 120064, 600)

    def test_partial_block_keeps_evidence_without_acceptance(self):
        @contextmanager
        def server(out, load, cfg, plan):
            yield 42, dict(actual={"ctx": 120064}, before={"total": 12288}, loaded={"free": 2116},
                           exit=0, peak_mib=10000, load_s=1, close_s=1)

        item = e8.job("code", 300, 8192, 45001, True)
        block = selection.block("cache", "test", [("a", e8.Config(5120)), ("b", e8.Config(4096))], [item])
        request = dict(input=8192, output=300, decode=40, ttft_s=3.5, fixed=True, technical_length=True)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(e8, "observe"), patch.object(e8, "verify_series"), \
                    patch.object(e8, "open_server", side_effect=server), \
                    patch.object(q, "request", return_value={"data": [{"id": "q4lab"}]}), \
                    patch.object(e8, "collect", side_effect=[(request, {}), ValueError("service failed")]), \
                    patch.object(q, "say"):
                with self.assertRaisesRegex(ValueError, "service failed"):
                    e8.run_block(out, block, e8.read(e8.PLAN), {}, {e8.input_id(item): {}}, "previous")
            self.assertEqual([r["state"] for r in e8.rows(out/"blocks.jsonl")], ["running", "excluded"])
            self.assertEqual(len(list(e8.rows(out/"metrics.jsonl"))), 1)
            self.assertFalse(any(r["state"] == "accepted" for r in e8.rows(out/"attempts.jsonl")))

    def test_report_uses_direct_gpu_free_for_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            load = out/"loads"/"test-load"
            load.mkdir(parents=True)
            q.save(out/"plan.json", dict(loaded_reserve_mib=512))
            q.save(load/"load.json", dict(exit=0, actual={}, loaded={"free": 700}))
            q.append(load/"resources.jsonl", dict(free=470, total=12288, used=11646))
            q.append(out/"blocks.jsonl", dict(state="accepted", block="test", attempt="batch",
                     variants=[dict(load="test-load", min_free_mib=642, memory_admitted=True)]))
            q.append(out/"metrics.jsonl", dict(load="test-load", attempt="batch", request=1,
                     kind="code", tokens_sha="tokens", rendered_sha="rendered", limit=300))
            result = list(report.accepted(out, False))[0]["variants"][0]
            self.assertEqual(result["min_free_mib"], 470)
            self.assertFalse(result["memory_admitted"])


if __name__ == "__main__":
    unittest.main()
