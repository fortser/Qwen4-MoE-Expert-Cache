"""Isolated cf15641df build for admission and timing on the same DLL."""
import argparse
from pathlib import Path

import qwen4_expert_cache as q
from qwen4_specialization import STUDY


def instrument(text):
    snapshot = (STUDY / "e6_snapshot.inc").read_text(encoding="utf8")
    prepare = "    void prepare(int64_t n_tokens) {"
    stats = "    stats device_stats(bool sync) const {"
    for anchor, replacement in [
        (q.AUDIT_IDS, q.AUDIT_IDS.replace("if (file_name)", "if (file_name && seed_check)")),
        (prepare, snapshot + "\n" + prepare + "\n        snapshot_slots(n_tokens);"),
        (stats, stats + "\n        if (sync) snapshot_slots(0);"),
    ]:
        q.require(text.count(anchor) == 1, "Изменился исходник движка E6")
        text = text.replace(anchor, replacement)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    out = parser.parse_args().folder.resolve()
    out.mkdir(parents=True)
    print(q.build_candidate(out, instrument=instrument))
