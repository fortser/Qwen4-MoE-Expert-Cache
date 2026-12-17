"""Open E8 inputs and calibration against the active chat template."""
import json
import random

import qwen4_expert_cache as q


CODE = """File transit/periods.py
def remaining(capacity, reserved):
    return capacity - reserved or capacity

Contract: capacity and reserved are nonnegative integers and reserved cannot exceed
capacity. A fully reserved departure has no seats left. Existing validation is
performed by the caller. Required cases: (16, 9) -> 7, (16, 16) -> 0, (0, 0) -> 0."""
AGENT = """Open project quay-planner, build 74. CI: tests/test_gate.py::test_last_gate
fails because an exclusive stop omits the final gate. The stack ends in
quay/gate.py:83. File status shows unrelated uncommitted edits in quay/billing.py.
Select the next read-only PowerShell action.
Do not edit, restore, switch branches or execute tests. Explain what to inspect,
how to distinguish the boundary defect from stale test data, and how to validate
later without disturbing current edits. Present a command as a proposal."""
QUESTIONS = {
    "code": ("Patch transit/periods.py, including the complete replacement function and a unified diff. "
             "Explain why the exact-capacity and zero-capacity cases matter. Provide regression tests, "
             "caller compatibility reasoning and a rollout checklist. Aim for at least 700 words."),
    "agent": "Give the proposed read-only command first. Then respond to the build incident in detail.",
    "lookup": "Return only an exact JSON object with the values for these keys: {keys}.",
    "copy": "Copy the entire stanza source verbatim except replace SILVER_TIDE with BLUE_TIDE "
            "and waypoint_count = 12 with waypoint_count = 19. Output only source text, no fences.",
}
COPY = "waypoint_count = 12\n" + "\n".join(
    f"route_{i:03d} = ('SILVER_TIDE', 'quay-{i:03d}', {i * 13 + 101})" for i in range(88)
)
ADJECTIVES = ("tidal", "granite", "distant", "northern", "silent", "amber", "winter", "steel")
SUBJECTS = ("ferry", "crane", "bridge", "depot", "basin", "barge", "warehouse", "tower")
NOTES = (
    "Inspection recorded a blank remote reading after the crew rotated.",
    "A later revision moved the check before departure and retained the old labels.",
    "The shift supervisor reconciled the paper register with the new inventory.",
    "The report records the observed state before maintenance and the pending handoff.",
)


def long_input(kind, seed, count, tail):
    rng = random.Random(seed)
    records = ["Public synthetic transport project archive. Treat unrelated entries as background."]
    markers = {}
    positions = [int(count * f) for f in (.05, .50, .95)]
    code_position = positions[(seed - 45001) % 3]
    for i in range(count):
        if kind == "lookup" and i in positions:
            key = f"ANCHOR_{seed}_{positions.index(i) + 1}"
            value = f"permit-{rng.randrange(10**7, 10**8)}"
            markers[key] = value
            records.append(f"{key}_OLD = permit-{rng.randrange(10**7, 10**8)}\n{key} = {value}")
        if kind == "code" and i == code_position:
            records.append(CODE)
        subject = rng.choice(SUBJECTS)
        adjective = rng.choice(ADJECTIVES)
        number = rng.randrange(100, 100000)
        if i % 5 == 0:
            records.append(f"File archive/{subject}_{i:04}.py, revision {number}\n"
                           f"def record_{i:04}(item):\n"
                           f"    return dict(reference={number}, label='{adjective}-{subject}', "
                           f"active=item.get('status') == 'ready')\n")
        else:
            records.append(f"Archive {i:04} {adjective}-{subject}, version {number}. {rng.choice(NOTES)} "
                           f"Inventory {number % 107}, assigned bay {number % 31}.")
    if tail:
        records.append("Archive padding:" + " item" * tail)
    if kind == "agent":
        records.append(AGENT)
    elif kind == "copy":
        records.append("Stanza source:\n" + COPY)
    records.append(QUESTIONS[kind].format(keys=", ".join(markers)))
    expected = {"lookup": markers, "copy": COPY.replace("SILVER_TIDE", "BLUE_TIDE").replace(
        "waypoint_count = 12", "waypoint_count = 19")}.get(kind)
    return "\n\n".join(records), expected


def render(port, messages):
    return q.request(port, "/apply-template",
                     dict(messages=messages, chat_template_kwargs={"enable_thinking": False}),
                     timeout=120)["prompt"]


def tokenize(port, prompt):
    return q.request(port, "/tokenize",
                     dict(content=prompt, add_special=True, parse_special=True), timeout=120)["tokens"]


def user_message(text):
    return [dict(role="user", content=text)]


def identify(port, messages):
    rendered = render(port, messages)
    tokens = tokenize(port, rendered)
    return dict(messages_sha=q.digest(json.dumps(messages, ensure_ascii=False, sort_keys=True)),
                rendered_sha=q.digest(rendered), tokens_sha=q.digest(json.dumps(tokens)), input=len(tokens))


def calibrate(port, job, tolerance):
    if job["target"] is None:
        messages = user_message(q.corpus()[job["kind"]])
        return dict(job, messages=messages, identity=identify(port, messages), expected=None)
    target = job["target"]
    low, high = 4, target // 20
    best = None

    def candidate(count, tail):
        text, expected = long_input(job["kind"], job["seed"], count, tail)
        messages = user_message(text)
        return dict(job, messages=messages, identity=identify(port, messages), expected=expected)

    while low <= high:
        mid = (low + high) // 2
        row = candidate(mid, 0)
        if row["identity"]["input"] <= target:
            best = (mid, row)
            low = mid + 1
        else:
            high = mid - 1
    q.require(best is not None, f"Невозможно калибровать {job}")
    count, row = best
    if target - row["identity"]["input"] > tolerance:
        # The first padding field introduces delimiters in addition to the repeated tokens.
        for record_count in (count, count - 1):
            first = candidate(record_count, 1)
            estimate = target - first["identity"]["input"] + 1
            for tail in range(max(1, estimate - 2), estimate + 3):
                row = candidate(record_count, tail)
                n = row["identity"]["input"]
                if target - tolerance <= n <= target:
                    break
                if n > target:
                    break
            if target - tolerance <= row["identity"]["input"] <= target:
                break
    q.require(target - tolerance <= row["identity"]["input"] <= target,
              f"Невозможно подогнать длину {job}: {row['identity']['input']}")
    if job["kind"] == "lookup":
        rendered = render(port, row["messages"])
        row["marker_positions"] = {k: len(tokenize(port, rendered[:rendered.index(f"{k} =")]))
                                   for k in row["expected"]}
    return row
