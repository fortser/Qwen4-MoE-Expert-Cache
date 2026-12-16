"""Open E3 scenarios and one-way duplicate checks. Never print private prompts."""
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from difflib import SequenceMatcher

from qwen4_expert_cache import digest, require, sha
from qwen4_specialization import STUDY, ROOT, read_json
import qwen4_pilot as pilot


# Use the same format control within each family and an independent operation.
TASKS = {
    "PY-GEN": ("Implement the requested Python 3 function. Show the code and explain the key invariant.",
               "Design boundary tests for the requested Python 3 function. Show the tests and explain what they catch."),
    "PY-FIX": ("Diagnose the Python defect and give a minimal corrected snippet with a brief justification.",
               "Design a failing Python regression test for the defect and justify its expected result. Do not repair the code."),
    "CPP": ("Implement the requested C++17 function. Explain one relevant complexity or lifetime constraint.",
            "Design C++17 test cases for the stated function. Explain one relevant edge condition. Omit the implementation."),
    "REVIEW": ("Review the change for correctness. State a verdict and support it with a concrete reason.",
               "Construct a test comparing both versions. State the input and the two expected outcomes."),
    "AGENT": ("Select exactly one next action and give its arguments and a short reason. Do not execute anything.",
              "Describe one premature action to avoid and explain what evidence is missing. Do not execute anything."),
    "LOG": ("Answer the diagnostic question and identify the most relevant log entries in your reasoning.",
            "Reconstruct the observed sequence in order. State what the record leaves unresolved instead of diagnosing it."),
    "JSON": ("Extract the fields as requested. Return only valid JSON. Preserve the indicated types and capitalization.",
             "Instead of values, describe the requested output shape as JSON with type names in place of the scalar values."),
    "RU": ("Объясните содержание источника читателю, который его не видел. Передайте факты и ограничения.",
           "Составьте два вопроса к источнику и ответьте на них, пользуясь только приведёнными сведениями."),
    "EN": ("Explain the source to someone who has not seen it. Keep the important facts and limitations.",
           "Write two comprehension questions about the source and answer them using only the supplied information."),
    "MATH": ("Solve the problem, showing the main calculation, units when relevant, and the final result.",
             "Outline a way to check a proposed answer independently without giving the numerical result."),
}

CONTEXT = ("This is a self-contained exercise. The passage below is the complete active case. "
           "Do not assume access to any other files, tools, or earlier conversation. "
           "If the evidence leaves something unspecified, say so only when it matters for the requested answer. "
           "Keep the response concise and avoid repeating the instructions.")
RU_CONTEXT = ("Перед вами самостоятельное задание. Используйте только данные текущего отрывка. "
              "Не ссылайтесь на предыдущую переписку и не добавляйте сведений из других источников. "
              "Если каких-то данных не хватает, укажите это лишь в том случае, когда это существенно для ответа. "
              "Излагайте кратко, без вводных фраз и пересказа инструкции.")


def archive(index):
    # The medium subgroup tests retrieval in the presence of irrelevant archived records.
    return "\n".join(f"Archived record {k} / shelf {(index*7+k)%19} / sample {(k*67+index)%997} / status expired"
                     for k in range(1, 64))


def form(category, alternate):
    if category == "JSON":
        return "Use two-space indentation." if alternate else "Use compact single-line JSON."
    if category == "RU":
        return "Оформите ответ списком Markdown." if alternate else "Ответьте связным текстом без заголовков."
    if category in ("PY-GEN", "PY-FIX", "CPP"):
        return "Put code inside Markdown fences." if alternate else "Use plain text, without Markdown fences."
    return "Use a short Markdown list." if alternate else "Use prose without headings or lists."


def source_cases(filename="open.txt", expected=18):
    cases = defaultdict(list)
    for line in (STUDY/filename).read_text(encoding="utf8").splitlines():
        if line.startswith("["):
            category = line.strip("[]")
        else:
            case, rubric = line.split("|")
            cases[category].append((case, rubric))
    require(list(cases) == pilot.PLAN["classes"] and all(len(v) == expected for v in cases.values()),
            f"Требуется десять классов по {expected} семейств")
    return cases


def corpus():
    jobs = []
    for c, (category, cases) in enumerate(source_cases().items()):
        for i, (case, rubric) in enumerate(cases, 1):
            family = f"E3-{category}-{i:02}"
            for variant in (("base","format","operation") if i <= 6 else ("base",)):
                operation = TASKS[category][int(variant == "operation")]
                style = form(category, variant == "format")
                context = RU_CONTEXT if category == "RU" else CONTEXT
                if i == 18:
                    label = "Архивные записи, не относящиеся к заданию" if category == "RU" else "Unrelated archived data"
                    context = label+"\n"+archive(c)+"\n\n"+context
                prompt = "\n\n".join((context, case, operation, style))
                jobs.append(dict(family_id=family, cluster_id=family, variant_id=variant, category=category,
                                 language="ru" if category == "RU" else "en", split="open", operation=operation,
                                 format=style, length_group="medium" if i==18 else "short",
                                 prompt=prompt, prompt_sha256=digest(prompt), limit=pilot.TARGET["max_tokens"],
                                 rubric=rubric if variant != "operation" else operation+" Reference facts: "+rubric))
    # Spread categories evenly in time. Each round has one item per category.
    return [jobs[30*c+i] for i in range(30) for c in range(10)]


def normalized(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?m)//[^\n]*|#[^\n]*|/\*.*?\*/", " ", text)
    text = re.sub(r"\b[A-Z][a-z]+\b|\b\w*_\w*\b|\b\w+(?=\()", " ", text)
    return "".join(ch for ch in text.casefold() if ch.isalpha())


def conflicts(entries):
    # Compare task bodies without boilerplate, including near matches after normalization.
    counts = [(key, normalized(body)) for key,body in entries]
    for (a,x), (b,y) in combinations(counts, 2):
        if a == b or not x or not y:
            continue
        if x == y or (min(len(x),len(y)) >= 32 and (x in y or y in x)):
            yield a,b
        elif min(len(x),len(y)) >= .75*max(len(x),len(y)):
            matcher = SequenceMatcher(None, x, y, autojunk=False)
            if matcher.quick_ratio() >= .85 and matcher.ratio() >= .85:
                yield a,b


def screen(jobs, validation=False):
    registry = read_json(STUDY/"closed.json")
    path = ROOT/"results/qwen4_specialization_v1/closed/corpus.jsonl"
    require(sha(path) == registry["sha256"], "Не совпал хеш закрытого корпуса")
    bodies = [(f"E3-{cat}-{i:02}", case) for cat,items in source_cases().items()
              for i,(case,_) in enumerate(items,1)]
    others = [(j["family_id"],j["prompt"]) for j in pilot.make_corpus().values()]
    others.extend((r["family_id"],r["prompt"]) for r in pilot.rows(path))
    shared = {digest(text) for _,text in others}
    if validation:
        others.extend(bodies)
        others.extend((f"E2-{cat}", item["context"]) for cat,item in read_json(STUDY/"pilot.json").items())
        shared.update(j["prompt_sha256"] for j in corpus())
        bodies = [(f"E4-{cat}-{i:02}", case) for cat,items in source_cases("validation.txt",6).items()
                  for i,(case,_) in enumerate(items,1)]
    require(len(jobs) == len({j["prompt_sha256"] for j in jobs}) == (80 if validation else 300),
            "Дубликат или неполный корпус")
    require(not any(j["prompt_sha256"] in shared for j in jobs), "Совпадение с другой выборкой")
    bad = [(a,b) for a,b in conflicts(bodies+others) if a.startswith("E4-" if validation else "E3-")]
    require(not bad, f"Пересечение семейств по ID {bad}")
    return dict(scenarios=len(jobs), families=len(bodies), categories=Counter(j["category"] for j in jobs),
                closed_sha256=registry["sha256"], conflicts=bad)


if __name__ == "__main__":
    print(screen(corpus()))
