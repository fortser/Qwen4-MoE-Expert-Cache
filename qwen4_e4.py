"""E4 validation corpus and R1 collection, using E3 controls and audit."""
import argparse
from pathlib import Path

import qwen4_corpus as corpus
import qwen4_e3 as e3
import qwen4_pilot as p
from qwen4_specialization import ROOT


CONTEXT = ("Work from the following brief alone. It contains all the information available for this assignment. "
           "Do not rely on a network connection, additional documents, a running application or messages from a previous session. "
           "Use ordinary conventions where appropriate and make any essential assumption explicit. "
           "Focus on the requested deliverable. Keep your answer short enough for a reader who wants to use it immediately. "
           "Leave out introductory remarks, unrelated examples and suggestions for further work.")
RU_CONTEXT = ("Передайте смысл заметки человеку, который не может прочесть её сам. "
              "Вся доступная информация содержится в отрывке ниже. Не ищите другие источники и не додумывайте обстоятельства. "
              "Сохраните важные детали и отделите известное от предположений. "
              "Пишите кратко, простыми словами. Опустите вводные замечания и советы, которые выходят за пределы задания.")

OPERATIONS = {
    "PY-GEN": ("Supply Python 3 code and explain why your algorithm works.",
               "Give the implementation in Python 3 with a short explanation of its correctness."),
    "PY-FIX": ("Identify the Python bug, show a small repair and justify it.",
               "What went wrong in this Python example? Include a minimal fix and explain why it works."),
    "CPP": ("Give C++17 code and discuss its cost or object lifetime.",
            "Provide a C++17 implementation with a note about complexity or lifetime."),
    "REVIEW": ("Assess the proposed edit and give evidence for your verdict.",
               "Is the proposed change correct? Give a reason for your judgment."),
    "AGENT": ("Propose one tool call with parameters and a reason, without running it.",
              "Name just the next tool invocation, its arguments and your rationale. Take no action."),
    "LOG": ("Diagnose the issue using specific entries from the record.",
            "Answer the question by citing the lines that support your diagnosis."),
    "JSON": ("Convert the supplied data to valid JSON with exactly the requested types. Output nothing else.",
             "Respond solely with valid JSON matching the indicated fields and data types."),
    "RU": ("Кратко объясните, о чём говорит эта заметка и какие выводы из неё можно сделать.",
           "Изложите суть сообщения и укажите, что из него следует."),
    "EN": ("Summarize the passage and state the limits of what it tells us.",
           "Explain the main facts and what cannot be inferred from this account."),
    "MATH": ("Find the answer and include the calculation with appropriate units.",
             "Work out the result, showing your arithmetic and any relevant units."),
}


def validation_jobs():
    rounds = [[] for _ in range(8)]
    for category, cases in corpus.source_cases("validation.txt", 6).items():
        context = RU_CONTEXT if category == "RU" else CONTEXT
        for index, (case, rubric) in enumerate(cases, 1):
            family = f"E4-{category}-{index:02}"
            variants = [(index-1, "base")]
            if index <= 2:
                variants.append((index+5, "format" if index == 1 else "wording"))
            for turn, variant in variants:
                operation = OPERATIONS[category][variant == "wording"]
                style = corpus.form(category, variant == "format")
                prompt = "\n\n".join((context, case, operation, style))
                rounds[turn].append(dict(family_id=family, cluster_id=family, variant_id=variant,
                    category=category, language="ru" if category == "RU" else "en", split="validation",
                    operation=operation, format=style, length_group="short", prompt=prompt,
                    prompt_sha256=p.digest(prompt), limit=p.TARGET["max_tokens"], rubric=rubric))
    return [job for turn in rounds for job in turn]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    jobs = validation_jobs()
    print(corpus.screen(jobs, validation=True))
    if not args.check:
        if args.resume:
            out = args.resume.resolve()
        else:
            out = ROOT/"results"/p.datetime.now(p.timezone.utc).strftime("qwen4_e4_%Y%m%dT%H%M%SZ")
            e3.prepare(out, jobs)
        e3.run(out, jobs, validation=True)
