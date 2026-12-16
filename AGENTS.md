# Repository Guidelines

## Development Records

Read both files before starting project work and update them as work progresses.

- [PROGRESS.md](PROGRESS.md) tracks stages, development steps, verification commands and results, blockers, and the next action. Distinguish planned work from completed runs.
- [NOTES.md](NOTES.md) records findings, bugs, failed approaches, fixes, and open risks. Include evidence and a way to detect or prevent recurrence. Keep earlier findings when adding resolutions.

Write entries in Russian. Keep raw logs, private data and held-out prompts out of both files.

For plan 38, follow [the study protocol](specialization/protocol.md). Preserve `results/qwen4_specialization_v1/closed/` during cleanup. Until E7, use [the public registry](specialization/closed.json) and `python -X utf8 -B .\qwen4_specialization.py --check-closed` for integrity checks without displaying held-out prompts.

## Project Structure

- `qwen4_expert_cache.py` runs the benchmark, builds the experimental llama.cpp DLL, imports expert profiles, and audits GPU residency.
- `start_qwen4_pi.bat` starts `start_qwen4_pi.py`, which manages the local server and Pi session. `qwen4_dashboard.py` serves the dashboard in `qwen4_dashboard.html`.
- `tests/` contains offline unit tests. `report-data/` contains curated evidence for the numbered research reports. Generated logs, builds, and project-local Pi settings live in `results/`.

## Build, Test, and Run

Run commands from the repository root in PowerShell. Use 64-bit Python 3.10 or later. GPU runs require the compatible Unsloth llama.cpp build, CUDA, and both GGUF shards listed in [README.md](README.md). Set `$model` to the first shard when supplying `--model`.

- `python -X utf8 -B .\qwen4_expert_cache.py --build-only` builds a separate candidate DLL and checks CUDA visibility without loading weights.
- `python -X utf8 -B .\qwen4_expert_cache.py --fixed-only --pairs 1 --model $model` runs one paired cache comparison.
- `.\start_qwen4_pi.bat --check` checks launch prerequisites and available memory. Run `.\start_qwen4_pi.bat` to start Pi and open the dashboard.

## Coding and Testing

Use four-space indentation for Python, `snake_case` for functions and variables, and `PascalCase` for classes. Follow the existing HTML, CSS, and JavaScript style in the dashboard. Keep Python dependencies in the standard library and reuse the shared server lifecycle and audit helpers. The project has no configured formatter or linter.

Use `unittest` with `test_*.py` files and `test_*` methods. Run `python -X utf8 -B -m unittest discover -s tests -v`. Keep unit tests independent of Studio, CUDA, and model weights. For startup or API changes, also run `.\start_qwen4_pi.bat --smoke-test` when the GPU is available.

## Commits and Pull Requests

Git history is unavailable in this working copy. Use short, imperative commit subjects. In the PR, explain the behavior change, list verification commands, and link the issue if one exists. For performance changes, include the engine revision and test settings. Add a screenshot for visible dashboard changes.

## Local Configuration and Data

Keep user settings, credentials, weights, binaries, and raw runs out of commits. Preserve the bytes of published CSV profiles and MCT traces so their checksums remain reproducible.
