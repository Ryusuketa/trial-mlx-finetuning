# Repository Guidelines

## Project Structure & Module Organization
The project keeps its core scripts in the repository root. Use `main.py` for quick sanity checks and CLI experiments, and `finetune.py` for LoRA-style fine-tuning workflows on MLX. Dependency metadata lives in `pyproject.toml`, with lock state in `uv.lock`; keep these in sync when you introduce new packages. Create new modules under a dedicated directory (for example, `src/`) when functionality grows, and mirror that structure in a future `tests/` directory to simplify discovery.

## Environment, Build & Test Commands
Install dependencies with `uv sync` (preferred) or `pip install -e .`. Use `uv run python finetune.py --model_name gpt2 --dataset_name squad` to launch a reference fine-tune, overriding flags for custom setups. Validate the repo wiring with `uv run python main.py` to ensure entry points stay intact. Run style checks via `uv run ruff check .` and apply auto-formatting with `uv run ruff format .` before sending changes.

## Coding Style & Naming Conventions
Adopt PEP 8 with four-space indentation and descriptive snake_case identifiers. Centralize configuration constants near the argument parser in `finetune.py` and use type hints on new public functions. Keep training utilities pure where possible so they are testable, and document non-trivial tensors or scheduler choices with concise inline comments.

## Testing Guidelines
No automated tests exist yet; introduce them alongside new features. Structure unit and smoke tests under `tests/` (create the folder on first use) and exercise datasets or model wrappers with lightweight fixtures. Prefer `pytest` and run it through `uv run pytest`. When full end-to-end fine-tunes are too costly, add targeted checks that validate tokenization, batching, and optimizer steps with small synthetic batches.

## Commit & Pull Request Guidelines
The history is currently empty, so set the precedent of Conventional Commits (e.g., `feat: add lora adapter utils`). Write imperative, present-tense subjects under 72 characters. Each pull request should describe the motivation, summarise the approach, and call out training or evaluation impacts. Link related issues, attach logs for long-running jobs, and highlight any new configuration flags so reviewers can reproduce your runs.

## Model & Data Tips
Store experimental checkpoints outside the repo and only commit lightweight configs. When working with private datasets, load them via environment variables rather than hard-coded paths, and scrub notebooks or logs before sharing.
