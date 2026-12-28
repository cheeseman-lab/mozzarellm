# MozzareLLM

## Scope

`mozzarellm` annotates gene clusters from functional genomics screens with an LLM: pathway
identification, evidence-grounded gene categorization (`ESTABLISHED`, `NOVEL_ROLE`,
`UNCHARACTERIZED`), and understudied-gene prioritization. Upstream screen clustering lives in
Brieflow; this repo owns evidence-bundle assembly, LLM/MCP prompt execution, structured outputs,
and the offline/online prompt benchmark suite.

## Semantic Directory Map

- `mozzarellm/` — Importable Python package (single source of library logic; zero hardcoded site paths).
  - `mozzarellm/clients/` — LLM (`anthropic`, optional `openai`/`gemini`), UniProt, Affinage, and SQLite cache clients.
  - `mozzarellm/pipeline/` — `bundle_builder.py`, `screen_analysis.py`, `literature_mcp.py`.
  - `mozzarellm/prompts/` — Modular prompt wording (`components.py`) and chain assembly (`assembly.py`).
  - `mozzarellm/schemas/` — Pydantic schemas for evidence bundles and MCP tool payloads.
  - `mozzarellm/utils/` — Table/IO helpers, trace recording, pricing, screen context validation.
- `benchmarks/` — Prompt & evidence benchmarking suite (`benchmarks/experiments/`, `benchmarks/inputs/`, `benchmarks/bundles/`, `benchmarks/workflow/`). See `benchmarks/README.md`.
- `examples/` — Worked analysis notebook (`examples/analyze_clusters.ipynb`), `examples/screen_context_template.json`, and example screens (`examples/ops/`, `examples/depmap/`, `examples/proteomics/`).
- `tests/` — Fast offline pytest suite (including `tests/test_architecture.py` guardrails).
- `work/` *(gitignored)* — Local exploratory outputs, runs, and working notes (`work/notes/`). Never drop working scripts/notes at repo root.
- `tmp/` *(gitignored)* — Repo-local temp files (`tmp/pytest/`, `tmp/scratch/`). Never write to system `/tmp`.

## Environment Matrix

| Env | Setup | Runs here |
|---|---|---|
| `mozzarellm` (Python 3.11) | `conda env create -f environment.yml && conda activate mozzarellm && python -m pip install -e ".[dev]"` | Core package, `ruff`, full offline `pytest`, `examples/analyze_clusters.ipynb` |
| `mozzarellm` + `bench` extra | `python -m pip install -e ".[dev,bench]"` | Benchmark plotting (`matplotlib`, `pyyaml`) and optional `gepa` optimization scripts |

## Verification Commands

```bash
eval "$(conda shell.bash hook)" && conda activate mozzarellm
mkdir -p "$PWD/tmp/scratch" "$PWD/tmp/pytest"
ruff check .
ruff format --check .
TMPDIR="$PWD/tmp/scratch" python -m pytest
```

## Non-Obvious Invariants

- **Single dependency source of truth:** `pyproject.toml` declares all Python dependencies (`[project.optional-dependencies]` for `openai`, `gemini`, `bench`, `dev`). `environment.yml` provisions only `python=3.11` and `pip`.
- **Repo-local temp files only:** Always set `TMPDIR="$PWD/tmp/scratch"` on shared HPC servers (never system `/tmp`, and never point `TMPDIR` at `./tmp/pytest`, which `pytest` owns via `addopts = "--basetemp=./tmp/pytest"`).
- **Zero silent source backfill:** In `mozzarellm/pipeline/bundle_builder.py`, `"uniprot"`, `"affinage"`, and `"both"` never silently backfill missing annotations across sources; only explicit `"affinage_then_uniprot"` mixes sources (with per-gene `annotation_source` provenance).
- **SQLite caches on network FS:** Set `MOZZARELLM_UNIPROT_CACHE` and `MOZZARELLM_AFFINAGE_CACHE` to node-local storage (or `none`) when running concurrent cluster jobs to avoid SQLite corruption on shared filesystems.
- **Benchmark archive isolation:** `benchmarks/outputs/` is gitignored; `benchmarks/workflow/bench_evaluator.py` is the single metric generator and experiment state files are the sole metric source of truth.
- **No root clutter or site paths:** Enforced automatically by `tests/test_architecture.py`.
