#!/usr/bin/env python3
"""GEPA reflective prompt optimization & held-out generalization audit for MozzareLLM.

Strictly separates optimization train clusters from held-out validation clusters:
  - Train fold (4 clusters): whitney/9 (22g), aconcagua_interphase/41 (36g),
                             denali/24 (abstain), whitney/49 (abstain)
  - Held-out fold (3 clusters): denali/43 (20g), whitney/6 (25g),
                                aconcagua_interphase_shuffled/17 (abstain)

Evaluates 4 prompt builds over the 5 modular components (CAT, GCR, NPR, UPR, PCC):
  1. W0_blank       — empty components (schema + evidence only)
  2. W0_gepa        — GEPA reflective optimization starting from W0_blank (train-only)
  3. shipped_walkup — shipped mozzarellm/prompts/components.py
  4. shipped_gepa   — GEPA reflective optimization seeded from shipped_walkup (train-only)

Optionally audits generalization on 16 unseen clusters sampled across four new
optical pooled screens (damavand, kazbek, matterhorn, jannu) when `--paper-build`
and `--affinage-db` are supplied.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.workflow.bench_evaluator import CLASSES, consensus_coherence
from mozzarellm.prompts import (
    COMPONENTS,
    make_cluster_analysis_system_prompt,
    make_single_cluster_analysis_user_prompt,
)
from mozzarellm.utils.llm_analysis_utils import extract_json_from_markdown

BENCH_DIR = REPO_ROOT / "benchmarks"
INPUTS_DIR = BENCH_DIR / "inputs"
GT_DIR = INPUTS_DIR / "ground_truth"
BUNDLES_DIR = BENCH_DIR / "bundles"
GT_CSV = BENCH_DIR / "outputs" / "consensus_gt.csv"

OPT_COMPONENTS = ("CAT", "GCR", "NPR", "UPR", "PCC")

TRAIN_CLUSTERS = [
    ("whitney", "9", "scored"),
    ("aconcagua_interphase", "41", "scored"),
    ("denali", "24", "abstain"),
    ("whitney", "49", "abstain"),
]
VAL_CLUSTERS = [
    ("denali", "43", "scored"),
    ("whitney", "6", "scored"),
    ("aconcagua_interphase_shuffled", "17", "abstain"),
]


def load_env_keys() -> None:
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


@dataclass
class ClusterInst:
    screen: str
    cluster_id: str
    role: str  # "scored" | "abstain"
    bundle_path: Path
    context_path: Path
    user_prompt: str
    gold_genes: dict[str, tuple[str, str]]  # gene -> (consensus_class, consensus_subclass)
    gold_coherence: str  # "High" | "Medium" | "Low"


def load_cluster_instances() -> tuple[list[ClusterInst], list[ClusterInst]]:
    gt = pd.read_csv(GT_CSV)
    rev_csvs = {r: GT_DIR / f"annotation_{r}.csv" for r in ("eric", "liz", "iain")}
    coh_map = consensus_coherence(rev_csvs)

    def _build(spec: tuple[str, str, str]) -> ClusterInst:
        screen, cid, role = spec
        bpath = BUNDLES_DIR / f"{screen}__cluster_{cid}__bundle.json"
        cpath = INPUTS_DIR / f"{screen}_screen_context.json"
        uprompt = make_single_cluster_analysis_user_prompt(
            cluster_id=cid,
            screen_name=screen,
            cluster_to_bundle_path_map={cid: str(bpath)},
            include_features=False,
            include_strength=False,
            source="affinage",
        )
        sub = gt[(gt["screen"] == screen) & (gt["cluster"].astype(str) == str(cid))]
        gg: dict[str, tuple[str, str]] = {}
        for _, row in sub.iterrows():
            g = str(row["gene"]).strip().upper()
            cc = (
                str(row["consensus_class"]).strip().upper()
                if pd.notna(row["consensus_class"])
                else ""
            )
            cs = (
                str(row["consensus_subclass"]).strip().upper()
                if pd.notna(row["consensus_subclass"])
                else ""
            )
            if cc in CLASSES:
                gg[g] = (cc, cs)
        gold_coh = coh_map.get((screen, str(cid)), "Low" if role == "abstain" else "Medium")
        return ClusterInst(screen, cid, role, bpath, cpath, uprompt, gg, gold_coh)

    return [_build(s) for s in TRAIN_CLUSTERS], [_build(s) for s in VAL_CLUSTERS]


def parse_mozzarellm_json(raw_text: str) -> dict[str, Any] | None:
    try:
        extracted = extract_json_from_markdown(raw_text)
        if isinstance(extracted, dict):
            return extracted
        if isinstance(extracted, str):
            obj = json.loads(extracted)
            if isinstance(obj, dict):
                return obj
    except Exception:
        pass
    dec = json.JSONDecoder()
    for pos, ch in enumerate(raw_text):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(raw_text[pos:])
                if isinstance(obj, dict) and "dominant_process" in obj:
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def extract_gene_calls(parsed: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """Map gene -> category (conservative hedge priority) and gene -> subclass."""
    prio = {"UNCHARACTERIZED": 0, "NOVEL_ROLE": 1, "ESTABLISHED": 2}
    cat_map: dict[str, str] = {}
    sub_map: dict[str, str] = {}

    def _put(g: str, cat: str, sub: str = "") -> None:
        g = str(g).strip().upper()
        if not g:
            return
        if g not in cat_map or prio[cat] < prio[cat_map[g]]:
            cat_map[g] = cat
            if sub:
                sub_map[g] = str(sub).strip().upper()

    for g in parsed.get("established_genes") or []:
        _put(g["gene"] if isinstance(g, dict) else g, "ESTABLISHED")
    for item in parsed.get("novel_role_genes") or []:
        if isinstance(item, dict):
            _put(item.get("gene", ""), "NOVEL_ROLE", item.get("class", ""))
        else:
            _put(str(item), "NOVEL_ROLE")
    for item in parsed.get("uncharacterized_genes") or []:
        if isinstance(item, dict):
            _put(item.get("gene", ""), "UNCHARACTERIZED", item.get("class", ""))
        else:
            _put(str(item), "UNCHARACTERIZED")
    return cat_map, sub_map


def score_single_cluster(inst: ClusterInst, parsed: dict[str, Any] | None) -> dict[str, Any]:
    if not parsed:
        return {
            "score": 0.0,
            "parse_ok": False,
            "feedback": "JSON parse failure — output must match schema.",
        }

    conf = str(parsed.get("pathway_confidence", "")).strip()
    dom = str(parsed.get("dominant_process", "")).strip()
    cat_map, sub_map = extract_gene_calls(parsed)
    n_listed = len(cat_map)
    abstained = ("no coherent" in dom.lower()) or (conf.lower() == "low" and n_listed == 0)

    if inst.role == "abstain":
        ok = conf.lower() == "low" and abstained
        fb = (
            f"Abstain cluster {inst.screen}/{inst.cluster_id}: PASS (conf={conf}, dom={dom!r}, listed={n_listed})."
            if ok
            else f"Abstain cluster {inst.screen}/{inst.cluster_id}: FAIL (conf={conf!r}, dom={dom!r}, listed={n_listed})."
        )
        return {
            "score": 1.0 if ok else 0.0,
            "parse_ok": True,
            "abstain_pass": ok,
            "coherence_ok": conf.lower() == "low",
            "confidence": conf,
            "dominant_process": dom,
            "feedback": fb,
            "cat_misses": [],
            "nov_misses": [],
            "unc_misses": [],
        }

    cat_ok = nov_ok = nov_tot = unc_ok = unc_tot = 0
    cat_misses, nov_misses, unc_misses = [], [], []
    for g, (gc, gs) in sorted(inst.gold_genes.items()):
        pc = cat_map.get(g, "MISSING")
        ps = sub_map.get(g, "")
        if pc == gc:
            cat_ok += 1
        else:
            cat_misses.append(f"{g}: pred={pc}, gold={gc}")
        if gc == "NOVEL_ROLE" and gs and pc == "NOVEL_ROLE":
            nov_tot += 1
            if ps == gs:
                nov_ok += 1
            else:
                nov_misses.append(f"{g}: pred_sub={ps or 'NONE'}, gold_sub={gs}")
        if gc == "UNCHARACTERIZED" and gs and pc == "UNCHARACTERIZED":
            unc_tot += 1
            if ps == gs:
                unc_ok += 1
            else:
                unc_misses.append(f"{g}: pred_sub={ps or 'NONE'}, gold_sub={gs}")

    n_g = max(1, len(inst.gold_genes))
    cat_acc = cat_ok / n_g
    nov_acc = (nov_ok / nov_tot) if nov_tot > 0 else 1.0
    unc_acc = (unc_ok / unc_tot) if unc_tot > 0 else 1.0
    coh_ok = conf.lower() == inst.gold_coherence.lower()
    score = 0.55 * cat_acc + 0.15 * nov_acc + 0.10 * unc_acc + 0.20 * (1.0 if coh_ok else 0.0)
    if abstained:
        score *= 0.2

    fb_parts = [
        f"Cluster {inst.screen}/{inst.cluster_id} (dom={dom!r}, conf={conf} vs gold={inst.gold_coherence}): "
        f"cat={cat_ok}/{len(inst.gold_genes)} ({cat_acc:.2f}), nov_sub={nov_ok}/{nov_tot}, unc_sub={unc_ok}/{unc_tot}."
    ]
    if cat_misses:
        fb_parts.append("Category misses: " + "; ".join(cat_misses[:8]))
    if nov_misses:
        fb_parts.append("Novel subclass misses: " + "; ".join(nov_misses[:6]))
    if unc_misses:
        fb_parts.append("Unchar subclass misses: " + "; ".join(unc_misses[:4]))
    if not coh_ok:
        fb_parts.append(
            f"Coherence mismatch: predicted {conf!r}, expected {inst.gold_coherence!r}."
        )

    return {
        "score": round(score, 4),
        "parse_ok": True,
        "cat_ok": cat_ok,
        "cat_n": len(inst.gold_genes),
        "cat_acc": round(cat_acc, 4),
        "nov_ok": nov_ok,
        "nov_tot": nov_tot,
        "unc_ok": unc_ok,
        "unc_tot": unc_tot,
        "coherence_ok": coh_ok,
        "confidence": conf,
        "dominant_process": dom,
        "cat_map": cat_map,
        "sub_map": sub_map,
        "cat_misses": cat_misses,
        "nov_misses": nov_misses,
        "unc_misses": unc_misses,
        "feedback": " | ".join(fb_parts),
    }


class MozzareLLMGEPAAdapter:
    """Native GEPA adapter driving MozzareLLM's 5 modular prompt components."""

    propose_new_texts = None

    def __init__(self, task_model: str = "claude-sonnet-5", max_workers: int = 4):
        import anthropic

        self.task_model = task_model
        self.max_workers = max_workers
        self._client = anthropic.Anthropic()
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.n_calls = 0

    def _run_one(
        self, inst: ClusterInst, candidate: dict[str, str]
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        sys_prompt = make_cluster_analysis_system_prompt(
            screen_name=inst.screen,
            screen_context_path=inst.context_path,
            mode="standard",
            mcp=False,
            component_overrides=candidate,
        )
        raw_text = ""
        for attempt in range(3):
            try:
                resp = self._client.messages.create(
                    model=self.task_model,
                    max_tokens=12000,
                    system=sys_prompt,
                    messages=[{"role": "user", "content": inst.user_prompt}],
                )
                self.total_input_tokens += getattr(resp.usage, "input_tokens", 0)
                self.total_output_tokens += getattr(resp.usage, "output_tokens", 0)
                self.n_calls += 1
                raw_text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
                break
            except Exception as e:
                if attempt == 2:
                    return None, {"score": 0.0, "parse_ok": False, "feedback": f"API error: {e}"}
                time.sleep(2.0 * (attempt + 1))
        parsed = parse_mozzarellm_json(raw_text)
        res = score_single_cluster(inst, parsed)
        res["raw_excerpt"] = raw_text[:400]
        return parsed, res

    def evaluate(
        self,
        batch: list[ClusterInst],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ):
        import gepa

        outputs, scores, trajectories = [], [], []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(self.max_workers, max(1, len(batch)))
        ) as ex:
            futs = [ex.submit(self._run_one, inst, candidate) for inst in batch]
            for inst, fut in zip(batch, futs, strict=True):
                parsed, res = fut.result()
                outputs.append(parsed)
                scores.append(float(res["score"]))
                if capture_traces:
                    trajectories.append({"inst": inst, "res": res})
        return gepa.EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories if capture_traces else None,
        )

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch,
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        ds: dict[str, list[dict[str, Any]]] = {c: [] for c in components_to_update}
        for tr in eval_batch.trajectories or []:
            inst: ClusterInst = tr["inst"]
            res: dict[str, Any] = tr["res"]
            base_in = {
                "cluster": f"{inst.screen}/{inst.cluster_id}",
                "n_genes": len(inst.gold_genes),
            }
            base_out = {
                "dominant_process": res.get("dominant_process", ""),
                "pathway_confidence": res.get("confidence", ""),
                "score": res.get("score", 0.0),
            }
            for comp in components_to_update:
                if comp in ("CAT", "GCR"):
                    fb = res["feedback"]
                elif comp == "NPR":
                    fb = (
                        "Novel subclass misses: " + "; ".join(res.get("nov_misses", []))
                        if res.get("nov_misses")
                        else f"Novel subclasses accurate ({res.get('nov_ok', 0)}/{res.get('nov_tot', 0)}). "
                        + res["feedback"]
                    )
                elif comp == "UPR":
                    fb = (
                        "Uncharacterized subclass misses: " + "; ".join(res.get("unc_misses", []))
                        if res.get("unc_misses")
                        else f"Uncharacterized subclasses accurate ({res.get('unc_ok', 0)}/{res.get('unc_tot', 0)}). "
                        + res["feedback"]
                    )
                else:
                    fb = (
                        f"Coherence/Abstain check: pred_conf={res.get('confidence')}, gold_conf={inst.gold_coherence}, "
                        f"abstain_pass={res.get('abstain_pass', 'n/a')}. " + res["feedback"]
                    )
                ds[comp].append({"Inputs": base_in, "Generated Outputs": base_out, "Feedback": fb})
        return ds


def make_reflection_lm(model: str = "claude-opus-5-5"):
    import anthropic

    client = anthropic.Anthropic()

    def _call(prompt: str) -> str:
        resp = client.messages.create(
            model=model,
            max_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    return _call


def _aggregate_cluster_runs(
    clusters: list[ClusterInst],
    all_runs: dict[tuple[str, str], list[dict[str, Any]]],
    replicates: int,
) -> dict[str, Any]:
    cat_ok = cat_n = nov_ok = nov_tot = unc_ok = unc_tot = 0
    coh_ok = coh_tot = abs_ok = abs_tot = 0
    per_cluster = {}
    for c in clusters:
        runs = all_runs[(c.screen, c.cluster_id)]
        confs = [r.get("confidence", "") for r in runs if r.get("parse_ok")]
        modal_conf = Counter(confs).most_common(1)[0][0] if confs else ""
        if c.role == "abstain":
            abs_tot += 1
            pass_votes = sum(1 for r in runs if r.get("abstain_pass"))
            passed = pass_votes >= (replicates + 1) // 2
            if passed:
                abs_ok += 1
            if modal_conf.lower() == "low":
                coh_ok += 1
            coh_tot += 1
            per_cluster[f"{c.screen}/{c.cluster_id}"] = {
                "role": "abstain",
                "modal_conf": modal_conf,
                "abstain_pass_reps": f"{pass_votes}/{replicates}",
                "passed": passed,
            }
        else:
            coh_tot += 1
            if modal_conf.lower() == c.gold_coherence.lower():
                coh_ok += 1
            c_ok = 0
            for g, (gc, gs) in c.gold_genes.items():
                votes = [r.get("cat_map", {}).get(g, "MISSING") for r in runs if r.get("parse_ok")]
                mcat = Counter(votes).most_common(1)[0][0] if votes else "MISSING"
                cat_n += 1
                if mcat == gc:
                    cat_ok += 1
                    c_ok += 1
                if gc == "NOVEL_ROLE" and gs and mcat == "NOVEL_ROLE":
                    nov_tot += 1
                    sv = [
                        r.get("sub_map", {}).get(g, "")
                        for r in runs
                        if r.get("cat_map", {}).get(g) == "NOVEL_ROLE"
                    ]
                    msub = Counter(sv).most_common(1)[0][0] if sv else ""
                    if msub == gs:
                        nov_ok += 1
                if gc == "UNCHARACTERIZED" and gs and mcat == "UNCHARACTERIZED":
                    unc_tot += 1
                    sv = [
                        r.get("sub_map", {}).get(g, "")
                        for r in runs
                        if r.get("cat_map", {}).get(g) == "UNCHARACTERIZED"
                    ]
                    msub = Counter(sv).most_common(1)[0][0] if sv else ""
                    if msub == gs:
                        unc_ok += 1
            per_cluster[f"{c.screen}/{c.cluster_id}"] = {
                "role": "scored",
                "modal_conf": modal_conf,
                "gold_conf": c.gold_coherence,
                "cat": f"{c_ok}/{len(c.gold_genes)}",
                "cat_acc": round(c_ok / max(1, len(c.gold_genes)), 4),
            }
    return {
        "category_acc": round(cat_ok / max(1, cat_n), 4),
        "category_frac": f"{cat_ok}/{cat_n}",
        "novel_subclass_frac": f"{nov_ok}/{nov_tot}",
        "novel_subclass_acc": round(nov_ok / max(1, nov_tot), 4),
        "unchar_subclass_frac": f"{unc_ok}/{unc_tot}",
        "unchar_subclass_acc": round(unc_ok / max(1, unc_tot), 4),
        "coherence_frac": f"{coh_ok}/{coh_tot}",
        "abstain_frac": f"{abs_ok}/{abs_tot}",
        "per_cluster": per_cluster,
    }


def eval_prompt_splits(
    adapter: MozzareLLMGEPAAdapter,
    candidate: dict[str, str],
    train_clusters: list[ClusterInst],
    val_clusters: list[ClusterInst],
    replicates: int = 3,
    label: str = "",
) -> dict[str, Any]:
    t0 = time.time()
    all_clusters = train_clusters + val_clusters
    all_runs: dict[tuple[str, str], list[dict[str, Any]]] = {
        (c.screen, c.cluster_id): [] for c in all_clusters
    }
    work = [(c, r) for r in range(replicates) for c in all_clusters]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [(c, ex.submit(adapter._run_one, c, candidate)) for c, _ in work]
        for c, fut in futs:
            _, res = fut.result()
            all_runs[(c.screen, c.cluster_id)].append(res)
    out = {
        "train_fold": _aggregate_cluster_runs(train_clusters, all_runs, replicates),
        "heldout_val_fold": _aggregate_cluster_runs(val_clusters, all_runs, replicates),
        "full_103g_all7": _aggregate_cluster_runs(all_clusters, all_runs, replicates),
    }
    f, v = out["full_103g_all7"], out["heldout_val_fold"]
    print(
        f"  [eval {label}] FULL cat={f['category_frac']} ({f['category_acc']:.4f}) nov={f['novel_subclass_frac']} "
        f"unc={f['unchar_subclass_frac']} coh={f['coherence_frac']} abs={f['abstain_frac']} | "
        f"HELDOUT cat={v['category_frac']} ({v['category_acc']:.4f}) coh={v['coherence_frac']} "
        f"abs={v['abstain_frac']} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return out


def run_out_of_benchmark_new_screens(
    adapter: MozzareLLMGEPAAdapter,
    candidates: dict[str, dict[str, str]],
    paper_build: Path,
    affinage_db: Path,
    n_per_screen: int = 4,
) -> dict[str, Any]:
    """Audit 16 unseen clusters across damavand, kazbek, matterhorn, and jannu."""
    cl = pd.read_parquet(paper_build / "clusters.parquet")
    asgn = pd.read_parquet(paper_build / "assignments.parquet")
    runs = pd.read_parquet(paper_build / "runs.parquet")

    con = sqlite3.connect(f"file:{affinage_db}?mode=ro", uri=True)
    aff_map = {
        str(g).upper(): (t or "")
        for g, t in con.execute(
            "SELECT gene, mechanistic_narrative FROM gene_mechanistic_narrative"
        ).fetchall()
    }
    con.close()

    selected = []
    rng = np.random.default_rng(20261208)
    for scr in ["damavand", "kazbek", "matterhorn", "jannu"]:
        sr = runs[runs["screen"] == scr].copy()
        sr_all = sr[sr["cell_class"] == "all"] if "cell_class" in sr.columns else sr
        pool_r = sr_all if len(sr_all) else sr
        pool_r = pool_r.assign(_clen=pool_r["combo"].astype(str).str.len()).sort_values(
            "_clen", ascending=False
        )
        rid = str(pool_r.iloc[0]["run_id"])
        ctx_raw = str(pool_r.iloc[0].get("screen_context") or "").strip()
        if not ctx_raw:
            non_empty = sr[sr["screen_context"].astype(str).str.len() > 10]
            ctx_raw = str(non_empty.iloc[0]["screen_context"]) if len(non_empty) else ""
        ctx_dict = json.loads(ctx_raw) if ctx_raw else None
        sub_c = cl[(cl["run_id"] == rid) & (cl["n_genes"].between(10, 35))].copy()
        picks = []
        for conf in ["High", "Medium", "Low"]:
            pool = sub_c[sub_c["pathway_confidence"] == conf]
            if len(pool):
                picks.append(pool.iloc[int(rng.integers(0, len(pool)))])
        while len(picks) < n_per_screen and len(sub_c) > len(picks):
            cand = sub_c.iloc[int(rng.integers(0, len(sub_c)))]
            if cand["cluster_id"] not in {p["cluster_id"] for p in picks}:
                picks.append(cand)
        for row in picks[:n_per_screen]:
            cid = str(row["cluster_id"])
            glist = sorted(
                asgn[(asgn["run_id"] == rid) & (asgn["cluster_id"].astype(str) == cid)]["gene"]
                .astype(str)
                .str.upper()
                .unique()
                .tolist()
            )
            selected.append(
                {
                    "screen": scr,
                    "run_id": rid,
                    "cluster_id": cid,
                    "genes": glist,
                    "screen_context": ctx_dict,
                    "paper_conf": str(row.get("pathway_confidence", "")),
                }
            )

    out: dict[str, Any] = {"n_clusters": len(selected), "arms": {}}
    for arm_name, cand in candidates.items():
        tiers: Counter[str] = Counter()
        no_pathway = empty_low_named = paper_conf_agree = 0
        gene_covs = []

        def _one(item, cand=cand):
            sys_p = make_cluster_analysis_system_prompt(
                screen_name=item["screen"],
                screen_context=item["screen_context"],
                override_screen_context=True,
                mode="standard",
                mcp=False,
                component_overrides=cand,
            )
            lines = [
                f"Cluster ID: {item['cluster_id']} (screen: {item['screen']}, {len(item['genes'])} genes)",
                "",
            ]
            for g in item["genes"]:
                nar = aff_map.get(g, "")
                lines.append(f"- {g}: {nar[:600] if nar else '(no annotation)'}")
            with adapter._client.messages.stream(
                model=adapter.task_model,
                max_tokens=24000,
                system=sys_p,
                messages=[{"role": "user", "content": "\n".join(lines)}],
            ) as stream:
                resp = stream.get_final_message()
            txt = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            return item, parse_mozzarellm_json(txt)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for item, parsed in ex.map(_one, selected):
                if not parsed:
                    tiers["PARSE_FAIL"] += 1
                    continue
                conf = str(parsed.get("pathway_confidence", "")).strip()
                dom = str(parsed.get("dominant_process", "")).strip()
                cmap, _ = extract_gene_calls(parsed)
                tiers[conf] += 1
                is_np = "no coherent" in dom.lower()
                if is_np:
                    no_pathway += 1
                elif conf.lower() == "low" and len(cmap) == 0:
                    empty_low_named += 1
                if not is_np:
                    gene_covs.append(
                        len(set(cmap) & set(item["genes"])) / max(1, len(item["genes"]))
                    )
                if conf.lower() == item["paper_conf"].lower():
                    paper_conf_agree += 1
        out["arms"][arm_name] = {
            "tiers": dict(tiers),
            "no_pathway_count": no_pathway,
            "empty_low_named_violations": empty_low_named,
            "mean_gene_coverage_on_named": round(float(np.mean(gene_covs)), 4)
            if gene_covs
            else 0.0,
            "agreement_with_paper_conf": f"{paper_conf_agree}/{len(selected)}",
        }
        print(f"  [heldout 4-new-screens | {arm_name}] {out['arms'][arm_name]}", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="GEPA prompt optimization & held-out evaluation for MozzareLLM"
    )
    ap.add_argument("--out-dir", type=Path, default=BENCH_DIR / "outputs" / "gepa_audit")
    ap.add_argument("--task-model", default="claude-sonnet-5")
    ap.add_argument("--reflection-model", default="claude-opus-5-5")
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument(
        "--eval-only",
        action="store_true",
        help="Load saved GEPA prompts from --out-dir and skip optimization",
    )
    ap.add_argument(
        "--paper-build",
        type=Path,
        default=None,
        help="Optional mascarpone data dir for 16-cluster new-screen audit",
    )
    ap.add_argument(
        "--affinage-db",
        type=Path,
        default=None,
        help="Optional affinage.db for 16-cluster new-screen audit",
    )
    args = ap.parse_args(argv)

    import gepa

    load_env_keys()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_insts, val_insts = load_cluster_instances()

    adapter = MozzareLLMGEPAAdapter(task_model=args.task_model, max_workers=4)
    refl_lm = make_reflection_lm(args.reflection_model)

    w0_blank = dict.fromkeys(OPT_COMPONENTS, "")
    shipped = {k: COMPONENTS[k] for k in OPT_COMPONENTS}

    w0_path = args.out_dir / "w0_gepa_prompt.json"
    ship_path = args.out_dir / "shipped_gepa_prompt.json"
    if args.eval_only and w0_path.exists() and ship_path.exists():
        w0_gepa = json.loads(w0_path.read_text())
        shipped_gepa = json.loads(ship_path.read_text())
    else:
        gepa_w0_res = gepa.optimize(
            seed_candidate=w0_blank,
            trainset=train_insts,
            valset=train_insts,  # val_insts stays strictly held out
            adapter=adapter,
            reflection_lm=refl_lm,
            reflection_minibatch_size=2,
            max_metric_calls=24,
            candidate_selection_strategy="pareto",
            module_selector="round_robin",
            seed=20261208,
            run_dir=str(args.out_dir / "gepa_from_w0"),
        )
        w0_gepa = dict(gepa_w0_res.best_candidate)
        w0_path.write_text(json.dumps(w0_gepa, indent=2))

        gepa_ship_res = gepa.optimize(
            seed_candidate=shipped,
            trainset=train_insts,
            valset=train_insts,  # val_insts stays strictly held out
            adapter=adapter,
            reflection_lm=refl_lm,
            reflection_minibatch_size=2,
            max_metric_calls=20,
            candidate_selection_strategy="pareto",
            module_selector="round_robin",
            seed=20261208,
            run_dir=str(args.out_dir / "gepa_from_shipped"),
        )
        shipped_gepa = dict(gepa_ship_res.best_candidate)
        ship_path.write_text(json.dumps(shipped_gepa, indent=2))

    cands = {
        "W0_blank": w0_blank,
        "W0_gepa": w0_gepa,
        "shipped_walkup": shipped,
        "shipped_gepa": shipped_gepa,
    }
    eval_table = {
        name: eval_prompt_splits(
            adapter, cand, train_insts, val_insts, replicates=args.replicates, label=name
        )
        for name, cand in cands.items()
    }
    summary: dict[str, Any] = {
        "task_model": args.task_model,
        "reflection_model": args.reflection_model,
        "benchmark_eval": eval_table,
    }
    if args.paper_build and args.affinage_db:
        summary["heldout_4_new_screens"] = run_out_of_benchmark_new_screens(
            adapter, cands, paper_build=args.paper_build, affinage_db=args.affinage_db
        )
    (args.out_dir / "gepa_eval_summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
