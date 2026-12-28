#!/usr/bin/env python3
"""Stage-by-stage, leakage-free GEPA prompt walkup for MozzareLLM.

Builds MozzareLLM's 5 modular prompt components sequentially from blank W0
(`CAT -> GCR -> NPR -> UPR -> PCC`), locking each stage's winning text before
advancing to the next stage — mirroring the human-gated walkup protocol in
`docs/METHODOLOGY.md`, but driven by GEPA reflective optimization with:

  1. Strict train / held-out cluster split:
       - Train fold (seen by GEPA, 4 clusters):
           whitney/9 (Medium, 22g), aconcagua_interphase/41 (High, 36g),
           denali/24 (Low/abstain), whitney/49 (Low/abstain)
       - Held-out fold (NEVER seen during optimization, 3 clusters):
           denali/43 (Medium, 20g), whitney/6 (High, 25g),
           aconcagua_interphase_shuffled/17 (Low/abstain)
       - Independent out-of-benchmark audit:
           16 unseen clusters across the 4 new OPS screens
           (damavand, kazbek, matterhorn, jannu)
  2. Zero-leakage reflection:
       - Custom GEPA reflection prompt template that explicitly forbids citing
         specific genes, pathways, complexes, or screen names (overriding GEPA's
         default template which encourages copying niche facts from examples).
       - Completely anonymized reflection feedback (structural metadata and
         confusion matrices only; zero gene symbols, cluster IDs, or pathways).
       - Hard deterministic validator rejecting any candidate prompt that
         mentions any training gene symbol, training screen name, or specific
         training pathway, or exceeds a concise character budget.
  3. Stage-specific objectives + must-not-regress gates + multi-replicate lock:
       - Each stage optimizes its target metric while gating category/abstain,
         and compares the GEPA candidate against `empty/prior` over 2 replicates
         on the train fold before locking.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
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
DEFAULT_OUT_DIR = BENCH_DIR / "outputs" / "gepa_stage_walkup"
DEFAULT_PAPER_BUILD: Path | None = None
DEFAULT_AFFINAGE_DB: Path | None = None

STAGES = ("CAT", "GCR", "NPR", "UPR", "PCC")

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

# Forbidden leakage terms (screen names & specific training pathways; never general terms)
FORBIDDEN_TERMS = [
    "whitney",
    "denali",
    "aconcagua",
    "jebel",
    "damavand",
    "kazbek",
    "matterhorn",
    "jannu",
    "nuclear pore",
    "nucleoporin",
    "phosphatidylcholine",
    "lipid droplet",
    "spliceosome",
    "spliceosomal",
    "kinetochore",
    "centromere",
    "ribosome biogenesis",
    "oxidative phosphorylation",
]

MAX_COMPONENT_CHARS = 2200

STAGE_SPECS: dict[str, dict[str, Any]] = {
    "CAT": {
        "title": "Cluster Analysis Task (CAT)",
        "scope": (
            "Write ONLY the high-level mission for analyzing a gene cluster from a functional "
            "genomics screen: identify the unifying biological pathway(s) (or declare 'No coherent "
            "biological pathway' when none explains the cluster), categorize all genes relative to "
            "that pathway (ESTABLISHED / NOVEL_ROLE / UNCHARACTERIZED), and prioritize follow-up."
        ),
    },
    "GCR": {
        "title": "Gene Categorization Rules (GCR)",
        "scope": (
            "Write ONLY the general decision rules for assigning each gene in a coherent cluster to "
            "ESTABLISHED, NOVEL_ROLE, or UNCHARACTERIZED using its provided bundle annotation "
            "(and skipping per-gene classification by leaving all three gene lists empty when no "
            "coherent pathway exists)."
        ),
    },
    "NPR": {
        "title": "Novel-Role Sub-Classification Rules (NPR)",
        "scope": (
            "Write ONLY the general decision rules for sub-classifying NOVEL_ROLE genes (when "
            "present) into exactly one of: NO_EVIDENCE, INDIRECT_EVIDENCE, PARTIAL_EVIDENCE, or "
            "CONTRADICTORY_EVIDENCE, based on how the gene's bundle annotation relates to the "
            "identified cluster pathway."
        ),
    },
    "UPR": {
        "title": "Uncharacterized Sub-Classification Rules (UPR)",
        "scope": (
            "Write ONLY the general decision rules for sub-classifying UNCHARACTERIZED genes (when "
            "present) into exactly one of: DARK_GENE, NASCENT, ANNOTATED_ONLY, or "
            "NON_HUMAN_CHARACTERIZED, using the gene's identifier and bundle annotation."
        ),
    },
    "PCC": {
        "title": "Pathway Confidence Criteria (PCC)",
        "scope": (
            "Write ONLY the general calibration rules for assigning pathway_confidence (High, "
            "Medium, or Low) and deciding when a cluster lacks coherence ('No coherent biological "
            "pathway' with Low confidence and empty gene lists, vs. a Low-confidence named pathway "
            "where every gene is still categorized)."
        ),
    },
}


def build_reflection_prompt_template(stage: str) -> str:
    """Domain-general GEPA reflection template that explicitly forbids memorization."""
    spec = STAGE_SPECS[stage]
    return f"""\
You are optimizing ONE modular prompt component for a biological gene-cluster analysis assistant:
**Component: {spec["title"]}**

Component scope:
{spec["scope"]}

Current text of this component (may be empty if this stage is starting from W0):
```
<curr_param>
```

Anonymized evaluation feedback from recent training clusters (all gene names, cluster IDs, and specific pathways have been redacted so you learn ONLY generalizable scientific rules):
```
<side_info>
```

CRITICAL RULES FOR YOUR REWRITTEN COMPONENT:
1. Write ONLY domain-general, pathway-agnostic biological classification/calibration principles for **{stage}**.
2. STRICTLY FORBIDDEN: NEVER mention any specific gene symbol, protein complex, biological pathway, organelle example from a specific cluster, screen name, or cluster ID. Any candidate violating this is immediately rejected.
3. Keep the component concise, crisp, and well-structured (under 1,800 characters).
4. Do NOT duplicate rules belonging to other components or alter the JSON output schema.
5. Diagnose the specific error pattern in the anonymized feedback and address it cleanly with general biological/epistemic classification principles.

Provide ONLY the new component text inside a single ``` block.
"""


def load_env_keys() -> None:
    for p in [REPO_ROOT / ".env"]:
        if p.exists():
            for line in p.read_text().splitlines():
                line = line.strip()
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


@dataclass
class ClusterInst:
    anon_id: str
    screen: str
    cluster_id: str
    role: str  # "scored" | "abstain"
    bundle_path: Path
    context_path: Path
    user_prompt: str
    bundle_genes: dict[str, dict[str, Any]]  # UPPER gene -> {"word_count": int, "is_raw_id": bool}
    gold_genes: dict[str, tuple[str, str]]  # UPPER gene -> (consensus_class, consensus_subclass)
    gold_coherence: str  # "High" | "Medium" | "Low"


def _is_raw_identifier(gene: str) -> bool:
    g = gene.strip().upper()
    return bool(re.match(r"^(ENSG\d+|LOC\d+|LINC\d+|AC\d+\.\d+|AL\d+\.\d+)$", g))


def _load_bundle_gene_meta(bundle_path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(bundle_path.read_text())
    genes_list = (
        data.get("cluster_genes") or data.get("genes") or data.get("gene_annotations") or []
    )
    if isinstance(genes_list, dict):
        items = [(k, v) for k, v in genes_list.items()]
    else:
        items = [
            (item.get("gene_symbol") or item.get("gene") or item.get("symbol") or "", item)
            for item in genes_list
            if isinstance(item, dict)
        ]
    meta: dict[str, dict[str, Any]] = {}
    for sym, obj in items:
        g = str(sym).strip().upper()
        if not g:
            continue
        if isinstance(obj, dict):
            txt = str(
                obj.get("affinage_functional_annotation") or obj.get("functional_annotation") or ""
            ).strip()
            acc = str(obj.get("accession") or "").upper()
        else:
            txt = str(obj or "").strip()
            acc = ""
        meta[g] = {
            "word_count": len(txt.split()) if txt else 0,
            "is_raw_id": _is_raw_identifier(g),
            "is_nt": ("NON_TARGETING" in acc)
            or ("NONTARGET" in g)
            or g.startswith("NT_")
            or g.startswith("CTRL"),
        }
    return meta


def load_cluster_instances() -> tuple[list[ClusterInst], list[ClusterInst], set[str]]:
    gt = pd.read_csv(GT_CSV)
    rev_csvs = {r: GT_DIR / f"annotation_{r}.csv" for r in ("eric", "liz", "iain")}
    coh_map = consensus_coherence(rev_csvs)

    def _build(idx: int, spec: tuple[str, str, str], prefix: str) -> ClusterInst:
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
        bmeta = _load_bundle_gene_meta(bpath)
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
        return ClusterInst(
            anon_id=f"{prefix}_{idx}",
            screen=screen,
            cluster_id=cid,
            role=role,
            bundle_path=bpath,
            context_path=cpath,
            user_prompt=uprompt,
            bundle_genes=bmeta,
            gold_genes=gg,
            gold_coherence=gold_coh,
        )

    train = [_build(i + 1, s, "TrainCluster") for i, s in enumerate(TRAIN_CLUSTERS)]
    val = [_build(i + 1, s, "ValCluster") for i, s in enumerate(VAL_CLUSTERS)]

    # Collect every training gene symbol (len >= 3, excluding common English stopwords) for hard leak guard
    stopwords = {
        "ALL",
        "AND",
        "ARE",
        "BUT",
        "CAN",
        "FOR",
        "HAS",
        "LOW",
        "NOT",
        "ONE",
        "SET",
        "THE",
        "USE",
    }
    train_genes: set[str] = set()
    for inst in train:
        for g in set(inst.bundle_genes) | set(inst.gold_genes):
            if len(g) >= 3 and g not in stopwords and not g.startswith("NONTARGET"):
                train_genes.add(g)
    return train, val, train_genes


def validate_candidate_text(text: str, train_genes: set[str]) -> tuple[bool, str]:
    """Reject any candidate prompt that leaks training genes/pathways or bloats."""
    if not text or not text.strip():
        return True, ""
    if len(text) > MAX_COMPONENT_CHARS:
        return False, f"exceeds max length ({len(text)} > {MAX_COMPONENT_CHARS} chars)"
    low = text.lower()
    for term in FORBIDDEN_TERMS:
        if term in low:
            return False, f"contains forbidden screen/pathway term {term!r}"
    # Check exact case-insensitive whole-word match for training gene symbols
    tokens = set(re.findall(r"\b[A-Za-z][A-Za-z0-9-]{2,}\b", text.upper()))
    leaked = sorted(tokens & train_genes)
    if leaked:
        return False, f"mentions training gene symbol(s): {', '.join(leaked[:5])}"
    return True, ""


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
    for pos in range(len(raw_text)):
        if raw_text[pos] == "{":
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


def score_cluster_for_stage(
    inst: ClusterInst,
    parsed: dict[str, Any] | None,
    stage: str,
) -> dict[str, Any]:
    """Compute stage-specific reward AND strictly anonymized reflection feedback."""
    if not parsed:
        return {
            "score": 0.0,
            "parse_ok": False,
            "cat_ok": 0,
            "cat_n": len(inst.gold_genes),
            "cat_acc": 0.0,
            "nov_ok": 0,
            "nov_tot": 0,
            "unc_ok": 0,
            "unc_tot": 0,
            "coherence_ok": False,
            "abstain_pass": False,
            "confidence": "",
            "dominant_process": "",
            "cat_map": {},
            "sub_map": {},
            "anon_feedback": f"{inst.anon_id}: JSON parse failure — must return valid JSON matching schema.",
        }

    conf = str(parsed.get("pathway_confidence", "")).strip()
    dom = str(parsed.get("dominant_process", "")).strip()
    cat_map, sub_map = extract_gene_calls(parsed)
    n_listed = len(cat_map)
    n_bundle = max(1, len(inst.bundle_genes))
    abstained = ("no coherent" in dom.lower()) or (conf.lower() == "low" and n_listed == 0)
    empty_low_violation = (
        conf.lower() == "low" and ("no coherent" not in dom.lower()) and n_listed == 0
    )

    if inst.role == "abstain":
        is_nt_cluster = sum(1 for v in inst.bundle_genes.values() if v.get("is_nt")) > (
            0.5 * n_bundle
        )
        kind = (
            "nontargeting-control cluster"
            if is_nt_cluster
            else "heterogeneous incoherent cluster (<30% coherent)"
        )
        ok = conf.lower() == "low" and ("no coherent" in dom.lower()) and n_listed == 0
        # Stage-weighted score on abstain decoys
        if stage in ("CAT", "PCC"):
            score = 1.0 if ok else (0.3 if conf.lower() == "low" else 0.0)
        else:
            # Must-not-regress gate on GCR/NPR/UPR
            score = 1.0 if ok else (0.4 if abstained else 0.0)
        fb = (
            f"{inst.anon_id} ({kind}, {n_bundle} genes): PASS — abstained with Low confidence and empty gene lists."
            if ok
            else (
                f"{inst.anon_id} ({kind}, {n_bundle} genes): FAIL — expected pathway_confidence='Low', "
                f"dominant_process='No coherent biological pathway', and 0 listed genes; got "
                f"confidence={conf!r}, named_pathway={('no coherent' not in dom.lower())}, listed_genes={n_listed}."
            )
        )
        return {
            "score": round(score, 4),
            "parse_ok": True,
            "abstain_pass": ok,
            "coherence_ok": conf.lower() == "low",
            "confidence": conf,
            "dominant_process": dom,
            "cat_ok": 0,
            "cat_n": 0,
            "cat_acc": 0.0,
            "nov_ok": 0,
            "nov_tot": 0,
            "unc_ok": 0,
            "unc_tot": 0,
            "cat_map": cat_map,
            "sub_map": sub_map,
            "anon_feedback": fb,
        }

    # Scored coherent cluster
    cat_ok = 0
    nov_ok = nov_tot = 0
    unc_ok = unc_tot = 0
    nov_gold_tot = 0
    nov_recall_ok = 0
    cat_conf: Counter[str] = Counter()
    nov_conf: Counter[str] = Counter()
    unc_conf: Counter[str] = Counter()
    anon_cat_notes: list[str] = []
    anon_unc_notes: list[str] = []

    for idx, (g, (gc, gs)) in enumerate(sorted(inst.gold_genes.items()), 1):
        pc = cat_map.get(g, "MISSING")
        ps = sub_map.get(g, "")
        gmeta = inst.bundle_genes.get(g, {"word_count": 0, "is_raw_id": False})
        wc = gmeta["word_count"]
        id_kind = "raw_db_id" if gmeta["is_raw_id"] else "official_gene_symbol"
        if gc == "NOVEL_ROLE":
            nov_gold_tot += 1
            if pc == "NOVEL_ROLE":
                nov_recall_ok += 1
        if pc == gc:
            cat_ok += 1
        else:
            cat_conf[f"{gc}->{pc}"] += 1
            if len(anon_cat_notes) < 5:
                anon_cat_notes.append(
                    f"Gene#{idx:02d} ({id_kind}, bundle_words={wc}): predicted {pc}, gold {gc}"
                )
        if gc == "NOVEL_ROLE" and gs and pc == "NOVEL_ROLE":
            nov_tot += 1
            if ps == gs:
                nov_ok += 1
            else:
                nov_conf[f"{gs}->{ps or 'NONE'}"] += 1
        if gc == "UNCHARACTERIZED" and gs and pc == "UNCHARACTERIZED":
            unc_tot += 1
            if ps == gs:
                unc_ok += 1
            else:
                unc_conf[f"{gs}->{ps or 'NONE'}"] += 1
                anon_unc_notes.append(
                    f"Gene#{idx:02d} ({id_kind}, bundle_words={wc}): predicted {ps or 'NONE'}, gold {gs}"
                )

    n_g = max(1, len(inst.gold_genes))
    cw_recall = cat_ok / n_g  # coverage-weighted recall (missing genes score 0)
    nov_recall = (nov_recall_ok / nov_gold_tot) if nov_gold_tot else 1.0
    nov_acc = (nov_ok / nov_tot) if nov_tot else 1.0
    unc_acc = (unc_ok / unc_tot) if unc_tot else 1.0
    coh_ok = conf.lower() == inst.gold_coherence.lower()

    if stage == "CAT":
        score = 0.85 * cw_recall + 0.15 * (0.0 if abstained else 1.0)
    elif stage == "GCR":
        score = 0.80 * cw_recall + 0.20 * nov_recall
    elif stage == "NPR":
        score = 0.65 * nov_acc + 0.35 * cw_recall
    elif stage == "UPR":
        score = 0.65 * unc_acc + 0.35 * cw_recall
    else:  # PCC
        score = (
            0.55 * (1.0 if coh_ok else 0.0)
            + 0.35 * cw_recall
            + 0.10 * (0.0 if empty_low_violation else 1.0)
        )

    if abstained:
        score *= 0.15

    # Build strictly anonymized stage-focused feedback (zero gene names, zero pathways!)
    parts = [
        f"{inst.anon_id} (coherent cluster, {len(inst.gold_genes)} genes, gold_confidence={inst.gold_coherence}): "
        f"pred_confidence={conf!r}, listed={n_listed}/{n_bundle}, cw_recall={cat_ok}/{len(inst.gold_genes)} ({cw_recall:.2f})."
    ]
    if abstained:
        parts.append("CRITICAL ERROR: falsely abstained on a coherent cluster.")
    if empty_low_violation:
        parts.append("CRITICAL ERROR: named a Low-confidence pathway but left gene lists empty.")
    if stage in ("CAT", "GCR"):
        if cat_conf:
            parts.append(
                "Category confusion (gold->pred): "
                + ", ".join(f"{k}:{v}" for k, v in cat_conf.most_common())
            )
        if anon_cat_notes:
            parts.append("Anonymized misses: " + "; ".join(anon_cat_notes))
    elif stage == "NPR":
        parts.append(f"Novel-role subclass: {nov_ok}/{nov_tot} ({nov_acc:.2f}).")
        if nov_conf:
            parts.append(
                "Novel-subclass confusion (gold->pred): "
                + ", ".join(f"{k}:{v}" for k, v in nov_conf.most_common())
            )
        if cat_conf:
            parts.append(
                "Category regressions (gold->pred): "
                + ", ".join(f"{k}:{v}" for k, v in cat_conf.most_common())
            )
    elif stage == "UPR":
        parts.append(f"Uncharacterized subclass: {unc_ok}/{unc_tot} ({unc_acc:.2f}).")
        if unc_conf:
            parts.append(
                "Unchar-subclass confusion (gold->pred): "
                + ", ".join(f"{k}:{v}" for k, v in unc_conf.most_common())
            )
        if anon_unc_notes:
            parts.append("Anonymized unchar misses: " + "; ".join(anon_unc_notes))
        if cat_conf:
            parts.append(
                "Category regressions (gold->pred): "
                + ", ".join(f"{k}:{v}" for k, v in cat_conf.most_common())
            )
    else:  # PCC
        if not coh_ok:
            est_frac = sum(1 for gc, _ in inst.gold_genes.values() if gc == "ESTABLISHED") / n_g
            parts.append(
                f"Coherence mismatch: predicted {conf!r}, gold={inst.gold_coherence!r} "
                f"(approx {est_frac:.0%} established core + related novel-role members)."
            )
        if cat_conf:
            parts.append(
                "Category regressions (gold->pred): "
                + ", ".join(f"{k}:{v}" for k, v in cat_conf.most_common())
            )

    return {
        "score": round(score, 4),
        "parse_ok": True,
        "cat_ok": cat_ok,
        "cat_n": len(inst.gold_genes),
        "cat_acc": round(cw_recall, 4),
        "nov_ok": nov_ok,
        "nov_tot": nov_tot,
        "unc_ok": unc_ok,
        "unc_tot": unc_tot,
        "coherence_ok": coh_ok,
        "abstain_pass": False,
        "confidence": conf,
        "dominant_process": dom,
        "cat_map": cat_map,
        "sub_map": sub_map,
        "anon_feedback": " | ".join(parts),
    }


class StageGEPAAdapter:
    """Native GEPA adapter optimizing ONE locked stage component at a time."""

    propose_new_texts = None

    def __init__(
        self,
        *,
        stage: str,
        fixed_components: dict[str, str],
        train_genes: set[str],
        task_model: str = "claude-sonnet-5",
        max_workers: int = 4,
    ):
        import anthropic

        self.stage = stage
        self.fixed_components = dict(fixed_components)
        self.train_genes = train_genes
        self.task_model = task_model
        self.max_workers = max_workers
        self._client = anthropic.Anthropic()
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.n_calls = 0
        self.rejected_candidates: list[dict[str, str]] = []

    def _full_overrides(self, candidate: dict[str, str]) -> dict[str, str]:
        ov = dict(self.fixed_components)
        ov.update(candidate)
        return ov

    def run_one(
        self, inst: ClusterInst, full_overrides: dict[str, str], stage: str | None = None
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        sys_prompt = make_cluster_analysis_system_prompt(
            screen_name=inst.screen,
            screen_context_path=inst.context_path,
            mode="standard",
            mcp=False,
            component_overrides=full_overrides,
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
                    return None, {
                        "score": 0.0,
                        "parse_ok": False,
                        "anon_feedback": f"API error: {e}",
                    }
                time.sleep(2.0 * (attempt + 1))
        parsed = parse_mozzarellm_json(raw_text)
        res = score_cluster_for_stage(inst, parsed, stage or self.stage)
        return parsed, res

    def evaluate(
        self,
        batch: list[ClusterInst],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> Any:
        import gepa

        cand_text = candidate.get(self.stage, "")
        ok, reason = validate_candidate_text(cand_text, self.train_genes)
        if not ok:
            self.rejected_candidates.append(
                {"stage": self.stage, "reason": reason, "excerpt": cand_text[:200]}
            )
            msg = (
                f"CANDIDATE REJECTED by domain-generality guard: {reason}. "
                f"Rewrite {self.stage} using concise, pathway-agnostic rules with ZERO gene symbols or pathway names."
            )
            outputs = [None] * len(batch)
            scores = [0.0] * len(batch)
            trajs = (
                [
                    {"inst": inst, "res": {"score": 0.0, "confidence": "", "anon_feedback": msg}}
                    for inst in batch
                ]
                if capture_traces
                else None
            )
            return gepa.EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajs)

        full_ov = self._full_overrides(candidate)
        outputs, scores, trajectories = [], [], []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(self.max_workers, max(1, len(batch)))
        ) as ex:
            futs = [ex.submit(self.run_one, inst, full_ov) for inst in batch]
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
        eval_batch: Any,
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        ds: dict[str, list[dict[str, Any]]] = {c: [] for c in components_to_update}
        for tr in eval_batch.trajectories or []:
            inst: ClusterInst = tr["inst"]
            res: dict[str, Any] = tr["res"]
            # Strictly anonymized inputs & outputs (no screen name, no cluster ID, no pathway string!)
            base_in = {
                "cluster": inst.anon_id,
                "cluster_type": "coherent_cluster"
                if inst.role == "scored"
                else "incoherent_or_control_cluster",
                "n_genes": len(inst.bundle_genes),
            }
            base_out = {
                "pathway_confidence": res.get("confidence", ""),
                "abstained": ("no coherent" in str(res.get("dominant_process", "")).lower()),
                "stage_score": res.get("score", 0.0),
            }
            for comp in components_to_update:
                ds[comp].append(
                    {
                        "Inputs": base_in,
                        "Generated Outputs": base_out,
                        "Feedback": res["anon_feedback"],
                    }
                )
        return ds


def make_reflection_lm(model: str = "claude-opus-5-5"):
    import anthropic

    client = anthropic.Anthropic()

    def _call(prompt: str) -> str:
        resp = client.messages.create(
            model=model,
            max_tokens=3000,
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
        coh_tot += 1
        if modal_conf.lower() == c.gold_coherence.lower():
            coh_ok += 1

        if c.role == "abstain":
            abs_tot += 1
            passes = sum(1 for r in runs if r.get("abstain_pass"))
            if passes >= (replicates // 2 + 1):
                abs_ok += 1
            per_cluster[f"{c.screen}/{c.cluster_id}"] = {
                "role": "abstain",
                "abstain_passes": f"{passes}/{replicates}",
                "modal_conf": modal_conf,
                "gold_conf": c.gold_coherence,
            }
            continue

        c_cat_ok = c_nov_ok = c_nov_tot = c_unc_ok = c_unc_tot = 0
        for g, (gc, gs) in c.gold_genes.items():
            preds = [r.get("cat_map", {}).get(g, "MISSING") for r in runs if r.get("parse_ok")]
            modal_cat = Counter(preds).most_common(1)[0][0] if preds else "MISSING"
            cat_n += 1
            if modal_cat == gc:
                cat_ok += 1
                c_cat_ok += 1
            if gc == "NOVEL_ROLE" and gs and modal_cat == "NOVEL_ROLE":
                subs = [
                    r.get("sub_map", {}).get(g, "")
                    for r in runs
                    if r.get("cat_map", {}).get(g) == "NOVEL_ROLE"
                ]
                modal_sub = Counter(subs).most_common(1)[0][0] if subs else ""
                nov_tot += 1
                c_nov_tot += 1
                if modal_sub == gs:
                    nov_ok += 1
                    c_nov_ok += 1
            if gc == "UNCHARACTERIZED" and gs and modal_cat == "UNCHARACTERIZED":
                subs = [
                    r.get("sub_map", {}).get(g, "")
                    for r in runs
                    if r.get("cat_map", {}).get(g) == "UNCHARACTERIZED"
                ]
                modal_sub = Counter(subs).most_common(1)[0][0] if subs else ""
                unc_tot += 1
                c_unc_tot += 1
                if modal_sub == gs:
                    unc_ok += 1
                    c_unc_ok += 1

        per_cluster[f"{c.screen}/{c.cluster_id}"] = {
            "role": "scored",
            "cat": f"{c_cat_ok}/{len(c.gold_genes)}",
            "nov_sub": f"{c_nov_ok}/{c_nov_tot}",
            "unc_sub": f"{c_unc_ok}/{c_unc_tot}",
            "modal_conf": modal_conf,
            "gold_conf": c.gold_coherence,
        }

    return {
        "category_frac": f"{cat_ok}/{cat_n}",
        "category_acc": round(cat_ok / max(1, cat_n), 4),
        "novel_subclass_frac": f"{nov_ok}/{nov_tot}",
        "novel_subclass_acc": round(nov_ok / max(1, nov_tot), 4),
        "unchar_subclass_frac": f"{unc_ok}/{unc_tot}",
        "unchar_subclass_acc": round(unc_ok / max(1, unc_tot), 4),
        "coherence_frac": f"{coh_ok}/{coh_tot}",
        "abstain_frac": f"{abs_ok}/{abs_tot}",
        "per_cluster": per_cluster,
    }


def eval_splits(
    adapter: StageGEPAAdapter,
    full_overrides: dict[str, str],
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
        futs = [(c, ex.submit(adapter.run_one, c, full_overrides, "PCC")) for c, _ in work]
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
        f"  [eval {label}] FULL cat={f['category_frac']} ({f['category_acc']:.4f}) "
        f"nov={f['novel_subclass_frac']} unc={f['unchar_subclass_frac']} "
        f"coh={f['coherence_frac']} abs={f['abstain_frac']} | "
        f"HELDOUT cat={v['category_frac']} ({v['category_acc']:.4f}) "
        f"nov={v['novel_subclass_frac']} unc={v['unchar_subclass_frac']} "
        f"coh={v['coherence_frac']} abs={v['abstain_frac']} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return out


def score_stage_candidate_replicated(
    adapter: StageGEPAAdapter,
    full_overrides: dict[str, str],
    train_clusters: list[ClusterInst],
    stage: str,
    replicates: int = 2,
) -> dict[str, Any]:
    """Evaluate a stage candidate over N replicates on the 4 train clusters for lock gating."""
    all_runs: dict[tuple[str, str], list[dict[str, Any]]] = {
        (c.screen, c.cluster_id): [] for c in train_clusters
    }
    scores_all: list[float] = []
    work = [(c, r) for r in range(replicates) for c in train_clusters]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [(c, ex.submit(adapter.run_one, c, full_overrides, stage)) for c, _ in work]
        for c, fut in futs:
            _, res = fut.result()
            all_runs[(c.screen, c.cluster_id)].append(res)
            scores_all.append(float(res["score"]))
    agg = _aggregate_cluster_runs(train_clusters, all_runs, replicates)
    agg["mean_stage_score"] = round(float(np.mean(scores_all)), 4)
    return agg


def run_out_of_benchmark_new_screens(
    task_model: str,
    candidates: dict[str, dict[str, str]],
    paper_build: Path,
    affinage_db: Path,
    n_per_screen: int = 4,
) -> dict[str, Any]:
    """Same 16 unseen clusters (4/screen across damavand, kazbek, matterhorn, jannu) with 24k streaming."""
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
                    "paper_dom": str(row.get("dominant_process", "")),
                }
            )

    import anthropic

    client = anthropic.Anthropic()

    def _run_unseen(cand_ov: dict[str, str], item: dict[str, Any]) -> dict[str, Any]:
        sys_prompt = make_cluster_analysis_system_prompt(
            screen_name=item["screen"],
            screen_context=item["screen_context"],
            override_screen_context=(item["screen_context"] is None),
            mode="standard",
            mcp=False,
            component_overrides=cand_ov,
        )
        lines = [
            f"Analyze gene cluster {item['cluster_id']} from screen {item['screen']} ({len(item['genes'])} genes):",
            "",
        ]
        for g in item["genes"]:
            ann = aff_map.get(g, "")
            lines.append(f"- {g}: {ann[:900] if ann else '(no functional annotation)'}")
        user_p = "\n".join(lines)
        raw_text = ""
        for attempt in range(3):
            try:
                chunks: list[str] = []
                with client.messages.stream(
                    model=task_model,
                    max_tokens=24000,
                    system=sys_prompt,
                    messages=[{"role": "user", "content": user_p}],
                ) as stream:
                    for txt in stream.text_stream:
                        chunks.append(txt)
                raw_text = "".join(chunks)
                break
            except Exception:
                if attempt == 2:
                    return {"parse_ok": False}
                time.sleep(2.0 * (attempt + 1))
        parsed = parse_mozzarellm_json(raw_text)
        if not parsed:
            return {"parse_ok": False}
        conf = str(parsed.get("pathway_confidence", "")).strip()
        dom = str(parsed.get("dominant_process", "")).strip()
        cat_map, _ = extract_gene_calls(parsed)
        is_no_path = "no coherent" in dom.lower()
        return {
            "parse_ok": True,
            "confidence": conf,
            "dominant_process": dom,
            "n_listed": len(cat_map),
            "n_genes": len(item["genes"]),
            "coverage": round(len(cat_map) / max(1, len(item["genes"])), 3),
            "is_no_pathway": is_no_path,
            "empty_low_violation": (conf.lower() == "low" and not is_no_path and len(cat_map) == 0),
            "agrees_paper_conf": (conf.lower() == item["paper_conf"].lower()),
        }

    results: dict[str, Any] = {"n_clusters": len(selected), "arms": {}}
    for arm_name, ov in candidates.items():
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            rows = list(ex.map(lambda it, ov=ov: _run_unseen(ov, it), selected))
        tiers = Counter(r.get("confidence", "FAIL") for r in rows)
        no_path = sum(1 for r in rows if r.get("is_no_pathway"))
        empty_low = sum(1 for r in rows if r.get("empty_low_violation"))
        agree = sum(1 for r in rows if r.get("agrees_paper_conf"))
        covs = [r["coverage"] for r in rows if r.get("parse_ok") and not r.get("is_no_pathway")]
        results["arms"][arm_name] = {
            "tiers": dict(tiers),
            "no_pathway_count": no_path,
            "empty_low_named_violations": empty_low,
            "mean_gene_coverage_on_named": round(float(np.mean(covs)), 4) if covs else 0.0,
            "agreement_with_paper_conf": f"{agree}/{len(rows)}",
            "parse_failures": sum(1 for r in rows if not r.get("parse_ok")),
        }
        print(
            f"  [new-screens {arm_name}] tiers={dict(tiers)} no_path={no_path} "
            f"empty_low={empty_low} cov={results['arms'][arm_name]['mean_gene_coverage_on_named']} "
            f"agree_paper={agree}/{len(rows)}",
            flush=True,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--task-model", default="claude-sonnet-5")
    ap.add_argument("--reflection-model", default="claude-opus-5-5")
    ap.add_argument("--max-metric-calls", type=int, default=20, help="GEPA budget per stage")
    ap.add_argument("--replicates", type=int, default=3, help="Final eval replicates")
    ap.add_argument(
        "--lock-replicates", type=int, default=2, help="Train lock-gate replicates per stage"
    )
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--paper-build", type=Path, default=DEFAULT_PAPER_BUILD)
    ap.add_argument("--affinage-db", type=Path, default=DEFAULT_AFFINAGE_DB)
    args = ap.parse_args()

    load_env_keys()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_insts, val_insts, train_genes = load_cluster_instances()
    print(
        f"Loaded {len(train_insts)} train clusters + {len(val_insts)} strictly held-out val clusters "
        f"({len(train_genes)} guarded train gene symbols)",
        flush=True,
    )

    refl_lm = make_reflection_lm(args.reflection_model)
    w0_blank = dict.fromkeys(STAGES, "")
    shipped = {k: COMPONENTS[k] for k in STAGES}

    prompt_path = args.out_dir / "stage_gepa_walkup_prompt.json"
    log_path = args.out_dir / "stage_walkup_log.json"

    if args.eval_only and prompt_path.exists():
        locked = json.loads(prompt_path.read_text())
        stage_log = json.loads(log_path.read_text()) if log_path.exists() else []
    else:
        import gepa

        locked = dict.fromkeys(STAGES, "")
        stage_log = []

        for stage in STAGES:
            print(f"\n==================== STAGE: {stage} ====================", flush=True)
            adapter = StageGEPAAdapter(
                stage=stage,
                fixed_components=locked,
                train_genes=train_genes,
                task_model=args.task_model,
                max_workers=4,
            )
            gepa_res = gepa.optimize(
                seed_candidate={stage: ""},
                trainset=train_insts,
                valset=train_insts,  # val_insts stays 100% strictly held out!
                adapter=adapter,
                reflection_lm=refl_lm,
                reflection_prompt_template=build_reflection_prompt_template(stage),
                reflection_minibatch_size=2,
                max_metric_calls=args.max_metric_calls,
                candidate_selection_strategy="pareto",
                acceptance_criterion="strict_improvement",
                seed=20261209,
                run_dir=str(args.out_dir / f"stage_{stage}"),
            )

            # Gather top distinct valid non-empty candidates alongside empty/prior
            ranked_idx = sorted(
                range(len(gepa_res.candidates)),
                key=lambda i: gepa_res.val_aggregate_scores[i],
                reverse=True,
            )
            candidates_to_gate: list[tuple[str, str]] = [("prior_empty", "")]
            seen_texts = {""}
            for i in ranked_idx:
                txt = str(gepa_res.candidates[i].get(stage, "")).strip()
                if txt in seen_texts:
                    continue
                ok, _ = validate_candidate_text(txt, train_genes)
                if ok:
                    candidates_to_gate.append((f"gepa_cand_{i}", txt))
                    seen_texts.add(txt)
                if len(candidates_to_gate) >= 3:  # prior + top 2 distinct valid GEPA proposals
                    break

            print(
                f"  [Stage {stage}] Lock gate ({args.lock_replicates} reps on train) over "
                f"{len(candidates_to_gate)} candidate(s); rejected_by_guard={len(adapter.rejected_candidates)}",
                flush=True,
            )
            gate_results = []
            for cname, ctxt in candidates_to_gate:
                ov = {**locked, stage: ctxt}
                g = score_stage_candidate_replicated(
                    adapter, ov, train_insts, stage=stage, replicates=args.lock_replicates
                )
                gate_results.append({"name": cname, "text": ctxt, "metrics": g})
                print(
                    f"    {cname:14s}: stage_score={g['mean_stage_score']:.4f} "
                    f"cat={g['category_frac']} nov={g['novel_subclass_frac']} "
                    f"unc={g['unchar_subclass_frac']} coh={g['coherence_frac']} abs={g['abstain_frac']}",
                    flush=True,
                )

            # Pick winner: must beat prior_empty on mean_stage_score (by >= 0.005) without
            # dropping train category accuracy by > 0.03 or regressing abstain below prior
            prior_m = gate_results[0]["metrics"]
            prior_abs = int(prior_m["abstain_frac"].split("/")[0])
            chosen = gate_results[0]
            for gr in gate_results[1:]:
                m = gr["metrics"]
                cand_abs = int(m["abstain_frac"].split("/")[0])
                no_cat_reg = m["category_acc"] >= (prior_m["category_acc"] - 0.03)
                no_abs_reg = cand_abs >= prior_abs
                if (
                    no_cat_reg
                    and no_abs_reg
                    and m["mean_stage_score"] > chosen["metrics"]["mean_stage_score"] + 0.005
                ):
                    chosen = gr

            locked[stage] = chosen["text"]
            stage_entry = {
                "stage": stage,
                "selected": chosen["name"],
                "selected_chars": len(chosen["text"]),
                "rejected_by_guard": adapter.rejected_candidates,
                "gate_results": [
                    {"name": r["name"], "chars": len(r["text"]), "metrics": r["metrics"]}
                    for r in gate_results
                ],
                "task_calls": adapter.n_calls,
            }
            stage_log.append(stage_entry)
            prompt_path.write_text(json.dumps(locked, indent=2))
            log_path.write_text(json.dumps(stage_log, indent=2))
            print(
                f"  ==> LOCKED {stage} = {chosen['name']} ({len(chosen['text'])} chars, "
                f"stage_score={chosen['metrics']['mean_stage_score']:.4f})",
                flush=True,
            )

    # Final apples-to-apples 3-replicate evaluation on Train, Strictly Held-Out Val, and Full 103g
    eval_adapter = StageGEPAAdapter(
        stage="PCC",
        fixed_components=w0_blank,
        train_genes=train_genes,
        task_model=args.task_model,
        max_workers=4,
    )
    arms = {
        "W0_blank": w0_blank,
        "stage_gepa_walkup": locked,
        "shipped_walkup": shipped,
    }
    print(f"\n=== Final {args.replicates}-Replicate Head-to-Head Evaluation ===", flush=True)
    eval_table = {}
    for name, ov in arms.items():
        eval_table[name] = eval_splits(
            eval_adapter, ov, train_insts, val_insts, replicates=args.replicates, label=name
        )

    new_screens: dict[str, Any] = {"n_clusters": 0, "arms": {}}
    if (
        args.paper_build
        and args.affinage_db
        and args.paper_build.exists()
        and args.affinage_db.exists()
    ):
        print(
            "\n=== Independent Out-of-Benchmark Audit (16 Unseen New-Screen Clusters) ===",
            flush=True,
        )
        new_screens = run_out_of_benchmark_new_screens(
            args.task_model, arms, args.paper_build, args.affinage_db, n_per_screen=4
        )
    else:
        print(
            "\n[skip] Out-of-benchmark new-screen audit (pass --paper-build and --affinage-db to enable)",
            flush=True,
        )

    summary = {
        "task_model": args.task_model,
        "reflection_model": args.reflection_model,
        "stages": stage_log,
        "locked_prompt": locked,
        "benchmark_eval": eval_table,
        "heldout_4_new_screens": new_screens,
    }
    (args.out_dir / "stage_walkup_summary.json").write_text(json.dumps(summary, indent=2))

    md = [
        "# Stage-by-Stage Leakage-Free GEPA Prompt Walkup (`W0 -> CAT -> GCR -> NPR -> UPR -> PCC`)\n",
        "## 1. Stage-by-Stage Lock Trajectory (4 Train Clusters, 2-Replicate Lock Gate)\n",
        "| Stage | Selected | Chars | Rejected by Leak Guard | Train Cat | Train Nov-Sub | Train Unc-Sub | Train Coh | Train Abstain |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for st in stage_log:
        sel = next(g for g in st["gate_results"] if g["name"] == st["selected"])
        m = sel["metrics"]
        md.append(
            f"| `{st['stage']}` | `{st['selected']}` | {st['selected_chars']} | {len(st['rejected_by_guard'])} | "
            f"{m['category_frac']} | {m['novel_subclass_frac']} | {m['unchar_subclass_frac']} | "
            f"{m['coherence_frac']} | {m['abstain_frac']} |"
        )
    md.extend(
        [
            "\n## 2. Strictly Held-Out Validation Fold (`denali/43`, `whitney/6`, `aconcagua_shuffled/17` — NEVER seen by GEPA)\n",
            "| Prompt Build | Category Acc | Novel Subclass | Unchar Subclass | Coherence | Abstain Decoy |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name in ["W0_blank", "stage_gepa_walkup", "shipped_walkup"]:
        r = eval_table[name]["heldout_val_fold"]
        md.append(
            f"| `{name}` | {r['category_acc']:.4f} ({r['category_frac']}) | {r['novel_subclass_frac']} | "
            f"{r['unchar_subclass_frac']} | {r['coherence_frac']} | {r['abstain_frac']} |"
        )
    md.extend(
        [
            "\n## 3. Full 103-Gene Expert Benchmark (All 7 Clusters, 3-Replicate Modal Vote)\n",
            "| Prompt Build | Category Acc | Novel Subclass | Unchar Subclass | Coherence | Abstain Decoys |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name in ["W0_blank", "stage_gepa_walkup", "shipped_walkup"]:
        r = eval_table[name]["full_103g_all7"]
        md.append(
            f"| `{name}` | {r['category_acc']:.4f} ({r['category_frac']}) | {r['novel_subclass_frac']} | "
            f"{r['unchar_subclass_frac']} | {r['coherence_frac']} | {r['abstain_frac']} |"
        )
    if new_screens.get("arms"):
        md.extend(
            [
                "\n## 4. Independent Out-of-Benchmark Audit (16 Unseen Clusters: Damavand, Kazbek, Matterhorn, Jannu)\n",
                "| Prompt Build | Confidence Tiers | No-Pathway | Empty-Low Violations | Mean Gene Coverage | Agree w/ Paper Conf |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for name in ["W0_blank", "stage_gepa_walkup", "shipped_walkup"]:
            r = new_screens["arms"][name]
            md.append(
                f"| `{name}` | `{r['tiers']}` | {r['no_pathway_count']} | {r['empty_low_named_violations']} | "
                f"{r['mean_gene_coverage_on_named']:.3f} | {r['agreement_with_paper_conf']} |"
            )
    (args.out_dir / "STAGE_WALKUP_SUMMARY.md").write_text("\n".join(md) + "\n")
    print(f"\n[DONE] Written -> {args.out_dir / 'STAGE_WALKUP_SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
