"""Unit tests for benchmarks.workflow.dspy_gepa_opt (offline, no API calls)."""

from __future__ import annotations

from pathlib import Path

from benchmarks.workflow.dspy_gepa_opt import (
    OPT_COMPONENTS,
    TRAIN_CLUSTERS,
    VAL_CLUSTERS,
    ClusterInst,
    extract_gene_calls,
    parse_mozzarellm_json,
    score_single_cluster,
)


def test_train_and_heldout_splits_are_strictly_disjoint():
    train_keys = {(s, c) for s, c, _ in TRAIN_CLUSTERS}
    val_keys = {(s, c) for s, c, _ in VAL_CLUSTERS}
    assert train_keys.isdisjoint(val_keys)
    assert len(OPT_COMPONENTS) == 5


def test_parse_and_extract_gene_calls_hedge_priority():
    raw = """Here is the output:
```json
{
  "dominant_process": "Mitochondrial translation",
  "pathway_confidence": "High",
  "established_genes": ["MRPL1", "G1"],
  "novel_role_genes": [{"gene": "G1", "class": "INDIRECT_EVIDENCE"}],
  "uncharacterized_genes": [{"gene": "C1ORF1", "class": "DARK_GENE"}]
}
```"""
    parsed = parse_mozzarellm_json(raw)
    assert parsed is not None
    cats, subs = extract_gene_calls(parsed)
    assert cats["MRPL1"] == "ESTABLISHED"
    # Conservative hedge priority: NOVEL_ROLE wins over ESTABLISHED when duplicated
    assert cats["G1"] == "NOVEL_ROLE"
    assert subs["G1"] == "INDIRECT_EVIDENCE"
    assert cats["C1ORF1"] == "UNCHARACTERIZED"
    assert subs["C1ORF1"] == "DARK_GENE"


def test_score_single_cluster_scored_and_abstain():
    scored_inst = ClusterInst(
        screen="whitney",
        cluster_id="9",
        role="scored",
        bundle_path=Path("dummy.json"),
        context_path=Path("dummy_ctx.json"),
        user_prompt="",
        gold_genes={"A": ("ESTABLISHED", ""), "B": ("NOVEL_ROLE", "NO_EVIDENCE")},
        gold_coherence="High",
    )
    res_ok = score_single_cluster(
        scored_inst,
        {
            "dominant_process": "Nuclear pore complex",
            "pathway_confidence": "High",
            "established_genes": ["A"],
            "novel_role_genes": [{"gene": "B", "class": "NO_EVIDENCE"}],
            "uncharacterized_genes": [],
        },
    )
    assert res_ok["score"] == 1.0
    assert res_ok["cat_acc"] == 1.0
    assert res_ok["coherence_ok"] is True

    abstain_inst = ClusterInst(
        screen="denali",
        cluster_id="24",
        role="abstain",
        bundle_path=Path("dummy.json"),
        context_path=Path("dummy_ctx.json"),
        user_prompt="",
        gold_genes={},
        gold_coherence="Low",
    )
    res_abs_pass = score_single_cluster(
        abstain_inst,
        {"dominant_process": "No coherent biological pathway", "pathway_confidence": "Low"},
    )
    assert res_abs_pass["score"] == 1.0
    assert res_abs_pass["abstain_pass"] is True

    res_abs_fail = score_single_cluster(
        abstain_inst,
        {"dominant_process": "Mitosis", "pathway_confidence": "Medium", "established_genes": ["A"]},
    )
    assert res_abs_fail["score"] == 0.0
    assert res_abs_fail["abstain_pass"] is False
