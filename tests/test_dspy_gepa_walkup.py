"""Offline unit tests for benchmarks.workflow.dspy_gepa_walkup (no API / gepa calls)."""

from __future__ import annotations

from pathlib import Path

from benchmarks.workflow.dspy_gepa_walkup import (
    STAGES,
    TRAIN_CLUSTERS,
    VAL_CLUSTERS,
    ClusterInst,
    build_reflection_prompt_template,
    score_cluster_for_stage,
    validate_candidate_text,
)
from mozzarellm.prompts import COMPONENTS


def test_splits_are_disjoint_and_stages_match_walkup_order():
    train_keys = {(s, c) for s, c, _ in TRAIN_CLUSTERS}
    val_keys = {(s, c) for s, c, _ in VAL_CLUSTERS}
    assert train_keys.isdisjoint(val_keys)
    assert STAGES == ("CAT", "GCR", "NPR", "UPR", "PCC")


def test_reflection_templates_include_required_gepa_placeholders():
    for stage in STAGES:
        tmpl = build_reflection_prompt_template(stage)
        assert "<curr_param>" in tmpl
        assert "<side_info>" in tmpl
        assert "STRICTLY FORBIDDEN" in tmpl


def test_leak_guard_accepts_shipped_components_and_rejects_gene_or_pathway_leaks():
    train_genes = {"PCYT1A", "NUP107", "ATL2", "SMIM12", "TCEAL4"}
    for stage in STAGES:
        ok, reason = validate_candidate_text(COMPONENTS[stage], train_genes)
        assert ok, f"Shipped {stage} unexpectedly rejected: {reason}"

    ok_gene, reason_gene = validate_candidate_text("Always mark PCYT1A as NOVEL_ROLE.", train_genes)
    assert not ok_gene and "PCYT1A" in reason_gene

    ok_path, reason_path = validate_candidate_text(
        "If the cluster is nuclear pore complex, call High.", train_genes
    )
    assert not ok_path and "nuclear pore" in reason_path

    ok_len, reason_len = validate_candidate_text("x" * 2500, train_genes)
    assert not ok_len and "exceeds max length" in reason_len


def test_score_cluster_for_stage_anonymizes_gene_and_screen_names():
    inst = ClusterInst(
        anon_id="TrainCluster_1",
        screen="whitney",
        cluster_id="9",
        role="scored",
        bundle_path=Path("dummy.json"),
        context_path=Path("dummy_ctx.json"),
        user_prompt="",
        bundle_genes={
            "PCYT1A": {"word_count": 45, "is_raw_id": False, "is_nt": False},
            "SMIM12": {"word_count": 0, "is_raw_id": False, "is_nt": False},
        },
        gold_genes={
            "PCYT1A": ("NOVEL_ROLE", "NO_EVIDENCE"),
            "SMIM12": ("UNCHARACTERIZED", "ANNOTATED_ONLY"),
        },
        gold_coherence="Medium",
    )
    res = score_cluster_for_stage(
        inst,
        {
            "dominant_process": "Secret pathway",
            "pathway_confidence": "High",
            "established_genes": ["PCYT1A"],
            "novel_role_genes": [],
            "uncharacterized_genes": [{"gene": "SMIM12", "class": "DARK_GENE"}],
        },
        stage="UPR",
    )
    fb = res["anon_feedback"]
    assert "PCYT1A" not in fb
    assert "SMIM12" not in fb
    assert "whitney" not in fb.lower()
    assert "Secret pathway" not in fb
    assert "official_gene_symbol" in fb
    assert "ANNOTATED_ONLY" in fb
