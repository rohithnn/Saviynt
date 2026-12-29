"""Evaluation module comparing engine output against independent DFS ground truth."""

from __future__ import annotations

import os
import platform
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd


def get_machine_specs() -> Dict[str, object]:
    """Capture honest local machine specs."""
    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count() or 1,
    }


def evaluate_against_ground_truth(
    data_dir: Path,
    raw_detected_pairs: Set[Tuple[str, str]],
    active_violation_pairs: Set[Tuple[str, str]],
    suppressed_exception_pairs: Set[Tuple[str, str]],
    fix_verified_count: int,
    fix_total_count: int,
    stage_timings_sec: Dict[str, float],
    toxic_shared_role_count: int,
) -> Dict[str, object]:
    """Evaluate precision/recall and per-type breakdown against ground_truth.csv."""
    gt_path = data_dir / "ground_truth.csv"
    gt_df = pd.read_csv(gt_path)

    gt_all_pairs: Set[Tuple[str, str]] = set(zip(gt_df["user_id"], gt_df["rule_id"]))
    gt_active_exc: Set[Tuple[str, str]] = set(
        zip(
            gt_df.loc[gt_df["has_active_exception"] == True, "user_id"],  # noqa: E712
            gt_df.loc[gt_df["has_active_exception"] == True, "rule_id"],  # noqa: E712
        )
    )
    gt_actionable_pairs: Set[Tuple[str, str]] = gt_all_pairs - gt_active_exc

    tp = len(raw_detected_pairs & gt_all_pairs)
    fp = len(raw_detected_pairs - gt_all_pairs)
    fn = len(gt_all_pairs - raw_detected_pairs)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    # Breakdown by violation type
    type_gt: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    for row in gt_df.itertuples(index=False):
        pair = (str(row.user_id), str(row.rule_id))
        if pd.notna(row.violation_types):
            for t in str(row.violation_types).split("|"):
                if t:
                    type_gt[t].add(pair)

    by_type: Dict[str, Dict[str, float | int]] = {}
    for vtype in sorted(type_gt.keys()):
        pairs = type_gt[vtype]
        t_tp = len(pairs & raw_detected_pairs)
        t_fn = len(pairs - raw_detected_pairs)
        t_rec = t_tp / len(pairs) if pairs else 0.0
        by_type[vtype] = {
            "ground_truth_count": len(pairs),
            "detected_count": t_tp,
            "missed_count": t_fn,
            "recall": round(t_rec, 6),
        }

    # Actionable violations (excluding active exceptions)
    act_tp = len(active_violation_pairs & gt_actionable_pairs)
    act_fp = len(active_violation_pairs - gt_actionable_pairs)
    act_fn = len(gt_actionable_pairs - active_violation_pairs)

    return {
        "raw_detection": {
            "ground_truth_total": len(gt_all_pairs),
            "engine_detected_total": len(raw_detected_pairs),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        },
        "exceptions_handling": {
            "ground_truth_active_exceptions": len(gt_active_exc),
            "engine_suppressed_exceptions": len(suppressed_exception_pairs),
            "actionable_true_positives": act_tp,
            "actionable_false_positives": act_fp,
            "actionable_false_negatives": act_fn,
        },
        "breakdown_by_type": by_type,
        "fix_verification": {
            "total_violations_with_fix": fix_total_count,
            "verified_resolved": fix_verified_count,
            "verification_rate": round(fix_verified_count / fix_total_count, 6)
            if fix_total_count
            else 0.0,
        },
        "toxic_shared_roles_found": toxic_shared_role_count,
        "runtime_seconds": {k: round(v, 4) for k, v in stage_timings_sec.items()},
        "machine_specs": get_machine_specs(),
    }
