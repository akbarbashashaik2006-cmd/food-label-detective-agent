"""
Evaluation test suite for Food Label Detective Agent.

Evaluates flag recall, risk level accuracy, allergen detection rate,
and contradiction detection rate against tests/eval_set.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.main import FoodLabelAgent


def load_eval_set() -> list[dict]:
    eval_file = PROJECT_ROOT / "tests" / "eval_set.json"
    with open(eval_file, "r", encoding="utf-8") as fh:
        return json.load(fh)


def run_evaluation(model: str = "llama3.1:8b") -> dict:
    eval_set = load_eval_set()
    agent = FoodLabelAgent(model=model)

    results = []
    correct_risk_count = 0
    flag_recalls = []
    allergen_recalls = []
    contradiction_hits = 0
    total_contradiction_cases = 0

    print(f"\n[EVAL] Running Agent Evaluation Suite ({len(eval_set)} products)...")
    print("=" * 70)

    for case in eval_set:
        barcode = case.get("barcode", "")
        name = case.get("name", "")
        expected_flags = set(case.get("expected_flags", []))
        expected_risk = case.get("expected_risk", "unknown")
        expected_allergens = set(case.get("expected_allergens", []))
        expected_contradictions = case.get("expected_contradictions", [])

        # Run pipeline
        pipeline_res = agent.analyze(barcode=barcode, name=name)
        ans = pipeline_res.analysis

        detected_flags = set(ans.flags) if ans else set()
        detected_risk = ans.risk_level if ans else "unknown"
        detected_allergens = (
            set(pipeline_res.product.allergens)
            if pipeline_res.product
            else set()
        )
        detected_contradictions = ans.contradictions if ans else []

        # Risk accuracy
        is_risk_correct = detected_risk == expected_risk
        if is_risk_correct:
            correct_risk_count += 1

        # Flag recall
        if expected_flags:
            flag_intersection = expected_flags.intersection(detected_flags)
            flag_recall = len(flag_intersection) / len(expected_flags)
        else:
            flag_recall = 1.0 if not detected_flags else 0.8
        flag_recalls.append(flag_recall)

        # Allergen recall
        if expected_allergens:
            allergen_intersection = expected_allergens.intersection(
                detected_allergens
            )
            allergen_recall = len(allergen_intersection) / len(
                expected_allergens
            )
        else:
            allergen_recall = 1.0
        allergen_recalls.append(allergen_recall)

        # Contradictions
        if expected_contradictions:
            total_contradiction_cases += 1
            if detected_contradictions:
                contradiction_hits += 1

        status_icon = "[OK]" if is_risk_correct else "[WARN]"
        print(
            f"{status_icon} [{name[:28]:<28}] Exp Risk: {expected_risk:<6} | Det Risk: {detected_risk:<6} | Flag Recall: {int(flag_recall*100)}%"
        )

        results.append(
            {
                "name": name,
                "barcode": barcode,
                "expected_risk": expected_risk,
                "detected_risk": detected_risk,
                "risk_match": is_risk_correct,
                "flag_recall": flag_recall,
                "allergen_recall": allergen_recall,
            }
        )

    agent.close()

    total_cases = len(eval_set)
    metrics = {
        "total_test_cases": total_cases,
        "risk_accuracy": round(correct_risk_count / total_cases, 3),
        "mean_flag_recall": round(sum(flag_recalls) / len(flag_recalls), 3),
        "mean_allergen_recall": round(
            sum(allergen_recalls) / len(allergen_recalls), 3
        ),
        "contradiction_hit_rate": (
            round(contradiction_hits / total_contradiction_cases, 3)
            if total_contradiction_cases > 0
            else 1.0
        ),
        "details": results,
    }

    print("=" * 70)
    print("EVALUATION SUMMARY METRICS")
    print(f"- Risk Level Accuracy:      {metrics['risk_accuracy'] * 100:.1f}%")
    print(f"- Mean Flag Recall:         {metrics['mean_flag_recall'] * 100:.1f}%")
    print(f"- Allergen Detection Rate:  {metrics['mean_allergen_recall'] * 100:.1f}%")
    print(f"- Contradiction Hit Rate:   {metrics['contradiction_hit_rate'] * 100:.1f}%")
    print("=" * 70 + "\n")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Food Label Agent Evaluation Suite"
    )
    parser.add_argument("--model", default="llama3.1:8b", help="Ollama model name")
    parser.add_argument(
        "--output", default="eval_results.json", help="Path to save output JSON"
    )
    args = parser.parse_args()

    res = run_evaluation(model=args.model)

    out_path = PROJECT_ROOT / args.output
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"Saved evaluation report to {out_path}")
