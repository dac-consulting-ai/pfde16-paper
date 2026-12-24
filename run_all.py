"""
Single entry-point script reproducing all finite verification checks for:
  "Simultaneous Signed Assignments in a Four-Valued Modal Logic:
   Reduction, Countermodel Size, and Complexity"

Author: Thomas Santori (dac. consulting)
License: MIT
Usage:
  python -B run_all.py           # Run all checks & regenerate results/all_results.json
  python -B run_all.py --verify  # Recompute in a temp dir and verify canonical JSON equality
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pfvel_verifier import check, run_all_modal_checks


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce or verify all P-FVEL finite checks.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Write to a temp file and verify canonical JSON equality (sort_keys=True, allow_nan=False) with results/all_results.json.",
    )
    args = parser.parse_args()

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / "all_results.json"

    print("Running P-FVEL verification suite (Suites A/B/C, DAG, normal form, Prop 1-3, Thm 2-3, random 4-world)...")
    full = run_all_modal_checks()

    # Hard verification gates (active even under python -O)
    check(full["total_failures"] == 0, f"Unexpected failures: {full['total_failures']}")
    check(full["section_4_suites_AB"]["combined_targeted_signed_checks"] == 245760, "Suites A+B count mismatch")
    check(full["section_4_suite_C_independent_2agent"]["signed_checks"] == 786432, "Suite C count mismatch")
    check(full["section_4_suite_C_independent_2agent"]["mutation_wrong_outer_rneg_failures_on_SDp"] == 45056, "Suite C mutation count mismatch")
    check(full["section_4_normal_form_and_dag"]["one_action_normal_form"]["total_signed_checks"] == 2048, "Normal-form count mismatch")
    check(full["section_4_normal_form_and_dag"]["one_action_normal_form"]["instances"]["swap_signs"]["sequential_mutation_divergences"] == 224, "swap_signs mutation mismatch")
    check(full["section_4_normal_form_and_dag"]["dag_translation"]["duplication_formula_k12_distinct_subformulas"] == 13, "DAG k=12 distinct count mismatch")
    check(full["proposition_1_static_linear_countermodels"]["invalid_static_consequences_tested"] == 500, "Prop 1 count mismatch")
    check(full["theorem_2_single_agent_exponential_lower_bound"]["max_worlds_verified"] == 2047, "Thm 2 2047-world witness mismatch")
    check(full["theorem_2_single_agent_exponential_lower_bound"]["exhaustive_small_frame_search_full_space"]["total_below_bound_configurations_checked"] == 2101312, "Thm 2 full-space count mismatch")
    check(full["theorem_2_single_agent_exponential_lower_bound"]["exhaustive_small_frame_search_monotone_reduced"]["total_below_bound_configurations_checked"] == 33040, "Thm 2 monotone count mismatch")
    check(full["proposition_2_positive_only_multi_agent_lower_bound"]["max_worlds_verified"] == 2303, "Prop 2 2303-world witness mismatch")
    check(full["theorem_3_pspace_qbf_reduction"]["qbfs_tested"] == 1200 and full["theorem_3_pspace_qbf_reduction"]["disagreements"] == 0, "Thm 3 PSPACE QBF check failed")
    check(full["proposition_3_finite_frame_monotone_iteration"]["exact_2mn_chain_witness_pairs_verified"] == 20, "Prop 3 2mn count mismatch")

    serialized = json.dumps(full, indent=2, allow_nan=False) + "\n"

    if args.verify:
        check(out_file.exists(), f"Expected baseline JSON not found: {out_file}")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / "verify_results.json"
            tmp_path.write_text(serialized, encoding="utf-8")
            recomputed = json.loads(tmp_path.read_text(encoding="utf-8"))
        committed = json.loads(out_file.read_text(encoding="utf-8"))
        canon_recomputed = json.dumps(recomputed, sort_keys=True, allow_nan=False)
        canon_committed = json.dumps(committed, sort_keys=True, allow_nan=False)
        if recomputed != committed or canon_recomputed != canon_committed:
            raise RuntimeError("VERIFICATION FAILED: recomputed canonical JSON differs from results/all_results.json")
        print(f"VERIFY OK (v1.0.0): recomputed canonical JSON matches {out_file} identically.")
    else:
        out_file.write_text(serialized, encoding="utf-8")
        print(f"Done (v1.0.0). Full reproducible results saved to: {out_file}")

    print(json.dumps({
        "schema_version": full["schema_version"],
        "targeted_AB_signed_checks": full["section_4_suites_AB"]["combined_targeted_signed_checks"],
        "suite_C_signed_checks": full["section_4_suite_C_independent_2agent"]["signed_checks"],
        "normal_form_signed_checks": full["section_4_normal_form_and_dag"]["one_action_normal_form"]["total_signed_checks"],
        "dag_k12_tree_vs_distinct": [
            full["section_4_normal_form_and_dag"]["dag_translation"]["duplication_formula_k12_tree_nodes"],
            full["section_4_normal_form_and_dag"]["dag_translation"]["duplication_formula_k12_distinct_subformulas"],
        ],
        "prop1_static_linear_cases": full["proposition_1_static_linear_countermodels"]["invalid_static_consequences_tested"],
        "thm2_max_worlds_and_full_small_space": [
            full["theorem_2_single_agent_exponential_lower_bound"]["max_worlds_verified"],
            full["theorem_2_single_agent_exponential_lower_bound"]["exhaustive_small_frame_search_full_space"]["total_below_bound_configurations_checked"],
        ],
        "prop2_max_worlds": full["proposition_2_positive_only_multi_agent_lower_bound"]["max_worlds_verified"],
        "thm3_pspace_qbfs_true_false_disagree": [
            full["theorem_3_pspace_qbf_reduction"]["true_qbfs"],
            full["theorem_3_pspace_qbf_reduction"]["false_qbfs"],
            full["theorem_3_pspace_qbf_reduction"]["disagreements"],
        ],
        "total_failures": full["total_failures"],
    }, indent=2))


if __name__ == "__main__":
    main()
