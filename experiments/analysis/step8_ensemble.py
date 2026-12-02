"""
step8_ensemble.py - offline ensemble-verification simulation (Step 8)

Reads the frozen dual verdicts (experiments/results/step7_judgments.jsonl,
906 judgements: 606 flagged instances with human audit labels + 300 supported
claims) and simulates ensemble verification strategies WITHOUT any new API
calls. Every number is computed from the frozen inputs only.

Strategies compared (all operate on the same dual verdicts):
  S0 single_verifier : flag = pipeline verifier refuted (the current pipeline)
  S1 and_gate        : flag = verifier refuted AND judge refuted
  S2 judge_veto      : flag = verifier refuted AND judge != supported
  S3 or_gate         : flag = verifier refuted OR judge refuted
                       (adds the 11 judge-refuted claims from the supported
                       sample; genuine errors among those 11 come from the
                       blind expert probe of accepted claims)

Outputs: experiments/analysis/step8_ensemble.csv + printed summary.
Run in Colab (or locally):
    python step8_ensemble.py --judgments /path/step7_judgments.jsonl --out /path/step8_ensemble.csv
"""

import argparse
import csv
import json
from collections import Counter

TH = "true_hallucination"
# blind expert probe (Appendix/frozen analysis): of the 11 judge-disputed
# accepted claims, 3 were confirmed clinically incorrect by the expert
PROBE_ERRORS_IN_JUDGE_DISPUTED = 3


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    flagged = [r for r in rows if r.get("kind") == "flagged"]
    supported = [r for r in rows if r.get("kind") != "flagged"]
    return flagged, supported


def evaluate(flagged, rule):
    n = len(flagged)
    th = sum(1 for r in flagged if r.get("human_label") == TH)
    return {
        "flagged": n,
        "th_flagged": th,
        "precision": th / n if n else 0.0,
        "th_recall": th / 284.0,  # 284 audited TH instances in the flagged set
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judgments", default="experiments/results/step7_judgments.jsonl")
    ap.add_argument("--out", default="experiments/analysis/step8_ensemble.csv")
    args = ap.parse_args()

    flagged, supported = load(args.judgments)
    assert len(flagged) == 606, f"expected 606 flagged, got {len(flagged)}"
    assert len(supported) == 300, f"expected 300 supported, got {len(supported)}"
    th_total = sum(1 for r in flagged if r.get("human_label") == TH)
    assert th_total == 284, f"expected 284 TH, got {th_total}"

    judge_refuted_in_supported = [r for r in supported if r["judge_verdict"] == "refuted"]

    rows = []

    def add(name, rule, note):
        m = evaluate([r for r in flagged if rule(r)], rule=None) if False else None
        sel = [r for r in flagged if rule(r)]
        m = evaluate(sel, rule)
        m["strategy"] = name
        m["note"] = note
        rows.append(m)

    add("S0 single_verifier", lambda r: True,
        "current pipeline (verifier only)")
    add("S1 and_gate", lambda r: r["judge_verdict"] == "refuted",
        "flag only if BOTH verifiers refute")
    add("S2 judge_veto", lambda r: r["judge_verdict"] != "supported",
        "flag unless judge says supported")

    # OR-gate: flagged set + judge-refuted claims in the supported sample
    or_flagged = len(flagged) + len(judge_refuted_in_supported)
    or_th = th_total + PROBE_ERRORS_IN_JUDGE_DISPUTED
    rows.append({
        "strategy": "S3 or_gate",
        "flagged": or_flagged,
        "th_flagged": or_th,
        "precision": or_th / or_flagged,
        "th_recall": or_th / 284.0,
        "note": ("adds %d judge-refuted supported claims; %d of them confirmed "
                 "incorrect by the blind expert probe" % (
                     len(judge_refuted_in_supported), PROBE_ERRORS_IN_JUDGE_DISPUTED)),
    })

    # breakdown for the audit classes under each gating rule
    print("strategy,flagged,th_flagged,precision,th_recall,note")
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["strategy", "flagged", "th_flagged", "precision", "th_recall", "note"])
        for m in rows:
            line = "%s,%d,%d,%.4f,%.4f,%s" % (
                m["strategy"], m["flagged"], m["th_flagged"], m["precision"],
                m["th_recall"], m["note"])
            print(line)
            w.writerow([m["strategy"], m["flagged"], m["th_flagged"],
                        f"{m['precision']:.4f}", f"{m['th_recall']:.4f}", m["note"]])

    # class-level breakdown of the AND-gate (for the thesis discussion)
    and_sel = [r for r in flagged if r["judge_verdict"] == "refuted"]
    print("\nAND-gate composition by audit label:")
    for label, n in sorted(Counter(r["human_label"] for r in and_sel).items()):
        print(f"  {label:20s} {n}")


if __name__ == "__main__":
    main()
