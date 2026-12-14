"""Check blind labels, freeze a metric gate, and replay policies on held-out data."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import math
from pathlib import Path

from filelock import FileLock

from jewelry_ai.io import digest, fingerprint, load_json, read_csv, save_json


VARIANTS = ("sdxl30", "lcm8", "lcm4", "lcm4_alt")
EDGE_THRESHOLDS = (0.0, 0.4, 0.55, 0.7, 0.85, 0.95)
MAE_THRESHOLDS = (0.01, 0.02, 0.04, 0.08, 0.16, 1.0)
RECALL_TARGET = 0.90
GATE_VERSION = 1


def unique_rows(path, field):
    rows = {}
    for row in read_csv(path):
        key = row.get(field)
        if not key or key in rows:
            raise ValueError(f"{path.name}: missing or duplicate {field}: {key!r}")
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{path.name}: malformed row for {key}")
        rows[key] = row
    return rows


def read_labels(directory, path, split):
    keys = unique_rows(directory / "review_key.csv", "review_id")
    inputs = unique_rows(path, "review_id")
    unknown = inputs.keys() - keys.keys()
    if unknown:
        raise ValueError("Unknown review IDs: " + ", ".join(sorted(unknown)))
    labels, incomplete, errors = {}, [], []
    expected = {rid: key["candidate_id"] for rid, key in keys.items() if key["split"] == split}
    if not expected or len(set(expected.values())) != len(expected):
        raise ValueError(f"{split}: missing or duplicate candidate mappings")
    for rid, cid in sorted(expected.items()):
        row = inputs.get(rid, {})
        verdict = row.get("verdict", "").strip().lower()
        critical = row.get("critical_defect", "").strip().lower()
        if verdict not in {"", "pass", "fail"} or critical not in {"", "yes", "no", "true", "false", "1", "0"}:
            errors.append(f"{rid}: use pass/fail for verdict and yes/no for critical_defect")
        elif verdict == "pass" and critical in {"yes", "true", "1"}:
            errors.append(f"{rid}: a critical defect requires fail")
        elif not verdict or not critical:
            incomplete.append(rid)
        else:
            labels[cid] = {"pass": verdict == "pass", "critical": critical in {"yes", "true", "1"}}
    return labels, set(expected.values()), incomplete, errors


def number(raw, maximum=None):
    if raw == "":
        return None
    value = float(raw)
    if not math.isfinite(value) or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid metric value: {raw!r}")
    return value


def read_requests(directory, split, expected):
    seed = str(load_json(directory / "summary.json")["review_base_seed"])
    requests = defaultdict(dict)
    successful = set()
    for cid, row in unique_rows(directory / "candidate_metrics.csv", "candidate_id").items():
        if row["split"] != split or row["base_seed"] != seed:
            continue
        variants = requests[row["product_id"]]
        variant = row["variant"]
        if variant not in VARIANTS or variant in variants or row["status"] not in {"success", "failed"}:
            raise ValueError(f"Unexpected candidate: {cid}")
        variants[variant] = {
            "id": cid,
            "success": row["status"] == "success",
            "edge": number(row["boundary_edge_f1_2px"], 1),
            "mae": number(row["foreground_rgb_mae"], 1),
            "ms": number(row["generation_ms"]),
        }
        if variants[variant]["success"]:
            successful.add(cid)
    if successful != expected or any(set(rows) != set(VARIANTS) for rows in requests.values()):
        raise ValueError(f"{split}: review mapping and first-seed metrics do not match")
    return seed, requests


def accepts(row, gate):
    return (
        row["success"] and row["edge"] is not None and row["mae"] is not None
        and row["edge"] >= gate["min_boundary_edge_f1_2px"]
        and row["mae"] <= gate["max_foreground_rgb_mae"]
    )


def ratio(count, total):
    return count / total if total else None


def confusion(rows, labels, gate):
    counts = Counter()
    for row in rows:
        label = labels[row["id"]]
        rejected = not accepts(row, gate)
        counts[("fp" if rejected else "tn") if label["pass"] else ("tp" if rejected else "fn")] += 1
        if label["critical"]:
            counts["critical_defects"] += 1
            counts["critical_defects_accepted"] += not rejected
    tp, fp, tn, fn = (counts[key] for key in ("tp", "fp", "tn", "fn"))
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "defect_recall": ratio(tp, tp + fn),
        "defect_precision": ratio(tp, tp + fp),
        "defect_f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_accept_rate": ratio(fn, tp + fn),
        "false_reject_rate": ratio(fp, fp + tn),
        "defect_fraction_among_accepted": ratio(fn, tn + fn),
        "critical_defects": counts["critical_defects"],
        "critical_defects_accepted": counts["critical_defects_accepted"],
    }


def replay(requests, labels, gate):
    results = defaultdict(list)
    for variants in requests.values():
        baseline, lcm8, lcm4, alternate = (variants[name] for name in VARIANTS)
        best = max(
            (row for row in (lcm4, alternate) if accepts(row, gate)),
            key=lambda row: row["edge"] - row["mae"],
            default=None,
        )
        attempts = [lcm4]
        selected = lcm4
        if not accepts(lcm4, gate):
            attempts.append(baseline)
            selected = baseline if accepts(baseline, gate) else None
        for name, used, output in (
            ("M0", [baseline], baseline), ("M1", [lcm8], lcm8), ("M2", [lcm4], lcm4),
            ("M3", [lcm4, alternate], best), ("M4", attempts, selected),
        ):
            label = labels[output["id"]] if output and output["success"] else None
            times = [row["ms"] for row in used]
            results[name].append({
                "returned": label is not None,
                "usable": bool(label and label["pass"]),
                "critical": bool(label and label["critical"]),
                "retried": name == "M4" and len(used) == 2,
                "generation_failures": sum(not row["success"] for row in used),
                "ms": sum(times) if None not in times else None,
            })
    summary = {}
    for name, rows in results.items():
        total = len(rows)
        returned = sum(row["returned"] for row in rows)
        usable = sum(row["usable"] for row in rows)
        times = [row["ms"] for row in rows if row["ms"] is not None]
        summary[name] = {
            "requests": total, "returned": returned, "usable": usable,
            "usable_yield": ratio(usable, total),
            "conditional_human_pass": ratio(usable, returned),
            "rejection_rate": ratio(total - returned, total),
            "critical_defect_rate_among_returned": ratio(sum(row["critical"] for row in rows), returned),
            "retry_rate": ratio(sum(row["retried"] for row in rows), total),
            "failed_generation_attempts": sum(row["generation_failures"] for row in rows),
            "requests_with_complete_generation_timing": len(times),
            "mean_generation_only_ms_complete_requests": ratio(sum(times), len(times)),
        }
    return summary


def calibrate(requests, labels):
    if {label["pass"] for label in labels.values()} != {True, False}:
        raise ValueError("Calibration requires at least one human pass and one human fail")
    rows = [row for variants in requests.values() for row in variants.values() if row["success"]]
    trials = []
    for edge, mae in product(EDGE_THRESHOLDS, MAE_THRESHOLDS):
        gate = {"min_boundary_edge_f1_2px": edge, "max_foreground_rgb_mae": mae}
        stats = confusion(rows, labels, gate)
        trials.append({"gate": gate, "calibration_confusion": stats})

    def priority(trial):
        stats = trial["calibration_confusion"]
        recall = stats["defect_recall"]
        meets_target = recall >= RECALL_TARGET
        return (meets_target, recall if not meets_target else 0,
                -stats["critical_defects_accepted"], -stats["false_reject_rate"], recall)

    best = max(trials, key=priority)
    return {**best, "defect_recall_target": RECALL_TARGET, "threshold_trials": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "calibrate", "evaluate"))
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--labels", type=Path, help="Defaults to blind_review/labels.csv")
    parser.add_argument("--split", choices=("calibration", "test"), help="Required for check")
    args = parser.parse_args()
    expected_split = {"calibrate": "calibration", "evaluate": "test"}.get(args.action)
    split = args.split or expected_split
    if not split or (expected_split and split != expected_split):
        parser.error("Use --split calibration or --split test for check, calibration for calibrate, and test for evaluate")
    directory = args.evaluation
    label_file = args.labels or directory / "blind_review/labels.csv"
    try:
        labels, expected, incomplete, errors = read_labels(directory, label_file, split)
        print(f"{split}: {len(labels)}/{len(expected)} valid labels")
        for rid in incomplete:
            print(f"Incomplete: {rid}")
        for error in errors:
            print(f"Invalid: {error}")
        if incomplete or errors:
            return 1
        if args.action == "check":
            return 0
        seed, requests = read_requests(directory, split, expected)
        # Bind the artifact to these inputs and this replay implementation version.
        provenance = {
            "version": GATE_VERSION, "review_base_seed": int(seed),
            "candidate_metrics_sha256": digest(directory / "candidate_metrics.csv"),
            "review_key_sha256": digest(directory / "review_key.csv"),
        }
        output = directory / "metric_gate"
        frozen = output / "frozen_gate.json"
        if args.action == "calibrate":
            result = {**provenance, **calibrate(requests, labels), "calibration_labels_sha256": fingerprint(labels)}
            output.mkdir(parents=True, exist_ok=True)
            with FileLock(f"{frozen}.lock"):
                if not frozen.exists():
                    save_json(frozen, result)
                elif load_json(frozen) != result:
                    raise ValueError(f"{frozen} already contains a different frozen gate")
            print(f"Frozen gate: {frozen}")
            return 0
        result = load_json(frozen)
        if any(result.get(key) != value for key, value in provenance.items()):
            raise ValueError("Frozen gate does not match this evaluation or script version")
        calibration_labels, _, incomplete, errors = read_labels(directory, label_file, "calibration")
        if incomplete or errors or fingerprint(calibration_labels) != result["calibration_labels_sha256"]:
            raise ValueError("Calibration labels differ from the labels used to freeze the gate")
        gate = result["gate"]
        rows = [row for variants in requests.values() for row in variants.values() if row["success"]]
        report = {
            **provenance, "frozen_gate_sha256": digest(frozen), "test_labels_sha256": fingerprint(labels),
            "test_gate_all_reviewed": confusion(rows, labels, gate),
            "test_gate_initial_lcm4": confusion(
                [variants["lcm4"] for variants in requests.values() if variants["lcm4"]["success"]], labels, gate
            ),
            "offline_policies": replay(requests, labels, gate),
        }
        path = output / "test_report.json"
        save_json(path, report)
        print(f"Held-out report: {path}")
        return 0
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
