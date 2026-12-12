"""Measure candidate diagnostics and prepare a blinded first-seed review."""

import argparse
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
import random
import shutil

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import canny

from jewelry_ai.data import SIZE
from jewelry_ai.generation import jobs
from jewelry_ai.io import atomic_write, digest, fingerprint, load_json, read_csv, read_png, save_csv, save_json
from jewelry_ai.masking import EVAL_RADIUS, binary_mask


def edge_f1(reference, candidate):
    if not reference.any():
        return None
    if not candidate.any():
        return 0.0
    precision = (ndi.distance_transform_edt(~reference)[candidate] <= 2).mean()
    recall = (ndi.distance_transform_edt(~candidate)[reference] <= 2).mean()
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def read_run(run, products, config):
    expected = {(j.row["product_id"], j.base_seed, j.variant): j for j in jobs(products, config, "generate")}
    summary = load_json(run / "summary-generate-all.json")
    records = {}
    for cid in summary["candidate_ids"]:
        record = load_json(run / "candidates" / cid / "record.json")
        settings = record["settings"]
        key = settings["product_id"], settings["base_seed"], settings["variant"]
        job = expected.get(key)
        if (job is None or key in records or cid != record["candidate_id"] or cid != fingerprint(settings)
                or settings["radius"] != job.radius or settings["actual_seed"] != job.actual_seed
                or settings["split"] != job.row["split"] or settings["input_sha256"] != job.row["image_sha256"]
                or record["status"] not in {"success", "failed"}):
            raise ValueError(f"Unexpected or stale candidate {cid}")
        records[key] = record
    counts = Counter(record["status"] for record in records.values())
    if records.keys() != expected.keys() or any(summary[k] != counts[k] for k in ("success", "failed")):
        raise ValueError("Generation summary does not match the expected candidates")
    grouped = defaultdict(list)
    for (product_id, _, _), record in records.items():
        grouped[product_id].append(record)
    return grouped, summary


def evaluations(data, run, product, records, mask, review, first_seed):
    source = data / product["image_path"]
    fg_file, edit_file = data / product["fg_mask_path"], data / mask["edit_mask_path"]
    if (digest(source) != product["image_sha256"]
            or digest(fg_file) != mask["foreground_sha256"] or digest(edit_file) != mask["edit_mask_sha256"]):
        raise ValueError(f"{product['product_id']}: source or mask changed")
    original = read_png(source, "RGB", SIZE)
    foreground, edit = binary_mask(fg_file, SIZE), binary_mask(edit_file, SIZE)
    inner = foreground & edit
    distance_in = ndi.distance_transform_edt(np.pad(foreground, 1))[1:-1, 1:-1]
    boundary = (foreground & (distance_in <= EVAL_RADIUS)) | (
        ~foreground & (ndi.distance_transform_edt(~foreground) <= EVAL_RADIUS))
    source_rgb = np.asarray(original, dtype=np.int16)
    source_edges = canny(np.asarray(original.convert("L"))) & boundary
    reference_name = f"images/original-{product['product_id']}.png"
    shutil.copyfile(source, review / reference_name)
    for record in records:
        settings = record["settings"]
        cid = record["candidate_id"]
        if (settings["foreground_sha256"] != mask["foreground_sha256"]
                or settings["edit_sha256"] != mask["edit_mask_sha256"]):
            raise ValueError(f"{cid}: mask differs from the one used during generation")
        result = {key: settings[key] for key in ("product_id", "split", "base_seed", "variant", "radius", "dtype")}
        result.update(candidate_id=cid, category=product["category"], level=product["level"],
                      gpu=settings["hardware"]["name"], status=record["status"],
                      generation_ms=record.get("generation_ms"), effective_steps=record.get("effective_steps"),
                      peak_reserved_bytes=record.get("peak_reserved_bytes"),
                      mask_review_status=mask["mask_review_status"], thin_ratio=mask["thin_ratio"],
                      perimeter_sq_area=mask["perimeter_sq_area"], edited_foreground_pixels=int(inner.sum()),
                      foreground_rgb_mae=None, edited_foreground_rgb_mae=None, boundary_edge_f1_2px=None)
        label, key = None, None
        if record["status"] == "success":
            target = run / record["image_path"]
            if digest(target) != record["image_sha256"]:
                raise ValueError(f"{cid}: generated image checksum mismatch")
            generated = read_png(target, "RGB", SIZE)
            difference = np.abs(source_rgb - np.asarray(generated, dtype=np.int16))
            result["foreground_rgb_mae"] = float(difference[foreground].mean() / 255)
            if inner.any():
                result["edited_foreground_rgb_mae"] = float(difference[inner].mean() / 255)
            result["boundary_edge_f1_2px"] = edge_f1(
                source_edges, canny(np.asarray(generated.convert("L"))) & boundary)
            if settings["base_seed"] == first_seed:
                rid = fingerprint(["review-v1", cid])[:16]
                candidate_name = f"images/candidate-{rid}.png"
                shutil.copyfile(target, review / candidate_name)
                label = dict(review_id=rid, original=reference_name, generated=candidate_name,
                             verdict="", critical_defect="", issue="")
                key = dict(review_id=rid, candidate_id=cid, split=settings["split"])
        yield result, label, key


def write_review(directory, labels, keys):
    random.Random(42).shuffle(labels)
    path = directory / "labels.csv"
    if path.exists():
        if {r["review_id"] for r in read_csv(path)} != {r["review_id"] for r in labels}:
            raise ValueError("Existing labels refer to another run. Use a new --output folder.")
    else:
        save_csv(path, labels, ("review_id", "original", "generated", "verdict", "critical_defect", "issue"))
    header = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Candidate review</title>'
              '<style>body{font:16px system-ui;max-width:1100px;margin:24px auto;padding:0 16px}'
              'details{padding:10px;border-bottom:1px solid #ddd}.pair{display:flex;gap:12px}'
              'figure{min-width:0;flex:1;margin:8px 0}img{display:block;width:100%;height:auto}</style>'
              '<h1>Candidate review</h1>')
    split_by_id = {row["review_id"]: row["split"] for row in keys}
    links = []
    for split in ("calibration", "test"):
        subset = [r for r in labels if split_by_id[r["review_id"]] == split]
        cards = "\n".join(
            f'<details><summary>{i}. {escape(r["review_id"])}</summary><div class="pair">'
            f'<figure>Original<img loading="lazy" src="{escape(r["original"])}"></figure>'
            f'<figure>Generated<img loading="lazy" src="{escape(r["generated"])}"></figure>'
            '</div></details>' for i, r in enumerate(subset, 1)
        )
        page = (header + '<p>Record the verdict in <a href="labels.csv">labels.csv</a> using '
                'the review ID. Use pass or fail. Mark critical defect for changes to the product.</p>'
                + cards + '</html>')
        atomic_write(directory / f"{split}.html", lambda stream: stream.write(page.encode("utf-8")))
        links.append(f'<li><a href="{split}.html">{split.title()} ({len(subset)})</a></li>')
    index = header + "<ul>" + "".join(links) + "</ul></html>"
    atomic_write(directory / "index.html", lambda stream: stream.write(index.encode("utf-8")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_2px.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.run / "evaluation"
    config = load_json(args.config)
    products = read_csv(args.data / "manifests/metadata.csv")
    grouped, summary = read_run(args.run, products, config)
    mask_rows = read_csv(args.data / "manifests/masks.csv")
    masks = {(r["product_id"], int(r["edit_radius"])): r for r in mask_rows}
    if len(masks) != len(mask_rows):
        raise ValueError("Duplicate entries in the mask manifest")
    review = output / "blind_review"
    (review / "images").mkdir(parents=True, exist_ok=True)
    scores, labels, keys = [], [], []
    first_seed = config["base_seeds"][0]
    for index, product in enumerate(products, 1):
        product_id = product["product_id"]
        mask = masks[product_id, config["edit_radius"]]
        for score, label, key in evaluations(args.data, args.run, product, grouped[product_id], mask,
                                             review, first_seed):
            scores.append(score)
            if label:
                labels.append(label)
                keys.append(key)
        print(f"{index}/{len(products)} scored {product_id}", flush=True)
    write_review(review, labels, keys)
    save_csv(output / "candidate_metrics.csv", scores)
    save_csv(output / "review_key.csv", keys, ("review_id", "candidate_id", "split"))
    save_json(output / "summary.json", {"generated_success": summary["success"],
              "generation_failed": summary["failed"], "scored_candidates": len(scores),
              "review_base_seed": first_seed, "blind_review_by_split": dict(Counter(r["split"] for r in keys)),
              "run_summary_sha256": digest(args.run / "summary-generate-all.json")})
    print(f"{len(scores)} candidate records and {len(labels)} review pairs in {output}")


if __name__ == "__main__":
    main()
