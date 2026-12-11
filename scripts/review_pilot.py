"""Create image comparisons and a review CSV for pilot or mask-ablation results."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from jewelry_ai.data import SIZE
from jewelry_ai.generation import VARIANTS
from jewelry_ai.io import digest, load_json, read_csv, read_png, save_csv, save_png
from jewelry_ai.masking import RADII

TILE = 512
GAP = 12
HEADER = 26


def load_candidates(run, rows, conditions, ablation):
    mode = "mask-ablation" if ablation else "pilot"
    summary = load_json(run / f"summary-{mode}-all.json")
    ids = summary["candidate_ids"]
    expected = {(row["product_id"], variant, radius) for row in rows for variant, radius in conditions}
    candidates = {}
    for candidate_id in ids:
        record = load_json(run / "candidates" / candidate_id / "record.json")
        radius = record["settings"]["radius"] if ablation else None
        key = record["product_id"], record["variant"], radius
        if record["candidate_id"] != candidate_id or key in candidates:
            raise ValueError(f"The {mode} summary contains a duplicate or mismatched candidate record")
        candidates[key] = record
    if candidates.keys() != expected:
        raise ValueError(f"The {mode} summary does not match the expected dataset products and settings")
    return candidates


def comparison(path, product_id, panel_rows):
    width = 3 * TILE + 4 * GAP
    height = HEADER + len(panel_rows) * (TILE + HEADER + GAP) + GAP
    sheet = Image.new("RGB", (width, height), "#f3f4f6")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    draw.text((GAP, GAP), product_id, fill="#111827", font=font)
    for index, panels in enumerate(panel_rows):
        y = HEADER + GAP + index * (TILE + HEADER + GAP)
        for column, (title, image) in enumerate(panels):
            x = GAP + column * (TILE + GAP)
            draw.text((x, y + 2), title, fill="#111827", font=font)
            if image is None:
                draw.rectangle((x, y + HEADER, x + TILE - 1, y + HEADER + TILE - 1), fill="#e5e7eb")
                draw.text((x + GAP, y + HEADER + GAP), "Generation failed", fill="#111827", font=font)
            else:
                sheet.paste(image.resize((TILE, TILE), Image.Resampling.LANCZOS), (x, y + HEADER))
    save_png(path, sheet)


def review_run(data, run, output, ablation=False):
    metadata = read_csv(data / "manifests/metadata.csv")
    rows = [row for row in metadata if row["split"] == "calibration" and row["pilot"] == "1"]
    if len({(row["category"], row["level"]) for row in rows}) != 8:
        raise ValueError("Expected one pilot product per category and difficulty")
    if ablation:
        conditions = [(variant, radius) for variant in ("sdxl30", "lcm4") for radius in RADII]
        review_csv = output / "mask_ablation_review.csv"
    else:
        conditions = [(variant, None) for variant in VARIANTS]
        review_csv = output / "pilot_review.csv"
    if len({row["product_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate product IDs in the dataset manifest")
    candidates = load_candidates(run, rows, conditions, ablation)
    if review_csv.exists():
        recorded = {row["candidate_id"] for row in read_csv(review_csv)}
        if recorded != {record["candidate_id"] for record in candidates.values()}:
            raise ValueError("The review CSV is for another run. Pick a new --output folder.")

    review_rows = []
    for row in rows:
        product_id = row["product_id"]
        source = data / row["image_path"]
        if digest(source) != row["image_sha256"]:
            raise ValueError(f"{product_id}: source image differs from the dataset manifest")
        panels = [("Original", read_png(source, "RGB", SIZE))]
        for variant, radius in conditions:
            record = candidates[product_id, variant, radius]
            if record["settings"]["input_sha256"] != row["image_sha256"]:
                raise ValueError(f"{product_id} {variant}: run used a different source image")
            image = None
            if record["status"] == "success":
                path = run / record["image_path"]
                if digest(path) != record["image_sha256"]:
                    raise ValueError(f"{product_id} {variant}: generated image checksum mismatch")
                image = read_png(path, "RGB", SIZE)
            title = f"{variant} · {radius}px" if ablation else variant
            panels.append((title, image))
            radius_column = {"edit_radius": radius} if ablation else {}
            review_rows.append({"product_id": product_id, "variant": variant, **radius_column,
                                "candidate_id": record["candidate_id"],
                                "generation_status": record["status"],
                                "verdict": "", "issue": "",
                                "image_path": record.get("image_path", "")})
        panel_rows = [panels[:1], panels[1:4], panels[4:]] if ablation else [panels[:3], panels[3:]]
        comparison(output / f"{product_id}.png", product_id, panel_rows)

    if not review_csv.exists():
        save_csv(review_csv, review_rows)
    print(f"{len(rows)} comparison sheets and {len(review_rows)} review rows in {output}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--run", type=Path, default=Path("results/day1-40"))
    cli.add_argument("--output", type=Path)
    cli.add_argument("--ablation", action="store_true", help="Compare 0/2/4 px results for the eight reviewed pilot products")
    args = cli.parse_args()
    try:
        default_output = "mask_ablation_review" if args.ablation else "pilot_review"
        review_run(args.data, args.run, args.output or args.run / default_output, args.ablation)
    except (OSError, KeyError, ValueError) as exc:
        cli.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
