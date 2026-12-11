"""Create image comparisons and a review CSV from a completed pilot run."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from jewelry_ai.data import SIZE
from jewelry_ai.generation import VARIANTS
from jewelry_ai.io import digest, load_json, read_csv, read_png, save_csv, save_png

TILE = 512
GAP = 12
HEADER = 26


def load_candidates(run, rows):
    summary = load_json(run / "summary-pilot-all.json")
    ids = summary["candidate_ids"]
    expected = {(row["product_id"], variant) for row in rows for variant in VARIANTS}
    candidates = {}
    for candidate_id in ids:
        record = load_json(run / "candidates" / candidate_id / "record.json")
        key = record["product_id"], record["variant"]
        if record["candidate_id"] != candidate_id or key in candidates:
            raise ValueError("The pilot summary contains a duplicate or mismatched candidate record")
        candidates[key] = record
    if candidates.keys() != expected:
        raise ValueError("This pilot summary does not match the eight products in the dataset manifest")
    return candidates


def comparison(path, product_id, panels):
    width = 3 * TILE + 4 * GAP
    height = HEADER + 2 * (TILE + HEADER) + 3 * GAP
    sheet = Image.new("RGB", (width, height), "#f3f4f6")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    draw.text((GAP, GAP), product_id, fill="#111827", font=font)
    for index, (title, image) in enumerate(panels):
        x = GAP + (index % 3) * (TILE + GAP)
        y = HEADER + GAP + (index // 3) * (TILE + HEADER + GAP)
        draw.text((x, y + 2), title, fill="#111827", font=font)
        if image is None:
            draw.rectangle((x, y + HEADER, x + TILE - 1, y + HEADER + TILE - 1), fill="#e5e7eb")
            draw.text((x + GAP, y + HEADER + GAP), "Generation failed", fill="#111827", font=font)
        else:
            sheet.paste(image.resize((TILE, TILE), Image.Resampling.LANCZOS), (x, y + HEADER))
    save_png(path, sheet)


def review_pilot(data, run, output):
    rows = [row for row in read_csv(data / "manifests/metadata.csv") if row["pilot"] == "1"]
    if len(rows) != 8 or len({row["product_id"] for row in rows}) != 8:
        raise ValueError("Expected eight distinct products marked as pilot")
    candidates = load_candidates(run, rows)
    review_csv = output / "pilot_review.csv"
    if review_csv.exists():
        recorded = {row["candidate_id"] for row in read_csv(review_csv)}
        if recorded != {record["candidate_id"] for record in candidates.values()}:
            raise ValueError("The review CSV is for another pilot run. Pick a new --output folder.")

    review_rows = []
    for row in rows:
        product_id = row["product_id"]
        source = data / row["image_path"]
        if digest(source) != row["image_sha256"]:
            raise ValueError(f"{product_id}: source image differs from the dataset manifest")
        panels = [("Original", read_png(source, "RGB", SIZE))]
        for variant in VARIANTS:
            record = candidates[product_id, variant]
            if record["settings"]["input_sha256"] != row["image_sha256"]:
                raise ValueError(f"{product_id} {variant}: run used a different source image")
            image = None
            if record["status"] == "success":
                path = run / record["image_path"]
                if digest(path) != record["image_sha256"]:
                    raise ValueError(f"{product_id} {variant}: generated image checksum mismatch")
                image = read_png(path, "RGB", SIZE)
            panels.append((variant, image))
            review_rows.append({"product_id": product_id, "variant": variant,
                                "candidate_id": record["candidate_id"],
                                "generation_status": record["status"],
                                "verdict": "", "issue": "",
                                "image_path": record.get("image_path", "")})
        comparison(output / f"{product_id}.png", product_id, panels)

    if not review_csv.exists():
        save_csv(review_csv, review_rows)
    print(f"8 comparison sheets and {len(review_rows)} review rows in {output}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--run", type=Path, default=Path("results/day1-40"))
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    try:
        review_pilot(args.data, args.run, args.output or args.run / "pilot_review")
    except (OSError, KeyError, ValueError) as exc:
        cli.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
