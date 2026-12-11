import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.fft import dctn

from .io import digest, fingerprint, read_csv, read_png, save_csv, save_json, save_png

SIZE = (1024, 1024)
SOURCE = "sidd707/jewelry-design-dataset"
SOURCE_URL = f"https://huggingface.co/datasets/{SOURCE}"
CATEGORIES = ("ring", "necklace", "earring", "bracelet")
LEVELS = ("easy", "diff")
PROMPT = ("premium jewelry product photography, elegant warm beige studio backdrop, "
          "soft natural lighting, realistic contact shadow, clean composition, no text")


def normalize(path):
    with Image.open(path) as original:
        raw_size = original.size
        original.verify()
    with Image.open(path) as original:
        oriented = ImageOps.exif_transpose(original).convert("RGBA")
        rgb = Image.new("RGBA", oriented.size, "white")
        rgb.alpha_composite(oriented)
        rgb = rgb.convert("RGB")
    resized = ImageOps.contain(rgb, SIZE, Image.Resampling.LANCZOS)
    left = (SIZE[0] - resized.width) // 2
    top = (SIZE[1] - resized.height) // 2
    canvas = Image.new("RGB", SIZE, "white")
    canvas.paste(resized, (left, top))
    return rgb, canvas, raw_size, (left, top, left + resized.width, top + resized.height)


def perceptual_hash(image):
    pixels = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    low_frequency = dctn(pixels, norm="ortho")[:8, :8].ravel()[1:]
    return int("".join("1" if bit else "0" for bit in low_frequency > np.median(low_frequency)), 2)


def split_counts(size):
    if size == 80:
        return {(category, level): 3 for category in CATEGORIES for level in LEVELS}
    if size == 40:
        return {(category, level): 1 + int(index % 2 == level_index)
                for index, category in enumerate(CATEGORIES)
                for level_index, level in enumerate(LEVELS)}
    raise ValueError("Expected a cohort of 40 or 80 products")


def stratify(rows, seed=42):
    rng = random.Random(seed)
    counts = split_counts(len(rows))
    for category in CATEGORIES:
        for level in LEVELS:
            group = sorted((r for r in rows if (r["category"], r["level"]) == (category, level)),
                           key=lambda row: row["product_id"])
            rng.shuffle(group)
            for index, row in enumerate(group):
                row["split"] = "calibration" if index < counts[category, level] else "test"
                row["pilot"] = int(index == 0)


def apply_selection_split(rows, selection):
    counts = split_counts(len(rows))
    group_size = len(rows) // len(counts)
    for row in rows:
        entry = selection[row["source_id"]]
        if entry.get("split") not in {"calibration", "test"} or entry.get("pilot") not in {"0", "1"}:
            raise ValueError("A fixed selection must specify split and pilot (0 or 1) for every image")
        row["split"] = entry["split"]
        row["pilot"] = int(entry["pilot"])
    actual = Counter((row["category"], row["level"], row["split"]) for row in rows)
    expected = {(category, level, split): count for (category, level), calibration in counts.items()
                for split, count in (("calibration", calibration), ("test", group_size - calibration))}
    pilot = [(row["category"], row["level"], row["split"]) for row in rows if row["pilot"]]
    if actual != expected or Counter(pilot) != Counter((*group, "calibration") for group in counts):
        raise ValueError("Fixed selection must satisfy the split balance and pilot design")


def contact_sheet(rows, root):
    tile = 144
    columns = len(rows) // (len(CATEGORIES) * len(LEVELS))
    sheet = Image.new("RGB", (tile * columns, (tile + 32) * len(CATEGORIES) * len(LEVELS)), "#eeeeee")
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(rows):
        x, y = index % columns * tile, index // columns * (tile + 32)
        image = read_png(root / row["image_path"], "RGB", SIZE)
        sheet.paste(image.resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 3, y + tile + 3), row["product_id"], fill="black")
        draw.text((x + 3, y + tile + 16), f'{row["level"]} / {row["split"]}', fill="black")
    save_png(root / "manifests/contact_sheet.png", sheet)


def prepare(source_root, labels, output, exclusions=None, selection=None):
    source_root = source_root.resolve()
    output = output.resolve()
    if output.is_relative_to(source_root):
        raise ValueError("The output directory must be outside the original image directory")
    aliases = {"ring_best": "ring", "earring_best": "earring"}
    groups = defaultdict(list)
    excluded = {row["image_path"].replace("\\", "/"): row["reason"]
                for row in read_csv(exclusions)} if exclusions else {}
    requested = None
    if selection:
        entries = read_csv(selection)
        requested = {row["image_path"].replace("\\", "/"): row for row in entries}
        if len(requested) != len(entries):
            raise ValueError("Selection contains duplicate paths")
        split_counts(len(requested))
    group_size = len(requested) // (len(CATEGORIES) * len(LEVELS)) if requested is not None else 10
    for row in read_csv(labels):
        category = row["type"].strip().lower()
        category = aliases.get(category, category)
        level = row["level"].strip().lower()
        entry = requested.get(row["image_path"].replace("\\", "/"), {}) if requested else {}
        level = entry.get("level") or level
        if category in CATEGORIES and level in LEVELS:
            groups[category, level].append(row)

    if requested is not None:
        counts = {}
        for category in CATEGORIES:
            for level in LEVELS:
                counts[category, level] = sum(row["image_path"].replace("\\", "/") in requested
                                             for row in groups[category, level])
        if any(count != group_size for count in counts.values()):
            raise ValueError(f"Expected {group_size} listed paths per category and difficulty: {counts}")

    selected, audit, seen = [], [], []
    rng = random.Random(42)
    for category in CATEGORIES:
        for level in LEVELS:
            group = sorted(groups[category, level], key=lambda row: row["image_path"].casefold())
            rng.shuffle(group)
            count = 0
            for candidate in group:
                relative = PurePosixPath(candidate["image_path"].replace("\\", "/"))
                path = (source_root / relative).resolve()
                if not path.is_relative_to(source_root):
                    raise ValueError(f"Source path escapes source directory: {relative}")
                entry = {"source_id": relative.as_posix(), "category": category, "level": level,
                         "status": "unused", "detail": ""}
                audit.append(entry)
                if relative.as_posix() in excluded:
                    entry.update(status="excluded", detail=excluded[relative.as_posix()])
                    continue
                if requested is not None and relative.as_posix() not in requested:
                    continue
                try:
                    original, canvas, raw_size, box = normalize(path)
                    sha = digest(path)
                    phash = perceptual_hash(original)
                    pixels = fingerprint([original.size, hashlib.sha256(original.tobytes()).hexdigest()])
                except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                    entry.update(status="invalid", detail=type(exc).__name__)
                    continue
                matches = [(row, (phash ^ other_hash).bit_count())
                           for row, other_hash in seen
                           if sha == row["sha256"] or pixels == row["pixel_sha256"]
                           or (phash ^ other_hash).bit_count() <= 5]
                exact = any(sha == row["sha256"] or pixels == row["pixel_sha256"] for row, _ in matches)
                if matches:
                    entry.update(status="exact_duplicate" if exact else "near_duplicate",
                                 detail="; ".join(f'{row["source_id"]} (pHash={dist})' for row, dist in matches))
                if matches or count == group_size:
                    continue
                count += 1
                entry.update(status="selected", detail=requested[relative.as_posix()]["reason"] if requested else "")
                product_id = f"{category}-{sha[:10]}"
                image_path = f"processed/images/{product_id}.png"
                save_png(output / image_path, canvas)
                row = dict(product_id=product_id, category=category, level=level, source=SOURCE,
                           source_id=relative.as_posix(), source_url=SOURCE_URL, license="MIT (dataset card)",
                           description=candidate["description"], original_width=raw_size[0],
                           original_height=raw_size[1], oriented_width=original.width,
                           oriented_height=original.height, content_box=" ".join(map(str, box)),
                           sha256=sha, pixel_sha256=pixels, phash=f"{phash:016x}",
                           image_path=image_path, image_sha256=digest(output / image_path),
                           fg_mask_path=f"processed/foreground_masks/{product_id}.png",
                           edit_mask_path="", roi_mask_path="", perimeter_sq_area="", thin_ratio="",
                           mask_review_status="pending", prompt_id="studio-beige-v1", prompt=PROMPT)
                selected.append(row)
                seen.append((row, phash))
            if count != group_size:
                rejected = [entry for entry in audit if (entry["category"], entry["level"]) == (category, level)
                            and entry["status"] in {"invalid", "near_duplicate", "exact_duplicate", "excluded"}
                            and (requested is None or entry["source_id"] in requested)]
                raise ValueError(f"{category}/{level}: only {count} of {group_size} eligible: {rejected}")

    if len({row["product_id"] for row in selected}) != len(selected):
        raise ValueError("Product ID collision")
    fixed_split = bool(requested and any(entry.get("split") or entry.get("pilot") for entry in requested.values()))
    if fixed_split:
        apply_selection_split(selected, requested)
    else:
        stratify(selected)
    save_csv(output / "manifests/metadata.csv", selected)
    save_csv(output / "manifests/selection_audit.csv", audit)
    save_json(output / "manifests/dataset_config.json",
              {"selection_seed": 42, "split_seed": None if fixed_split else 42, "size": SIZE, "pad": "white",
               "near_duplicate_max_hamming": 5, "labels_sha256": digest(labels),
               "exclusions_sha256": digest(exclusions) if exclusions else None,
               **({"selection_sha256": digest(selection)} if selection else {}),
               "metadata_sha256": digest(output / "manifests/metadata.csv")})
    contact_sheet(selected, output)
    return selected
