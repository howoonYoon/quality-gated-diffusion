from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.measure import perimeter
from skimage.morphology import skeletonize

from .data import SIZE
from .io import digest, load_json, read_csv, read_png, save_csv, save_json, save_png

RADII = (0, 2, 4)
EVAL_RADIUS = 6
THIN_RADIUS = 4


def binary_mask(path, size=SIZE):
    image = read_png(path, "L", size)
    values = np.asarray(image)
    if not np.all((values == 0) | (values == 255)):
        raise ValueError(f"{path}: mask must use only 0 and 255")
    if not np.any(values) or np.all(values):
        raise ValueError(f"{path}: empty or full mask")
    return values == 255


def mask_image(mask):
    return Image.fromarray(mask.astype(np.uint8) * 255)


def overlay(image, foreground):
    tint = Image.new("RGB", image.size, (20, 210, 110))
    return Image.composite(Image.blend(image, tint, 0.42), image, mask_image(foreground))


def mask_geometry(foreground):
    if not foreground.any() or foreground.all():
        raise ValueError("Foreground must contain both product and background")
    distance = ndi.distance_transform_edt(np.pad(foreground, 1))[1:-1, 1:-1]
    skeleton = skeletonize(foreground)
    nearest_y, nearest_x = ndi.distance_transform_edt(
        ~skeleton, return_distances=False, return_indices=True)
    thin = foreground & (distance[nearest_y, nearest_x] <= THIN_RADIUS)
    labels, _ = ndi.label(foreground, structure=np.ones((3, 3), dtype=bool))
    surviving_labels = np.unique(labels[distance > max(RADII)])
    # Protect any entire component that would disappear even if its skeleton is off-center.
    protection = thin | (foreground & ~np.isin(labels, surviving_labels))
    boundary_out = (~foreground) & (ndi.distance_transform_edt(~foreground) <= EVAL_RADIUS)
    boundary_in = foreground & (distance <= EVAL_RADIUS)
    metrics = {
        "perimeter_sq_area": float(perimeter(np.pad(foreground, 1), neighborhood=8) ** 2 / foreground.sum()),
        "thin_ratio": float(thin.sum() / foreground.sum()),
    }
    return distance, protection, boundary_in, boundary_out, metrics


def edit_masks(foreground, protect_thin=True):
    distance, thin, inside, outside, metrics = mask_geometry(foreground)
    edits = {}
    for radius in RADII:
        protected = foreground & (distance > radius)
        if protect_thin:
            protected |= thin
        edit = ~protected
        if not edit[~foreground].all() or (radius == 0 and edit[foreground].any()):
            raise ValueError("Edit mask polarity check failed")
        edits[radius] = edit
    return edits, inside, outside, metrics


def mask_paths(root, row):
    fg = root / row["fg_mask_path"]
    product = row["product_id"]
    return fg, root / "processed/mask_reviews" / f"{product}.json"


def approve(root, row, manual=None):
    fg, review = mask_paths(root, row)
    image_path = root / row["image_path"]
    if digest(image_path) != row["image_sha256"]:
        raise ValueError(f"{image_path}: differs from dataset manifest")
    foreground = binary_mask(manual if manual else fg)
    if manual:
        save_png(fg, mask_image(foreground))
    save_png(root / "processed/overlays" / f'{row["product_id"]}.png',
             overlay(read_png(image_path, "RGB", SIZE), foreground))
    save_json(review, {"image_sha256": row["image_sha256"], "foreground_sha256": digest(fg),
                       "review_status": "manual" if manual else "approved"})


def is_reviewed(root, row):
    fg, review = mask_paths(root, row)
    if not (fg.is_file() and review.is_file()):
        return False
    record = load_json(review)
    return (record["review_status"] in {"manual", "approved"}
            and record["image_sha256"] == row["image_sha256"]
            and record["foreground_sha256"] == digest(fg))


def build_masks(root, allow_unreviewed=False, protect_thin=True):
    metadata = read_csv(root / "manifests/metadata.csv")
    records = []
    for row in metadata:
        fg, review = mask_paths(root, row)
        if not fg.is_file():
            continue
        reviewed = is_reviewed(root, row)
        if not (reviewed or allow_unreviewed):
            continue
        foreground = binary_mask(fg)
        edits, inside, outside, metrics = edit_masks(foreground, protect_thin)
        product = row["product_id"]
        roi_path = f"processed/roi_masks/{product}_boundary.png"
        save_png(root / roi_path, mask_image(inside | outside))
        for name, roi in [("inside", inside), ("outside", outside)]:
            save_png(root / f"processed/roi_masks/{product}_{name}.png", mask_image(roi))
        fg_hash = digest(fg)
        status = load_json(review)["review_status"] if reviewed else "pending"
        for radius, edit in edits.items():
            edit_path = f"processed/edit_masks/{product}_{radius}px.png"
            inner = foreground & edit
            save_png(root / edit_path, mask_image(edit))
            inner_path = f"processed/roi_masks/{product}_{radius}px_inner_edit.png"
            save_png(root / inner_path, mask_image(inner))
            records.append({**row, **metrics, "mask_review_status": status, "edit_radius": radius,
                            "edit_mask_path": edit_path, "roi_mask_path": roi_path,
                            "inner_edit_path": inner_path, "foreground_sha256": fg_hash,
                            "edit_mask_sha256": digest(root / edit_path),
                            "thin_protection": int(protect_thin), "edit_ratio": float(edit.mean()),
                            "protected_ratio": float((~edit).sum() / foreground.sum()),
                            "inner_edit_pixels": int(inner.sum())})
    if not records:
        raise ValueError("No eligible foreground masks. Segment and review masks first.")
    save_csv(root / "manifests/masks.csv", records)
    return records
