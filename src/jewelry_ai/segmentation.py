import numpy as np
from scipy import ndimage as ndi

from .data import SIZE
from .io import digest, read_png, save_json, save_png
from .masking import mask_image, mask_paths, overlay


def prompt_args(group, default_box):
    if not isinstance(group, dict) or set(group) - {"box", "points", "candidate"}:
        raise ValueError("A prompt group accepts box, points and candidate")
    points = np.asarray(group.get("points", []), dtype=float)
    box = group.get("box", None if points.size else default_box)
    if box is not None:
        box = np.asarray(box, dtype=np.float32)
        if (box.shape != (4,) or not np.isfinite(box).all()
                or not (0 <= box[0] < box[2] < SIZE[0] and 0 <= box[1] < box[3] < SIZE[1])):
            raise ValueError("Box must be [x0,y0,x1,y1] within the 1024px image")
    if points.size:
        if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
                or not ((0 <= points[:, :2]) & (points[:, :2] < SIZE[0])).all()
                or not np.isin(points[:, 2], [0, 1]).all()):
            raise ValueError("Point prompts must be [x,y,label] with label 0 or 1")
    if box is None and (not points.size or not (points[:, 2] == 1).any()):
        raise ValueError("Provide a box or at least one positive point")
    return {"box": box, "point_coords": points[:, :2] if points.size else None,
            "point_labels": points[:, 2].astype(int) if points.size else None,
            "multimask_output": True}


def foreground_candidates(masks, scores, arguments, content_box, *, automatic=False, rejected=None):
    """Filter masks that disagree with user clicks or cover the backdrop at the corners."""
    x0, y0, x1, y1 = content_box
    corner_size = min(16, (x1 - x0) // 2, (y1 - y0) // 2)
    points = arguments["point_coords"]
    labels = arguments["point_labels"]
    accepted = []
    for index, (mask, score) in enumerate(zip(masks, scores)):
        if not np.isfinite(score) or not mask.any() or mask.all():
            if rejected is not None:
                rejected[index] = "invalid score or degenerate mask"
            continue
        if points is not None:
            xs, ys = points.astype(int).T
            predicted = mask[ys, xs]
            missed_product = np.count_nonzero((labels == 1) & ~predicted)
            covered_background = np.count_nonzero((labels == 0) & predicted)
            if missed_product or covered_background > int(automatic):
                if rejected is not None:
                    rejected[index] = (f"missed product clicks={missed_product}, "
                                       f"covered background clicks={covered_background}")
                continue
        if corner_size:
            corner_starts = (
                (x0, y0), (x1 - corner_size, y0),
                (x0, y1 - corner_size), (x1 - corner_size, y1 - corner_size),
            )
            covered = sum(
                mask[y:y + corner_size, x:x + corner_size].mean() >= 0.75
                for x, y in corner_starts
            )
            if covered >= 3:
                if rejected is not None:
                    rejected[index] = f"covered content corners={covered}"
                continue
        accepted.append(index)
    return accepted


def plain_background_prompt(image, content_box):
    """Seed SAM from a prominent object and consistent corner background."""
    x0, y0, x1, y1 = content_box
    crop = image[y0:y1, x0:x1].astype(np.int16)
    height, width = crop.shape[:2]
    inset = min(24, height // 8, width // 8)
    if inset < 5:
        return None
    corners = [
        (inset, inset), (width - 1 - inset, inset),
        (inset, height - 1 - inset), (width - 1 - inset, height - 1 - inset),
    ]
    colors = np.array([np.median(crop[y - 4:y + 5, x - 4:x + 5], axis=(0, 1)) for x, y in corners])
    background = np.median(colors, axis=0)
    close_corners = np.max(np.abs(colors - background), axis=1) <= 18
    if np.count_nonzero(close_corners) < 3:
        return None
    distance = np.max(np.abs(crop - background), axis=2)
    components, count = ndi.label(distance >= 28)
    sizes = np.bincount(components.ravel(), minlength=count + 1)
    sizes[0] = 0
    if sizes.max() < 64:
        return None
    object_hint = components == sizes.argmax()
    interior = ndi.distance_transform_edt(np.pad(object_hint, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(interior.argmax(), interior.shape)
    if interior[y, x] < 3 or x < inset or x >= width - inset or y < inset or y >= height - inset:
        return None
    return {
        "box": [x0, y0, x1 - 1, y1 - 1],
        "points": [[int(x) + x0, int(y) + y0, 1]] + [
            [cx + x0, cy + y0, 0]
            for (cx, cy), close in zip(corners, close_corners)
            if close and distance[cy, cx] <= 18
        ],
    }


def segment(root, rows, prompts, checkpoint, model_config, device, overwrite=False):
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    planned = []
    for row in rows:
        product = row["product_id"]
        foreground_path, _ = mask_paths(root, row)
        if foreground_path.is_file() and not overwrite:
            continue
        planned.append((row, foreground_path))
    if not planned:
        return 0
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for segmentation")
    predictor = SAM2ImagePredictor(build_sam2(
        model_config, str(checkpoint), device=device, apply_postprocessing=False))
    model_hash = digest(checkpoint)
    failures = []

    def report_failure(product, reason):
        failures.append(product)
        print(f"{product}: segmentation failed: {reason}", flush=True)

    for row, foreground_path in planned:
        product = row["product_id"]
        content_box = tuple(map(int, row["content_box"].split()))
        source = root / row["image_path"]
        if digest(source) != row["image_sha256"]:
            raise ValueError(f"{source}: differs from dataset manifest")
        image = read_png(source, "RGB", SIZE)
        pixels = np.array(image)
        x0, y0, x1, y1 = content_box
        default_box = [min(x0, x1 - 2), min(y0, y1 - 2), x1 - 1, y1 - 1]
        groups = prompts.get(product)
        automatic = product not in prompts
        if automatic:
            inferred = plain_background_prompt(pixels, content_box)
            if inferred is None or len(inferred["points"]) < 4:
                report_failure(product, "unable to seed SAM from the background; supply product/background clicks")
                continue
            groups = [inferred]
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"{product}: expected a non-empty list of prompt groups")
        arguments = [prompt_args(group, default_box) for group in groups]
        combined = np.zeros(SIZE[::-1], dtype=bool)
        group_results = []
        with torch.inference_mode():
            predictor.set_image(pixels)
            for index, (group, kwargs) in enumerate(zip(groups, arguments)):
                candidate_dir = root / "processed/sam_candidates" / product
                attempts = [("", kwargs)]
                if automatic:
                    attempts.append(("_points", {**kwargs, "box": None}))
                diagnostics = {}
                for suffix, effective in attempts:
                    masks, scores, _ = predictor.predict(**effective)
                    masks = masks.astype(bool)
                    for candidate, mask in enumerate(masks):
                        if mask.any() and not mask.all():
                            save_png(candidate_dir / f"{index}{suffix}_{candidate}.png", overlay(image, mask))
                    rejected = {}
                    valid = foreground_candidates(
                        masks, scores, effective, content_box, automatic=automatic, rejected=rejected
                    )
                    diagnostics[suffix or "_default"] = rejected
                    if valid:
                        arguments[index] = effective
                        break
                if not valid:
                    report_failure(
                        product, f"no SAM foreground candidate passed for prompt group {index}; "
                        f"{diagnostics}; inspect {candidate_dir}"
                    )
                    break
                choice = group.get("candidate", max(valid, key=lambda i: scores[i]))
                if type(choice) is not int or choice not in valid:
                    report_failure(product, f"invalid mask choice for group {index}: {choice}")
                    break
                combined |= masks[choice]
                group_results.append({"selected_index": choice, "scores": {
                    str(i): float(scores[i]) for i in valid}})
        if len(group_results) != len(groups):
            continue
        if combined.all():
            report_failure(product, "union of mask groups covers the whole canvas")
            continue
        save_png(root / "processed/overlays" / f"{product}.png", overlay(image, combined))
        save_json(root / "processed/sam_candidates" / product / "prediction.json",
                  {"prompts": groups, "effective_prompts": [
                      {key: value.tolist() if isinstance(value, np.ndarray) else value
                       for key, value in args.items()} for args in arguments],
                   "groups": group_results, "model_config": model_config, "checkpoint_sha256": model_hash,
                   "image_sha256": row["image_sha256"]})
        save_png(foreground_path, mask_image(combined))
        print(f"{product}: review processed/overlays/{product}.png", flush=True)
    if failures:
        raise ValueError(
            f"{len(planned) - len(failures)}/{len(planned)} foreground masks generated. "
            f"Failed products: {', '.join(failures)}"
        )
    return len(planned)
