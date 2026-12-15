from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from jewelry_ai.data import CATEGORIES, LEVELS, SIZE, apply_selection_split, normalize, stratify
from jewelry_ai.cli import pilot_only
from jewelry_ai.generation import cached_record, checked_masks, jobs, render_output, run_job, scheduler_settings
from jewelry_ai.io import digest, fingerprint, load_json, read_csv, save_csv, save_png
from jewelry_ai.masking import approve, binary_mask, build_masks, edit_masks, mask_image
from jewelry_ai.segmentation import foreground_candidates, prompt_args, segment


@pytest.fixture
def cohort():
    rows = [{"product_id": f"{category}-{level}-{i}", "category": category, "level": level}
            for category in CATEGORIES for level in LEVELS for i in range(10)]
    stratify(rows)
    return [{**row, "pilot": str(row["pilot"])} for row in rows]


def test_split_and_candidate_counts(cohort):
    reversed_rows = list(reversed([row.copy() for row in cohort]))
    stratify(reversed_rows)
    assert {row["product_id"]: row["split"] for row in cohort} == {
        row["product_id"]: row["split"] for row in reversed_rows}
    assert Counter(row["split"] for row in cohort) == {"calibration": 24, "test": 56}
    config = load_json(Path(__file__).parents[1] / "configs/experiment.json")
    core = jobs(cohort, config, "generate")
    assert len(core) == len({(job.row["product_id"], job.actual_seed, job.variant) for job in core}) == 960
    assert Counter(job.row["split"] for job in core) == {"calibration": 288, "test": 672}
    assert all(job.actual_seed - job.base_seed == (100000 if job.variant == "lcm4_alt" else 0)
               for job in core)
    assert len(jobs(cohort, config, "pilot")) == 32
    assert len(pilot_only(jobs(cohort, config, "mask-ablation"))) == 48
    assert [job.variant for job in jobs(cohort, config, "smoke")] == ["lcm4", "sdxl30", "lcm4", "lcm8"]


def test_reselected_cohort_keeps_balanced_pilot(cohort):
    rows = [row for row in cohort if int(row["product_id"].rsplit("-", 1)[1]) < 5]
    stratify(rows)
    rows = [{**row, "pilot": str(row["pilot"])} for row in rows]
    config = load_json(Path(__file__).parents[1] / "configs/experiment.json")
    assert Counter(row["split"] for row in rows) == {"calibration": 12, "test": 28}
    assert Counter(row["level"] for row in rows if row["split"] == "calibration") == {"easy": 6, "diff": 6}
    assert all(sum(row["category"] == category and row["split"] == "calibration" for row in rows) == 3
               for category in CATEGORIES)
    assert Counter(job.row["split"] for job in jobs(rows, config, "generate")) == {
        "calibration": 144, "test": 336}
    assert len(jobs(rows, config, "pilot")) == 32
    ablation = pilot_only(jobs(rows, config, "mask-ablation"))
    assert len(ablation) == 48
    assert {job.row["product_id"] for job in ablation} == {
        row["product_id"] for row in rows if row["pilot"] == "1"}
    assert Counter((job.variant, job.radius) for job in ablation) == {
        (variant, radius): 8 for variant in ("sdxl30", "lcm4") for radius in (0, 2, 4)}
    with pytest.raises(ValueError, match="cohort design"):
        jobs([{**rows[0], "split": "invalid"}, *rows[1:]], config, "generate")


def test_fixed_selection_keeps_previous_assignments(cohort):
    rows = [{**row, "source_id": row["product_id"]} for row in cohort]
    saved = {row["source_id"]: {"split": row["split"], "pilot": row["pilot"]} for row in rows}
    reordered = list(reversed(rows))
    apply_selection_split(reordered, saved)
    assert all(saved[row["source_id"]] == {"split": row["split"], "pilot": str(row["pilot"])}
               for row in reordered)
    test_id = next(key for key, entry in saved.items() if entry["split"] == "test")
    saved[test_id]["pilot"] = "1"
    with pytest.raises(ValueError, match="pilot design"):
        apply_selection_split(rows, saved)


def test_normalize_exif_alpha_and_source_integrity(tmp_path):
    path = tmp_path / "input.png"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGBA", (40, 20), (0, 0, 0, 0)).save(path, exif=exif)
    original_hash = digest(path)
    original, canvas, source_size, box = normalize(path)
    assert digest(path) == original_hash
    assert source_size == (40, 20)
    assert original.size == (20, 40)
    assert original.getpixel((0, 0)) == (255, 255, 255)
    assert canvas.mode == "RGB" and canvas.size == SIZE
    assert box == (256, 0, 768, 1024)


def test_polarity_thin_chain_hole_and_monotonicity():
    fg = np.zeros((90, 90), dtype=bool)
    fg[10:60, 10:60] = True
    fg[25:45, 25:45] = False
    fg[35:38, 60:86] = True
    fg[75:77, 20:65] = True
    masks, inner, outer, metrics = edit_masks(fg)
    assert np.array_equal(masks[0], ~fg)
    assert all(edit.shape == fg.shape and edit[~fg].all() for edit in masks.values())
    assert not masks[4][35:38, 68:86].any()
    assert not masks[4][75:77, 20:65].any()
    assert masks[4][25:45, 25:45].all()
    assert np.all(~masks[0] | masks[2]) and np.all(~masks[2] | masks[4])
    assert inner.any() and outer.any() and not (inner & outer).any()
    assert 0 < metrics["thin_ratio"] < 1 and metrics["perimeter_sq_area"] > 0
    unprotected, *_ = edit_masks(fg, protect_thin=False)
    assert unprotected[4][75:77, 20:65].all()


@pytest.mark.parametrize("fill", (0, 255, 128))
def test_invalid_masks(tmp_path, fill):
    path = tmp_path / "mask.png"
    save_png(path, Image.new("L", (10, 10), fill))
    with pytest.raises(ValueError):
        binary_mask(path, (10, 10))


def test_protected_composite_keeps_source_pixels():
    edit = np.array([[False, True], [True, False]])
    source = Image.new("RGB", (2, 2), (8, 10, 13))
    generated = np.ones((2, 2, 3), dtype=float)
    result = np.asarray(render_output(generated, source, mask_image(edit), True))
    assert np.array_equal(result[~edit], np.asarray(source)[~edit])
    assert (result[edit] == 255).all()


def test_manual_review_checksum_and_mask_manifest(tmp_path):
    image_path = tmp_path / "product.png"
    save_png(image_path, Image.new("RGB", SIZE, "white"))
    row = {"product_id": "ring-unit", "image_path": image_path.name,
           "image_sha256": digest(image_path), "fg_mask_path": "foreground.png"}
    save_csv(tmp_path / "manifests/metadata.csv", [row])
    mask = np.zeros(SIZE[::-1], dtype=bool)
    mask[123:234, 345:456] = True
    manual_path = tmp_path / "manual.png"
    save_png(manual_path, mask_image(mask))
    approve(tmp_path, row, manual_path)
    assert len(build_masks(tmp_path)) == 3
    job = SimpleNamespace(row=row, radius=0)
    checked_masks(tmp_path, [job], False)
    manifest = read_csv(tmp_path / "manifests/masks.csv")
    assert {entry["mask_review_status"] for entry in manifest} == {"manual"}
    assert manifest[0]["inner_edit_pixels"] == "0"
    mask[1, 1] = True
    save_png(tmp_path / row["fg_mask_path"], mask_image(mask))
    with pytest.raises(ValueError, match="unreviewed"):
        checked_masks(tmp_path, [job], False)


def test_cache_skip_retry_and_corruption(tmp_path):
    save_png(tmp_path / "source.png", Image.new("RGB", SIZE))
    save_png(tmp_path / "edit.png", Image.new("L", SIZE))
    job = SimpleNamespace(row={"image_path": "source.png"})
    mask = {"edit_mask_path": "edit.png"}
    settings = dict(product_id="ring-unit", split="test", base_seed=42, actual_seed=42,
                    variant="sdxl30", hardware={"name": "mock"}, prompt="beige")
    calls = []

    def generate(image, edit, config):
        calls.append(config)
        if len(calls) == 1:
            raise RuntimeError("mock failure")
        return image, {"effective_steps": 30}

    backend = SimpleNamespace(settings=lambda *args: settings, generate=generate)
    run_options = (tmp_path, tmp_path, job, mask, backend)
    assert run_job(*run_options, resume=True, retry_failed=False)["status"] == "failed"
    assert run_job(*run_options, resume=True, retry_failed=False)["status"] == "failed"
    record = run_job(*run_options, resume=True, retry_failed=True)
    assert record["status"] == "success"
    assert run_job(*run_options, resume=True, retry_failed=False) == record
    assert len(calls) == 2
    image_path = tmp_path / record["image_path"]
    image_path.write_bytes(b"corrupt")
    assert cached_record(image_path.parent, settings) is None
    assert run_job(*run_options, resume=True, retry_failed=False)["status"] == "success"
    assert len(calls) == 3
    assert fingerprint(settings) != fingerprint({**settings, "actual_seed": 43})
    assert scheduler_settings({"beta_end": 0.012, "_use_default_values": ["b", "a"]}) == {"beta_end": 0.012}


def test_prompt_coordinates_and_labels():
    default = [0, 0, 1023, 1023]
    assert np.array_equal(prompt_args({}, default)["box"], default)
    point_only = prompt_args({"points": [[100, 200, 1], [5, 8, 0]]}, default)
    assert point_only["box"] is None
    assert point_only["point_labels"].tolist() == [1, 0]
    with pytest.raises(ValueError):
        prompt_args({"points": [[1024, 6, 1]]}, default)


def test_foreground_selection_rejects_backdrop_and_wrong_clicks():
    foreground = np.zeros((64, 64), dtype=bool)
    foreground[20:40, 20:40] = True
    wrong_object = foreground.copy()
    wrong_object[3:7, 3:7] = True
    masks = [~foreground, foreground, wrong_object]
    scores = [0.99, 0.7, 0.95]
    assert foreground_candidates(masks, scores, prompt_args({}, [0, 0, 63, 63]), (0, 0, 64, 64)) == [1, 2]
    clicks = prompt_args({"points": [[25, 25, 1], [5, 5, 0]]}, [0, 0, 63, 63])
    assert foreground_candidates(masks, scores, clicks, (0, 0, 64, 64)) == [1]
    inferred = prompt_args({"points": [[25, 25, 1], [5, 5, 0], [59, 5, 0], [5, 59, 0]]}, [0, 0, 63, 63])
    rejected = {}
    assert foreground_candidates(masks, scores, inferred, (0, 0, 64, 64),
                                 automatic=True, rejected=rejected) == [1, 2]
    assert "missed product clicks=1" in rejected[0]


def test_segment_continues_after_rejected_product(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    save_png(source, Image.new("RGB", SIZE, "white"))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"fixture")
    rows = [
        {"product_id": product, "image_path": source.name, "image_sha256": digest(source),
         "fg_mask_path": f"{product}.png", "content_box": "0 0 1024 1024"}
        for product in ("rejected", "accepted")
    ]
    foreground = np.zeros(SIZE[::-1], dtype=bool)
    foreground[400:600, 400:600] = True
    masks = iter(((~foreground)[None], foreground[None]))
    predictor = SimpleNamespace(set_image=lambda image: None, predict=lambda **kwargs: (next(masks), [0.9], None))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setitem(sys.modules, "sam2.build_sam", SimpleNamespace(build_sam2=lambda *args, **kwargs: None))
    monkeypatch.setitem(sys.modules, "sam2.sam2_image_predictor",
                        SimpleNamespace(SAM2ImagePredictor=lambda model: predictor))
    prompts = {row["product_id"]: [{"points": [[512, 512, 1], [32, 32, 0]]}] for row in rows}

    with pytest.raises(ValueError, match="1/2 foreground masks generated. Failed products: rejected"):
        segment(tmp_path, rows, prompts, checkpoint, "fixture", "cpu")

    assert not (tmp_path / "rejected.png").exists()
    assert (tmp_path / "processed/sam_candidates/rejected/0_0.png").is_file()
    assert np.array_equal(binary_mask(tmp_path / "accepted.png"), foreground)
