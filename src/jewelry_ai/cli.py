import argparse
import json
import platform
import shutil
from pathlib import Path

from .data import prepare
from .generation import DiffusionBackend, checked_masks, download_models, jobs, run_job, run_smoke
from .io import load_json, read_csv, save_json
from .masking import RADII, approve, build_masks
from .segmentation import segment

EXPERIMENT = Path("configs/experiment.json")
MODEL_MANIFEST = Path("models/model_snapshots.json")


def parser():
    cli = argparse.ArgumentParser(description="Jewelry dataset and inpainting experiments")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    prep = commands.add_parser("prepare")
    prep.add_argument("--source", type=Path, default=Path("jewelry_dataset"))
    prep.add_argument("--labels", type=Path)
    prep.add_argument("--exclusions", type=Path, default=Path("configs/selection_exclusions.csv"))
    prep.add_argument("--selection", type=Path, help="CSV with explicitly selected image paths and reasons")
    prep.add_argument("--data", type=Path, default=Path("data"))

    sam = commands.add_parser("segment")
    sam.add_argument("--split", choices=("all", "calibration", "test"), default="all")
    sam.add_argument("--pilot", action="store_true", help="Segment only the eight calibration pilot products")
    sam.add_argument("--product", action="append")
    sam.add_argument("--prompts", type=Path)
    sam.add_argument("--checkpoint", type=Path, required=True)
    sam.add_argument("--model-config", default="configs/sam2.1/sam2.1_hiera_b+.yaml")
    sam.add_argument("--device", default="cuda")
    sam.add_argument("--overwrite", action="store_true")
    review = commands.add_parser("review")
    review.add_argument("--product", required=True, action="append")
    review.add_argument("--manual", type=Path)
    mask = commands.add_parser("masks")
    mask.add_argument("--allow-unreviewed", action="store_true")
    mask.add_argument("--no-thin-protection", action="store_true")
    fetch = commands.add_parser("download-models")
    fetch.add_argument("--config", type=Path, default=EXPERIMENT)
    fetch.add_argument("--models", type=Path, default=MODEL_MANIFEST)

    for name in ("generate", "pilot", "smoke", "mask-ablation"):
        run = commands.add_parser(name)
        run.add_argument("--config", type=Path, default=EXPERIMENT)
        run.add_argument("--models", type=Path, default=MODEL_MANIFEST)
        run.add_argument("--output", type=Path, default=Path("results") / name)
        run.add_argument("--device", default="cuda")
        run.add_argument("--dry-run", action="store_true")
        run.add_argument("--allow-unreviewed", action="store_true",
                         help="Use valid automatic masks even if human review is pending")
        if name == "generate":
            run.add_argument("--split", choices=("all", "calibration", "test"), required=True)
            run.add_argument("--edit-radius", type=int, choices=RADII,
                             help="Override the experiment config's edit radius")
        if name != "smoke":
            run.add_argument("--resume", action="store_true")
            run.add_argument("--retry-failed", action="store_true")
    for name in ("segment", "review", "masks", "generate", "pilot", "smoke", "mask-ablation"):
        commands.choices[name].add_argument("--data", type=Path, default=Path("data"))
    return cli


def doctor():
    report = {"python": platform.python_version(), "system": platform.platform(),
              "disk_free_bytes": shutil.disk_usage(Path.cwd()).free}
    try:
        import torch
    except ImportError:
        report["torch"] = "not installed"
    else:
        report.update(torch=torch.__version__, cuda_build=torch.version.cuda,
                      gpus=[{"name": torch.cuda.get_device_name(index),
                             "vram_bytes": torch.cuda.get_device_properties(index).total_memory}
                            for index in range(torch.cuda.device_count())])
    print(json.dumps(report, indent=2))


def filter_products(rows, products):
    if not products:
        return rows
    selected = [row for row in rows if row["product_id"] in products]
    missing = set(products) - {row["product_id"] for row in selected}
    if missing:
        raise ValueError(f"Unknown or filtered out product IDs: {sorted(missing)}")
    return selected


def pilot_only(planned):
    """Mask ablation compares only the eight reviewed pilot products, one per category and difficulty."""
    selected = [job for job in planned if job.row["pilot"] == "1"]
    if len({(job.row["category"], job.row["level"]) for job in selected}) != 8:
        raise ValueError("Expected one pilot product per category and difficulty")
    return selected


def execute(args):
    command = args.command
    if command == "doctor":
        doctor()
        return 0
    if command == "prepare":
        labels = args.labels or args.source / "dataset_selections_labels.csv"
        rows = prepare(args.source, labels, args.data, args.exclusions, args.selection)
        print(f"{len(rows)} products in {args.data / 'manifests/metadata.csv'}")
        return 0
    if command == "download-models":
        download_models(load_json(args.config), args.models)
        print(args.models)
        return 0
    if command == "masks":
        records = build_masks(args.data, args.allow_unreviewed, not args.no_thin_protection)
        print(f"{len(records)} edit masks in {args.data / 'manifests/masks.csv'}")
        return 0

    rows = read_csv(args.data / "manifests/metadata.csv")
    if command == "review":
        if args.manual and len(set(args.product)) != 1:
            raise ValueError("A manual PNG can only be applied to one product")
        for row in filter_products(rows, args.product):
            approve(args.data, row, args.manual)
        return 0
    if command == "segment":
        selected = [row for row in rows if (args.split == "all" or row["split"] == args.split)
                    and (not args.pilot or row["pilot"] == "1")]
        prompts = load_json(args.prompts) if args.prompts else {}
        if not isinstance(prompts, dict) or set(prompts) - {row["product_id"] for row in rows}:
            raise ValueError("Prompt overrides must be keyed by known product IDs")
        count = segment(args.data, filter_products(selected, args.product), prompts, args.checkpoint,
                        args.model_config, args.device, args.overwrite)
        print(f"{count} foreground masks generated")
        return 0

    config = load_json(args.config)
    if getattr(args, "edit_radius", None) is not None:
        config["edit_radius"] = args.edit_radius
    planned = jobs(rows, config, command, getattr(args, "split", "all"))
    if command == "mask-ablation":
        planned = pilot_only(planned)
    print(json.dumps({"mode": command, "products": len({job.row["product_id"] for job in planned}),
                      "candidates": len(planned), "edit_radii": sorted({job.radius for job in planned})},
                     ensure_ascii=False), flush=True)
    if args.dry_run:
        return 0
    masks = checked_masks(args.data, planned, args.allow_unreviewed)
    if command == "smoke":
        report = args.output / "smoke.json"
        save_json(report, {"status": "running"})
        try:
            backend = DiffusionBackend(config, load_json(args.models), args.device)
            run_smoke(args.data, args.output, planned, masks, backend)
        except Exception as exc:
            if load_json(report)["status"] == "running":
                save_json(report, {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
            raise
        print(f"GPU smoke passed. See {args.output / 'smoke.json'}")
        return 0

    pending_mask_products = sorted({product for (product, _), row in masks.items()
                                    if row["mask_review_status"] == "pending"})
    if pending_mask_products:
        print(f"Using masks pending review for {len(pending_mask_products)} products", flush=True)
    backend = DiffusionBackend(config, load_json(args.models), args.device)
    records = []
    for index, job in enumerate(planned, 1):
        record = run_job(args.data, args.output, job, masks[job.row["product_id"], job.radius],
                         backend, args.resume, args.retry_failed)
        print(f'{index}/{len(planned)} {job.row["product_id"]} {job.variant} '
              f'{job.actual_seed} {job.radius}px {record["status"]}', flush=True)
        records.append(record)
    failed = sum(record["status"] == "failed" for record in records)
    save_json(args.output / f"summary-{command}-{getattr(args, 'split', 'all')}.json",
              {"planned": len(planned), "success": len(records) - failed, "failed": failed,
               "allow_unreviewed": args.allow_unreviewed, "pending_mask_products": pending_mask_products,
               "candidate_ids": [record["candidate_id"] for record in records]})
    return int(failed > 0)


def main():
    cli = parser()
    try:
        return execute(cli.parse_args())
    except (FileNotFoundError, ImportError, ValueError, RuntimeError) as exc:
        cli.exit(1, f"{type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
