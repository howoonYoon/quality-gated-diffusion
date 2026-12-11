import copy
import importlib.metadata
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from filelock import FileLock
from PIL import Image

from .data import CATEGORIES, LEVELS, SIZE, split_counts
from .io import digest, fingerprint, load_json, read_csv, read_png, save_json, save_png
from .masking import RADII, binary_mask, is_reviewed

VARIANTS = ("sdxl30", "lcm8", "lcm4", "lcm4_alt")


@dataclass(frozen=True)
class Job:
    row: dict
    base_seed: int
    actual_seed: int
    variant: str
    radius: int


def scheduler_settings(config):
    # Diffusers tracks implicit defaults in a set-derived list that can change order across processes.
    return {key: value for key, value in config.items() if not key.startswith("_")}


def render_output(output, source, edit, composite_protected):
    result = Image.fromarray(np.round(output.clip(0, 1) * 255).astype(np.uint8))
    return Image.composite(result, source, edit) if composite_protected else result


def pilot_rows(rows):
    """The eight reviewed calibration products, one per category and difficulty."""
    selected = sorted((row for row in rows if row["split"] == "calibration" and row["pilot"] == "1"),
                      key=lambda row: row["product_id"])
    if len(selected) != 8 or len({(row["category"], row["level"]) for row in selected}) != 8:
        raise ValueError("Expected one pilot product per category and difficulty")
    return selected


def jobs(rows, config, mode, split="all"):
    calibration = split_counts(len(rows))
    group_size = len(rows) // (len(CATEGORIES) * len(LEVELS))
    actual = Counter((row["category"], row["level"], row["split"]) for row in rows)
    expected = {(category, level, name): count for (category, level), calibration_count in calibration.items()
                for name, count in (("calibration", calibration_count), ("test", group_size - calibration_count))}
    if len({row["product_id"] for row in rows}) != len(rows) or actual != expected:
        raise ValueError("Product IDs and category/difficulty splits must match the cohort design")
    seeds = config["base_seeds"]
    offset = config["alternate_seed_offset"]
    if (len(seeds) != 3 or len(set(seeds + [seed + offset for seed in seeds])) != 6
            or any(type(seed) is not int or not 0 <= seed < 2**64
                   for seed in seeds + [seed + offset for seed in seeds])):
        raise ValueError("Expected three distinct base seeds and three distinct alternate seeds")
    if set(config["methods"]) != set(VARIANTS):
        raise ValueError("Expected all four candidate variants")
    if config["edit_radius"] not in RADII:
        raise ValueError("edit_radius must be 0, 2 or 4")
    selected = sorted((row for row in rows if split == "all" or row["split"] == split),
                      key=lambda row: row["product_id"])
    radii, variants = (config["edit_radius"],), VARIANTS
    if mode in {"pilot", "smoke"}:
        selected = [row for row in rows if row["split"] == "calibration" and row["pilot"] == "1"]
        pilot_rows(rows)
        if mode == "smoke":
            selected = selected[:1]
            variants = ("lcm4", "sdxl30", "lcm4", "lcm8")
        seeds = seeds[:1]
    elif mode == "mask-ablation":
        # Only the eight reviewed pilot products; the other calibration masks are not needed.
        selected = pilot_rows(rows)
        radii, variants, seeds = RADII, ("sdxl30", "lcm4"), seeds[:1]
    return [Job(row, seed, seed + (offset if variant == "lcm4_alt" else 0), variant, radius)
            for row in selected for seed in seeds for radius in radii for variant in variants]


def download_models(config, destination):
    from huggingface_hub import snapshot_download

    paths = {}
    for key, patterns in {
        "model": ["*.json", "*.txt", "*.model", f"*.{config['variant']}.safetensors"],
        "adapter": [config["adapter_weight"]],
    }.items():
        snapshot = Path(snapshot_download(config[key], revision=config[f"{key}_revision"],
                                          allow_patterns=patterns))
        paths[key] = {"repo": config[key], "requested_revision": config[f"{key}_revision"],
                      "snapshot": str(snapshot), "revision": snapshot.name}
    save_json(destination, paths)
    return paths


class DiffusionBackend:
    def __init__(self, config, models, device):
        import torch
        from diffusers import LCMScheduler, StableDiffusionXLInpaintPipeline
        from peft.tuners.tuners_utils import BaseTunerLayer

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Generation requires a visible CUDA GPU")
        self.config = config
        self.dtype = config["dtype"]
        if self.dtype not in {"float16", "bfloat16"}:
            raise ValueError("Use float16 or bfloat16 for CUDA inference")
        if self.dtype == "bfloat16":
            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError(f"{device} does not support bfloat16")
        for key in ("model", "adapter"):
            record = models[key]
            if (record["repo"] != config[key]
                    or record["requested_revision"] != config[f"{key}_revision"]
                    or Path(record["snapshot"]).name != record["revision"]
                    or not re.fullmatch(r"[0-9a-f]{40}", record["revision"])):
                raise ValueError(f"{key}: regenerate the model manifest for this config")
        self.pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            models["model"]["snapshot"], torch_dtype=getattr(torch, self.dtype),
            variant=config["variant"], local_files_only=True, use_safetensors=True)
        self.baseline_class = type(self.pipe.scheduler)
        self.baseline_config = copy.deepcopy(dict(self.pipe.scheduler.config))
        self.lcm_class = LCMScheduler
        self.lcm_config = dict(LCMScheduler.from_config(self.baseline_config).config)
        self.pipe.load_lora_weights(models["adapter"]["snapshot"], weight_name=config["adapter_weight"],
                                    adapter_name="lcm", local_files_only=True)
        self.pipe.set_adapters("lcm", adapter_weights=1.0)
        self.layers = [layer for model in (self.pipe.unet, self.pipe.text_encoder, self.pipe.text_encoder_2)
                       if model is not None for layer in model.modules()
                       if isinstance(layer, BaseTunerLayer)]
        if not any(isinstance(layer, BaseTunerLayer) for layer in self.pipe.unet.modules()):
            raise RuntimeError("The LCM adapter did not load into the UNet")
        self.pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.stack = {name: importlib.metadata.version(name) for name in
                      ("torch", "diffusers", "transformers", "peft", "accelerate", "safetensors",
                       "huggingface-hub", "Pillow", "numpy")}
        self.stack["cuda"] = torch.version.cuda
        self.hardware = {"name": torch.cuda.get_device_name(self.device),
                         "capability": torch.cuda.get_device_capability(self.device),
                         "total_vram": torch.cuda.get_device_properties(self.device).total_memory}
        self.model = {key: {name: models[key][name] for name in ("repo", "revision")}
                      for key in ("model", "adapter")}
        self.model["in_channels"] = self.pipe.unet.config.in_channels
        self.model["variant"] = config["variant"]
        self.model["adapter_weight"] = config["adapter_weight"]
        self.code_hash = fingerprint({name: digest(Path(__file__).with_name(name)) for name in
                                      ("generation.py", "masking.py", "io.py")})

    def settings(self, job, masks):
        lcm = job.variant != "sdxl30"
        row = job.row
        return {"product_id": row["product_id"], "split": row["split"], "variant": job.variant,
                "base_seed": job.base_seed, "actual_seed": job.actual_seed,
                "source_sha256": row["sha256"], "input_sha256": row["image_sha256"],
                "edit_sha256": masks["edit_mask_sha256"], "foreground_sha256": masks["foreground_sha256"],
                "radius": job.radius, "thin_protection": masks["thin_protection"],
                "prompt": row["prompt"], "negative_prompt": self.config["negative_prompt"],
                "resolution": list(SIZE), "dtype": self.dtype, "strength": self.config["strength"],
                "composite_protected": self.config["composite_protected"], "generator_device": "cpu",
                "model": self.model, "lcm_enabled": lcm, "adapter_scale": 1.0 if lcm else 0.0,
                "scheduler": (self.lcm_class if lcm else self.baseline_class).__name__,
                "scheduler_config": scheduler_settings(self.lcm_config if lcm else self.baseline_config),
                "stack": self.stack, "hardware": self.hardware, "code_hash": self.code_hash,
                **self.config["methods"][job.variant]}

    def generate(self, image, edit, settings):
        torch = self.torch
        lcm = settings["lcm_enabled"]
        if lcm:
            self.pipe.enable_lora()
            self.pipe.scheduler = self.lcm_class.from_config(self.lcm_config)
        else:
            self.pipe.disable_lora()
            self.pipe.scheduler = self.baseline_class.from_config(self.baseline_config)
        if (type(self.pipe.scheduler).__name__ != settings["scheduler"]
                or any(layer.disable_adapters == lcm for layer in self.layers)
                or lcm and any("lcm" not in layer.active_adapters for layer in self.layers)):
            raise RuntimeError("Scheduler or LoRA state differs from requested settings")
        effective = 0
        final_latents = None

        def count_steps(pipe, step, timestep, tensors):
            nonlocal effective, final_latents
            effective += 1
            final_latents = tensors["latents"]
            return tensors

        generator = torch.Generator(device="cpu").manual_seed(settings["actual_seed"])
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        start = perf_counter()
        with torch.inference_mode():
            output = self.pipe(prompt=settings["prompt"], negative_prompt=settings["negative_prompt"],
                               image=image, mask_image=edit, width=SIZE[0], height=SIZE[1],
                               strength=settings["strength"], guidance_scale=settings["guidance"],
                               num_inference_steps=settings["steps"], generator=generator,
                               callback_on_step_end=count_steps,
                               callback_on_step_end_tensor_inputs=["latents"], output_type="np").images[0]
        torch.cuda.synchronize(self.device)
        stats = {"generation_ms": (perf_counter() - start) * 1000, "effective_steps": effective,
                 "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                 "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device)}
        if (final_latents is None or not torch.isfinite(final_latents).all().item()
                or output.shape != (*SIZE[::-1], 3) or not np.isfinite(output).all()):
            raise RuntimeError("Invalid output or non-finite latents")
        if settings["strength"] == 1.0 and effective != settings["steps"]:
            raise RuntimeError(f"Expected {settings['steps']} denoising iterations, observed {effective}")
        return render_output(output, image, edit, settings["composite_protected"]), stats


def checked_masks(root, planned, allow_unreviewed):
    masks = read_csv(root / "manifests/masks.csv")
    by_key = {(row["product_id"], int(row["edit_radius"])): row for row in masks}
    if len(by_key) != len(masks):
        raise ValueError("Duplicate mask manifest entries")
    checked = {}
    verified_images = set()
    for job in planned:
        row = job.row
        product = row["product_id"]
        key = product, job.radius
        if key in checked:
            continue
        mask = by_key.get(key)
        if (not mask or mask["image_sha256"] != row["image_sha256"]
                or mask["fg_mask_path"] != row["fg_mask_path"]
                or not (allow_unreviewed or is_reviewed(root, row))):
            raise ValueError(f"{product}: missing, stale or unreviewed mask for {job.radius}px")
        if product not in verified_images:
            if digest(root / row["image_path"]) != row["image_sha256"]:
                raise ValueError(f"{product}: image checksum mismatch")
            verified_images.add(product)
        fg_path, edit_path = root / row["fg_mask_path"], root / mask["edit_mask_path"]
        if (digest(fg_path) != mask["foreground_sha256"]
                or digest(edit_path) != mask["edit_mask_sha256"]):
            raise ValueError(f"{product}: mask checksum mismatch. Rebuild edit masks.")
        fg, edit = binary_mask(fg_path), binary_mask(edit_path)
        if not edit[~fg].all() or (job.radius == 0 and edit[fg].any()):
            raise ValueError(f"{product}: invalid edit mask polarity")
        checked[key] = mask
    return checked


def cached_record(directory, settings):
    try:
        record = load_json(directory / "record.json")
        candidate_id = fingerprint(settings)
        if record["candidate_id"] != candidate_id or fingerprint(record["settings"]) != candidate_id:
            return None
        if record["status"] == "failed":
            return record
        image = directory / "image.png"
        if (record["status"] != "success" or not image.is_file()
                or digest(image) != record["image_sha256"]):
            return None
        read_png(image, "RGB", SIZE)
        return record
    except (OSError, KeyError, TypeError, ValueError):
        return None


def run_job(root, out, job, mask, backend, resume, retry_failed):
    settings = backend.settings(job, mask)
    candidate_id = fingerprint(settings)
    directory = out / "candidates" / candidate_id
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".lock"), timeout=0):
        previous = cached_record(directory, settings)
        if previous:
            if previous["status"] == "success" and resume:
                return previous
            if previous["status"] == "failed" and not retry_failed:
                return previous
        record = {"candidate_id": candidate_id, "settings": settings,
                  **{key: settings[key] for key in ("product_id", "split", "base_seed", "actual_seed", "variant")},
                  "config_hash": fingerprint({key: value for key, value in settings.items()
                                             if key not in {"product_id", "split", "base_seed",
                                                            "actual_seed", "source_sha256", "input_sha256",
                                                            "edit_sha256", "foreground_sha256"}}),
                  "hardware_id": fingerprint(settings["hardware"])}
        try:
            start = perf_counter()
            image = read_png(root / job.row["image_path"], "RGB", SIZE)
            edit = read_png(root / mask["edit_mask_path"], "L", SIZE)
            record["preprocess_ms"] = (perf_counter() - start) * 1000
            result, stats = backend.generate(image, edit, settings)
            image_path = directory / "image.png"
            save_png(image_path, result)
            record.update(stats, status="success", image_sha256=digest(image_path),
                          image_path=image_path.relative_to(out).as_posix())
        except (RuntimeError, ValueError, OSError) as exc:
            record.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        save_json(directory / "record.json", record)
        return record


def run_smoke(root, out, planned, masks, backend):
    samples, outputs = [], []
    for index, job in enumerate(planned):
        mask = masks[job.row["product_id"], job.radius]
        settings = backend.settings(job, mask)
        image = read_png(root / job.row["image_path"], "RGB", SIZE)
        edit = read_png(root / mask["edit_mask_path"], "L", SIZE)
        result, stats = backend.generate(image, edit, settings)
        name = f"{index}_{job.variant}.png"
        save_png(out / name, result)
        samples.append({**stats, "settings": settings, "image_path": name})
        outputs.append(np.asarray(result, dtype=np.int16))
    delta = np.abs(outputs[0] - outputs[2])
    switched = float(np.abs(outputs[0] - outputs[1]).mean())
    passed = bool(delta.max() <= 2 and switched > 0)
    save_json(out / "smoke.json", {"status": "passed" if passed else "failed", "samples": samples,
                                  "lcm4_repeat_max_pixel_delta": int(delta.max()),
                                  "lcm4_vs_baseline_mean_pixel_delta": switched})
    if not passed:
        raise RuntimeError("GPU smoke output comparison failed. Inspect smoke.json.")
