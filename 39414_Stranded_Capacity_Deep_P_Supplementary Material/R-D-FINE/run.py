"""Portable launchers for the four recovered R-D-FINE experiments."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {'visdrone_l': {'dataset': 'VisDrone', 'config': 'configs/visdrone_l.yml'}, 'visdrone_m': {'dataset': 'VisDrone', 'config': 'configs/visdrone_m.yml'}, 'visdrone_s': {'dataset': 'VisDrone', 'config': 'configs/visdrone_s.yml'}, 'tt100k_l': {'dataset': 'TT100K', 'config': 'configs/tt100k_l.yml'}}


def prepare(args):
    experiments = EXPERIMENTS
    spec = experiments[args.experiment]
    cfg = yaml.safe_load((ROOT / spec["config"]).read_text(encoding="utf-8"))
    data_root = Path(args.data_root).expanduser().resolve()
    split = args.split or ("val" if args.mode == "train" and spec["dataset"] == "VisDrone" else "test")
    if spec["dataset"] == "TT100K" and split != "test":
        raise ValueError("TT100K has train/test annotations; no val split is supplied.")
    if args.mode == "train" and spec["dataset"] == "VisDrone" and split != "val":
        raise ValueError("VisDrone training validates on val. Use eval --split test for the paper table.")
    if args.mode == "train" and args.max_images:
        raise ValueError("--max-images is only for evaluation.")
    if args.mode == "eval" and (args.resume or args.tuning or args.amp):
        raise ValueError("Use --checkpoint for evaluation; --resume/--tuning/--amp are training options.")
    if args.mode == "train" and args.checkpoint:
        raise ValueError("Use --resume or --tuning for training.")
    if args.max_images < 0:
        raise ValueError("--max-images must be nonnegative.")

    for key in ("train_dataloader", "val_dataloader"):
        ds = cfg[key]["dataset"]
        ds["img_folder"] = str(data_root / ds["img_folder"])
        ds["ann_file"] = str(data_root / ds["ann_file"])
        if args.batch_size is not None:
            if args.batch_size < 1:
                raise ValueError("--batch-size must be positive.")
            cfg[key]["total_batch_size"] = args.batch_size
        if args.workers is not None:
            if args.workers < 0:
                raise ValueError("--workers must be nonnegative.")
            cfg[key]["num_workers"] = args.workers
    ds = cfg["val_dataloader"]["dataset"]
    ds["img_folder"] = str(data_root / spec["dataset"] / split / "images")
    ann_name = split + (".json" if spec["dataset"] == "VisDrone" else "_0indexed.json")
    ds["ann_file"] = str(data_root / spec["dataset"] / split / ann_name)
    cfg["HGNetv2"]["local_model_dir"] = str(ROOT / "checkpoints/backbone")
    cfg["use_amp"] = (bool(cfg.get("use_amp")) if args.amp is None else args.amp) if args.mode == "train" else False
    if args.mode == "eval":
        cfg["use_ema"] = args.weights == "ema"
    cfg["use_wandb"] = False
    if args.epochs is not None:
        if args.epochs < 1:
            raise ValueError("--epochs must be positive.")
        cfg["epochs"] = args.epochs
    if args.smoke_test:
        if args.mode != "train" or args.resume or args.tuning:
            raise ValueError("--smoke-test runs one short training epoch from random initialization.")
        cfg["epochs"] = 1
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else ROOT / "runs" / args.experiment / (args.mode + "_" + stamp)
    cfg["output_dir"] = str(output)
    checkpoint = None
    if args.mode == "eval":
        checkpoint = Path(args.checkpoint).expanduser().resolve()
    elif args.resume:
        checkpoint = Path(args.resume).expanduser().resolve()
    if args.resume and not args.output_dir:
        output = checkpoint.parent
        cfg["output_dir"] = str(output)
    tuning = Path(args.tuning).expanduser().resolve() if args.tuning else None
    return spec, cfg, split, output, checkpoint, tuning


def main():
    experiments = EXPERIMENTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["eval", "train"])
    parser.add_argument("--experiment", choices=sorted(experiments), required=True)
    parser.add_argument("--data-root", default=os.getenv("RD_FINE_DATA_ROOT", str(ROOT / "data")),
                        help="Directory containing VisDrone/ and TT100K/.")
    parser.add_argument("--checkpoint", help="Checkpoint produced by training (required for eval).")
    training = parser.add_mutually_exclusive_group()
    training.add_argument("--resume", help="Resume training with optimizer state.")
    training.add_argument("--tuning", help="Explicit initialization checkpoint for fine-tuning.")
    parser.add_argument("--weights", choices=["ema", "model"], default="ema", help="Evaluation branch.")
    parser.add_argument("--split", choices=["val", "test"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                        help="Training only; default follows the YAML. Evaluation uses FP32.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, help="Override training epochs; default follows the YAML.")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Train one epoch on 128 real images and validate on 8 images.")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--max-images", type=int, default=0,
                        help="Evaluate the first N images as a smoke test; 0 evaluates the complete split.")
    parser.add_argument("--output-dir")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved settings without running.")
    args = parser.parse_args()
    if args.mode == "eval" and not args.checkpoint:
        parser.error("eval requires --checkpoint /path/to/trained_checkpoint.pth")
    try:
        spec, cfg, split, output, checkpoint, tuning = prepare(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(yaml.safe_dump({"experiment": args.experiment, "mode": args.mode, "split": split,
                             "checkpoint": str(checkpoint) if checkpoint else None,
                             "tuning": str(tuning) if tuning else None, "config": cfg}, sort_keys=False))
        return

    for key in (["train_dataloader", "val_dataloader"] if args.mode == "train" else ["val_dataloader"]):
        for field in ("img_folder", "ann_file"):
            path = Path(cfg[key]["dataset"][field])
            if not path.exists():
                parser.error(f"Missing dataset path: {path}")
    for path in (checkpoint, tuning):
        if path is not None and not path.is_file():
            parser.error(f"Missing checkpoint: {path}")
    if output.exists() and not (args.mode == "train" and args.resume):
        parser.error(f"Output exists: {output}. Choose a new --output-dir.")
    output.mkdir(parents=True, exist_ok=bool(args.resume))
    annotations = json.loads(Path(cfg["val_dataloader"]["dataset"]["ann_file"]).read_text(encoding="utf-8"))
    full_count = len(annotations["images"])
    if args.smoke_test:
        for key in ("train_dataloader", "val_dataloader"):
            data = cfg[key]["dataset"]
            subset = json.loads(Path(data["ann_file"]).read_text(encoding="utf-8"))
            count = max(128 if key == "train_dataloader" else 8, cfg[key]["total_batch_size"])
            subset["images"] = subset["images"][:count]
            ids = {im["id"] for im in subset["images"]}
            subset["annotations"] = [a for a in subset["annotations"] if a["image_id"] in ids]
            path = output / (key + "_smoke_annotations.json")
            path.write_text(json.dumps(subset), encoding="utf-8")
            data["ann_file"] = str(path)
        annotations = json.loads(Path(cfg["val_dataloader"]["dataset"]["ann_file"]).read_text(encoding="utf-8"))
    if args.max_images:
        annotations["images"] = annotations["images"][:args.max_images]
        ids = {im["id"] for im in annotations["images"]}
        annotations["annotations"] = [a for a in annotations["annotations"] if a["image_id"] in ids]
        subset_path = output / "subset_annotations.json"
        subset_path.write_text(json.dumps(annotations), encoding="utf-8")
        cfg["val_dataloader"]["dataset"]["ann_file"] = str(subset_path)
    if not annotations["images"]:
        parser.error("The evaluation split is empty.")
    resolved = output / "resolved_config.yml"
    resolved.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    metadata = {
        "experiment": args.experiment, "mode": args.mode, "split": split,
        "evaluation_images": len(annotations["images"]), "complete_split_images": full_count,
        "is_full_evaluation": args.mode == "eval" and not args.max_images, "smoke_test": args.smoke_test, "checkpoint": str(checkpoint) if checkpoint else None,
        "checkpoint_branch": args.weights if args.mode == "eval" else None,
        "effective_amp": cfg["use_amp"], "use_ema": cfg["use_ema"], "seed": args.seed,
        "configured_num_classes": cfg["num_classes"], "annotation_num_classes": len(annotations["categories"]),
        "input_size": cfg["eval_spatial_size"],
    }
    (output / "run_info.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Starting {args.mode}: {args.experiment}; outputs: {output}", flush=True)
    os.environ["WANDB_MODE"] = "disabled"
    os.chdir(ROOT)
    from engine_train import main as engine_main
    engine_main(argparse.Namespace(
        config=str(resolved), resume=str(checkpoint) if checkpoint else None,
        tuning=str(tuning) if tuning else None, device=args.device, seed=args.seed,
        use_amp=cfg["use_amp"], output_dir=str(output), summary_dir=None,
        test_only=args.mode == "eval", update=None, print_method="builtin", print_rank=0, local_rank=0,
    ))
    if args.mode == "eval":
        import numpy as np
        import torch
        evaluation = torch.load(output / "eval.pth", map_location="cpu", weights_only=False)
        precision = np.asarray(evaluation["precision"])
        def metric(iou, area):
            values = precision[iou, :, :, area, -1]
            values = values[values > -1]
            return float(values.mean() * 100) if values.size else None
        observed = dict(AP=metric(slice(None), 0), AP50=metric(0, 0), APs=metric(slice(None), 1),
                        APm=metric(slice(None), 2), APl=metric(slice(None), 3))
        expected = spec.get("paper_percent", {}) if split == "test" and not args.max_images else {}
        metadata.update(
            observed_percent=observed, paper_percent=expected,
            delta_from_paper_points={k: observed[k] - v for k, v in expected.items() if observed[k] is not None},
        )
        (output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print("RESULT " + json.dumps(metadata))
    print(f"Run directory: {output}")


if __name__ == "__main__":
    main()

