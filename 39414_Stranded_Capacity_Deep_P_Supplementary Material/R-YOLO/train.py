"""Train R-YOLOv11-L with the bundled Ultralytics implementation."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

ROOT = Path(__file__).resolve().parent
os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="YOLO dataset YAML (train, val, names)")
    parser.add_argument("--model", default=str(ROOT / "configs/r-yolo11-l.yaml"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="r-yolo11-l")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--weights", help="Optional local weights for initialization")
    group.add_argument("--resume", help="Local last.pt checkpoint to resume")
    args = parser.parse_args()

    import yaml
    from ultralytics import YOLO

    data = str(Path(args.data).expanduser().resolve(strict=True))
    options = yaml.safe_load((ROOT / "configs/train.yaml").read_text())
    options.update(data=data, device=args.device, workers=args.workers, seed=args.seed,
                   project=str(Path(args.project).resolve()), name=args.name)
    for key in ("epochs", "imgsz", "batch"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    if args.resume:
        model = YOLO(str(Path(args.resume).expanduser().resolve(strict=True)), task="detect")
        resume_options = dict(resume=True, data=data, device=args.device)
        for key in ("imgsz", "batch"):
            if getattr(args, key) is not None:
                resume_options[key] = getattr(args, key)
        model.train(**resume_options)
    else:
        model = YOLO(str(Path(args.model).expanduser().resolve(strict=True)), task="detect")
        if args.weights:
            model.load(str(Path(args.weights).expanduser().resolve(strict=True)))
        model.train(**options)

if __name__ == "__main__":
    main()
