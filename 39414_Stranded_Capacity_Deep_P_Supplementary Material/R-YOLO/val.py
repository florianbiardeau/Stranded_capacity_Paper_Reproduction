"""Evaluate local R-YOLO weights on a named dataset split."""
import argparse
import os
from pathlib import Path
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--annotations", help="Optional COCO ground-truth JSON for COCO AP")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", default="runs/val")
    parser.add_argument("--name", default="r-yolo11-l")
    args = parser.parse_args()
    from ultralytics import YOLO
    model = YOLO(str(Path(args.weights).expanduser().resolve(strict=True)), task="detect")
    state = {}
    if args.annotations:
        def capture(validator):
            state["predictions"] = validator.jdict
            state["files"] = validator.dataloader.dataset.im_files
        model.add_callback("on_val_end", capture)
    model.val(data=str(Path(args.data).expanduser().resolve(strict=True)),
              split=args.split, imgsz=args.imgsz, batch=args.batch, device=args.device,
              workers=args.workers, rect=False, conf=0.001, iou=0.7, max_det=300,
              half=False, save_json=bool(args.annotations), plots=False,
              project=str(Path(args.project).resolve()), name=args.name)

    if args.annotations:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        gt = COCO(str(Path(args.annotations).expanduser().resolve(strict=True)))
        image_ids = {Path(im["file_name"]).stem: im["id"] for im in gt.dataset["images"]}
        prediction_ids = {str(int(k)) if k.isnumeric() else k: v for k, v in image_ids.items()}
        category_ids = {c["name"].strip(): c["id"] for c in gt.dataset["categories"]}
        class_map = {i + 1: category_ids[name.strip()] for i, name in model.names.items()}
        predictions = [
            {**p, "image_id": prediction_ids[str(p["image_id"])],
             "category_id": class_map[p["category_id"]]}
            for p in state["predictions"]
        ]
        results = gt.loadRes(predictions)
        evaluator = COCOeval(gt, results, "bbox")
        evaluator.params.imgIds = [image_ids[Path(f).stem] for f in state["files"]]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

if __name__ == "__main__":
    main()
