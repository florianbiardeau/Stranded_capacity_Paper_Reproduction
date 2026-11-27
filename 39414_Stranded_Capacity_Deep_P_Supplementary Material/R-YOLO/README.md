# R-YOLOv11-L training

Training source for the P2-only R-YOLOv11-L model, based on the bundled
Ultralytics 8.3.180 implementation. The VisDrone model has 997,850 parameters
and 46.6 GFLOPs at 960 pixels.

## Install

Tested with Linux, Python 3.8, PyTorch 2.0.0, CUDA 11.8 and an RTX 4090.
Create a Python 3.8 environment and run:

~~~bash
python -m pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
~~~

Run the commands below from this repository. They import the bundled
implementation directly.

## Dataset

Prepare images and YOLO labels in parallel images/ and labels/ directories.
Each label row is: class_id center_x center_y width height; coordinates are
normalized to [0, 1], and class IDs start at zero.

Create a dataset YAML outside this repository, for example:

~~~yaml
path: /absolute/path/to/VisDrone
train: train/images
val: valid/images
test: test/images
names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
~~~

## Train

~~~bash
python train.py --data /absolute/path/to/data.yaml --device 0
~~~

The default configuration uses 960-pixel images, batch size 8, SGD, an initial
learning rate of 0.01, linear decay to 0.0001, weight decay 0.0005, three warmup
epochs and AMP disabled. Training uses 300 epochs by default.
Use --epochs to override the training duration.

Training starts with random initialization. To initialize matching layers from
local pretrained weights, add --weights /absolute/path/to/weights.pt.
The architecture YAML defines explicit channel widths; the internal scale key
s is part of its parser configuration.

Results and weights are written to runs/train/r-yolo11-l/ (or the next available
numbered directory). Use --project and --name to select an output directory.
For lower GPU memory use, set --batch 4. Multiple GPUs can be selected with
--device 0,1. Additional hyperparameters are in configs/train.yaml.

To resume an interrupted run with its saved training settings:

~~~bash
python train.py --data /absolute/path/to/data.yaml --resume /absolute/path/to/last.pt --device 0
~~~

## Evaluate

~~~bash
python val.py --data /absolute/path/to/data.yaml --weights /absolute/path/to/best.pt --split test
~~~

This prints Ultralytics detection metrics. To also compute COCO AP, AP50 and
AP by object size against external COCO annotations:

~~~bash
python val.py --data /absolute/path/to/data.yaml --weights /absolute/path/to/best.pt --split test --annotations /absolute/path/to/test.json
~~~

The COCO evaluation uses maxDets=[1, 10, 100]. Category names must match the
dataset YAML; annotation image filenames must match the evaluated images.

## License

The bundled Ultralytics source retains its AGPL-3.0 license; see LICENSE.
