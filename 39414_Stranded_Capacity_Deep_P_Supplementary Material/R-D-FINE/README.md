# R-D-FINE

Training code for R-D-FINE-L/M/S on VisDrone and R-D-FINE-L on TT100K.

## Setup

Linux, Python 3.12, and a compatible NVIDIA GPU/PyTorch environment.

~~~bash
python -m pip install -r requirements.txt
~~~

## Data

Prepare images and COCO-format annotations in your own data directory:

~~~text
datasets/
  VisDrone/
    train/images/
    train/train.json
    val/images/
    val/val.json
    test/images/
    test/test.json
  TT100K/
    train/images/
    train/train_0indexed.json
    test/images/
    test/test_0indexed.json
~~~

VisDrone test files are needed only for test evaluation. Images and annotations are not included.

## Train

~~~bash
DATA_ROOT=/path/to/datasets bash train.sh
~~~

Default: VisDrone, R-D-FINE-L, random initialization, 500 epochs, batch size 4, base input 960, AMP and EMA enabled.

~~~bash
DATA_ROOT=/path/to/datasets bash train.sh visdrone_m
DATA_ROOT=/path/to/datasets bash train.sh visdrone_s
DATA_ROOT=/path/to/datasets bash train.sh tt100k_l
~~~

Use --batch-size, --workers, --device, --epochs, --seed, or --no-amp to override settings. Outputs are saved under runs/<experiment>/train_<timestamp>/.

~~~bash
DATA_ROOT=/path/to/datasets bash train.sh visdrone_l --resume /path/to/run/last.pth
~~~

Resume defaults to the checkpoint directory. For initialization from an existing model, pass --tuning /path/to/checkpoint.pth.

## Evaluate

~~~bash
python run.py eval --experiment visdrone_l --data-root /path/to/datasets \
  --checkpoint /path/to/trained_checkpoint.pth
~~~

## Configuration notes

The available configs retain the original training settings. TT100K uses 500 epochs and random initialization; its historical pretrained initialization was not established. VisDrone retains the existing 20-channel classifier for ten annotated categories. All four configurations passed short real-data training checks; full 500-epoch training was not repeated during packaging.

Upstream copyright and licensing are retained in LICENSE.
