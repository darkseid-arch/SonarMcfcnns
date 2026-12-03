# Dataset layout

The paper uses side-scan sonar images collected with a Shark-S450D sonar in
Qingdao, China. Targets (airplane / shipwreck) are annotated red and the
background black with LabelMe, producing binary masks.

Place your data like this:

```
data/
├── images/                 # sonar images (.png / .jpg / .tif)
│   ├── 0001.png
│   └── ...
├── masks/                  # binary masks, same filename as the image
│   ├── 0001.png            # 0 = background, 255 (or 1) = target
│   └── ...
├── train.txt               # one image filename per line
├── val.txt
└── test.txt
```

Example `train.txt`:

```
0001.png
0002.png
```

The paper splits the dataset into 4120 training / 932 validation / 1125 test
images. Since the original sonar dataset is not publicly released with the
paper, this repository does **not** ship the data. Any binary sonar segmentation
dataset following the layout above can be used.

For a quick smoke test without real data, run:

```bash
python examples/demo.py
```

which generates synthetic sonar-like images on the fly.
