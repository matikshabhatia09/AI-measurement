# roof-measure

AI-assisted roof measurement from aerial/drone imagery.

Pipeline: image → segmentation mask (`segment.py`) → real-world metrics (`measure.py`).

```
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" && pytest
roof-measure data/house.jpg --gsd 0.1 --pitch 25 --save-mask mask.png
```

`--gsd` (metres/pixel) is required for correct scale. The default segmenter is a
naive threshold baseline; plug in a real model (SAM, U-Net) via the `Segmenter` protocol.
