import argparse
import json
from dataclasses import asdict

import cv2

from .measure import measure_mask
from .segment import SamSegmenter, ThresholdSegmenter


def main() -> None:
    p = argparse.ArgumentParser(description="Measure a roof from an aerial image")
    p.add_argument("image")
    p.add_argument("--gsd", type=float, required=True, help="metres per pixel")
    p.add_argument("--pitch", type=float, default=0.0, help="roof pitch in degrees")
    p.add_argument("--save-mask", help="write mask PNG for visual checking")
    p.add_argument("--click", help="x,y pixel on the roof; enables SAM")
    a = p.parse_args()

    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"cannot read image: {a.image}")
    if a.click:
        x, y = (int(v) for v in a.click.split(","))
        seg = SamSegmenter((x, y))
    else:
        seg = ThresholdSegmenter()
    mask = seg(img)
    if a.save_mask:
        cv2.imwrite(a.save_mask, mask.astype("uint8") * 255)
    print(json.dumps(asdict(measure_mask(mask, a.gsd, a.pitch)), indent=2))
