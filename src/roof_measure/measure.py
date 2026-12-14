"""Convert a roof mask to real-world measurements."""
import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RoofMeasurement:
    footprint_area_m2: float
    surface_area_m2: float  # footprint corrected for pitch
    perimeter_m: float
    length_m: float  # long side of min-area rectangle
    width_m: float


def pitch_factor(pitch_deg: float) -> float:
    """Slope area multiplier: 1/cos(pitch)."""
    return 1.0 / math.cos(math.radians(pitch_deg))


def measure_mask(mask: np.ndarray, gsd_m: float, pitch_deg: float = 0.0) -> RoofMeasurement:
    """gsd_m = metres per pixel (ground sample distance) of the image."""
    m = mask.astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("empty mask: no roof found")
    c = max(contours, key=cv2.contourArea)
    footprint = float(m.sum()) * gsd_m**2
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    return RoofMeasurement(
        footprint_area_m2=footprint,
        surface_area_m2=footprint * pitch_factor(pitch_deg),
        perimeter_m=cv2.arcLength(c, True) * gsd_m,
        length_m=max(w, h) * gsd_m,
        width_m=min(w, h) * gsd_m,
    )
