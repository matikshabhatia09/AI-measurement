"""Roof segmentation. Swap `Segmenter` implementations for a real ML model."""
from typing import Protocol

import cv2
import numpy as np


class Segmenter(Protocol):
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Return a boolean HxW mask where True = roof pixel."""


class ThresholdSegmenter:
    """Baseline placeholder: Otsu threshold + largest blob.

    Replace with a trained model (e.g. SAM, a U-Net on roof datasets) for
    real use. Any callable image -> bool mask works.
    """

    def __call__(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
        if n <= 1:
            return np.zeros(gray.shape, bool)
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return labels == biggest


class SamSegmenter:
    """Prompted segmentation with Meta's Segment Anything (ViT-B).

    `point` is an (x, y) pixel click on the roof of interest.
    """

    def __init__(self, point, checkpoint="models/sam_vit_b.pth"):
        from segment_anything import SamPredictor, sam_model_registry

        self.point = point
        self.predictor = SamPredictor(sam_model_registry["vit_b"](checkpoint=checkpoint))

    def __call__(self, image: np.ndarray) -> np.ndarray:
        self.predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        masks, scores, _ = self.predictor.predict(
            point_coords=np.array([self.point]),
            point_labels=np.array([1]),
            multimask_output=True,
        )
        return masks[int(np.argmax(scores))]
