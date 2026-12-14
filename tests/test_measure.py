import numpy as np
import pytest

from roof_measure.measure import measure_mask, pitch_factor


def test_rectangle_area_and_pitch():
    mask = np.zeros((100, 100), bool)
    mask[10:60, 10:30] = True  # 50 x 20 px
    r = measure_mask(mask, gsd_m=0.1, pitch_deg=30)
    assert r.footprint_area_m2 == pytest.approx(10.0)  # 1000 px * 0.01
    assert r.surface_area_m2 == pytest.approx(10.0 * pitch_factor(30))
    assert r.length_m == pytest.approx(5.0, abs=0.2)


def test_empty_mask():
    with pytest.raises(ValueError):
        measure_mask(np.zeros((10, 10), bool), 0.1)
