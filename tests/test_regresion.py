"""Regression: three DESI r cutouts must give the validated bar (tests/data/expected.json).
Run from the repository root: python -m pytest tests  (≈ 15 s)."""
import json
from pathlib import Path

import numpy as np
import pytest

from barras.measure import measure_fits

DATA = Path(__file__).parent / "data"
EXPECTED = json.loads((DATA / "expected.json").read_text())


@pytest.mark.parametrize("tid", EXPECTED)
def test_bar(tid):
    exp = EXPECTED[tid]
    got = measure_fits(DATA / f"{tid}_desi_r.fits", z=exp["z"], pixscale=0.262)
    for key, value in exp.items():
        if key not in ("case", "z"):
            assert np.isclose(got[key], np.nan if value is None else value, rtol=1e-5, equal_nan=True), (key, exp["case"])
