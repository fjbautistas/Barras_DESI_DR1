"""Error per galaxy (barras/errors.py): the table is read at x̂ = 1.233 a_eps / PSF; no error below x̂ = 2."""
import numpy as np

from barras import errors


def test_reads_the_bin():
    # a_eps = 5″, PSF = 1.3″ → x̂ = 4.74, bin 4–5
    assert np.isclose(errors.log_error("a_even", 5.0, 1.3), np.hypot(0.0099, 0.0094))
    assert np.isclose(errors.log_error("a_eps", 5.0, 1.3), np.hypot(0.0150, 0.0164))


def test_edges():
    assert np.isnan(errors.log_error("a_even", 1.0, 1.3))  # x̂ = 0.95 < 2: unresolved
    assert np.isnan(errors.log_error("a_even", np.nan, 1.3))
    assert np.isnan(errors.log_error("a_even", 5.0, np.nan))
    assert np.isclose(errors.log_error("a_even", 20.0, 1.0), np.hypot(0.0099, 0.0071))  # beyond the bank: last bin
