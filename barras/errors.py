"""
Uncertainty of the bar semi-lengths a_eps and a_even [dex], one value per galaxy and band.

Neither length has an error of its own: both are rules that return one radius, and new sky noise
moves them by only ~0.1 % (a_even) and ~1.5 % (a_eps), far less than the PSF, the band or the
galaxy structure do. The error is therefore calibrated once and then read for each galaxy.

Calibration (once; private/pruebas/errores/tabla_final.py):
    SIGMA_REP   repeatability, the same bar in the DESI r and z images of the 448 reference galaxies
                (no bit 64, a_eps / PSF ≥ 2.5): p68 of |Δ − median Δ| / √2, Δ = log10(a_r / a_z).
    SIGMA_BANK  error against a known length: Ferrers bars injected into real DESI r cutouts at known
                x = R_true / PSF, R_true being the same rule on the bar alone (no PSF, no noise);
                1.4826 MAD of log10(measured / R_true) per bin of x, on the even replicas. Validated on
                the odd ones: |y − μ| ≤ σ for 70 % (a_even) and 71 % (a_eps), as set beforehand (60–76 %).
                For a_eps the reference is the same R_true, so σ also holds the scatter between the two
                definitions: an upper bound.
    X_FACTOR    R_true ≈ 1.233 a_eps (bank median); a_eps, which never jumps to a ring or arm, places
                a galaxy on the x axis.

Use (per galaxy; R_true is neither known nor needed):
    x̂ = X_FACTOR a_eps / PSF,   σ_log = √(σ_rep² + σ_bank(x̂)²) [dex],   σ_a = a ln10 σ_log [arcsec].
    x̂ beyond the bank (> 8) reads the last bin; x̂ < X_MIN gives NaN (half the bank bars fail there).

Not included: the bias BIAS(x) = median log10(measured / R_true), given for reference and never
subtracted, and the difference between the two definitions (a_even / a_eps scatter 0.05 dex), a
systematic of the choice of method (Cuomo et al. 2019). The bank is band r; z uses the same table.
"""
import numpy as np

X_EDGES = np.array([2.0, 2.5, 3.0, 4.0, 5.0, 8.0])
SIGMA_BANK = {"a_eps": np.array([0.0250, 0.0301, 0.0331, 0.0164, 0.0199]),
              "a_even": np.array([0.0147, 0.0203, 0.0120, 0.0094, 0.0071])}
BIAS = {"a_eps": np.array([-0.1341, -0.1174, -0.0947, -0.0672, -0.0451]),
        "a_even": np.array([0.0304, 0.0296, 0.0145, 0.0070, 0.0029])}
SIGMA_REP = {"a_eps": 0.0150, "a_even": 0.0099}
X_FACTOR = 1.233
X_MIN = 2.0


def x_hat(a_eps, psf):
    """Estimated x = R_true / PSF from a_eps and the PSF FWHM [arcsec]."""
    return X_FACTOR * np.asarray(a_eps, float) / np.asarray(psf, float)


def _read(table, a_eps, psf):
    """table[bin of x̂], NaN where x̂ < X_MIN or not finite."""
    x = x_hat(a_eps, psf)
    i = np.clip(np.searchsorted(X_EDGES, np.nan_to_num(x), side="right") - 1, 0, len(X_EDGES) - 2)
    return np.where(np.isfinite(x) & (x >= X_MIN), table[i], np.nan)


def log_error(length, a_eps, psf):
    """σ_log [dex] of length ("a_eps" or "a_even") for galaxies with a_eps and PSF [arcsec]."""
    return _read(np.sqrt(SIGMA_REP[length] ** 2 + SIGMA_BANK[length] ** 2), a_eps, psf)


def log_bias(length, a_eps, psf):
    """Median bias log10(measured / R_true) [dex] at x̂, for reference."""
    return _read(BIAS[length], a_eps, psf)
