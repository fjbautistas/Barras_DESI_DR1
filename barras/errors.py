"""
Uncertainty of the two bar semi-lengths, a_eps and a_even, one value per galaxy and band, in dex.

Neither method gives an error by itself: both are rules that return one radius. Re-measuring the
image with new sky noise moves a_even by ~0.1 % and a_eps by ~1.5 %, far below what moves them in
practice (the PSF, the band, the structure of the galaxy). So the error is CALIBRATED once, outside
the galaxy, and then READ for each galaxy. Two stages:

1. Calibration (done once; numbers below, script private/pruebas/errores/tabla_final.py):
   - SIGMA_REP, repeatability: the same bar measured on two images (DESI r and z) of the 448 reference
     galaxies (no bit 64, a_eps/PSF ≥ 2.5): σ_rep = p68 of |Δ − median Δ| / √2, Δ = log10(a_r / a_z).
     Per band: 0.015 dex (a_eps), 0.010 dex (a_even).
   - SIGMA_BANK(x), error against a known length: synthetic Ferrers bars injected into real DESI r
     cutouts at known R_true / PSF = x, with R_true the same rule on the bar alone (no PSF, no noise).
     σ_bank = 1.4826 MAD of log10(measured / R_true) in bins of x (even replicas). Validated on the odd
     replicas: |y − μ| ≤ σ for 70 % (a_even) and 71 % (a_eps) of the bars, as fixed beforehand (60–76 %).
     For a_eps the reference is the same R_true, so its σ also holds the bar-to-bar scatter between the
     two definitions: an upper bound.
   - X_FACTOR: R_true ≈ 1.233 a_eps (median in the bank); a_eps, unlike a_even, never jumps to a ring
     or arm, so it is the one used to place a galaxy on the x axis.
2. Use (each galaxy; R_true is not known and not used):
       x̂ = X_FACTOR · a_eps / PSF  →  bin of x̂  →  σ_bank(x̂)
       σ_log = sqrt(σ_rep² + σ_bank(x̂)²)   [dex];   in arcsec, σ_a = a · ln10 · σ_log
   x̂ beyond the bank (> 8): the last bin. x̂ < 2: NaN (in the bank half of those bars fail; the bar is
   not measurable at that resolution).

Not in this error: the bias BIAS(x) (median of log10(measured / R_true), given apart, never subtracted)
and the difference between the two definitions (a_even / a_eps: 0.05 dex scatter), a systematic stated
in the text, as the spread between methods in Cuomo et al. (2019).
The bank is band r only; the table is applied to z as well (assumption, stated).
"""
import numpy as np

X_EDGES = np.array([2.0, 2.5, 3.0, 4.0, 5.0, 8.0])  # bins of x = R_true / PSF
SIGMA_BANK = {"a_eps": np.array([0.0250, 0.0301, 0.0331, 0.0164, 0.0199]),
              "a_even": np.array([0.0147, 0.0203, 0.0120, 0.0094, 0.0071])}
BIAS = {"a_eps": np.array([-0.1341, -0.1174, -0.0947, -0.0672, -0.0451]),
        "a_even": np.array([0.0304, 0.0296, 0.0145, 0.0070, 0.0029])}
SIGMA_REP = {"a_eps": 0.0150, "a_even": 0.0099}
X_FACTOR = 1.233
X_MIN = 2.0


def x_hat(a_eps, psf):
    """Estimated x = R_true / PSF of a galaxy, from a_eps (arcsec) and the PSF FWHM (arcsec)."""
    return X_FACTOR * np.asarray(a_eps, float) / np.asarray(psf, float)


def _bin(x):
    return np.clip(np.searchsorted(X_EDGES, x, side="right") - 1, 0, len(X_EDGES) - 2)


def log_error(length, a_eps, psf):
    """σ_log [dex] of length ("a_eps" or "a_even") for galaxies with a_eps and PSF [arcsec]; NaN if x̂ < X_MIN
    or a_eps / PSF is not finite."""
    x = x_hat(a_eps, psf)
    s = np.sqrt(SIGMA_REP[length] ** 2 + SIGMA_BANK[length][_bin(np.nan_to_num(x))] ** 2)
    return np.where(np.isfinite(x) & (x >= X_MIN), s, np.nan)


def log_bias(length, a_eps, psf):
    """Median bias log10(measured / R_true) [dex] read at x̂, for reference; NaN where log_error is NaN."""
    x = x_hat(a_eps, psf)
    return np.where(np.isfinite(x) & (x >= X_MIN), BIAS[length][_bin(np.nan_to_num(x))], np.nan)
