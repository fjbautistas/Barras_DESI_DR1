"""
Fourier modes of the light on circles (Ohta et al. 1990; Aguerri et al. 2000):
    I(r, φ) = A0(r) + Σ_m [a_m(r) cos mφ + b_m(r) sin mφ],
with φ from +x, counter-clockwise (photutils). A0 is the axisymmetric light (bulge + disc); the bar
lives in the even modes. The bar ends where the m = 2 phase stops being constant (Rosas-Guevara
et al. 2022); its width is measured on the image minus A0, where the round bulge and disc are gone.
"""
import warnings

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import find_peaks, savgol_filter

M_MAX = 6


def polar_modes(img, mask, x0, y0, rmax, n_phi=360, m_max=M_MAX):
    """r = 1..rmax [px], A0(r) and a_m(r), b_m(r) for m = 1..m_max (arrays of shape (len(r), m_max)).

    Least-squares fit to n_phi samples per circle without the masked ones; NaN where more than 20 %
    of the circle is masked.
    """
    data = np.where(mask, np.nan, img)
    phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    m = np.arange(1, m_max + 1)
    design = np.column_stack([np.ones_like(phi), np.cos(np.outer(phi, m)), np.sin(np.outer(phi, m))])
    r = np.arange(1, int(rmax) + 1, dtype=float)
    coef = np.full((len(r), 1 + 2 * m_max), np.nan)
    for i, ri in enumerate(r):
        vals = map_coordinates(data, [y0 + ri * np.sin(phi), x0 + ri * np.cos(phi)], order=1, cval=np.nan)
        ok = np.isfinite(vals)
        if ok.sum() > 0.8 * n_phi:
            coef[i] = np.linalg.lstsq(design[ok], vals[ok], rcond=None)[0]
    return r, coef[:, 0], coef[:, 1:1 + m_max], coef[:, 1 + m_max:]


def _m2(r, a0, a, b):
    """r, A2/A0 and the m = 2 phase φ2 [rad] where both are finite."""
    a2, phi = np.hypot(a[:, 1], b[:, 1]) / a0, np.unwrap(np.arctan2(b[:, 1], a[:, 1])) / 2
    ok = np.isfinite(a2) & np.isfinite(phi)
    return r[ok], a2[ok], phi[ok]


def _first_peak(r, a2, r_min, a2_min):
    """Index of the first maximum of A2/A0 beyond r_min with A2/A0 ≥ a2_min, or None."""
    peaks = find_peaks(a2)[0]
    peaks = peaks[(r[peaks] >= r_min) & (a2[peaks] >= a2_min)]
    return peaks[0] if peaks.size else None


def phase_scatter(r, a0, a, b, r_min, a2_min=0.2, window=10, order=2):
    """r, smoothed A2/A0 and σφ(r), the standard deviation of φ2 [rad] from the first A2/A0 peak out to r.

    A2/A0 and φ2 are smoothed with a Savitzky–Golay filter (window, order); σφ is NaN before the
    peak, or everywhere without one.
    """
    r, a2, phi = _m2(r, a0, a, b)
    sigma = np.full(len(r), np.nan)
    if len(r) <= window:
        return r, a2, sigma
    a2, phi = savgol_filter(a2, window, order), savgol_filter(phi, window, order)
    i = _first_peak(r, a2, r_min, a2_min)
    if i is not None:
        sigma[i:] = [np.std(phi[i:k + 1]) for k in range(i, len(r))]
    return r, a2, sigma


def phase_end(r, a0, a, b, r_min, tol=0.1, **kw):
    """r_phi, the last radius before σφ exceeds tol [rad], in units of r; NaN if it never does."""
    r, _, sigma = phase_scatter(r, a0, a, b, r_min, **kw)
    turned = np.flatnonzero(sigma > tol)
    return r[turned[0] - 1] if turned.size else np.nan


def bar_phase(r, a0, a, b, r_min, a2_min=0.2, window=10, order=2):
    """Bar axis [rad, image frame]: the smoothed φ2 at the first A2/A0 peak; NaN without one."""
    r, a2, phi = _m2(r, a0, a, b)
    if len(r) <= 12:
        return np.nan
    a2, phi = savgol_filter(a2, window, order), savgol_filter(phi, window, order)
    i = _first_peak(r, a2, r_min, a2_min)
    return np.nan if i is None else phi[i]


def even_half_max(r, a0, a, b, t, r_min, frac=0.5):
    """Radius [units of r] where the even excess along the axis t [rad] drops to frac of its maximum.

    L(r) = Σ_{m=2,4,6} a_m cos mt + b_m sin mt, smoothed (Savitzky–Golay 7, 2); maximum beyond r_min,
    crossing interpolated linearly. NaN if t is NaN, the maximum is ≤ 0 or L never drops.
    """
    ok = np.isfinite(a0) & np.isfinite(a).all(1) & np.isfinite(b).all(1)
    if not np.isfinite(t) or ok.sum() <= 12:
        return np.nan
    r, a, b = r[ok], a[ok], b[ok]
    L = savgol_filter(sum(a[:, m - 1] * np.cos(m * t) + b[:, m - 1] * np.sin(m * t) for m in (2, 4, 6)), 7, 2)
    sel = np.flatnonzero(r >= r_min)
    if not sel.size:
        return np.nan
    j = sel[np.argmax(L[sel])]
    below = np.flatnonzero((np.arange(len(r)) > j) & (L < frac * L[j]))
    if not below.size or L[j] <= 0:
        return np.nan
    k = below[0]
    return float(np.interp(frac * L[j], [L[k], L[k - 1]], [r[k], r[k - 1]]))


def residual(img, x, y, x0, y0, r, a0):
    """Image minus A0(r) at the points (x, y) [px]: the bar, arms and rings, without bulge and disc."""
    ok = np.isfinite(a0)
    if ok.sum() < 2:
        return np.full(np.shape(x), np.nan)
    return map_coordinates(img, [y, x], order=1, cval=np.nan) - np.interp(np.hypot(x - x0, y - y0), r[ok], a0[ok])


def _fwhm(prof, i_axis):
    """FWHM [px] of the peak within 3 samples of i_axis, half-maximum crossings interpolated linearly;
    NaN if those samples are all NaN or the peak is not above zero."""
    core = prof[max(i_axis - 3, 0):i_axis + 4]
    if not np.isfinite(core).any() or np.nanmax(core) <= 0:
        return np.nan
    ip = max(i_axis - 3, 0) + np.nanargmax(core)
    half = prof[ip] / 2
    lo, hi = ip, ip
    while lo > 0 and prof[lo - 1] >= half:
        lo -= 1
    while hi < len(prof) - 1 and prof[hi + 1] >= half:
        hi += 1
    left = lo - (prof[lo] - half) / (prof[lo] - prof[lo - 1]) if lo > 0 else lo - 0.5
    right = hi + (prof[hi] - half) / (prof[hi] - prof[hi + 1]) if hi < len(prof) - 1 else hi + 0.5
    return np.nan_to_num(right, nan=hi + 0.5) - np.nan_to_num(left, nan=lo - 0.5)


def width_cuts(img, x0, y0, r, a0, a_eps, phi_bar, at=(0.5, 0.75), half_width=2):
    """Profiles of the image minus A0 across the bar (phi_bar, deg from +x) at ±at × a_eps [px], 1 px
    steps, each the mean of 2 half_width + 1 parallel lines (NaN pixels left out). The bar axis is at
    index int(a_eps)."""
    t = np.deg2rad(phi_bar)
    v = np.arange(-int(a_eps), int(a_eps) + 1)
    profs = []
    for f in at:
        for s in (-1, 1):
            u = s * f * a_eps + np.arange(-half_width, half_width + 1)[:, None]
            x, y = x0 + u * np.cos(t) - v * np.sin(t), y0 + u * np.sin(t) + v * np.cos(t)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                profs.append(np.nanmean(residual(img, x, y, x0, y0, r, a0), 0))
    return profs


def bar_width(img, x0, y0, r, a0, a_eps, phi_bar, **kw):
    """Observed bar full width [px]: mean FWHM of the cuts of width_cuts with a measurable width.
    Cuts at half and three quarters of the length avoid the bulge."""
    if not (np.isfinite(a_eps) and np.isfinite(phi_bar)):
        return np.nan
    widths = np.array([_fwhm(p, int(a_eps)) for p in width_cuts(img, x0, y0, r, a0, a_eps, phi_bar, **kw)], float)
    widths = widths[np.isfinite(widths) & (widths > 0)]
    return float(widths.mean()) if widths.size else np.nan
