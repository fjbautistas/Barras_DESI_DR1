"""
Fourier modes of the light: end of the bar by its phase, and bar width
(Ohta et al. 1990; Aguerri et al. 2000; Rosas-Guevara et al. 2022).

On each circle of radius r the light is written as
    I(r, φ) = A0(r) + Σ_m [a_m(r) cos mφ + b_m(r) sin mφ].
A0 is the axisymmetric light (bulge + disk); the bar lives in the even modes
m = 2, 4, 6. Inside the bar the m = 2 phase is constant; where it starts to
turn, the bar has ended. The image minus A0 has no bulge nor disc (they are
round): the bar width is measured there.
"""
import warnings

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import find_peaks, savgol_filter

M_MAX = 6


def polar_modes(img, mask, x0, y0, rmax, n_phi=360, m_max=M_MAX):
    """A0 and (a_m, b_m) for m = 1..m_max on circles r = 1..rmax px.

    Each circle is sampled at n_phi angles; masked samples are dropped and the
    coefficients are a least-squares fit, so a masked star does not bias them.
    φ is counted from +x, counter-clockwise (the photutils convention).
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


def phase_scatter(r, a0, a, b, r_min, a2_min=0.2, window=10, order=2):
    """Smoothed A2/A0 and the running standard deviation of the m = 2 phase φ2 [rad].

    A2/A0 and φ2 are smoothed with a Savitzky–Golay filter (window, order); the
    scatter σφ(r) = std of φ2 from the first maximum of A2/A0 ≥ a2_min beyond r_min
    out to r (NaN before that maximum, or everywhere without one).
    Returns r, A2/A0, σφ on the radii where the modes are finite.
    """
    a2, phi = np.hypot(a[:, 1], b[:, 1]) / a0, np.unwrap(np.arctan2(b[:, 1], a[:, 1])) / 2
    ok = np.isfinite(a2) & np.isfinite(phi)
    r, sigma = r[ok], np.full(ok.sum(), np.nan)
    if ok.sum() <= window:
        return r, a2[ok], sigma
    a2, phi = savgol_filter(a2[ok], window, order), savgol_filter(phi[ok], window, order)
    peaks = find_peaks(a2)[0]
    peaks = peaks[(r[peaks] >= r_min) & (a2[peaks] >= a2_min)]
    if peaks.size:
        i = peaks[0]
        sigma[i:] = [np.std(phi[i:k + 1]) for k in range(i, len(r))]
    return r, a2, sigma


def phase_end(r, a0, a, b, r_min, tol=0.1, **kw):
    """Last radius where the m = 2 phase is still constant (the bar has not ended), in units of r:
    the last radius before σφ (phase_scatter) exceeds tol [rad]. NaN without an A2 maximum
    or if the phase never turns."""
    r, _, sigma = phase_scatter(r, a0, a, b, r_min, **kw)
    turned = np.flatnonzero(sigma > tol)
    return r[turned[0] - 1] if turned.size else np.nan


def bar_phase(r, a0, a, b, r_min, a2_min=0.2, window=10, order=2):
    """Bar axis from the Fourier modes [rad, image frame]: the smoothed m = 2 phase φ2 at the
    first maximum of A2/A0 ≥ a2_min beyond r_min (as in phase_scatter). NaN without one."""
    a2, phi = np.hypot(a[:, 1], b[:, 1]) / a0, np.unwrap(np.arctan2(b[:, 1], a[:, 1])) / 2
    ok = np.isfinite(a2) & np.isfinite(phi)
    if ok.sum() <= 12:
        return np.nan
    r, a2, phi = r[ok], savgol_filter(a2[ok], window, order), savgol_filter(phi[ok], window, order)
    peaks = find_peaks(a2)[0]
    peaks = peaks[(r[peaks] >= r_min) & (a2[peaks] >= a2_min)]
    return phi[peaks[0]] if peaks.size else np.nan


def even_half_max(r, a0, a, b, t, r_min, frac=0.5):
    """Half-maximum radius of the even excess along the axis at angle t [rad, image frame], in units of r.

    L(r) = Σ_{m=2,4,6} [a_m cos mt + b_m sin mt] is I − A0 rebuilt with the even modes only, along
    the bar axis (smoothed, Savitzky–Golay 7, 2). From its maximum beyond r_min, the first radius where
    L drops below frac × max (linear interpolation). NaN if t is NaN, L never drops, or max ≤ 0.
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
    """Image minus its axisymmetric light A0(r) at the points (x, y) [px]: what is left
    is the bar, the arms and the rings; the bulge and the disc, being round, are gone."""
    ok = np.isfinite(a0)  # rings with every pixel masked have no A0: interpolate over the others
    if ok.sum() < 2:
        return np.full(np.shape(x), np.nan)
    return map_coordinates(img, [y, x], order=1, cval=np.nan) - np.interp(np.hypot(x - x0, y - y0), r[ok], a0[ok])


def _fwhm(prof, i_axis):
    """Full width at half maximum [px] of the peak next to i_axis: the contiguous samples
    above half the peak, with the two half-maximum crossings interpolated linearly.
    NaN when the 7 central samples are all NaN or the peak is not above zero (no bar light
    left after removing A0): there is no width to measure in that cut."""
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


def bar_width(img, x0, y0, r, a0, a_eps, phi_bar, at=(0.5, 0.75), half_width=2):
    """Bar full width [px]: mean FWHM of the cuts across the bar at ±at × a_eps.

    Each cut is a line perpendicular to the bar (phi_bar, deg from +x), with 1 px steps,
    on the image minus A0 (residual), averaging 2 half_width + 1 parallel lines; its width
    is the FWHM. Masked pixels (NaN in img) are left out of the average. The width is the
    observed one: it includes the PSF. Near the centre the bulge dominates, so the cuts are
    taken at half and three quarters of the bar length.
    """
    if not (np.isfinite(a_eps) and np.isfinite(phi_bar)):
        return np.nan
    t = np.deg2rad(phi_bar)
    v = np.arange(-int(a_eps), int(a_eps) + 1)  # across the bar [px]
    widths = []
    for f in at:
        for s in (-1, 1):
            u = s * f * a_eps + np.arange(-half_width, half_width + 1)[:, None]  # along the bar
            x, y = x0 + u * np.cos(t) - v * np.sin(t), y0 + u * np.sin(t) + v * np.cos(t)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # mean of an all-masked column: NaN
                prof = np.nanmean(residual(img, x, y, x0, y0, r, a0), 0)
            widths.append(_fwhm(prof, int(a_eps)))
    widths = np.array(widths, float)
    widths = widths[np.isfinite(widths) & (widths > 0)]  # cuts with no measurable width are left out
    return float(widths.mean()) if widths.size else np.nan
