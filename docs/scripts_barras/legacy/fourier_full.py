"""
Superseded Fourier length and width of the bar (Ohta et al. 1990; Aguerri et al. 2000): the bar
ends where φ2 departs by more than dphi from its value at the first A2/A0 peak; the width is the
FWHM across the image of the even modes. The current method is barras/fourier.py.
"""
import numpy as np
from scipy.ndimage import median_filter, rotate
from scipy.signal import find_peaks


def amplitude_phase(a, b, m):
    """Amplitude I_m and phase φ_m [deg, 0–180/m] of mode m."""
    return np.hypot(a[:, m - 1], b[:, m - 1]), np.rad2deg(np.arctan2(b[:, m - 1], a[:, m - 1]) / m) % (360 / m)


def bar_length(r, a0, a, b, r_min, dphi=10.0, a2_min=0.2, smooth=5):
    """φ2(r) [deg], the first A2/A0 peak beyond r_min (a2_max, r_a2_max, phi2_bar) and a_phase [px]."""
    i2, phi2 = amplitude_phase(a, b, 2)
    a2 = median_filter(i2 / a0, smooth, mode="nearest")
    out = {"phi2": phi2, "a_phase": np.nan, "a2_max": np.nan, "r_a2_max": np.nan, "phi2_bar": np.nan}
    peaks = find_peaks(np.nan_to_num(a2, nan=-np.inf))[0]
    peaks = peaks[(peaks >= np.searchsorted(r, r_min)) & (a2[peaks] >= a2_min)]
    if not len(peaks):
        return out
    j = peaks[0]
    out.update(a2_max=a2[j], r_a2_max=r[j], phi2_bar=phi2[j])
    off = (np.arange(len(r)) > j) & (np.abs((phi2 - phi2[j] + 90) % 180 - 90) > dphi)
    if off.any():
        out["a_phase"] = r[np.flatnonzero(off)[0]]
    return out


def bar_width(shape, x0, y0, r, a, b, a_bar, phi_bar, at=(0.5, 0.75), half_width=2):
    """Mean FWHM [px, contiguous pixels] of the even-mode image (m = 2, 4, 6 inside a_bar) across the
    bar at ±at × a_bar, each cut the mean of 2 half_width + 1 columns."""
    yy, xx = np.indices(shape)
    rr, pp = np.hypot(xx - x0, yy - y0), np.arctan2(yy - y0, xx - x0)
    bo, inside = np.zeros(shape), rr <= a_bar
    for m in (2, 4, 6):
        am = np.interp(rr[inside], r, np.nan_to_num(a[:, m - 1]))
        bm = np.interp(rr[inside], r, np.nan_to_num(b[:, m - 1]))
        bo[inside] += am * np.cos(m * pp[inside]) + bm * np.sin(m * pp[inside])
    c = (np.array(shape) - 1) / 2
    rot = rotate(np.roll(bo, (int(round(c[0] - y0)), int(round(c[1] - x0))), axis=(0, 1)), phi_bar, reshape=False, order=1)
    i_axis, widths = int(round(c[0])), []
    for f in at:
        for s in (-1, 1):
            xc = int(round(c[1] + s * f * a_bar))
            prof = rot[:, xc - half_width:xc + half_width + 1].mean(1)
            ip = i_axis - 3 + np.argmax(prof[i_axis - 3:i_axis + 4])
            lo = hi = ip
            while lo > 0 and prof[lo - 1] >= prof[ip] / 2:
                lo -= 1
            while hi < len(prof) - 1 and prof[hi + 1] >= prof[ip] / 2:
                hi += 1
            widths.append(hi - lo + 1)
    return float(np.mean(widths))
