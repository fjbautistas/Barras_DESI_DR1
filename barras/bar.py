"""
The bar read from the isophote profiles ε(a), PA(a).

Bar (Marinova & Jogee 2007): the first local maximum of ε beyond a_min with
ε ≥ 0.25 that is followed by a drop of at least 0.1. Its semi-major axis
a_eps_peak is the radius of the ε peak (Erwin 2005, lower limit; measure.py caps it at r_phi to give a_eps); its PA is the bar
orientation.

Angles in degrees, in the image frame of photutils (from +x, counter-clockwise).
"""
import numpy as np
from astropy.cosmology import Planck18
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from barras.isophotes import GOOD_STOP


def axis_diff(x, y):
    """Difference between two axis orientations [deg], in [0, 90]."""
    return np.abs((np.asarray(x) - y + 90) % 180 - 90)


def profiles(t, pixscale):
    """a [arcsec], ε and PA [deg, 0–180] of the converged isophotes."""
    ok = np.isin(np.array(t["stop_code"]), GOOD_STOP)
    return (np.array(t["sma"])[ok] * pixscale, np.array(t["ellipticity"])[ok],
            np.array(t["pa"])[ok] % 180)


def bar_candidates(a, eps, a_min, deps=0.1, eps_bar_min=0.25, smooth=3):
    """Indices of the ε peaks that qualify as a bar, inner first: local maxima of ε
    (median-smoothed over smooth points) beyond a_min, with ε ≥ eps_bar_min and followed
    by a drop of at least deps."""
    eps_s = median_filter(eps, smooth, mode="nearest")
    peaks = find_peaks(eps_s)[0]
    peaks = peaks[(a[peaks] >= a_min) & (eps_s[peaks] >= eps_bar_min)]
    return [i for i in peaks if (eps_s[i + 1:] < eps_s[i] - deps).any()]


def bar_from_profile(a, eps, pa, a_min, deps=0.1, dpa=10.0, eps_bar_min=0.25):
    """Radius of the ε peak a_eps_peak [arcsec], ellipticity, PA, the radii of all the candidate peaks
    a_cand [arcsec] and quality flags:
    flag_eps  ε_bar ≥ eps_bar_min
    flag_end  ε drops by deps or PA turns by dpa beyond a_eps_peak (the bar ends)
    flag_pa   PA constant within dpa over a_eps_peak/2 ≤ a ≤ a_eps_peak
    """
    cand = bar_candidates(a, eps, a_min, deps, eps_bar_min)
    inner = np.flatnonzero(a >= a_min)
    if not inner.size:  # no isophote beyond a_min (small or faint galaxy): nothing to measure
        return {"a_eps_peak": np.nan, "eps_bar": np.nan, "pa_bar": np.nan, "a_cand": a[cand],
                "flag_eps": False, "flag_end": False, "flag_pa": False}
    # the first candidate; an inclined or lopsided outer disc can be more elongated than the bar,
    # so the global maximum is only the fallback when no peak qualifies (flag_eps, flag_end say so)
    i = cand[0] if cand else inner[np.argmax(eps[inner])]
    eps_bar, pa_bar, a_eps_peak = eps[i], pa[i], a[i]
    plateau = (a >= max(a_min, a_eps_peak / 2)) & (a <= a_eps_peak)
    return {
        "a_eps_peak": a_eps_peak, "eps_bar": eps_bar, "pa_bar": pa_bar, "a_cand": a[cand],
        "flag_eps": bool(eps_bar >= eps_bar_min),
        "flag_end": bool(((eps[i + 1:] < eps_bar - deps) | (axis_diff(pa[i + 1:], pa_bar) > dpa)).any()),
        "flag_pa": bool(axis_diff(pa[plateau], pa_bar).max() <= dpa),
    }


def kpc_per_arcsec(z):
    """Proper scale at redshift z, Planck18."""
    return Planck18.kpc_proper_per_arcmin(z).value / 60
