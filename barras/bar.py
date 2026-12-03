"""
The bar in the isophote profiles ε(a), PA(a) (Marinova & Jogee 2007): the first local maximum
of ε beyond a_min with ε ≥ 0.25 followed by a drop of at least 0.1. Its radius a_eps_peak is a
lower limit of the bar length (Erwin 2005); measure.py caps it at r_phi to give a_eps.

Angles in degrees, image frame of photutils (from +x, counter-clockwise).
"""
import numpy as np
from astropy.cosmology import Planck18
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from barras.isophotes import GOOD_STOP


def axis_diff(x, y):
    """Difference between two axis orientations [deg], in [0, 90]."""
    return np.abs((np.asarray(x) - y + 90) % 180 - 90)


def axis_mean(pa):
    """Mean of axis orientations [deg, 0–180]: circular mean of the doubled angle."""
    t = np.radians(2 * np.asarray(pa))
    return np.degrees(np.arctan2(np.sin(t).mean(), np.cos(t).mean())) / 2 % 180


def profiles(t, pixscale):
    """a [arcsec], ε and PA [deg, 0–180] of the converged isophotes of a photutils table."""
    ok = np.isin(np.array(t["stop_code"]), GOOD_STOP)
    return np.array(t["sma"])[ok] * pixscale, np.array(t["ellipticity"])[ok], np.array(t["pa"])[ok] % 180


def bar_candidates(a, eps, a_min, deps=0.1, eps_bar_min=0.25, smooth=3):
    """Indices of the ε peaks that qualify as a bar, inner first (ε median-smoothed over smooth points)."""
    eps_s = median_filter(eps, smooth, mode="nearest")
    peaks = find_peaks(eps_s)[0]
    peaks = peaks[(a[peaks] >= a_min) & (eps_s[peaks] >= eps_bar_min)]
    return [i for i in peaks if (eps_s[i + 1:] < eps_s[i] - deps).any()]


def bar_from_profile(a, eps, pa, a_min, deps=0.1, eps_bar_min=0.25):
    """ε peak of the bar: radius a_eps_peak [arcsec], eps_bar, pa_bar and the radii of all candidates a_cand.

    The first candidate is the bar: an inclined or lopsided outer disc can be more elongated. Without
    candidates the most elongated isophote beyond a_min is returned (measure.py flags it no_peak).
    """
    cand = bar_candidates(a, eps, a_min, deps, eps_bar_min)
    inner = np.flatnonzero(a >= a_min)
    if not inner.size:
        return {"a_eps_peak": np.nan, "eps_bar": np.nan, "pa_bar": np.nan, "a_cand": a[cand]}
    i = cand[0] if cand else inner[np.argmax(eps[inner])]
    return {"a_eps_peak": a[i], "eps_bar": eps[i], "pa_bar": pa[i], "a_cand": a[cand]}


def kpc_per_arcsec(z):
    """Proper scale [kpc/arcsec] at redshift z, Planck18."""
    return Planck18.kpc_proper_per_arcmin(z).value / 60
