"""
Galaxy size: Petrosian R50 and R90 (as SDSS; Blanton et al. 2001), on circles or on ellipses.

The Petrosian radius R_P is where the mean surface brightness in the annulus
0.8–1.25 r falls to ETA times the mean surface brightness inside r. The
Petrosian flux is the light inside 2 R_P; R50 and R90 enclose 50 % and 90 % of it.
With eps > 0 the apertures are ellipses of that ellipticity and PA, and the radii
are semi-major axes. Masked pixels are left out: each ring uses the mean of its
unmasked pixels times its full area.
"""
import numpy as np

ETA = 0.2
STEP = 0.5  # px, ring width


def petrosian(img, mask, x0, y0, eps=0.0, pa=0.0, eta=ETA):
    """(R50, R90) [px] of the sky-subtracted img; pa in deg from +x, counter-clockwise. NaN if R_P is not reached."""
    if not (np.isfinite(eps) and np.isfinite(pa)):
        return np.nan, np.nan
    yy, xx = np.indices(img.shape)
    t = np.radians(pa)
    u = (xx - x0) * np.cos(t) + (yy - y0) * np.sin(t)
    v = (yy - y0) * np.cos(t) - (xx - x0) * np.sin(t)
    q = 1 - eps
    rad = np.hypot(u, v / q)[~mask]
    edges = np.arange(0, min(x0, y0, img.shape[1] - x0, img.shape[0] - y0), STEP)
    ring = np.histogram(rad, edges, weights=img[~mask])[0] / np.maximum(np.histogram(rad, edges)[0], 1)
    flux = np.concatenate([[0], np.cumsum(ring * np.pi * q * np.diff(edges ** 2))])  # light inside each edge
    F = lambda r: np.interp(r, edges, flux)  # noqa: E731
    r = edges[1:]
    with np.errstate(divide="ignore", invalid="ignore"):  # annulus mean / mean inside r (π q r² cancels)
        ratio = (F(1.25 * r) - F(0.8 * r)) / (1.25 ** 2 - 0.8 ** 2) / F(r)
    below = np.flatnonzero((ratio < eta) & (1.25 * r < edges[-1]))
    if not below.size:
        return np.nan, np.nan
    r_p = r[below[0]]
    if 2 * r_p > edges[-1]:  # the total light (inside 2 R_P) does not fit in the cutout: R50, R90 would be truncated
        return np.nan, np.nan
    grow = np.maximum.accumulate(flux)  # the growth curve cannot go down (noise beyond the galaxy)
    total = F(2 * r_p)
    return tuple(np.interp(f * total, grow, edges) for f in (0.5, 0.9))
