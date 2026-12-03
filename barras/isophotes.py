"""
Sky, masks, centre and isophote fit of the central galaxy. Angles as photutils returns them:
from +x, counter-clockwise (east is −x, north +y in Legacy cutouts).
"""
import numpy as np
from astropy.convolution import convolve
from astropy.stats import sigma_clipped_stats
from photutils.isophote import EllipseGeometry, EllipseSample, IsophoteList
from photutils.isophote.fitter import EllipseFitter
from photutils.segmentation import detect_sources, make_2dgaussian_kernel
from scipy.ndimage import binary_dilation, center_of_mass

GOOD_STOP = (0, 2)  # converged, or max iterations reached
STUCK = 6  # own code: max iterations reached without leaving the starting geometry


def sky_and_mask(img, nsigma=2.0, npixels=10, dilate=5):
    """Sky level, sky noise, mask of every source but the central galaxy, and the galaxy segment.

    Sources are detected nsigma above the sky on a smoothed image; the galaxy is the segment under
    the image centre. The others are dilated by `dilate` px to cover their wings; stars on the galaxy
    belong to its segment and are left to the sigma clipping of the fit.
    """
    _, med, std = sigma_clipped_stats(img, sigma=3.0)
    segm = detect_sources(convolve(img - med, make_2dgaussian_kernel(3.0, size=5)), nsigma * std, npixels)
    cy, cx = (np.array(img.shape) - 1) // 2
    if segm.data[cy, cx] == 0:
        raise ValueError("no source at the image centre")
    galaxy = segm.data == segm.data[cy, cx]
    others = binary_dilation((segm.data > 0) & ~galaxy, iterations=dilate)
    _, sky, sky_std = sigma_clipped_stats(img, mask=binary_dilation(segm.data > 0, iterations=dilate))
    return sky, sky_std, others & ~galaxy, galaxy


def galaxy_centre(img, galaxy, box=5, r_search=10):
    """Light-weighted centre [px] in a (2 box + 1) px box around the brightest galaxy pixel within
    r_search px of the image centre (a bright star in the galaxy segment would win a wider search)."""
    yy, xx = np.indices(img.shape)
    c = (np.array(img.shape) - 1) / 2
    near = galaxy & (np.hypot(xx - c[1], yy - c[0]) <= r_search)
    y, x = np.unravel_index(np.argmax(np.where(near, img, -np.inf)), img.shape)
    dy, dx = center_of_mass(np.clip(img[y - box:y + box + 1, x - box:x + box + 1], 0, None))
    return x - box + dx, y - box + dy


def light_moments(img, mask, x0, y0, radius):
    """Ellipticity (clipped to 0.05–0.6) and orientation [rad] of the light within radius [px], from
    its second moments: the starting ellipse of the fit."""
    yy, xx = np.indices(img.shape)
    dx, dy = xx - x0, yy - y0
    w = np.where(~mask & (np.hypot(dx, dy) <= radius), np.clip(img, 0, None), 0)
    mxx, myy, mxy = (w * dx * dx).sum(), (w * dy * dy).sum(), (w * dx * dy).sum()
    lam = np.linalg.eigvalsh([[mxx, mxy], [mxy, myy]])
    return float(np.clip(1 - np.sqrt(lam[0] / lam[1]), 0.05, 0.6)), float(0.5 * np.arctan2(2 * mxy, mxx - myy))


def fit_isophotes(img, mask, x0, y0, maxsma, sma0=15.0, step=0.05, maxgerr=2.0):
    """Isophotes from 1 px to maxsma [px], geometric step, fixed centre; photutils table (sma [px],
    intens, ellipticity, pa [deg], errors, stop_code: 0 converged, 2 max iterations, STUCK).

    Each radius is fitted on its own from the last converged ellipse: photutils' fit_image freezes
    the geometry of all larger radii after two flat or rising profiles, which bars and rings produce.
    Median intensity along the ellipse (robust to HII regions, dust and stars); maxgerr = 2 for the
    shallow gradient of the bar region.
    """
    data = np.ma.masked_array(img, mask)

    def run(smas, eps, pa, going_inwards):
        out = []
        for sma in smas:
            geom = EllipseGeometry(x0, y0, sma, eps, pa, fix_center=True)
            sample = EllipseSample(data, sma, geometry=geom, sclip=3.0, nclip=3, integrmode="median")
            sample.update(geom.fix)
            iso = EllipseFitter(sample).fit(maxgerr=maxgerr, going_inwards=going_inwards)
            if iso.stop_code == 2 and iso.sample.geometry.eps == eps:  # returned its start untouched
                iso.stop_code = STUCK
            out.append(iso)
            if iso.stop_code in GOOD_STOP:
                eps, pa = iso.sample.geometry.eps, iso.sample.geometry.pa
        return out

    start = light_moments(img, mask, x0, y0, sma0)
    outward = run(sma0 * (1 + step) ** np.arange(int(np.log(maxsma / sma0) / np.log1p(step)) + 1), *start, False)
    first = next((i.sample.geometry for i in outward if i.stop_code == 0), None)
    inward = run(sma0 / (1 + step) ** np.arange(1, int(np.log(sma0) / np.log1p(step)) + 1),
                 *((first.eps, first.pa) if first is not None else start), True)
    isos = outward + inward
    if not any(i.stop_code in GOOD_STOP for i in isos):
        raise RuntimeError("isophote fit failed")
    return IsophoteList(sorted(isos, key=lambda i: i.sma)).to_table()
