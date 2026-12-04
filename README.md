# Bars in DESI DR1

Length, width and orientation of galactic bars from a single-band image,
with an analytic method (no training, no hand marks).

```text
Barras_DESI_DR1/
├── barras/     library: cutouts, isophotes, bar, Fourier width, size, measure
├── scripts/    samples and the measurement of a whole sample
├── tools/      gallery and comparison with a reference
├── checks/     validation done while building the method (not needed to measure)
├── tests/      regression test on three galaxies (python -m pytest)
├── modelo/     reference measurements and code of Alonso et al. (2024)
└── outputs/    samples, bar tables, cutouts, figures
```

## Method

1. **Image**: a FITS cutout in one band (Legacy Survey DR10 r or z, 0.262″/px),
   centred on the galaxy, reaching 4 half-light radii (Tractor `SHAPE_R`), and
   the PSF FWHM there (Tractor `psfsize`, from the Legacy viewer).
2. **Sky and masks**: sky level by sigma clipping; every source except the
   central galaxy is masked.
3. **Isophotes**: an ellipse is fitted at each radius on its own, starting
   from the last converged one (photutils); ε(a) and PA(a).
4. **Length and orientation**: `a_eps_peak` is the first peak of ε ≥ 0.25 followed
   by a drop of 0.1 (Marinova & Jogee 2007), searched beyond
   a_min = max(2″, 1 kpc); its PA is the bar orientation. `r_phi` is where the
   m = 2 Fourier phase stops being constant (Rosas-Guevara et al. 2022). The bar
   semi-length is `a_eps = min(a_eps_peak, r_phi)`: the phase cuts the ε peak when it
   falls on a ring or on arms.
5. **Width**: the image minus its axisymmetric light A0(r) (the round bulge
   and disc) keeps the bar; the semi-width `b_bar` is half its FWHM across the
   bar, mean of four cuts at ±0.5 and ±0.75 of the length.
6. **Disc and deprojection**: disc ε and PA from the isophotes beyond
   1.5 `a_eps_peak` with 23.5 < μ_r < 25; sizes are given projected and on the
   disc plane.
7. **Galaxy size**: Petrosian R50 and R90 on circles, as SDSS.
8. **Errors**: for the two lengths, calibrated once on synthetic bars and on
   the r − z repeatability, read per galaxy from a_eps / PSF (see *Errors*
   below); for the width, the PSF σ, FWHM / 2.355.

All sizes are **observed**: projected on the sky and with the seeing in. The
width is not corrected for the PSF (the quadrature subtraction fails for bar
profiles); compare it with the `PSF` column: in the 448 reference galaxies
the full width is a median 1.7 PSF, so most bar widths are not resolved.

Validation against the 448 bars of Alonso et al. (2024), band r: `a_eps` /
reference = 1.00 ± 0.10, 89 % within 20 %, the same for the 157 galaxies used
while building the method (90 %) and the 291 never looked at (88 %)
(`outputs/gallery/reference_1to1.png`). The phase cap acts in 64 of them.
The error of `A_EPS` covers the r − z difference within 1σ in 82 % of the
galaxies (92 % at 2σ). The reference widths include the bulge; ours
do not. The deprojection agrees
with S⁴G orientations (factor ratio 0.98, 93 % within 20 %). The z band gives
the same agreement with the reference (89 %) and the same deprojection
(0.98), with the same disc window; r is deeper, z follows the stellar mass.
The Petrosian radii R50 and R90 (circles, band r) agree with SDSS
`petroR50_r` and `petroR90_r` within 1–2 % (median; 91–92 % within 20 %).
Measuring both and flagging |r/z − 1| > 0.15 picks out galaxies to check. Details, tests
and the error of the length: `docs/barras.pdf`.

## Use

```bash
pip install -e .          # the package `barras`, the tools and their dependencies
```

One image:

```python
from barras.measure import measure_fits
bar = measure_fits("galaxy_r.fits", z=0.039)       # pixel scale from the WCS
bar["a_eps"], bar["b_bar"], bar["pa_bar"], bar["bits"]   # errors need psf=FWHM [″]
```

A list of galaxies: only RA and DEC are needed. `build_input.py` adds the
missing TARGETID (row number), Z (NaN: sizes in arcsec only) and `SHAPE_R`
(nearest Legacy DR10 Tractor source within 1″, from Astro Data Lab); then the
cutouts are downloaded and every galaxy measured.

```bash
python scripts/build_input.py --list galaxies.csv --output outputs/sample/input.parquet
python scripts/measure_bars.py --sample outputs/sample/input.parquet \
    --output outputs/bars/bars.parquet --band rz --n-jobs 8   # r, z or rz (one row per band)
python tools/plot_gallery.py --bars outputs/bars/bars.parquet --out-dir outputs/gallery/all --rotate
```

The isophote fit takes 99 % of the time. `--reuse-iso` reads the isophotes of an
earlier run, so re-measuring after a change downstream takes seconds and gives
the same numbers. `python -m pytest tests` checks three galaxies against their
validated bars (≈ 15 s).

On a cluster: build the input and download on a machine with internet,
then one job per block, then join the blocks.

```bash
python scripts/measure_bars.py --sample S --output outputs/bars/bars.parquet --download-only --n-jobs 4
python scripts/measure_bars.py --sample S --output outputs/bars/bars.parquet \
    --n-chunks 100 --chunk $SLURM_ARRAY_TASK_ID --n-jobs $SLURM_CPUS_PER_TASK
python scripts/merge_bars.py --output outputs/bars/bars.parquet
```

Each product gets a `.json` with inputs, parameters and counts (including
the galaxies that failed and why).

To look at galaxies of a catalogue (band r): colour image, r image with ±A_EPS
and ±A_EVEN, and the even Fourier modes with r_φ, one PNG each in `show_galaxy/`.
The catalogue needs TARGETID, RA, DEC, Z and R50_KPC (or R50).

```bash
python scripts/show_galaxy.py --catalog bars_vale_desi_rz_kpc.csv --targetid 39627694467454179
python scripts/show_galaxy.py --catalog bars_vale_desi_rz_kpc.csv --random 5 --seed 1
```

## Output columns

One row per galaxy and band (16 columns). A_EPS and A_EVEN are two definitions of the bar semi-length
(radius from the centre to the tip; the full length is 2a); the user picks one, the same for pairs and control.

| Column | Meaning |
|---|---|
| `TARGETID`, `RA`, `DEC`, `Z` | galaxy, position [deg] and redshift (from the input list; Z may be NaN) |
| `BAND` | r or z |
| `A_EPS`, `A_EPS_ERR` | a_ε, semi-length from the ellipticity peak of the isophotes, capped where the m = 2 phase stops being constant (bit 1), observed, and its error (see below) [″] |
| `A_EVEN`, `A_EVEN_ERR` | a_even, semi-length from the even Fourier modes: radius where the even excess (m = 2, 4, 6) along the bar axis drops to half its maximum (shorter of the φ2 and PA axes), observed, and its error (see below) [″] |
| `B_OBS`, `B_OBS_ERR` | bar semi-width, observed, and its error [″] (PSF σ; NaN without width or with bit 128) |
| `PA_BAR` | bar PA [deg, north through east] |
| `PSF` | seeing FWHM of that image [″]; sizes of the order of it are not resolved |
| `R50`, `R90` | Petrosian radii of the galaxy [″] |
| `BAR_BITS` | 0 = clean; sum of: 1 the phase end cut the ε peak, 2 more than one candidate ε peak inside the phase end (look at it), 4 disc inclined > 70°, 8 \|a_r / a_z − 1\| > 0.15, 16 no ε peak met the criteria (no bar: A, B and PA are NaN), 32 the centre found is more than 1 PSF FWHM from the DESI position (in about half of them the fibre is off the nucleus and the bar is measured about the wrong point), 64 A_EVEN > max(r_φ, 2 A_EPS): A_EVEN likely reached a ring, arm or source beyond the bar, 128 unresolved: 1.233 A_EPS / PSF < 2, no error is given, 256 no ε peak beyond 2″, found in a second search from 1″ (small bars; in injected bars of 1.5–2.5 PSF, A_EVEN is ~1.2× and A_EPS ~0.5× the true length) |

**Errors** (`barras/errors.py`). Neither method gives an error by itself (re-measuring with new sky noise
moves a_even by ~0.1 % and a_eps by ~1.5 %), so the error is calibrated once and read per galaxy:

1. *Calibration.* Repeatability σ_rep: the same bar in the r and z images of the 448 reference galaxies
   (0.015 dex a_ε, 0.010 dex a_even, per band). Error against a known length σ_bank(x): synthetic bars
   injected into real DESI cutouts, binned in x = R_true / PSF (half the bank calibrates, the other half
   validates: 70–71 % within ±σ). R_true is used only here.
2. *Use.* For each galaxy x̂ = 1.233 A_EPS / PSF, σ_log = √(σ_rep² + σ_bank(x̂)²) [dex], and
   ERR = A · ln10 · σ_log [″]: 3–8 %. R_true is not needed. Below x̂ = 2 no error (bit 128).

Not in the error: the bias of each rule (given in `barras/errors.py`, not subtracted) and the difference
between the two definitions (A_EVEN / A_EPS: median +0.03 dex, scatter 0.05 dex), a systematic of the
choice of method, as the spread between methods in Cuomo et al. (2019). The bank is band r only.

`--all-columns` keeps everything `measure_image` returns (a_eps_peak, r_phi, centre,
disc, deprojected sizes), to check the method. `tools/steps.py: show_method`
draws the method for one galaxy (`docs/barras.pdf`, figure "El método en una columna").

## Files

| File | Content |
|---|---|
| `barras/cutout.py` | Legacy viewer cutouts (FITS, JPG; DESI or SDSS), PSF and `SHAPE_R` from Tractor |
| `barras/isophotes.py` | sky, masks, galaxy centre and the radius-by-radius isophote fit |
| `barras/bar.py` | the bar in ε(a), PA(a): first peak and candidates; kpc per arcsec |
| `barras/fourier.py` | Fourier modes on circles, end of the bar by its phase, the width on the image minus A0 |
| `barras/measure.py` | one galaxy end to end: disc, deprojection, errors, quality bits |
| `barras/size.py` | galaxy size: Petrosian R50 and R90 on circles or ellipses |
| `barras/sample.py` | GZ DESI bars matched to DESI DR1, with the Legacy shape |
| `barras/utils.py` | provenance `.json` of every product |
| `scripts/build_sample.py` | parent sample (27 283 barred galaxies) |
| `scripts/build_reference_sample.py` | the 448 galaxies of the reference, as a sample |
| `scripts/build_input.py` | any list with RA, DEC into a sample for `measure_bars.py` |
| `scripts/measure_bars.py` | measure a sample, in parallel or in cluster blocks |
| `scripts/merge_bars.py` | join the cluster blocks |
| `tools/plot_gallery.py` | gallery of measured bars over the images |
| `tools/compare_reference.py` | our bars against the reference |
| `tools/compare_surveys.py` | method vs data: DESI, SDSS and the reference |
| `tools/steps.py` | figures of each step (used by the notebook) and drawing helpers |
| `notebooks/01_Barra_ejemplo.ipynb` | the method step by step on one galaxy |
| `checks/` | validation done while building the method (see `checks/README.md`) |
| `docs/barras.tex`, `docs/barras.pdf` | the method explained, with every test (in Spanish) |
| `docs/scripts_barras/` | one script per figure of the document |
| `modelo/` | reference measurements and code of Alonso et al. (2024) (not tracked) |

## Samples

| Script | Product |
|---|---|
| `scripts/build_sample.py` | `outputs/sample/barred_sample.parquet`: Galaxy Zoo DESI p_bar > 0.5, DESI DR1 within 1″, z < 0.1 (27 283) |
| `scripts/build_reference_sample.py` | `outputs/sample/reference_all.parquet`: the 448 galaxies of the reference |

## Open

- Resolution limit: most bars of the full sample are 2–5″, close to the
  seeing; 2″ is still provisional (1 kpc only fixes nearby galaxies).
- Stars on top of the galaxy and artefacts are not masked (GLIDErS?).
