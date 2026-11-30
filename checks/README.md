# checks/

Validation done while building the method (11–14 Nov 2026). Not needed to
measure bars; kept because section 11 of `docs/barras.pdf` uses it. The full
versions of `barras/bar.py` and `barras/fourier.py` before the simplification, used only
by the figures of the document, are in `docs/scripts_barras/legacy/`.

- `decompose.py`, `decompose_bars.py`: 2D decomposition bulge + disk + bar +
  ring with pyimfit (angle check on large bars, section 11 of the document).

Run from the repository root, e.g. `python -m checks.decompose_bars ...`.
