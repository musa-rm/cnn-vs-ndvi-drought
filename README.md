# CNN vs. vegetation indices for drought-stress monitoring in Nigerian cropland

A leakage-resistant comparison of a convolutional neural network against NDVI,
VCI and a random forest, on 20,132 cropland samples from seven Sentinel-2
growing seasons over Katsina, Kano and Jigawa States, northern Nigeria.

**The CNN did not beat NDVI. Changing only how the data were split moved the
same model's R² by +0.458 — more than the entire claimed benefit of deep
learning for this task.**

---

## Headline results

Held-out seasons (2021 and 2024), three random seeds per arm:

| Model | R² | 2021 ρ | 2024 ρ |
|---|---|---|---|
| **NDVI (linear)** | 0.016 | **0.462** | **0.619** |
| CNN | −0.019 ± 0.019 | 0.412 ± 0.014 | 0.521 ± 0.026 |
| MLP on band means (no spatial structure) | 0.018 ± 0.008 | 0.397 ± 0.030 | 0.519 ± 0.039 |
| Random forest (NDVI + VCI) | −0.048 | 0.197 | 0.178 |
| VCI (linear) | −0.077 | 0.177 | −0.265 |
| predict training mean | −0.004 | — | — |

ρ is Spearman rank correlation computed **within** each test season.

### The leakage result

| Protocol | R² | Spearman ρ |
|---|---|---|
| Held-out seasons | −0.019 ± 0.019 | 0.189 ± 0.007 |
| Random split, **size-matched** | 0.439 ± 0.005 | 0.626 ± 0.003 |
| **difference** | **+0.458** | **+0.437** |

Identical architecture, identical tiles, identical split sizes
(11,533 / 2,866 / 5,733), identical hyperparameters and augmentation, run
inside one script so no preprocessing difference can contribute. The only
change is whether test tiles come from seasons the model has already seen.

Both protocols cluster tightly — held-out seeds span −0.036 to +0.002, random
seeds 0.433 to 0.443 — so the gap is about ten times the within-protocol
spread.

### Two controls that close the obvious objections

**"Your CNN was undertrained."** A model given only six per-band tile means,
with every pixel of spatial structure discarded, matches the CNN on both test
seasons. At a 5.12 km label resolution there is no spatial signal to find.

**"You trained it on the wrong target."** We also retrained on a target with
the per-season offset removed — the framing most favourable to the network.
It performed *worse* (2021 ρ fell from 0.412 to 0.201), and NDVI still led by
a wide margin. See `code/s10_rank.m`.

### A finding we did not go looking for

**VCI computed on a short record can invert.** Its within-season rank
correlation with rainfall changes sign across the archive: +0.087 (2019),
−0.009 (2020), −0.177 (2021), −0.359 (2022), −0.045 (2023), +0.265 (2024),
+0.094 (2025).

VCI normalises each pixel against its own historical min and max. With seven
seasons those are order statistics of seven draws, so the index's denominator
is dominated by sampling noise. We tested and rejected the saturation
explanation — only 0.1% of 2024 tiles exceed VCI 95 (`code/s07_vci_check.m`).
A monitoring product built on a short record may rank the wettest cells as
the driest.

---

## Why the design looks like this

| Decision | Why |
|---|---|
| Labels from CHIRPS rainfall anomalies | Meteorological, never optical. If ground truth is made by thresholding a vegetation index computed from the same imagery the model reads, the model is reconstructing a deterministic function of its own input — it will score near-perfectly, and comparing it against that index is meaningless. |
| One sample = one CHIRPS cell (64×64 px @ 80 m = 5.12 km) | Matching the sample to the label's native resolution means no two samples share a label, removing the spatial autocorrelation that comes from cutting many patches out of one label cell. |
| Whole seasons held out (2021, 2024) | The operationally meaningful test. 2021 is the driest season in the record, 2024 the wettest. |
| Random-split arm matched to **exactly** the same sizes | Without this the random arm also gets more training data and the gap can't be attributed to leakage alone. An earlier version used 70/15/15, which handed the random arm 22% more training tiles; that number is superseded. |
| CNN never sees any vegetation index | Otherwise the comparison isn't between representations. |
| VCI computed in MATLAB, not Earth Engine | ~7× less cloud compute, keeping the export inside the Earth Engine Community Tier allowance. |

---

## Pipeline

| Script | Does | Runtime |
|---|---|---|
| `code/s01_export.js` | Earth Engine Code Editor script. Builds the seven annual composites, exports 10-band GeoTIFFs to Drive. | hours, cloud-side |
| `code/s02_make_tiles.m` | Two passes: NDVI climatology for VCI, then tiling, cropland filtering, per-tile features. Writes `drought_tiles.mat`. | ~15 min |
| `code/s06_baselines.m` | NDVI, VCI, random forest, constant predictor. | seconds |
| `code/s07_vci_check.m` | Tests and rejects the VCI-saturation hypothesis. | seconds |
| `code/s08_final.m` | The main experiment. Three arms × three seeds, one shared preprocessing pass. | ~3 h CPU |
| `code/s10_rank.m` | The de-offset target experiment. | ~45 min |
| `code/s09_figures.m` | Figures 1 and 2. Retrains one CNN to recover predictions. | ~13 min |
| `code/s11_fig2.m` | Redraws Figure 2 only. | seconds |

`code/superseded/` holds `s03`–`s05`, kept for provenance. `s08_final.m`
replaces all three and fixes a split-size mismatch in `s05`.

### Requirements

MATLAB R2024b with the Deep Learning, Statistics and Machine Learning, and
Mapping toolboxes. **CPU only** — no GPU was used.

An Earth Engine account on the Community Tier (no institutional affiliation
needed) for `s01_export.js`.

### Reproducing

1. Run `code/s01_export.js` in the Earth Engine Code Editor — seven export tasks.
2. Put the resulting `drought_YYYY.tif` files in `data/`.
3. `s02_make_tiles` → `s06_baselines` → `s08_final` → `s10_rank` → `s09_figures`.

The Sentinel-2 composites are not in this repository (~2 GB) and can be
regenerated from the export script. `logs/` contains the console output of
every run reported above, and `results/` the saved metrics.

---

## A bug that was found and fixed

The first version of `s02_make_tiles.m` did not convert cloud-masked NDVI
pixels (which come back as 0) to NaN before computing VCI. Those pixels
entered VCI as roughly −50 instead of being excluded, so `'omitnan'` did not
drop them and the tile mean was poisoned in proportion to how cloudy the tile
was. The error correlated with cloudiness rather than with drought, and hurt
VCI far more than NDVI.

It is fixed, and commented in place in `code/s02_make_tiles.m`. **All reported
numbers are post-fix.** Pre-fix VCI within-season correlations (0.037 and
0.203) appear in the paper only where explicitly labelled as such.

Recorded here rather than quietly corrected, because anyone reusing this
pipeline will write the same bug.

---

## Limitations

In full in §6 of `PAPER.md`. The three that most constrain the claims:

- **2019–2025 was anomalously wet** in northern Nigeria (pooled median
  z = +1.19; two seasons contained no drought cells at all). This measures
  anomaly estimation in a wet period, not drought detection under drought.
- **The CNN ran on a constrained budget**: 32×32 pooled input, three
  convolutional blocks, CPU training. The claim is "no advantage under a
  modest compute budget", not "CNNs cannot work here".
- **Labels are meteorological drought, not observed crop stress.** No ground
  data was used. Validation against the NAERLS Agricultural Performance
  Survey and NiMet records is the named next step.

We do not claim to have measured how common the splitting problem is in
published work. We show on one dataset that the mechanism is large enough to
turn a null result into a respectable-looking one.

---

## Licence

Code: MIT (see `LICENSE`). Sentinel-2 and CHIRPS are free and open;
ESA WorldCover is CC-BY-4.0.

## Author

Musa Rabiu
