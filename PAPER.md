# Does a convolutional neural network beat a vegetation index for drought-stress monitoring in Nigerian cropland?

**Musa Rabiu**

*Preprint draft, December 2026. All reported figures are final.*

---

## Abstract

Convolutional neural networks are now routinely proposed for satellite-based
drought and crop-stress monitoring, and reported accuracies in this literature
are commonly above 95%. We test whether that advantage survives an evaluation
designed to resist the two failure modes most common in the field: labels
derived from the same optical imagery the model reads, and train/test splits
that let a model match a test sample to its own growing season.

Over 390 × 244 km of rainfed cereal cropland in Katsina, Kano and Jigawa
States, northern Nigeria, we assemble 20,132 cropland samples from seven
Sentinel-2 growing seasons (2019–2025). Each sample is one 5.12 km cell
matched to its CHIRPS seasonal rainfall anomaly, so the target is
meteorological and cannot be recovered from the imagery by construction. We
compare a CNN reading raw six-band reflectance against NDVI, the Vegetation
Condition Index (VCI) and a random forest, under a held-out-season split, with
a spatially blind multilayer perceptron as an architecture control.

Four findings. First, no method — including the CNN — can estimate a season's
absolute rainfall anomaly when that season is absent from training; the CNN's
R² is −0.019 ± 0.019 over three seeds, indistinguishable from a constant
predictor, and every model's predictions collapse toward the training-season
mean. Second, within a season NDVI ranks cells with moderate skill (Spearman
ρ 0.462 and 0.619 on the two test seasons) and the CNN does not beat it
(0.412 ± 0.014 and 0.521 ± 0.026). Third, VCI computed on a
seven-season climatology is not merely weak but sign-unstable: its
within-season rank correlation with the rainfall anomaly ranges from +0.27 to
−0.36 across the record, so a slope fitted on one set of seasons is wrong in
others. Fourth, and most consequentially, replacing the held-out-season split
with a size-matched random split raises the same model's R² from
−0.019 ± 0.019 to 0.439 ± 0.005, a difference of **+0.458** — an apparent
result produced entirely by the evaluation protocol.

We conclude that deep learning offered no advantage over a vegetation index
for this task at this scale, and that absolute anomaly estimation from
single-season optical imagery is in any case the wrong target: within-season
ranking is both achievable and closer to what operational users need. We do
not claim to have measured how common the splitting problem is in the
published literature; we show on one dataset that the mechanism is large
enough to account for a substantial gap, and argue that papers in this area
should state how their data were split and where their labels came from.

---

## 1. Introduction

Agricultural drought in the Nigerian Sahel is monitored, in practice, with
vegetation indices. NDVI and the Vegetation Condition Index (VCI) of
Kogan (1995) underpin the operational products that extension services and
early-warning systems actually consult. They are old, they are simple, and
they have the considerable merit of being computable anywhere there is a
clear optical image and a long enough archive.

Over the past decade a large body of work has proposed replacing them with
convolutional neural networks, on the reasoning that a model reading raw
multispectral reflectance can learn features an index designer did not
anticipate — canopy texture, field-boundary structure, band combinations
outside the standard ratios. Reported accuracies in this literature are
routinely above 95%.

That figure is the motivation for this study, because it is difficult to
reconcile with the physics. A seasonal rainfall deficit expresses itself in
an optical image mainly through canopy greenness and moisture content, which
is precisely what NDVI and the SWIR bands already measure. A 95% accuracy
implies that a CNN has found something substantial that a vegetation index
misses. Before accepting that, it is worth asking whether the evaluation
could produce such a number without the model having learned anything of the
kind.

Two mechanisms can.

**Circular labelling.** Where the ground truth is itself derived by
thresholding a vegetation index computed from the same imagery the model
reads, the task is not drought detection but index reconstruction. A model
that learns to approximate NDVI from the bands NDVI is computed from will
score near-perfectly, and a comparison against NDVI under that protocol is
vacuous by construction. Any such study measures the model's ability to
recover a deterministic function of its own input.

**Non-temporal splitting.** Satellite tiles from one growing season share
atmospheric state, sensor geometry, phenological stage and the season's
actual weather. A split drawn at random over a multi-year archive therefore
places tiles from the same season on both sides of the partition, and a model
that learns to recognise *which season a tile belongs to* can recover most of
the label without any drought-specific skill at all. This is the
spatial-and-temporal-dependence problem described for ecological models by
Roberts et al. (2017) and demonstrated for large-scale remote-sensing maps by
Ploton et al. (2020) and Meyer and Pebesma (2022), and it is one of the eight
leakage types catalogued by Kapoor and Narayanan (2023) in their survey of
reproducibility failures across ML-based science.

Neither mechanism is exotic, and neither is usually reported. The present
study is designed so that neither can operate, and then asks what remains.

Our labels are meteorological: CHIRPS seasonal rainfall anomalies, derived
from rain gauges and thermal-infrared precipitation estimates, with nothing
optical in their construction. Our samples are matched one-to-one to the
label's native resolution, so no two samples share a label. Our primary
evaluation holds out entire growing seasons. And because the second mechanism
is the one that can be measured rather than merely avoided, we run the
identical architecture a second time under a size-matched random split and
report the difference.

The contribution is therefore threefold, and two parts of it are negative.
We report that under a leakage-resistant protocol a CNN offers no advantage
over NDVI for this task at this scale; that the operational VCI index, on a
seven-season climatology, is not merely weak but sign-unstable between
seasons; and that changing nothing but the split protocol moves the same
model's R² by an amount comparable to the entire claimed benefit of deep
learning in this application.

We are explicit about what this does not establish. We did not survey how
published work in this area splits its data, and we did not reproduce any
published method under both protocols. We demonstrate on one dataset that the
mechanism is large enough to matter. Whether it explains any particular
reported result is a question for the authors of that result, and the point
of this paper is that it is a question a reader currently has no way to
answer, because the splitting protocol usually goes unstated.

A systematic survey of how this literature splits its data, and of how often
labels are index-derived, is outside the scope of this study and remains an
open task. The characterisation above of reported accuracies is based on the
author's earlier narrative review of the CNN drought-monitoring literature
and should be read as indicative rather than as a measured prevalence.

---

## 2. Study area and data

### 2.1 Study area

A rectangle spanning 7.0–10.6°E and 11.0–13.2°N, covering roughly 390 × 244 km
of Katsina, Kano and Jigawa States. The area is dominated by rainfed millet,
sorghum, maize and cowpea on smallholdings, and carries a steep north–south
rainfall gradient, so drought-sensitive variation is available within a compact
area. The Hadejia valley irrigation schemes lie to the east and are excluded.

### 2.2 Imagery

Sentinel-2 L2A surface reflectance, 1 August – 15 September of each year
2019–2025, which brackets peak canopy. Cloud and haze are masked with Cloud
Score+ at a threshold of 0.6, which handles Sahelian dust far better than the
QA60 band. Per-pixel medians are taken over the window. Six bands are
retained: B2, B3, B4, B8, B11, B12 — the visible, NIR and both SWIR bands,
the last of which carry most of the moisture signal.

### 2.3 Labels

Seasonal rainfall totals (1 June – 30 September) from CHIRPS daily
precipitation, standardised against a 1991–2020 climatology to give a z-score
per CHIRPS cell per year.

**The labels are meteorological and never optical.** This is the single most
important design decision in the study. Where a label is derived by
thresholding NDVI and a model is then trained to predict it from the same
imagery, the task is circular: a vegetation index will score near-perfectly by
construction and any comparison against it is meaningless.

### 2.4 Sampling

One sample is one CHIRPS cell: a 64 × 64 pixel tile at 80 m, 5.12 km on a
side. Matching the sample to the label's native resolution removes the
spatial autocorrelation that arises when many sub-cell patches share one
label. Tiles are kept when more than half their pixels are cropland (ESA
WorldCover v200 class 40) and the label is uniform across the tile — tiles
straddling a CHIRPS cell boundary are discarded. 20,132 tiles survive, about
2,870 per year from 3,572 candidates.

### 2.5 The study period was wet

The original design was a three-class drought-severity classification. It was
abandoned at a pre-registered checkpoint when the class balance proved
unworkable: only 3.1% of tiles fell below z = −0.5, and **2020 and 2023
contained no drought tiles at all**.

The cause is climatological, not methodological. Pooled median z over the
seven seasons is **+1.19**; the driest cropland pixel in the entire study area
in 2020 was still z = +0.35; 2024's median was +2.50. The 2019–2025 window
was markedly wetter than the 1991–2020 baseline — consistent with the
documented post-1980s Sahel recovery, and corroborated by the severe flooding
in northern Nigeria in 2022 and 2024.

The design was therefore changed to regression on the continuous anomaly.
This uses every sample, has no class balance to go wrong, and leaves the
comparison between methods unchanged.

| Year | n | min z | median | max z | within-year sd |
|------|------|-------|--------|-------|----------------|
| 2019 | 2963 | −1.29 | +0.70 | +2.25 | 0.63 |
| 2020 | 2825 | +0.57 | +2.13 | +3.84 | 0.58 |
| 2021 | 2874 | −1.78 | +0.14 | +1.72 | 0.52 |
| 2022 | 2866 | −1.75 | +1.25 | +4.65 | 1.16 |
| 2023 | 2806 | −0.32 | +0.73 | +2.12 | 0.41 |
| 2024 | 2859 | −2.98 | +2.53 | +4.34 | 1.13 |
| 2025 | 2939 | −1.31 | +1.50 | +2.82 | 0.59 |

Note the variance structure: season medians span about 2.4σ while within-season
spread is only 0.41–1.16σ. Most of the variance is **between** seasons. This
matters for interpretation and is returned to in Section 5.

---

## 3. Methods

### 3.1 Models

All five receive the same tiles and are fitted on the same training seasons.

| Model | Input |
|-------|-------|
| NDVI | mean NDVI per tile, linear |
| VCI | NDVI anomaly against the multi-year per-pixel min/max, linear |
| Random forest | NDVI + VCI, 150 trees |
| CNN | raw six-band reflectance, 32 × 32 tile; never sees any index |
| MLP (control) | the six per-band tile *means* — same spectral information as the CNN, all spatial structure discarded |

The MLP is an architecture control, not a competitor. Its purpose is to
separate "the CNN failed" from "there was no spatial signal to find", which a
CNN result on its own cannot distinguish.

The CNN is three convolutional blocks (32, 64, 128 filters), batch
normalisation, global average pooling, dropout 0.3, and a linear output.
Inputs are 2 × 2 average-pooled to 32 × 32 (160 m) and standardised per band
on training statistics only. Training uses Adam, a piecewise learning-rate
schedule, horizontal and vertical flip augmentation, early stopping on a
held-out validation season, and three random seeds.

### 3.2 Split

Training: 2019, 2020, 2023, 2025 (11,533 tiles).
Validation: 2022 (2,866).
Test: **2021 and 2024** (5,733) — the driest and the wettest seasons in the
record, chosen deliberately as the hardest available test.

### 3.3 The leakage experiment

The same architecture is additionally trained on a **random** partition of the
identical tiles, using **exactly the same split sizes** as the temporal
protocol: 11,533 train, 2,866 validation, 5,733 test. Matching the sizes
matters. An earlier version of this experiment used a 70/15/15 random split,
which gave the random arm 14,092 training tiles against the temporal arm's
11,533 — 22% more data as well as leakage — so the resulting gap could not be
attributed to the split alone. With sizes matched, the only remaining
difference between the two arms is whether test tiles come from seasons the
model has already seen.

Tiles from one season share atmospheric and phenological character, so a
random split allows a model to recognise a test tile's own season. Both arms
are run with three seeds; for the random arm each seed draws its own
partition, so the reported spread covers both partition and initialisation
variance.

### 3.4 The de-offset experiment

Sections 2.5 and 5.1 establish that most of the variance in z is a per-season
offset, and that single-season optical imagery cannot contain the information
needed to recover it. Training every model to predict absolute z therefore
poses a question that is unanswerable in principle, and a null result under
that framing says less than it appears to.

We therefore repeat the comparison on a target with the season offset
removed. For each training season independently, the anomaly is standardised
against that season's own mean and standard deviation:

&nbsp;&nbsp;&nbsp;&nbsp;*z*ˢ*ᵢ* = (*zᵢ* − μ*ᵧ*) / σ*ᵧ*  for tile *i* in season *y*

Only the training and validation seasons are relabelled for fitting; nothing
from the test seasons enters training. Evaluation is within-season Spearman
correlation against the raw anomaly, and because Spearman is invariant under
increasing affine transforms, the test seasons' own mean and standard
deviation are never required and never used.

This is the fairest framing available to the deep model: it is asked only for
the quantity the imagery can plausibly carry, and it is the quantity an
operational user needs (§5.2).

---

## 4. Results

### 4.1 Across unseen seasons, nothing works

| Model | R² | RMSE | Spearman ρ | prediction sd |
|-------|------|------|------------|---------------|
| predict training mean | −0.004 | 1.387 | — | 0.000 |
| NDVI (linear) | 0.016 | 1.373 | 0.157 | 0.136 |
| VCI (linear) | −0.077 | 1.436 | −0.445 | 0.103 |
| Random forest (NDVI+VCI) | −0.048 | 1.417 | −0.080 | 0.269 |
| CNN (3 seeds) | −0.019 ± 0.019 | 1.397 | 0.189 ± 0.007 | 0.513 |
| *actual z* | | | | *1.384* |

No method explains a meaningful share of variance in absolute seasonal
anomaly on unseen seasons. Only NDVI clears a constant predictor, and only
just.

The CNN's three seeds gave R² of −0.024, −0.036 and +0.002. The interval
straddles zero, so the correct statement is that the CNN is
**indistinguishable from a constant predictor**, not that it is worse than
one. Note that a single run would have supported either claim depending on
which seed was drawn — which is the argument for reporting seeds at all.

The prediction standard deviations separate two different failures. The
linear baselines and the MLP barely move at all (0.10 to 0.27 against an
actual 1.384): they have collapsed onto the training-season mean. The CNN's
predictions vary almost four times as much (0.513) while scoring no better.
It is not refusing to predict; it is producing structured predictions that
are wrong. Figure 1(a) shows where that structure goes — the 2021 cloud sits
slightly *above* the 2024 cloud in predicted z, when 2021 was the drier
season, so what the network has learned about season-level brightness is
weakly inverted relative to rainfall.

The last column is diagnostic. The actual anomalies span 1.384σ; every model's
predictions vary by at most a fifth of that. These models are not making wrong
predictions so much as declining to make predictions at all — they collapse
toward the training-season mean, which is the expected behaviour when the
quantity to be predicted is mostly a per-season offset and the test seasons'
offsets were never observed. Figure 1 shows this directly.

The negative Spearman figures for VCI and the random forest are not noise;
they follow from the sign instability documented in §4.2.

**Figure 1.** Predicted against actual seasonal anomaly on the two held-out
seasons, one panel per model, with the 1:1 line. Two features carry the
result. The points form a horizontal band: predictions occupy roughly
0 to +2 while the actual anomalies run −3 to +4. And the two test seasons
appear as two clusters separated along the horizontal axis but overlapping
almost completely along the vertical one — 2021 near z = 0 and 2024 near
z = +2.5 are, to every model here, indistinguishable.

### 4.2 Within a season, there is skill — and NDVI leads

Spearman ρ computed separately per test season, which removes the
between-season offset and measures what an operational user needs: which
cells are driest *this* season.

| Model | 2021 | 2024 |
|-------|------|------|
| NDVI | **0.462** | **0.619** |
| CNN (3 seeds) | 0.412 ± 0.014 | 0.521 ± 0.026 |
| Random forest (NDVI+VCI) | 0.197 | 0.178 |
| VCI | 0.177 | −0.265 |

The CNN's deficit against NDVI — 0.050 in 2021 and 0.098 in 2024 — is three
to four times the across-seed standard deviation, so it is not an artefact of
initialisation.

Two things stand out.

**NDVI ranks cropland cells by seasonal rainfall anomaly with moderate skill**
— ρ ≈ 0.46 to 0.62 — and this is the one positive result in the study. It is
also the operationally useful one: an extension officer needs to know which
wards are worst affected this season, not what the anomaly is in sigma.

**VCI is not merely weak; its sign is unstable across seasons.** Computed
directly, without any model fitted, VCI's within-season rank correlation with
the rainfall anomaly is +0.087 (2019), −0.009 (2020), −0.177 (2021), −0.359
(2022), −0.045 (2023), +0.265 (2024), +0.094 (2025). A linear model fitted on
the training seasons therefore learns a slope that is wrong in roughly half of
the remaining seasons, which is why its fitted predictions in the table above
carry the opposite sign to the raw index in both test years.

We tested and rejected the obvious explanation. If 2024 — the wettest season —
defined the per-pixel NDVI maximum for most pixels, VCI would saturate near
100 there and lose its ranking. It does not: only 0.1% of 2024 tiles exceed
VCI 95, and the seasonal means run 37.5 to 61.5 with no year pinned at the
top. The instability is therefore not saturation but the shortness of the
climatology itself: with seven seasons, the per-pixel min and max are
estimated from seven draws, so the normalisation is dominated by sampling
noise in whichever two seasons happen to be extreme for that pixel. Convention
is a 10–20 year record.

This is a limitation of the study design. It is also a caution worth stating
plainly for operational use: **VCI computed on a short record can invert.** A
monitoring product built on seven seasons of imagery may rank the wettest
cells as the driest.

### 4.3 The split is worth more than the model

Size-matched, three seeds per arm.

| Protocol | R² | Spearman ρ |
|----------|------|------------|
| Held-out seasons (3 seeds) | −0.019 ± 0.019 | 0.189 ± 0.007 |
| Random split, size-matched (3 seeds) | **0.439 ± 0.005** | **0.626 ± 0.003** |
| **difference** | **+0.458** | **+0.437** |

Identical architecture, identical tiles, identical split sizes
(11,533 / 2,866 / 5,733), identical hyperparameters and augmentation, run
inside a single script so that no preprocessing difference can contribute.
The only thing that changes is whether test tiles are drawn from seasons the
model has already seen.

Both protocols produce tightly clustered results — the held-out seeds span
−0.036 to +0.002, the random seeds 0.433 to 0.443 — so the separation of
0.458 in R² is about ten times the larger of the two within-protocol spreads.
Figure 2 shows the individual seeds.

Under the random protocol this model would be reported as working. It is the
same model.

Identical architecture, identical split sizes, identical hyperparameters and
augmentation. The only difference is whether test tiles come from seasons the
model has seen.

*(The uncontrolled version of this comparison — a 70/15/15 random split with
22% more training data — gave 0.388 against −0.032. The size-matched figure
above is the one to cite.)*

### 4.4 Is it the architecture, or is there nothing to find?

A multilayer perceptron on the six per-band tile means — the same spectral
information as the CNN, with all spatial structure discarded — against the
CNN, both on held-out seasons, three seeds each.

| | R² | 2021 ρ | 2024 ρ |
|---|---|---|---|
| CNN (32 × 32 × 6 input) | −0.019 ± 0.019 | 0.412 ± 0.014 | 0.521 ± 0.026 |
| MLP (6 numbers per tile) | 0.018 ± 0.008 | 0.397 ± 0.030 | 0.519 ± 0.039 |

**The convolutional layers contributed nothing measurable.** Discarding every
pixel of spatial structure and keeping six band means per tile matches the
CNN to well within the seed spread on both test seasons — 0.519 against 0.521
in 2024 — and is marginally ahead on R².

This is the control that distinguishes two very different conclusions, and it
comes down on the informative side. The CNN did not fail as an architecture:
at a 5.12 km label resolution the target is constant across the whole tile,
so a model that can see texture holds no more usable information than one
that sees six numbers. A CNN result reported on its own cannot make this
distinction, and without it the natural reading of §4.1 — that the network
was undertrained — is left standing unopposed.

### 4.5 The same comparison, on the task the imagery can support

Section 3.4's de-offset target, evaluated by within-season Spearman on the
two held-out seasons. Three seeds; NDVI is deterministic.

| Model | 2021 | 2024 | mean |
|-------|------|------|------|
| **NDVI, de-offset target** | **0.462** | **0.619** | **0.540** |
| CNN, de-offset target | 0.201 ± 0.050 | 0.440 ± 0.035 | 0.321 ± 0.024 |
| MLP (band means), de-offset target | 0.083 ± 0.016 | 0.408 ± 0.060 | 0.245 ± 0.023 |
| *CNN, absolute target (§4.2)* | *0.412* | *0.521* | *0.467* |

Two results here, and the first was not what we expected.

**Removing the season offset made the CNN worse, not better.** Within-season
ranking falls from 0.412 to 0.201 in 2021 and from 0.521 to 0.440 in 2024.
We had predicted the opposite: §5.1 argues that the absolute target is
unanswerable in principle, so posing the task fairly should have helped. It
did not, and the 2021 figure halves.

A plausible mechanism is that de-offsetting makes the seasons coincide in
target space while leaving them far apart in *image* space — different
atmosphere, different dust loading, different phenological timing. The
network is then required to treat visually dissimilar inputs as equivalent,
with no signal telling it which differences to ignore. NDVI, being a band
ratio, is partially normalised against exactly those nuisance differences by
construction, and its figures are unchanged (Spearman is invariant under the
increasing affine relabelling, which the identical 0.462 / 0.619 confirms —
a useful check that the de-offset harness is doing what it claims).

**Spatial structure does contribute something here, unlike in §4.4.** The CNN
beats the spatially blind MLP under this framing, clearly in 2021 (0.201 vs
0.083). So the §4.4 conclusion should be stated with its scope attached: at
this label resolution the convolutional layers add nothing *when predicting
absolute anomaly*, but they are not inert in general.

Neither finding rescues the deep model. NDVI leads by 0.26 in 2021 and 0.18
in 2024 — margins far larger than any seed spread — and it does so under the
framing chosen specifically to give the CNN its best chance. This is the
strongest available version of the null result, not the weakest.

---

## 5. Discussion

### 5.1 Why the absolute-anomaly task is close to hopeless

The variance structure in Table 1 explains most of what follows. Season
medians span about 2.4σ while within-season spread is 0.41 to 1.16σ. Most of
the variance in the target is *between* seasons, not within them.

Now consider what the imagery can carry. A Sentinel-2 composite taken at peak
canopy records the state of the vegetation — how green it is, how much water
is in the leaves. That state reflects the rainfall the crop has already
received. What it cannot contain is any information about the long-term
baseline that rainfall is being compared against. The anomaly z is a
*difference* between this season and a 1991–2020 climatology, and the
climatology is not visible in a photograph of this season.

A model trained on four seasons can learn the mapping from canopy state to
anomaly only to the extent that the offset between them is stable. It is not:
each season carries its own offset, set by factors the imagery does not
record — when the rains started, how they were distributed, what the
antecedent soil moisture was. Asked about a season it has not seen, the model
has no way to recover that offset and does the statistically correct thing,
which is to predict something close to the mean of the offsets it has seen.
That is exactly the behaviour in Figure 1 and in the prediction-sd column of
§4.1, and it is not a failure of any particular architecture.

This is worth stating because it reframes the headline result. The CNN did
not lose to NDVI because CNNs are unsuited to remote sensing. Both lost, to
the same structural feature of the problem, and the honest conclusion is that
**absolute seasonal anomaly estimation from single-season optical imagery is
the wrong task**, not that the wrong model was used for it.

### 5.2 Within-season ranking is the operational quantity anyway

Removing the between-season offset by computing rank correlation separately
within each test season recovers real skill: NDVI reaches ρ = 0.46 and 0.62.

This is not a consolation prize. It is closer to what an operational user
needs. An extension officer, a state agriculture ministry, or an early-warning
desk does not need to know that this season is −1.3σ; they need to know which
LGAs are worst affected *this* season so that seed, fertiliser or relief can
be directed there. That is a ranking problem, and a ranking problem is what
the imagery can support.

The methodological implication is that studies in this area should report
within-season ranking metrics alongside, or instead of, pooled accuracy.
Pooled metrics over a multi-year archive are dominated by the between-season
component, which flatters any model that has seen all the seasons and
destroys any model that has not.

### 5.3 Why NDVI matching a CNN is unsurprising here

A convolutional network's advantage is that it reads spatial structure. At
this label resolution there is none to read: the target is constant across the
entire 5.12 km tile, so any within-tile pattern the network detects has
nothing to be predictive *of*. The information available is, in effect, the
tile's average spectral signature — which is what NDVI already summarises.

§4.4 tests this directly by discarding spatial structure entirely and
training on the six per-band tile means. The MLP matches the CNN on both
test seasons to within the seed spread, so the convolutional machinery
contributed nothing measurable to this task and the architecture is not what
failed.

That conclusion is specific to the absolute-anomaly target. Under the
de-offset framing of §4.5 the CNN does beat the spatially blind control, so
spatial structure is not useless in general — it is useless for the quantity
§4.1 asks for.

The practical reading is that the choice of sample size relative to label
resolution matters more than the choice of model. A study that cuts many small
patches from inside one coarse label cell will have many samples, high apparent
within-cell structure, and severe spatial autocorrelation between train and
test — all three of which push reported accuracy up without any gain in real
skill.

### 5.4 Short-record VCI can invert

The VCI result in §4.2 was not anticipated and is, on reflection, the most
directly actionable finding here for anyone building a monitoring product.

VCI rescales each pixel against its own historical minimum and maximum NDVI.
With a seven-season record those two quantities are order statistics of seven
draws, so the denominator of the index is set by whichever two seasons
happened to be extreme at that pixel — a quantity dominated by sampling noise.
The consequence is not a uniform loss of precision but a correlation with
rainfall whose *sign* varies from season to season. A slope fitted on one set
of seasons is then actively wrong in others, which is why the fitted VCI model
in §4.1 scores a Spearman of −0.445.

We checked the alternative explanation — that the wettest season defines the
per-pixel maximum and saturates — and rejected it: 0.1% of 2024 tiles exceed
VCI 95.

The convention of a 10 to 20 year climatology is usually presented as a rule
of thumb. These results suggest it is closer to a hard requirement, and that
below it VCI does not degrade gracefully.

### 5.5 What this says about the literature

We can state the mechanism and its magnitude on our data; we cannot state its
prevalence. What we can say is that a reader of a paper reporting 95%+
accuracy for CNN-based drought detection currently has no way to tell whether
the number survives either of the two mechanisms in §1, because the
information needed — how the data were split, and where the labels came from —
is frequently absent.

The remedy is cheap. Three sentences in a methods section — how the split was
drawn, whether whole time periods were held out, and what the labels were
derived from — would let a reader calibrate the headline number themselves.
We suggest that reviewers in this area ask for them.

## 6. Limitations

1. **The study period was anomalously wet.** These results measure anomaly
   estimation in a wet period, not drought detection under drought.
2. **The CNN ran on a constrained budget**: 32 × 32 pooled input, three
   convolutional blocks, CPU training, early stopping. A larger network, full
   64 × 64 input, or pretrained multispectral weights might do better. The
   claim is "no advantage under a modest compute budget", not "CNNs cannot
   work here".
3. **VCI's climatology is only seven seasons**, against a convention of 10–20.
   Its poor showing — and the sign instability in §4.2 — substantially
   reflects this, and should not be read as a verdict on VCI computed over a
   proper record.
4. **Labels are meteorological drought**, not observed crop stress. No ground
   data was used.
5. **The cropland mask** (ESA WorldCover) carries its own error.
6. **A single region and seven seasons.** Nothing here establishes that the
   finding generalises.
7. **The implication for other published work is an argument, not a
   measurement.** We demonstrate the leakage mechanism on one dataset. We did
   not survey how papers in this area split their data, nor reproduce any
   published method under both protocols. Establishing prevalence would
   require either.

## 7. Future work

The obvious next step, and the one that would make this a Nigerian
contribution rather than a methodological one, is validation against ground
records: the NAERLS Agricultural Performance Survey, NiMet station data, and
FEWS NET seasonal bulletins. Agreement at LGA level between model output and
observed crop condition would turn a methods paper into an operational one.

## References

Funk, C. et al. (2015). The climate hazards infrared precipitation with
stations — a new environmental record for monitoring extremes. *Scientific
Data* 2, 150066.

Kapoor, S. and Narayanan, A. (2023). Leakage and the reproducibility crisis
in machine-learning-based science. *Patterns* 4(9), 100804.
doi:10.1016/j.patter.2023.100804

Kogan, F. N. (1995). Application of vegetation index and brightness
temperature for drought detection. *Advances in Space Research* 15(11),
91–100.

Meyer, H. and Pebesma, E. (2022). Machine learning-based global maps of
ecological variables and the challenge of assessing them. *Nature
Communications* 13, 2208. doi:10.1038/s41467-022-29838-9

Ploton, P. et al. (2020). Spatial validation reveals poor predictive
performance of large-scale ecological mapping models. *Nature Communications*
11, 4540.

Roberts, D. R. et al. (2017). Cross-validation strategies for data with
temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*
40(8), 913–929.

Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200. Zenodo.

*(Primary CNN drought-monitoring literature cited in §1 to be added from the
author's earlier review. DOIs above should be verified against publisher
pages before journal submission.)*

## Data and code availability

Earth Engine export script, MATLAB pipeline and trained models: *(GitHub URL)*.
The seven Sentinel-2 composites can be regenerated from the export script.
