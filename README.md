# The Cepheid Bias: Resolving the Hubble Tension

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18209702.svg)](https://doi.org/10.5281/zenodo.18209702)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

![TEP-H0: Cepheid Bias](site/public/image.webp)

**Author:** Matthew Lukin Smawfield  
**Version:** v0.14 (Kingston upon Hull)  
**First published:** 11 January 2026 · **Last updated:** 27 December 2026
**Status:** Preprint (Open for Collaboration)  
**DOI:** [10.5281/zenodo.18209702](https://doi.org/10.5281/zenodo.18209702)  
**Website:** [https://mlsmawfield.com/tep/h0/](https://mlsmawfield.com/tep/h0/)  
**Paper Series:** TEP Series: Paper 11 (Cosmological Observations)

## Abstract

<!-- Generated from site/components/1_abstract.html; update the manuscript source, then run tools/sync_current_corpus_readmes.py. -->

The Hubble Tension—the persistent $5\sigma$ discrepancy between local distance-ladder measurements ($H_0 \approx 73.0\ {\rm km\,s^{-1}\,Mpc^{-1}}$) and early-universe CMB inference ($H_0 = 67.4 \pm 0.5\ {\rm km\,s^{-1}\,Mpc^{-1}}$)—represents a significant challenge in precision cosmology. This paper demonstrates that the discrepancy is resolved by an environment-dependent Cepheid clock bias, as predicted by the Temporal Equivalence Principle (TEP).

The resolving mechanism is environmental clock calibration: Cepheid variable stars function as environment-dependent "standard clocks." Under TEP, proper time is a dynamical scalar field that couples universally to non-gravitational matter. Because stellar pulsation rates operate in local proper time, calibrating classical Cepheids in deep-potential SN Ia host galaxies against diffuse, low-mass anchor galaxies systematically misestimates host distance moduli. When interpreted through a universal Period–Luminosity relation, this environment-dependent pulsation shift mimics diminished luminosity, leading to underestimated distances and an inflated local Hubble constant.

In standard distance-ladder linear regression, unconstrained latent host distance moduli $\mu_i$ algebraically absorb host-level environmental shifts. A standard-ladder projection test that inserts a TEP environmental column into the SH0ES design matrix therefore yields an apparent null result. This structural degeneracy is resolved by formulating the calibrator-host distance ladder as a generative clock-aware model coupled to the Hubble flow.

This generative framework is tested using the complete public Riess et al. (2022) sample of 37 distinct SN Ia host galaxies, utilizing a local inner-potential coordinate $\sigma_*$ compiled from published stellar-absorption dispersions (18 hosts) and calibrated H I linewidth dispersion proxies (19 hosts), matched to the anchor endpoint construction and combined with continuous environmental screening. The canonical peculiar-velocity convention throughout is the R22 baseline $\sigma_v = 250\ {\rm km/s}$; all other $\sigma_v$ values are reported as sensitivity variants. A median split at $\sigma_* = 95\ {\rm km/s}$ stratifies the derived per-host expansion rates by $\Delta H_0 = 9.59\ {\rm km\,s^{-1}\,Mpc^{-1}}$ (Spearman $\rho = 0.553$, $p = 3.9\times10^{-4}$; Pearson $r = 0.501$, $p = 0.0016$), strengthening to $r = 0.556$ ($p = 0.017$) on the stellar-absorption-only subset. Across all 37 hosts, the generative endpoint likelihood yields $\Gamma_X=(3.846\pm1.653)\times10⁷\ {\rm km\,s^{-1}\,Mpc^{-1}}$ ($2.33\sigma$) under canonical $250\ {\rm km/s}$ velocity variance, strengthening to $(3.906\pm1.389)\times10⁷$ ($2.81\sigma$) under the reduced-scatter sensitivity variants ($\sigma_v = 150$–$182.1\ {\rm km/s}$), with permutation $p = 0.033$, 99.8% positive bootstrap draws, and 100% leave-one-host-out sign stability (37 of 37 refits positive). In the cosmologically constrained host-level expansion-rate likelihood across the 33 Hubble-flow hosts, the combined endpoint response is recovered at $\Gamma_X=(3.805\pm1.647)\times10⁷\ {\rm km\,s^{-1}\,Mpc^{-1}}$ ($2.31\sigma$; $3.47\sigma$ at $150\ {\rm km/s}$), yielding a conventional Hubble-flow intercept of $H_{\rm app}=68.48\pm1.47\ {\rm km\,s^{-1}\,Mpc^{-1}}$ at the canonical convention ($68.31\pm0.97$ at $\sigma_v = 150\ {\rm km/s}$). When evaluated in a joint multi-block framework with independent unshrunk Cepheid-to-TRGB distance differentials and geometric anchors, the multi-block likelihood favours an environmental response under the restricted Cepheid closure ($\kappa_{\rm Cep} = (0.885 \pm 0.391)\times 10⁶\ {\rm mag}$, $2.26\sigma$ at canonical $\sigma_v = 250\ {\rm km/s}$; $(0.947 \pm 0.361)\times 10⁶\ {\rm mag}$, $2.62\sigma$ at $\sigma_v = 150\ {\rm km/s}$), resolving the local Hubble constant to $H_{\rm app} = 68.69\pm 1.45\ {\rm km\,s^{-1}\,Mpc^{-1}}$ ($68.61\pm 1.24$ at $\sigma_v = 150\ {\rm km/s}$), while the standalone redshift-only regression in $H_0$ space yields $\kappa_{\rm Cep} = (1.206 \pm 0.528)\times 10⁶\ {\rm mag}$ ($2.29\sigma$ canonical; $(1.275 \pm 0.370)\times 10⁶\ {\rm mag}$, $3.44\sigma$ at $\sigma_v = 150\ {\rm km/s}$). Under the physical coupled observing-chain model, the spectroscopic tracer's direct gravitational redshift contributes a velocity slope $\beta_{X,\rm grav} = c/\langle d \rangle \sim 10⁴\ {\rm km\,s^{-1}\,Mpc^{-1}}$ (<0.1% of the combined slope), so that >99.9% of the response is carried by the Cepheid distance scale ($\kappa_{\rm Cep}^{\rm equiv} = (1.220 \pm 0.531)\times 10⁶\ {\rm mag}$); this channel allocation is physically derived from the observing-chain proper-time bookkeeping, with host-specific aperture validation supplied by a full-provenance NED tracer census (Appendix C.5). Model comparison favours the environmental response: at the canonical convention the velocity-carrier configuration attains the lowest information criteria of the multi-block family ($\Delta{\rm BIC} = -1.36$ relative to the null), a leave-one-out cross-validation tournament over fixed and scanned response shapes selects the bounded amplitude-sector form $S_A = \min[1,(\sigma_*/\sigma_T)^{2/3}]$ in every primary dataset, and a Stouffer combination of the four primary channels under the zero-correlation assumption returns $Z = +3.75$ ($p = 1.8\times10^{-4}$ two-sided) when the period channel carries the derived period-quadratic carrier — the form the stellar-structure derivation predicts and the same sample prefers — and $Z = +2.87$ ($p = 4.1\times10^{-3}$) under the conservative ad hoc linear-in-$\log P$ diagnostic; under a conservative shared correlation $\rho = 0.3$ the combinations stand at $Z = +2.78$ ($p = 0.0054$) and $Z = +2.13$ ($p = 0.033$) respectively. Propagating all catalogued per-host $\sigma_*$ measurement errors and method-specific systematic floors ($5\%$ stellar absorption, $10\%$ H I proxy) through an injection-validated hierarchical latent-variable errors-in-variables likelihood preserves every primary channel ($4/4$ directional concordance; EIV Stouffer $Z = +3.60$, $p = 3.1\times10^{-4}$, derived carrier; $Z = +2.71$, $p = 0.0067$, linear-in-$\log P$).

Propagating the TEP potential correction through the distance ladder requires an explicit estimator hierarchy. The primary cosmological estimate is the canonical joint multi-block likelihood, $H_{\rm app}=68.69\pm1.45\ {\rm km\,s^{-1}\,Mpc^{-1}}$, because it simultaneously uses the Hubble-flow redshift block, unshrunk Cepheid-to-TRGB differentials, and geometric anchors while avoiding latent-modulus absorption. The cosmologically constrained expansion likelihood ($68.48\pm1.47\ {\rm km\,s^{-1}\,Mpc^{-1}}$) is the corresponding redshift-block sensitivity estimate. The conditional endpoint projection through the full SH0ES design matrix propagates the measured endpoint-equivalent response under symmetric two-factor host and anchor screening and yields $H_0=70.420\pm0.971\ {\rm km\,s^{-1}\,Mpc^{-1}}$ ($\Delta\chi²=+9.967$ relative to the uncorrected ladder; $70.972\ {\rm km\,s^{-1}\,Mpc^{-1}}$ under canonical scaling). This is the prespecified matrix-propagation audit, not the total corrected-$H_0$ estimator: the fitted zero point and latent moduli absorb the common-mode component, so it provides a bounded stress test of the component visible inside the conventional ladder.

When the response coefficient is instead left free inside the ladder design matrix it returns $\kappa_{\rm Cep}=(0.056\pm0.370)\times10⁶\ {\rm mag}$ — the expected near-null: the shared Cepheid zero point absorbs the anchor-to-host common mode, so the matrix channel measures only the differential component and cannot see the term that closes the remaining offset. A separate unified host-level reconstruction, which re-optimizes the environmental response to flatten the host-environment trend, yields $H_0=67.83\pm1.56\ {\rm km\,s^{-1}\,Mpc^{-1}}$, internally consistent with the TEP CMB value ($66.70 \pm 0.58$, Paper 26) at $0.68\sigma$ — an agreement between two products of the same framework, not an independent cross-check — and $0.26\sigma$ from Planck. The latter is a host-level reconciliation route, not the primary cosmological estimator: it evaluates the fitted response at the cosmic baseline and is conditional on that response form extending below the anchor ensemble to the unperturbed potential. Full-matrix propagation through the 3,490-row SH0ES system confirms exact reference-gauge invariance. The statistically cleanest channel is the within-host period structure: the environment-coupled Cepheid period term, identified through the 41 independent period distributions (37 hosts plus 4 anchors) and immune to latent-modulus absorption and peculiar-velocity systematics by construction, returns $\kappa_P = (-4.20 \pm 3.38)\times 10⁵\ {\rm mag}$ for the ad hoc linear carrier, resolving to $\kappa_{P²} = (-1.352 \pm 0.500)\times 10⁴\ {\rm mag}$ ($2.4$–$3.2\sigma$; strengthening to $\kappa_U = (-1.582 \pm 0.537)\times 10⁴\ {\rm mag}$, $2.95\sigma$ screened and $3.06\sigma$ reference-zero, $\Delta\chi² = 8.71$–$15.56$, jointly with positive core-disk contraction $\kappa_0 = (+4.72 \pm 3.98)\times 10⁵\ {\rm mag}$ on the exact 3,132-Cepheid mask in Step 63, constraining the six-model median amplitude-sector product $\lambda_0 \rho_T = 0.233 \pm 0.086\ {\rm g\,cm^{-3}}$ and standalone screened value $0.226 \pm 0.084\ {\rm g\,cm^{-3}}$) under the stellar-structure-derived period-quadratic carrier $X\cdot(P/10\,{\rm d})²$, which serves as the primary matrix-level discriminant isolating the clock bias from host-metallicity confounding ($r = -0.17$), with a negative sign in all 41 leave-one-host-out refits and a fitted per-host slope ordering of $+1.12 \pm 0.30 \times 10⁶$ mag per unit $X$. Finally, single-galaxy differential tests provide internal signatures with the sign predicted by TEP free from host-to-host peculiar velocity systematics: M31 inner versus outer Cepheids exhibit an empirical Period–Luminosity offset of $+0.356 \pm 0.136\ {\rm mag}$ ($2.6\sigma$; $+0.630 \pm 0.195\ {\rm mag}$, $3.24\sigma$ in the PHAT footprint and $+0.489 \pm 0.154\ {\rm mag}$, $3.18\sigma$ in the upper quality bands $e_W < p_{75}$), increasing in the dedicated HST PHAT J/H catalogue to $+0.681 \pm 0.187\ {\rm mag}$ ($3.65\sigma$), retaining $+0.604 \pm 0.277\ {\rm mag}$ ($2.18\sigma$) under 2D period–colour matching and $+0.501 \pm 0.171\ {\rm mag}$ ($2.93\sigma$) under band decomposition, and sharpening to $+0.906 \pm 0.147\ {\rm mag}$ ($6.17\sigma$) under flux-independent neighbour-density crowding control (whereas pair-matching on propagated magnitude error $e_W$ reverses the sign to $-0.565 \pm 0.079$ mag in PHAT and $-0.103 \pm 0.129$ mag in Pan-STARRS because Poisson photon-noise uncertainty correlates directly with apparent magnitude $W_H$ at $r=+0.78$ and with the P–L residual at $r=+0.71$, inducing outcome-collider bias, while matching on the ambient-field mediator $\log u_{\rm amb}$ absorbs the radial contrast by causal mediation). The LMC gradient ($+0.0284 \pm 0.0086$ mag, $3.3\sigma$) is robust to period and colour matching and provides independent internal confirmation. Independent blinded HST/ACS outer-halo TRGB calibration across 26 supernova hosts (Jang, Hoyt, Freedman et al. 2026; $H_0 = 68.65 \pm 0.98\ {\rm km\,s^{-1}\,Mpc^{-1}}$ statistical) matches the multi-block TEP clock-corrected intercept ($68.69 \pm 1.45\ {\rm km\,s^{-1}\,Mpc^{-1}}$) to $0.04\ {\rm km\,s^{-1}\,Mpc^{-1}}$ ($0.02\sigma$): across all 15 shared R22 SH0ES hosts, the covariance-aware differential $\langle\mu_{{\rm TRGB},2026} - \mu_{\rm Cep,SH0ES}\rangle = +0.0520 \pm 0.0291\ {\rm mag}$ ($+1.79\sigma$; $+2.29\sigma$ under diagonal errors; $+1.09\sigma$ when Jang et al. 2026's shared $\pm 0.038\ {\rm mag}$ TRGB zero-point systematic is added) splits at the frozen $\sigma_* = 95\ {\rm km\,s^{-1}}$ threshold into $+0.0219 \pm 0.0349\ {\rm mag}$ ($0.63\sigma$, $n = 9$ shallow) versus $+0.0875 \pm 0.0375\ {\rm mag}$ ($+2.33\sigma$, $n = 6$ deep; $+1.64\sigma$ with the shared TRGB zero-point systematic). The inner-$\sigma_*$ ordering remains positive in all 15 exact leave-one-host-out refits and has a covariance-aware generalized-least-squares slope of $+139 \pm 70\ {\rm mmag}$ per $100\ {\rm km\,s^{-1}}$ ($1.97\sigma$, $p=0.070$, invariant to any shared zero-point systematic); the nested galaxy-plus-group coordinate is explicitly exploratory (raw $r = +0.590$, covariance-aware slope $+102 \pm 53\ {\rm mmag}$, $p=0.078$), while high-SNR ($\varpi/\sigma_\varpi \ge 10$) parallax-magnitude regression across 309 solar-annulus Gaia DR4 classical Cepheids and 106 Population II controls confirms null local drift consistent with the $< 0.002\ {\rm mag}$ predicted solar-annulus differential.

Keywords: Hubble tension – Cepheid variables – distance ladder – stellar velocity dispersion – peculiar velocities – temporal equivalence principle

Current manuscript source: [1_abstract.html](site/components/1_abstract.html).

## Key Findings

The current findings, numerical results and comparison assumptions are reported in [3. Results](site/components/4_results.html), [5. Conclusion](site/components/6_conclusion.html). The abstract above is synchronized from the current manuscript.

## The TEP Research Program

| Paper | Repository | Title | DOI |
|-------|-----------|-------|-----|
| **Paper 0** | [TEP](https://github.com/matthewsmawfield/TEP) | Temporal Equivalence Principle: Dynamic Time & Emergent Light Speed | [10.5281/zenodo.16921911](https://doi.org/10.5281/zenodo.16921911) |
| **Paper 1** | [TEP-GNSS](https://github.com/matthewsmawfield/TEP-GNSS) | Global Time Echoes: Distance-Structured Correlations in GNSS Clocks | [10.5281/zenodo.17127229](https://doi.org/10.5281/zenodo.17127229) |
| **Paper 2** | [TEP-GNSS-II](https://github.com/matthewsmawfield/TEP-GNSS-II) | Global Time Echoes: 25-Year Analysis of CODE Precise Clock Products | [10.5281/zenodo.17517141](https://doi.org/10.5281/zenodo.17517141) |
| **Paper 3** | [TEP-GNSS-RINEX](https://github.com/matthewsmawfield/TEP-GNSS-RINEX) | Global Time Echoes: Raw RINEX Consistency Test | [10.5281/zenodo.17860166](https://doi.org/10.5281/zenodo.17860166) |
| **Paper 4** | [TEP-GL](https://github.com/matthewsmawfield/TEP-GL) | Temporal-Spatial Coupling in Gravitational Lensing: A Reinterpretation of Dark Matter Observations | [10.5281/zenodo.17982540](https://doi.org/10.5281/zenodo.17982540) |
| **Paper 5** | [TEP-GTE](https://github.com/matthewsmawfield/TEP-GTE) | Global Time Echoes: Empirical Synthesis | [10.5281/zenodo.18004832](https://doi.org/10.5281/zenodo.18004832) |
| **Paper 6** | [TEP-UCD](https://github.com/matthewsmawfield/TEP-UCD) | Universal Critical Density: Cross-Scale Consistency of ρ_T | [10.5281/zenodo.18064365](https://doi.org/10.5281/zenodo.18064365) |
| **Paper 7** | [TEP-RBH](https://github.com/matthewsmawfield/TEP-RBH) | The Soliton Wake: Exploring RBH-1 as a Temporal Topology Candidate | [10.5281/zenodo.18059250](https://doi.org/10.5281/zenodo.18059250) |
| **Paper 8** | [TEP-SLR](https://github.com/matthewsmawfield/TEP-SLR) | Global Time Echoes: Optical-Domain Consistency Test via Satellite Laser Ranging | [10.5281/zenodo.18064581](https://doi.org/10.5281/zenodo.18064581) |
| **Paper 9** | [TEP-EXP](https://github.com/matthewsmawfield/TEP-EXP) | What Do Precision Tests of General Relativity Actually Measure? | [10.5281/zenodo.18109760](https://doi.org/10.5281/zenodo.18109760) |
| **Paper 10** | [TEP-COS](https://github.com/matthewsmawfield/TEP-COS) | The Temporal Equivalence Principle: Suppressed Density Scaling in Globular Cluster Pulsars | [10.5281/zenodo.18165798](https://doi.org/10.5281/zenodo.18165798) |
| **Paper 11** | **TEP-H0** (This repo) | The Cepheid Bias: Resolving the Hubble Tension | [10.5281/zenodo.18209702](https://doi.org/10.5281/zenodo.18209702) |
| **Paper 12** | [TEP-JWST](https://github.com/matthewsmawfield/TEP-JWST) | The Temporal Equivalence Principle: A Unified Resolution to the JWST High-Redshift Anomalies | [10.5281/zenodo.19000827](https://doi.org/10.5281/zenodo.19000827) |
| **Paper 13** | [TEP-WB](https://github.com/matthewsmawfield/TEP-WB) | The Temporal Equivalence Principle: Temporal Shear Recovery in Gaia DR3 Wide Binaries | [10.5281/zenodo.19102061](https://doi.org/10.5281/zenodo.19102061) |
| **Paper 15** | [TEP-EFA](https://github.com/matthewsmawfield/TEP-EFA) | Temporal Equivalence Principle: Temporal Shear in the Earth Flyby Anomaly | [10.5281/zenodo.19454862](https://doi.org/10.5281/zenodo.19454862) |
| **Paper 16** | [TEP-J0437](https://github.com/matthewsmawfield/TEP-J0437) | Synchronization Holonomy in Pulsar Scintillation | [10.5281/zenodo.19454619](https://doi.org/10.5281/zenodo.19454619) |
| **Paper 17** | [TEP-LLR](https://github.com/matthewsmawfield/TEP-LLR) | Lunar Laser Ranging and the Nordtvedt Effect | [10.5281/zenodo.19446028](https://doi.org/10.5281/zenodo.19446028) |

## Directory Structure

```
TEP-H0/
├── data/                          # Raw and processed data
│   ├── raw/                       # Original SH0ES/Gaia datasets
│   ├── processed/                 # Stratified and enriched host data
│   └── interim/                   # Intermediate calculation files
├── scripts/
│   ├── steps/                     # Analysis pipeline steps
│   ├── utils/                     # Shared utility functions
│   └── analysis/                  # Exploratory analysis scripts
├── results/
│   ├── outputs/                   # Analysis results (JSON, CSV, Tables)
│   └── figures/                   # Generated plots (PNG)
├── site/
│   ├── components/                # Manuscript HTML sections
│   └── public/                    # Static assets
├── E11-TEP-H0-v0.14-KingstonUponHull.md  # Full manuscript (Markdown)
└── requirements.txt               # Python dependencies
```

## Installation

```bash
# Clone repository
git clone https://github.com/matthewsmawfield/TEP-H0.git
cd TEP-H0

# Install dependencies
pip install -r requirements.txt
```

## Essential Data Files

- `results/outputs/step_04_tep_corrected_h0.csv` - Per-host residual-flattening diagnostic.
- `data/processed/hosts_processed.csv` - Stratified host galaxy data with velocity dispersions.
- `results/outputs/step_04_tep_correction_results.json` - Optimized TEP response coefficient ($\kappa_{\rm Cep}^{\rm emp}$), $\sigma_{\rm ref}$, and Planck-tension metrics.
- `results/outputs/step_39_environment_slope_decomposition.json` - Redshift-distance environmental slope $\Gamma_X$ and Cepheid-dominant equivalent coefficient $\kappa_{\rm equiv}$.
- `results/outputs/step_42_tep_native_ladder.json` - TEP-native generative distance-ladder detection.
- `results/outputs/step_34_full_ladder_likelihood_results.json` - Standard-ladder projection test demonstrating absorption of environmental signal by latent host moduli.
- `results/outputs/step_43_toy_recovery_experiment.json` - Toy recovery experiment validating gauge absorption and native TEP detection.
- `results/outputs/step_07_aperture_sensitivity_grid.csv` - Sensitivity analysis data for aperture corrections.

## Reproduction Steps

The authoritative pipeline rebuilds the input tables, descriptive diagnostics,
primary endpoint likelihood, flow/sky controls, SH0ES matrix fit, conditional
full-ladder projection, and regression gates.

```bash
python3 scripts/run_pipeline.py
```

The run ends with `scripts/utils/pipeline_audit.py`, after the current
inferential artifacts have been written. Historical Steps 28–31 and 49, plus
the gauge-failing Step 50 summary, are excluded from the authoritative path.
See `scripts/README.md` for the step-level status dictionary.


## Audit & Reproducibility

To support careful external scrutiny, this repository includes machine-checkable audit artifacts alongside the paper outputs:

- **Pipeline audit (sanity checks):**
  - Run: `python3 scripts/utils/pipeline_audit.py`
  - Purpose: validates internal consistency between key CSV/JSON outputs and critical manuscript values.
- **Primary audit reports:**
  - `results/outputs/step_31_TEP_FINAL_ROBUSTNESS_REPORT.md`

### Data provenance (non-exhaustive)

- **Hubble-flow SN / redshifts:** `data/raw/Pantheon+SH0ES.dat` (Pantheon+SH0ES release).
- **SH0ES host distance moduli:** reconstructed from SH0ES R22 inputs (see `data/raw/external/Cepheid-Distance-Ladder-Data/SH0ES2022/`).
- **Velocity dispersions:** manually curated from peer-reviewed literature with ADS bibcodes (see `data/raw/external/velocity_dispersions_literature.csv`). This is the single master file — the only source of sigma data used by the pipeline.
- **M31 HST Cepheids:** VizieR catalog `J/ApJ/864/59` (Kodric et al. 2018), summarized in `results/outputs/step_26_m31_phat_robustness_summary.json`.

### Interpretation scope

The analysis identifies a coherent multi-scale TEP signal: internal galaxy
Period--Luminosity offsets in M31 and the LMC, a homogeneous 37-host
environmental endpoint, and cosmologically constrained expansion
likelihoods ($H_{\rm app} = 68.42$–$68.82\ {\rm km\,s^{-1}\,Mpc^{-1}}$). The
separate host-level reconstruction is Planck-concordant ($67.83 \pm 1.56$,
$0.26\sigma$), while the prespecified
primary matrix projection leaves a $2.80\sigma$ residual — the identifiability
bound of the shared Cepheid zero point; neither route invokes
early-universe modifications. Local-gravity closure, pulsar coefficient
matching, and the gauge-failing Step 50 summary are not inferential results of
this repository.

## Citation

```bibtex
@article{smawfield2026cepheidbias,
  title={The Cepheid Bias: Resolving the Hubble Tension},
  author={Smawfield, Matthew Lukin},
  journal={Zenodo},
  year={2026},
  doi={10.5281/zenodo.18209702},
  note={Preprint v0.14 (Kingston upon Hull)}
}
```

---

## Open Science Statement

These are working preprints shared in the spirit of open science—all manuscripts, analysis code, and data products are openly available under Creative Commons and MIT licenses to encourage and facilitate replication. Feedback and collaboration are warmly invited and welcome.

---

**Contact:** matthew@mlsmawfield.com  
**ORCID:** [0009-0003-8219-3159](https://orcid.org/0009-0003-8219-3159)
