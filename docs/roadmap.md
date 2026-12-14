# Roadmap

Pitch: *Gong et al. 2012 at ~15× scale.* It adds calibrated amortised inference, a comparison of competing
mechanisms, and a test of whether *Conus* species sit near pattern-forming
bifurcations. The headline is the proximity test; the pipeline is how we get there.

## Status

| Step | What | State |
|---|---|---|
| 1 | Literature check ([literature.md](literature.md)) | done |
| 2 | Batched 1-D shell simulator (Meinhardt AI and AS), DCT diffusion, linear stability, prior probe | done |
| 3 | Nuisance renderer, NPE (ResNet + spline flow), calibration (SBC, TARP, coverage) | code done, smoke-tested on CPU |
| 3a | Simulation banks, 100k patterned samples per model | running (CPU) |
| 3b | Full NPE training plus calibration report | waiting for GPU |
| 4 | Gong et al. 2012 neurosecretory model as a third simulator | needs the paper's equations |
| 5 | Model comparison p(M \| x): mixed NPE or classifier | |
| 6 | Regime map over the prior box; signed distance to the Turing/Hopf boundary (linear and empirical) | |
| 7 | Real data: *Conus* image curation, unrolling and segmentation, posterior predictive checks, misspecification detection | |
| 8 | Validation: reproduce Gong's 19 species; *Arothron* hybrid check (2-D extension) | |
| 9 | Comparative analysis on ~300 tips: BM/OU with measurement error (mvMORPH), threshold model (threshBayes), ancestral reconstruction | |

## Key questions

1. **Identifiability.** Which dimensionless combinations of θ do photos constrain? Diagnose with the posterior correlation matrix and contraction, then reparametrise along the ridges, e.g. k_max and the distance to onset.
2. **Mechanism.** Can RD and neural/excitable models be told apart from images alone? A "no" is itself a result.
3. **Proximity.** Is the distribution of the signed distance to the boundary across species concentrated near 0, compared with a null in which tips evolve under the fitted BM/OU and are then conditioned on being patterned?
4. **Evolutionary mode.** Does a model with smooth evolution in θ and jumps in x through the regime map fit better than BM on the pattern features directly?
