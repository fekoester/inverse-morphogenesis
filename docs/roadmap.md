# Roadmap

Pitch: *Gong et al. 2012 at ~15× scale.* It adds calibrated amortised inference, a comparison of competing
mechanisms, and a test of whether *Conus* species sit near pattern-forming
bifurcations. The headline is the proximity test; the pipeline is how we get there.

## Status (v1.0, paper released)

| Step | What | State |
|---|---|---|
| 1 | Literature check ([literature.md](literature.md)) | done |
| 2 | Batched 1-D simulators: AI, AS, and Meinhardt–Klingler with hormone (mk); DCT diffusion; linear stability | done |
| 3 | Nuisance renderer (v1 → v3 with crop aspect), NPE (ResNet + spline flow), outlier exposure, calibration | done |
| 4 | Simulation banks (10⁵ per model), GPU training, calibration reports | done |
| 5 | Model comparison p(M \| x): AI-vs-mk classifier, four-class time-axis classifier, time-reversal test | done |
| 6 | Real data: 2,346 GBIF crops of 454 species, null controls, posterior-predictive checks | done |
| 7 | Paper ([paper/main.pdf](../paper/main.pdf)) | done |
| — | Gong et al. 2012 neurosecretory model as a further simulator | open |
| — | Closing the sim-to-real gap (richer renderer, domain adaptation, unrolled full-shell images) | open |
| — | Phylogenetic comparative analysis (BM/OU, threshold model) on calibrated posteriors | open, deferred until mechanism choice is above the systematic floor |

## Key questions

1. **Identifiability.** Which dimensionless combinations of θ do photos constrain? Diagnose with the posterior correlation matrix and contraction, then reparametrise along the ridges, e.g. k_max and the distance to onset.
2. **Mechanism.** Can RD and neural/excitable models be told apart from images alone? A "no" is itself a result.
3. **Proximity.** Is the distribution of the signed distance to the boundary across species concentrated near 0, compared with a null in which tips evolve under the fitted BM/OU and are then conditioned on being patterned?
4. **Evolutionary mode.** Does a model with smooth evolution in θ and jumps in x through the regime map fit better than BM on the pattern features directly?
