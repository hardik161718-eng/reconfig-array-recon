# reconfig-array-recon
# Tests channel reconstruction or array geometry/position estimation from sparse measurements so teams don't need exhaustive sweeps across every antenna position.

# Comparison plot
<img width="790" height="490" alt="nncompare" src="https://github.com/user-attachments/assets/837c21aa-dc3e-450d-bb2d-ce0e015195cf" />

## Related Repos
* **[`ma-isac-benchmarks`](https://github.com/hardik161718-eng/ma-isac-benchmarks)**: Compares classical/baseline optimization against neural surrogates for movable-antenna ISAC placement.
* **[`ma-isac-sim-data`](https://github.com/hardik161718-eng/ma-isac-sim-data)**: Generates synthetic single-path and multi-path movable-antenna ISAC spatial grid datasets (`.npz`) outside Git.
* **[`reconfig-array-recon`](https://github.com/hardik161718-eng/reconfig-array-recon)**: Evaluates sparse antenna position sampling against full-grid spatial channel reconstruction.

## Status
* **v0.1:** Core prototype scripts and initial baselines are working across the three repositories, with large datasets and checkpoints excluded via `.gitignore`.
* **Next:** Run an end-to-end smoke test to fill benchmark tables, refine documentation, and share for early feedback.
