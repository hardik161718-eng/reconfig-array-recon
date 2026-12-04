# reconfig-array-recon
# Tests channel reconstruction or array geometry/position estimation from sparse measurements so teams don't need exhaustive sweeps across every antenna position.
# Device: cuda | Grid: 16x16 (256 positions)
Sampling Ratio | Observed Pts | Full-Grid MSE | Full-Grid NMSE | Time (ms)
# --------------------------------------------------------------------------
           10% |           26 |      1.041503 |         2.8942 |    537.34
           25% |           64 |      0.593707 |         1.6498 |    393.13
           50% |          128 |      0.384783 |         1.0693 |    393.64
          100% |          256 |      0.285082 |         0.7922 |    420.99
