Device: cuda | Grid: 16x16 (256 positions)
Sampling Ratio | Observed Pts | Full-Grid MSE | Full-Grid NMSE | Time (ms)
 --------------------------------------------------------------------------
           10% |           26 |      1.041503 |         2.8942 |    537.34
           25% |           64 |      0.593707 |         1.6498 |    393.13
           50% |          128 |      0.384783 |         1.0693 |    393.64
          100% |          256 |      0.285082 |         0.7922 |    420.99
          
Dataset: outputs/multipath_ma_isac_grid.npz | Scenario: 0/199 | Device: cuda
Grid points: 256 | comm_angle=0.71 rad | sense_angle=3.06 rad | multipath=4
Ratio | Obs | NN MSE   | NN NMSE  | NN (ms) | MLP MSE  | MLP NMSE | MLP (ms)
