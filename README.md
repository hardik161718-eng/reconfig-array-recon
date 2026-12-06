# reconfig-array-recon
# Tests channel reconstruction or array geometry/position estimation from sparse measurements so teams don't need exhaustive sweeps across every antenna position.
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
----------------------------------------------------------------------------------
  10% |  26 |  0.68582 |   1.7785 |   13.02 |  2.25369 |   5.8443 |    396.4
  25% |  64 |  0.45183 |   1.1717 |    0.20 |  1.06078 |   2.7508 |    382.5
  50% | 128 |  0.23982 |   0.6219 |    0.23 |  0.42524 |   1.1027 |    385.3
 100% | 256 |  0.00000 |   0.0000 |    0.18 |  0.29728 |   0.7709 |    400.2

#Comparison plot
import matplotlib.pyplot as plt

# Data extracted from the benchmark results
ratios = ['10%', '25%', '50%', '100%']
nn_nmse = [1.7785, 1.1717, 0.6219, 0.0000]
mlp_nmse = [5.8443, 2.7508, 1.1027, 0.7709]

plt.figure(figsize=(8, 5))
plt.plot(ratios, nn_nmse, marker='o', linestyle='-', linewidth=2, label='Nearest Neighbor Baseline')
plt.plot(ratios, mlp_nmse, marker='s', linestyle='--', linewidth=2, label='Spatial Field MLP')

plt.title('Reconstruction Quality: Nearest Neighbor vs. Spatial Field MLP')
plt.xlabel('Sampling Ratio (Observed Points)')
plt.ylabel('Normalized Mean Squared Error (NMSE)')
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()
<img width="790" height="490" alt="nncompare" src="https://github.com/user-attachments/assets/4c7c7192-30e9-4cce-a3a2-300d73081fce" />



 
<img width="790" height="490" alt="nncompare" src="https://github.com/user-attachments/assets/837c21aa-dc3e-450d-bb2d-ce0e015195cf" />

[14]
0s
