# Table 1
Device: cuda | Grid: 16x16 (256 positions)
Sampling Ratio | Observed Pts | Full-Grid MSE | Full-Grid NMSE | Time (ms)
 --------------------------------------------------------------------------
           10% |           26 |      1.041503 |         2.8942 |    537.34
           25% |           64 |      0.593707 |         1.6498 |    393.13
           50% |          128 |      0.384783 |         1.0693 |    393.64
          100% |          256 |      0.285082 |         0.7922 |    420.99
          
# Table 2
Dataset: outputs/multipath_ma_isac_grid.npz | Scenario: 0/199 | Device: cuda
Grid points: 256 | comm_angle=0.71 rad | sense_angle=3.06 rad | multipath=4
Ratio | Obs | NN MSE   | NN NMSE  | NN (ms) | MLP MSE  | MLP NMSE | MLP (ms)
----------------------------------------------------------------------------------
  10% |  26 |  0.68582 |   1.7785 |   13.02 |  2.25369 |   5.8443 |    396.4
  25% |  64 |  0.45183 |   1.1717 |    0.20 |  1.06078 |   2.7508 |    382.5
  50% | 128 |  0.23982 |   0.6219 |    0.23 |  0.42524 |   1.1027 |    385.3
 100% | 256 |  0.00000 |   0.0000 |    0.18 |  0.29728 |   0.7709 |    400.2

#Table 1-code
import argparse
import time
import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_scenario_spatial_field(
    npz_path: str,
    scenario_idx: int = 0,
    wavelength: float = 0.01,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor, float, dict]:
    """
    Loads `grid_xy` and scenario parameters from a `ma-isac-sim-data` `.npz` archive
    and computes the ground-truth spatial field across all grid points `(G, 2)`
    as `[Re(field), Im(field)]`.
    """
    data = np.load(npz_path)
    if "grid_xy" not in data:
        raise KeyError(f"Expected 'grid_xy' in {npz_path}; found keys: {list(data.keys())}")

    grid_xy = torch.tensor(data["grid_xy"], dtype=torch.float32, device=device)
    num_scenarios = int(data["comm_angles"].shape[0]) if "comm_angles" in data else 1
    if scenario_idx < 0 or scenario_idx >= num_scenarios:
        raise IndexError(f"scenario_idx={scenario_idx} out of range for {num_scenarios} scenarios")

    comm_angle = float(data["comm_angles"][scenario_idx]) if "comm_angles" in data else 0.5
    sense_angle = float(data["sense_angles"][scenario_idx]) if "sense_angles" in data else 0.0
    target_range = float(data["target_ranges_m"][scenario_idx]) if "target_ranges_m" in data else 15.0
    mp_angles = data["mp_angles"][scenario_idx] if "mp_angles" in data else np.array([], dtype=np.float32)

    k = 2.0 * torch.pi / wavelength
    x = grid_xy[:, 0]
    y = grid_xy[:, 1]

    phase_los = k * (x * np.cos(comm_angle) + y * np.sin(comm_angle))
    field = 0.8 * torch.exp(-1j * phase_los)

    for idx, ang in enumerate(mp_angles, start=1):
        ang_f = float(ang)
        amp = 0.35 / np.sqrt(max(len(mp_angles), 1))
        phase_mp = k * (x * np.cos(ang_f) + y * np.sin(ang_f)) + 0.35 * idx
        field = field + amp * torch.exp(-1j * phase_mp)

    phase_sense = k * (x * np.cos(sense_angle) + y * np.sin(sense_angle)) + (2.0 * k * target_range)
    field = field + 0.2 * torch.exp(-1j * phase_sense)

    target_ri = torch.stack([field.real, field.imag], dim=-1)  # (G, 2)

    max_abs_coord = float(torch.max(torch.abs(grid_xy)).item())
    half_span = max_abs_coord if max_abs_coord > 0.0 else 0.02

    meta = {
        "keys": list(data.keys()),
        "num_scenarios": num_scenarios,
        "comm_angle": comm_angle,
        "sense_angle": sense_angle,
        "target_range_m": target_range,
        "num_multipath": int(len(mp_angles)),
    }
    return grid_xy, target_ri, half_span, meta


def compute_metrics(pred_full: torch.Tensor, target_ri: torch.Tensor) -> tuple[float, float]:
    mse = torch.mean((pred_full - target_ri) ** 2).item()
    denom = torch.sum(target_ri ** 2).item() + 1e-12
    nmse = (torch.sum((pred_full - target_ri) ** 2).item()) / denom
    return mse, nmse


def nearest_neighbor_reconstruct(
    grid_xy: torch.Tensor,
    obs_idx: torch.Tensor,
    y_obs: torch.Tensor,
) -> tuple[torch.Tensor, float, float, float]:
    """
    Baseline: assigns each grid point the `[Re(h), Im(h)]` value of its nearest
    observed antenna position in 2D Euclidean space.
    """
    if device_is_cuda := grid_xy.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    obs_xy = grid_xy[obs_idx]  # (M, 2)
    # Pairwise distance from all grid points (G, 1, 2) to observed points (1, M, 2)
    dists_sq = torch.sum((grid_xy[:, None, :] - obs_xy[None, :, :]) ** 2, dim=-1)  # (G, M)
    nearest_obs = torch.argmin(dists_sq, dim=-1)  # (G,)
    pred_full = y_obs[nearest_obs]  # (G, 2)

    if device_is_cuda:
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return pred_full, elapsed_ms


class SpatialFieldMLP(nn.Module):
    """Maps normalized 2D coordinates (x_norm, y_norm) -> predicted (Re[h], Im[h])."""

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, coords_norm: torch.Tensor) -> torch.Tensor:
        return self.net(coords_norm)


def mlp_reconstruct(
    grid_xy: torch.Tensor,
    obs_idx: torch.Tensor,
    y_obs: torch.Tensor,
    half_span: float,
    device: torch.device,
    epochs: int = 250,
    lr: float = 3e-3,
) -> tuple[torch.Tensor, float]:
    """Trains SpatialFieldMLP on sparse observed points and predicts the full grid."""
    coords_norm = grid_xy / half_span
    x_obs = coords_norm[obs_idx]

    model = SpatialFieldMLP(hidden_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    model.train()
    for _ in range(epochs):
        pred_obs = model(x_obs)
        loss = loss_fn(pred_obs, y_obs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        pred_full = model(coords_norm)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return pred_full, elapsed_ms


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare nearest-neighbor baseline vs. SpatialFieldMLP on sparse grid samples."
    )
    parser.add_argument(
        "--npz",
        type=str,
        default="outputs/multipath_ma_isac_grid.npz",
        help="Path to .npz file created by ma-isac-sim-data",
    )
    parser.add_argument("--scenario", type=int, default=0, help="Scenario index inside the .npz file")
    parser.add_argument("--wavelength", type=float, default=0.01, help="Carrier wavelength in meters")
    parser.add_argument("--epochs", type=int, default=250, help="MLP training epochs per sampling ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    # Passing an empty list prevents parsing interactive notebook flags
    args = parser.parse_args([])

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    grid_xy, target_ri, half_span, meta = load_scenario_spatial_field(
        npz_path=args.npz,
        scenario_idx=args.scenario,
        wavelength=args.wavelength,
        device=device,
    )

    ratios = [0.10, 0.25, 0.50, 1.00]
    num_grid = grid_xy.shape[0]

    print(f"Dataset: {args.npz} | Scenario: {args.scenario}/{meta['num_scenarios'] - 1} | Device: {device}")
    print(
        f"Grid points: {num_grid} | comm_angle={meta['comm_angle']:.2f} rad | "
        f"sense_angle={meta['sense_angle']:.2f} rad | multipath={meta['num_multipath']}"
    )
    print(
        "Ratio | Obs | NN MSE   | NN NMSE  | NN (ms) | MLP MSE  | MLP NMSE | MLP (ms)"
    )
    print("-" * 82)

    for r in ratios:
        num_obs = max(4, int(round(r * num_grid)))
        perm = torch.randperm(num_grid, device=device)
        obs_idx = perm[:num_obs]
        y_obs = target_ri[obs_idx]

        nn_pred, nn_ms = nearest_neighbor_reconstruct(grid_xy=grid_xy, obs_idx=obs_idx, y_obs=y_obs)
        nn_mse, nn_nmse = compute_metrics(nn_pred, target_ri)

        mlp_pred, mlp_ms = mlp_reconstruct(
            grid_xy=grid_xy,
            obs_idx=obs_idx,
            y_obs=y_obs,
            half_span=half_span,
            device=device,
            epochs=args.epochs,
        )
        mlp_mse, mlp_nmse = compute_metrics(mlp_pred, target_ri)

        print(
            f"{r * 100:4.0f}% | {num_obs:3d} | {nn_mse:8.5f} | {nn_nmse:8.4f} | {nn_ms:7.2f} | "
            f"{mlp_mse:8.5f} | {mlp_nmse:8.4f} | {mlp_ms:8.1f}"
        )


if __name__ == "__main__":
    main()

# Table 2-code
import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None: 
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_dataset_if_missing(npz_path: str, device: torch.device) -> None:
    """Generates the dataset if it does not exist on disk."""
    if os.path.exists(npz_path):
        return

    print(f"{npz_path} not found. Generating a synthetic dataset...")
    os.makedirs(os.path.dirname(npz_path) if os.path.dirname(npz_path) else ".", exist_ok=True)
    
    num_scenarios = 200
    grid_side = 16
    n_ant = 4
    num_layouts = 64
    num_multipath = 4
    aperture_m = 0.04
    wavelength = 0.01
    alpha = 0.5
    
    coords_1d = torch.linspace(-aperture_m / 2.0, aperture_m / 2.0, grid_side, device=device)
    gx, gy = torch.meshgrid(coords_1d, coords_1d, indexing="ij")
    grid_xy = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    num_grid = grid_xy.shape[0]

    comm_angles = torch.rand(num_scenarios, device=device) * 2.0 * torch.pi - torch.pi
    sense_angles = torch.rand(num_scenarios, device=device) * 2.0 * torch.pi - torch.pi
    target_ranges_m = 5.0 + 45.0 * torch.rand(num_scenarios, device=device)

    layout_indices = torch.randint(0, num_grid, (num_scenarios, num_layouts, n_ant), device=device)
    layouts_xy = grid_xy[layout_indices]

    mp_angles = torch.rand(num_scenarios, num_multipath, device=device) * 2.0 * torch.pi - torch.pi
    mp_amp = 0.35 * torch.rand(num_scenarios, num_multipath, device=device) / np.sqrt(max(num_multipath, 1))
    mp_phase_offset = torch.rand(num_scenarios, num_multipath, device=device) * 2.0 * torch.pi
    mp_complex_gain = mp_amp * torch.exp(1j * mp_phase_offset)

    k = 2.0 * torch.pi / wavelength
    los_ux = torch.cos(comm_angles)[:, None, None]
    los_uy = torch.sin(comm_angles)[:, None, None]
    a_los = torch.exp(-1j * k * (layouts_xy[..., 0] * los_ux + layouts_xy[..., 1] * los_uy))

    mp_ux = torch.cos(mp_angles)[:, :, None, None]
    mp_uy = torch.sin(mp_angles)[:, :, None, None]
    a_mp = torch.exp(-1j * k * (layouts_xy[:, None, ..., 0] * mp_ux + layouts_xy[:, None, ..., 1] * mp_uy))

    los_weight = 0.8
    h_comm = los_weight * a_los + torch.einsum("sp,spcn->scn", mp_complex_gain, a_mp)
    norm_factor_comm = (los_weight + mp_amp.sum(dim=-1)) ** 2 * (n_ant ** 2)
    comm_gain = (torch.abs(h_comm.sum(dim=-1)) ** 2) / (norm_factor_comm[:, None] + 1e-8)

    round_trip_phase = 2.0 * k * target_ranges_m[:, None, None]
    rcs_gain = 0.6 + 0.4 * torch.rand(num_scenarios, device=device)
    target_echo = rcs_gain[:, None, None] * torch.exp(-1j * round_trip_phase)

    sense_ux = torch.cos(sense_angles)[:, None, None]
    sense_uy = torch.sin(sense_angles)[:, None, None]
    a_sense = torch.exp(-1j * k * (layouts_xy[..., 0] * sense_ux + layouts_xy[..., 1] * sense_uy))

    echo_mp = 0.15 * torch.einsum("sp,spcn->scn", mp_complex_gain, a_mp)
    y_sense = target_echo * a_sense + echo_mp
    norm_factor_sense = ((rcs_gain + 0.15 * mp_amp.sum(dim=-1)) ** 2) * (n_ant ** 2)
    sense_gain = (torch.abs(y_sense.sum(dim=-1)) ** 2) / (norm_factor_sense[:, None] + 1e-8)

    isac_score = alpha * comm_gain + (1.0 - alpha) * sense_gain

    dataset = {
        "grid_xy": grid_xy.detach().cpu().numpy().astype(np.float32),
        "comm_angles": comm_angles.detach().cpu().numpy().astype(np.float32),
        "sense_angles": sense_angles.detach().cpu().numpy().astype(np.float32),
        "target_ranges_m": target_ranges_m.detach().cpu().numpy().astype(np.float32),
        "mp_angles": mp_angles.detach().cpu().numpy().astype(np.float32),
        "layouts_xy": layouts_xy.detach().cpu().numpy().astype(np.float32),
        "comm_gain": comm_gain.detach().cpu().numpy().astype(np.float32),
        "sense_gain": sense_gain.detach().cpu().numpy().astype(np.float32),
        "isac_score": isac_score.detach().cpu().numpy().astype(np.float32),
    }
    np.savez_compressed(npz_path, **dataset)
    print(f"Successfully generated and saved dataset to {npz_path}")


def load_scenario_spatial_field(
    npz_path: str,
    scenario_idx: int = 0,
    wavelength: float = 0.01,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, float, dict]:
    data = np.load(npz_path)
    if "grid_xy" not in data:
        raise KeyError(f"Expected 'grid_xy' in {npz_path}; found keys: {list(data.keys())}")

    grid_xy = torch.tensor(data["grid_xy"], dtype=torch.float32, device=device)
    num_scenarios = int(data["comm_angles"].shape[0]) if "comm_angles" in data else 1
    if scenario_idx < 0 or scenario_idx >= num_scenarios:
        raise IndexError(f"scenario_idx={scenario_idx} out of range for {num_scenarios} scenarios")

    comm_angle = float(data["comm_angles"][scenario_idx]) if "comm_angles" in data else 0.5
    sense_angle = float(data["sense_angles"][scenario_idx]) if "sense_angles" in data else 0.0
    target_range = float(data["target_ranges_m"][scenario_idx]) if "target_ranges_m" in data else 15.0
    mp_angles = data["mp_angles"][scenario_idx] if "mp_angles" in data else np.array([], dtype=np.float32)

    k = 2.0 * torch.pi / wavelength
    x = grid_xy[:, 0]
    y = grid_xy[:, 1]

    phase_los = k * (x * np.cos(comm_angle) + y * np.sin(comm_angle))
    field = 0.8 * torch.exp(-1j * phase_los)

    for idx, ang in enumerate(mp_angles, start=1):
        ang_f = float(ang)
        amp = 0.35 / np.sqrt(max(len(mp_angles), 1))
        phase_mp = k * (x * np.cos(ang_f) + y * np.sin(ang_f)) + 0.35 * idx
        field = field + amp * torch.exp(-1j * phase_mp)

    phase_sense = k * (x * np.cos(sense_angle) + y * np.sin(sense_angle)) + (2.0 * k * target_range)
    field = field + 0.2 * torch.exp(-1j * phase_sense)

    target_ri = torch.stack([field.real, field.imag], dim=-1)

    max_abs_coord = float(torch.max(torch.abs(grid_xy)).item())
    half_span = max_abs_coord if max_abs_coord > 0.0 else 0.02

    meta = {
        "keys": list(data.keys()),
        "num_scenarios": num_scenarios,
        "comm_angle": comm_angle,
        "sense_angle": sense_angle,
        "target_range_m": target_range,
        "num_multipath": int(len(mp_angles)),
    }
    return target_ri, half_span, meta


class SpatialFieldMLP(nn.Module):
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, coords_norm: torch.Tensor) -> torch.Tensor:
        return self.net(coords_norm)


def reconstruct_from_sparse_samples(
    grid_xy: torch.Tensor,
    target_ri: torch.Tensor,
    sampling_ratio: float,
    half_span: float,
    device: torch.device,
    epochs: int = 250,
    lr: float = 3e-3,
) -> tuple[float, float, float]:
    num_grid = grid_xy.shape[0]
    num_obs = max(4, int(round(sampling_ratio * num_grid)))

    perm = torch.randperm(num_grid, device=device)
    obs_idx = perm[:num_obs]

    coords_norm = grid_xy / half_span
    x_obs = coords_norm[obs_idx]
    y_obs = target_ri[obs_idx]

    model = SpatialFieldMLP(hidden_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    model.train()
    for _ in range(epochs):
        pred_obs = model(x_obs)
        loss = loss_fn(pred_obs, y_obs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        pred_full = model(coords_norm)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    mse = torch.mean((pred_full - target_ri) ** 2).item()
    denom = torch.sum(target_ri ** 2).item() + 1e-12
    nmse = (torch.sum((pred_full - target_ri) ** 2).item()) / denom
    return mse, nmse, elapsed_ms


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reconstruct full-grid spatial channel from sparse samples using a .npz dataset."
    )
    parser.add_argument(
        "--npz",
        type=str,
        default="outputs/multipath_ma_isac_grid.npz",
        help="Path to .npz file created by ma-isac-sim-data",
    )
    parser.add_argument("--scenario", type=int, default=0, help="Scenario index inside the .npz file")
    parser.add_argument("--wavelength", type=float, default=0.01, help="Carrier wavelength in meters")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args([])

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Safeguard: generate the target file dynamically if it doesn't exist
    generate_dataset_if_missing(args.npz, device)

    data = np.load(args.npz)
    grid_xy = torch.tensor(data["grid_xy"], dtype=torch.float32, device=device)
    target_ri, half_span, meta = load_scenario_spatial_field(
        npz_path=args.npz,
        scenario_idx=args.scenario,
        wavelength=args.wavelength,
        device=device,
    )

    ratios = [0.10, 0.25, 0.50, 1.00]
    print(f"Dataset: {args.npz} | Scenario: {args.scenario}/{meta['num_scenarios'] - 1} | Device: {device}")
    print(
        f"Grid points: {grid_xy.shape[0]} | comm_angle={meta['comm_angle']:.2f} rad | "
        f"sense_angle={meta['sense_angle']:.2f} rad | multipath={meta['num_multipath']}"
    )
    print("Sampling Ratio | Observed Pts | Full-Grid MSE | Full-Grid NMSE | Time (ms)")
    print("-" * 74)

    for r in ratios:
        obs_pts = max(4, int(round(r * grid_xy.shape[0])))
        mse, nmse, ms = reconstruct_from_sparse_samples(
            grid_xy=grid_xy,
            target_ri=target_ri,
            sampling_ratio=r,
            half_span=half_span,
            device=device,
        )
        print(f"{r * 100:13.0f}% | {obs_pts:12d} | {mse:13.6f} | {nmse:14.4f} | {ms:9.2f}")


if __name__ == "__main__":
    main()
