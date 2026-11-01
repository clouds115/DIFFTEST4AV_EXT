"""
Test suite for Phase 2: Closed-Loop Camera Frame Warping (Inverse Perspective Mapping)
Developed for the DIFFTEST4AV extension prototype deliverable for the LESS Lab at UVA in 2026
Developed by Claudio Vincenzo Catalano Leiva.
"""

import os
import sys
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
process_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "3_Process"))
sys.path.append(process_dir)

from data_loader import DataLoader
from frame_warper import (
    compute_warp_maps,
    warp_camera_frame,
)


def test_identity_warp():
    rng = np.random.default_rng(42)
    dummy_img = rng.integers(0, 256, size=(1208, 1928, 3), dtype=np.uint8)
    warped = warp_camera_frame(dummy_img, delta_y_m=0.0, delta_yaw_rad=0.0)
    assert np.array_equal(dummy_img, warped), "Identity warp must match input bit-for-bit!"
    print("[PASS] test_identity_warp: 0.0 m / 0.0 rad preserves image bit-for-bit.")


def test_yaw_and_lateral_warp_geometry():
    w, h = 1928, 1208
    cy = (h / 2.0) - 28.0 * (h / 874.0)

    # 1. Pure lateral shift (+1.0 m left, 0.0 rad yaw)
    map_u_lat, map_v_lat = compute_warp_maps(w, h, delta_y_m=1.0, delta_yaw_rad=0.0)
    u_grid = np.arange(w, dtype=np.float32)[np.newaxis, :]
    du_lat = map_u_lat - u_grid

    sky_rows = int(cy) - 5
    assert np.allclose(du_lat[:sky_rows, :], 0.0), "Sky rows above horizon must have 0 lateral parallax!"
    assert du_lat[h - 10, 0] < du_lat[sky_rows + 50, 0] < 0.0, (
        "Ground sampling shift must increase monotonically in magnitude from horizon to bottom hood!"
    )

    # 2. Pure yaw rotation (0.0 m lateral, +5.0 deg left yaw)
    yaw_rad = np.radians(5.0)
    map_u_yaw, _ = compute_warp_maps(w, h, delta_y_m=0.0, delta_yaw_rad=yaw_rad)
    du_yaw = map_u_yaw - u_grid
    expected_shift = -910.0 * (w / 1164.0) * np.tan(yaw_rad)
    assert np.allclose(du_yaw, expected_shift, atol=1e-3), (
        f"Pure yaw shift mismatch: got {du_yaw[0,0]}, expected {expected_shift}"
    )
    print(
        f"[PASS] test_yaw_and_lateral_warp_geometry: sky parallax = 0.0 px, "
        f"near-hood shift (+1m) = {du_lat[h-200, 0]:.1f} px, "
        f"yaw shift (+5 deg) = {du_yaw[0, 0]:.1f} px."
    )


def test_stationary_vs_moving_closed_loop_divergence():
    dl_284 = DataLoader("video_0284_15", bypass_checks=True)
    dl_284.load_data(terminal_print=False)
    dl_284.load_trajectory_data()

    # Stationary frame 267 (v = 0.0 m/s): must have zero pose divergence at all steps k=1..15
    stat_dy = dl_284.pose_divergence_consensus["delta_y"][4, 267, :]
    stat_dyaw = dl_284.pose_divergence_consensus["delta_yaw"][4, 267, :]
    assert np.allclose(stat_dy, 0.0) and np.allclose(stat_dyaw, 0.0), (
        "Stationary frame must have zero closed-loop pose divergence!"
    )
    print("[PASS] test_stationary_frame_267: delta_y = 0.000 m, delta_yaw = 0.00 deg across all 15 steps.")

    # Urban curve frame 190 (v = 9.11 m/s)
    print("\n--- Closed-Loop Pose Divergence on video_0284_15 (Start Frame 190, SUT = 2023_06) ---")
    for k in [0, 5, 10, 15]:
        dy_c = dl_284.pose_divergence_consensus["delta_y"][4, 190, k]
        dyaw_c = np.degrees(dl_284.pose_divergence_consensus["delta_yaw"][4, 190, k])
        dy_h = dl_284.pose_divergence_human["delta_y"][4, 190, k]
        dyaw_h = np.degrees(dl_284.pose_divergence_human["delta_yaw"][4, 190, k])
        print(
            f"  Step k={k:2d} (+{k/15.0:.2f}s): "
            f"vs Consensus: dY={dy_c:+.3f} m, dYaw={dyaw_c:+.2f} deg  |  "
            f"vs Human: dY={dy_h:+.3f} m, dYaw={dyaw_h:+.2f} deg"
        )

    # Highway divergence frame 404 on video_0320_15 (v = 22.94 m/s)
    dl_320 = DataLoader("video_0320_15", bypass_checks=True)
    dl_320.load_data(terminal_print=False)
    dl_320.load_trajectory_data()
    print("\n--- Closed-Loop Pose Divergence on video_0320_15 (Start Frame 404, SUT = 2023_06) ---")
    for k in [0, 5, 10, 15]:
        dy_c = dl_320.pose_divergence_consensus["delta_y"][4, 404, k]
        dyaw_c = np.degrees(dl_320.pose_divergence_consensus["delta_yaw"][4, 404, k])
        dy_h = dl_320.pose_divergence_human["delta_y"][4, 404, k]
        dyaw_h = np.degrees(dl_320.pose_divergence_human["delta_yaw"][4, 404, k])
        print(
            f"  Step k={k:2d} (+{k/15.0:.2f}s): "
            f"vs Consensus: dY={dy_c:+.3f} m, dYaw={dyaw_c:+.2f} deg  |  "
            f"vs Human: dY={dy_h:+.3f} m, dYaw={dyaw_h:+.2f} deg"
        )


if __name__ == "__main__":
    test_identity_warp()
    test_yaw_and_lateral_warp_geometry()
    test_stationary_vs_moving_closed_loop_divergence()
