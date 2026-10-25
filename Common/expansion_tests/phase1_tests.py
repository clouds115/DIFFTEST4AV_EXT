"""
Test suite for Phase 1: Telemetry Extraction & Kinematic Bicycle Trajectory Model
Developed for the DIFFTEST4AV extension prototype deliverable for the LESS Lab at UVA in 2026
Developed by Claudio Vincenzo Catalano Leiva.
"""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
process_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "3_Process"))
sys.path.append(process_dir)

from remotezip import RemoteZip
import pickle
import numpy as np
from telemetry_loader import (
    CHUNK_URL_TEMPLATE,
    list_segments_in_chunk,
    read_npy_from_zip,
    extract_segment_telemetry,
    match_video_to_chunk_segments,
)
from trajectory import compute_horizon_lateral_displacement, rollout_window_trajectories
from OutlierDetection import OutlierDetection

def test_inspect_first_segment(chunk_id: int = 1):
    url = CHUNK_URL_TEMPLATE.format(chunk_id)
    print(f"Connecting to remote archive on HuggingFace: {url} ...")

    with RemoteZip(url) as zip_file:
        segments = list_segments_in_chunk(zip_file)
        print(f"Found {len(segments)} segments in Chunk_{chunk_id}.zip")

        first_seg = segments[0]
        print(f"Inspecting first segment: {first_seg}")

        telemetry = extract_segment_telemetry(zip_file, first_seg, target_num_frames=901)
        print("Interpolated speeds shape:", telemetry["frame_speeds"].shape, "dt:", telemetry["dt"])


def test_cached_video_lookup():
    tel = match_video_to_chunk_segments("video_0284_15")
    print("Matched segment:", tel["segment_prefix"])
    print("Steering MAE (deg):", tel["match_mae_deg"])
    print("Speed at frame 190 (m/s):", tel["frame_speeds"][190])

def test_trajectory_on_video_0284():
    with open("./3_Process/cache/video_0284_15.pkl", "rb") as f:
        readings_deg = pickle.load(f)  # shape: (5, 901)

    tel = match_video_to_chunk_segments("video_0284_15")
    speeds = tel["frame_speeds"]
    dt = tel["dt"]

    horizon_y = compute_horizon_lateral_displacement(readings_deg, speeds, horizon_sec=1.0)
    window_traj = rollout_window_trajectories(readings_deg, speeds, dt=dt, window_frames=15)

    frame_id = 190
    print(f"\n--- Frame {frame_id} (Speed = {speeds[frame_id]:.2f} m/s) ---")
    print("Steering angles (deg):        ", np.round(readings_deg[:, frame_id], 2))
    print("1.0s Horizon Lat Disp (m):    ", np.round(horizon_y[:, frame_id], 4))
    print("15-Frame Window Lat Drift (m):", np.round(window_traj["final_y"][:, frame_id], 4))

def test_outlier_detection_comparison():
    # Add 3_Process to sys.path so we can import OutlierDetection
    with open("./3_Process/cache/video_0284_15.pkl", "rb") as f:
        readings_deg = pickle.load(f)

    tel = match_video_to_chunk_segments("video_0284_15")
    speeds = tel["frame_speeds"]
    dt = tel["dt"]

    horizon_y = compute_horizon_lateral_displacement(readings_deg, speeds, horizon_sec=1.0)
    window_y = rollout_window_trajectories(readings_deg, speeds, dt=dt, window_frames=15)["final_y"]

    versions = ["2022_04", "2022_07", "2022_11", "2023_03", "2023_06"]
    od_angle = OutlierDetection(readings_deg, versions, label="angle")
    od_horizon = OutlierDetection(horizon_y, versions, label="horizon")
    od_window = OutlierDetection(window_y, versions, label="window")

    f = 190
    print(f"\n=== OutlierDetection Comparison at Frame {f} (SUT = 2023_06) ===")
    print(f"Angle Baseline:  conf={100*od_angle.outlier_probs[f]:.2f}%, severity(gap)={od_angle.gap_arr[f]:.2f} deg")
    print(f"Mode 1 Horizon:  conf={100*od_horizon.outlier_probs[f]:.2f}%, severity(gap)={od_horizon.gap_arr[f]:.4f} m")
    print(f"Mode 2 Window:   conf={100*od_window.outlier_probs[f]:.2f}%, severity(gap)={od_window.gap_arr[f]:.4f} m")

if __name__ == "__main__":
    test_cached_video_lookup()
    test_trajectory_on_video_0284()
    test_outlier_detection_comparison()
