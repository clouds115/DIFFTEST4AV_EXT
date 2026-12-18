"""
CL_DIFFTEST4AV Phase 1 (Option 2): Trajectory Visualization & Presentation Panel Generator
Generates 3D road-projected trajectory overlays, Bird's-Eye View (BEV) insets, and
side-by-side comparison panels (Original Steering Arrows vs. Phase 1 Physical Trajectories)
on real comma2k19 camera frames.

Developed for the DIFFTEST4AV extension prototype deliverable for the LESS Lab at UVA in 2026
Developed by Claudio Vincenzo Catalano Leiva.
"""

import os
import sys
import cv2
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
common_dir = os.path.abspath(os.path.join(current_dir, "../Common"))
sys.path.append(common_dir)
sys.path.append(current_dir)

from data_loader import DataLoader, COLORS
from telemetry_loader import fetch_remote_video_frame
from visualization_functions import show_steering, show_trajectories, create_comparison_panel
from OutlierDetection import OutlierDetection

VERSIONS = ["2022_04", "2022_07", "2022_11", "2023_03", "2023_06"]

CASE_STUDIES = [
    {
        "video": "video_0284_15",
        "frame": 190,
        "slug": "1_video_0284_frame190_urban_curve",
        "title": "Urban Curve Failure (v = 32.8 km/h)",
    },
    {
        "video": "video_0284_15",
        "frame": 267,
        "slug": "2_video_0284_frame267_stationary_false_positive",
        "title": "Stationary False Positive Eliminated (v = 0.0 km/h)",
    },
    {
        "video": "video_0320_15",
        "frame": 404,
        "slug": "3_video_0320_frame404_highway_amplification",
        "title": "Highway Speed Amplification (v = 82.6 km/h)",
    },
    {
        "video": "video_0869_15",
        "frame": 222,
        "slug": "4_video_0869_frame222_micro_jitter_filtered",
        "title": "Highway Micro-Jitter Filtered by Mode 2 (v = 93.3 km/h)",
    },
    {
        "video": "video_0171_15",
        "frame": 252,
        "slug": "5_video_0171_frame252_consensus_divergence",
        "title": "Multi-System Consensus Divergence (v = 61.8 km/h)",
    },
]


def summarize_frame(od: OutlierDetection, frame_id: int, sut_idx: int = 4) -> dict:
    sut_outlier = bool(od.potential_outliers[sut_idx, frame_id])
    gap = float(od.gap_arr[frame_id]) if np.isfinite(od.gap_arr[frame_id]) else 0.0
    conf = float(od.outlier_probs[frame_id]) if np.isfinite(od.outlier_probs[frame_id]) else 0.0
    return {
        "sut_outlier": sut_outlier,
        "gap": gap,
        "conf": conf,
    }


def main():
    out_dir = os.path.join(current_dir, "phase1_results", "4_trajectory_visualizations")
    os.makedirs(out_dir, exist_ok=True)

    loaded_videos = {}

    for case in CASE_STUDIES:
        video = case["video"]
        frame_id = case["frame"]
        slug = case["slug"]

        if video not in loaded_videos:
            dl = DataLoader(filename=video, bypass_checks=True)
            dl.load_data(terminal_print=False)
            dl.load_trajectory_data()
            od_angle = OutlierDetection(dl.get_readings_by_mode("angle"), VERSIONS)
            od_horizon = OutlierDetection(dl.get_readings_by_mode("horizon"), VERSIONS)
            od_window = OutlierDetection(dl.get_readings_by_mode("window"), VERSIONS)
            loaded_videos[video] = (dl, od_angle, od_horizon, od_window)

        dl, od_angle, od_horizon, od_window = loaded_videos[video]

        print(f"Rendering {video} Frame {frame_id} ({case['title']})...")
        raw_frame = fetch_remote_video_frame(
            video,
            frame_id,
            steering_cache_dir=dl.cache_dir,
            telemetry_cache_dir=os.path.join(os.path.dirname(dl.cache_dir), "cache_telemetry"),
            frame_cache_dir=os.path.join(os.path.dirname(dl.cache_dir), "cache_frames"),
        )

        steering_angles = dl.readings[:, frame_id]
        horizon_disp = dl.readings_horizon[:, frame_id]
        window_disp = dl.readings_window[:, frame_id]
        traj_x_all = dl.window_trajectories["x"][:, frame_id, :]
        traj_y_all = dl.window_trajectories["y"][:, frame_id, :]
        speed_mps = float(dl.telemetry["frame_speeds"][frame_id])

        angle_sum = summarize_frame(od_angle, frame_id)
        horizon_sum = summarize_frame(od_horizon, frame_id)
        window_sum = summarize_frame(od_window, frame_id)

        # 1. Original Steering Overlay
        orig_img = show_steering(
            raw_frame.copy(),
            steering_angles,
            COLORS,
            labels=VERSIONS,
            CLIPPING_DEGREE=90,
            frame_id=frame_id,
        )
        cv2.imwrite(os.path.join(out_dir, f"{slug}_original.png"), orig_img)

        # 2. Phase 1 Trajectory Overlay
        traj_img = show_trajectories(
            raw_frame.copy(),
            steering_angles=steering_angles,
            traj_x_all=traj_x_all,
            traj_y_all=traj_y_all,
            horizon_disp=horizon_disp,
            window_disp=window_disp,
            speed_mps=speed_mps,
            colors=COLORS,
            labels=VERSIONS,
            frame_id=frame_id,
            horizon_summary=horizon_sum,
            window_summary=window_sum,
        )
        cv2.imwrite(os.path.join(out_dir, f"{slug}_trajectory.png"), traj_img)

        # 3. Side-by-Side Presentation Panel
        panel_img = create_comparison_panel(
            raw_frame=raw_frame,
            steering_angles=steering_angles,
            traj_x_all=traj_x_all,
            traj_y_all=traj_y_all,
            horizon_disp=horizon_disp,
            window_disp=window_disp,
            speed_mps=speed_mps,
            colors=COLORS,
            labels=VERSIONS,
            frame_id=frame_id,
            video_name=video,
            angle_summary=angle_sum,
            horizon_summary=horizon_sum,
            window_summary=window_sum,
        )
        cv2.imwrite(os.path.join(out_dir, f"{slug}_comparison.png"), panel_img)

    print(f"All visualizations saved to: {out_dir}")


if __name__ == "__main__":
    main()
