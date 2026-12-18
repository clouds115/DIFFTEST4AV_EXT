"""
CL_DIFFTEST4AV Phase 2: Closed-Loop Camera Frame Warping & Divergence Evaluation
Generates synthesized closed-loop camera views at t + k (k = 0, 5, 10, 15 frames)
comparing:
  1. Recorded Open-Loop Camera Frame (Human Trajectory)
  2. Consensus (AV1..AV4 Median) Closed-Loop Warped Camera Frame
  3. SUT (2023_06 / AV5) Closed-Loop Warped Camera Frame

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

from data_loader import DataLoader
from telemetry_loader import fetch_remote_video_frames
from frame_warper import warp_camera_frame, annotate_warped_frame

CASE_STUDIES = [
    {
        "video": "video_0284_15",
        "start_frame": 190,
        "slug": "1_video_0284_frame190_to_205_sut_regression",
        "title": "True SUT Regression (video_0284_15, Frames 190 -> 205)",
    },
    {
        "video": "video_0320_15",
        "start_frame": 404,
        "slug": "2_video_0320_frame404_to_419_majority_failure_vs_sut",
        "title": "Nighttime Highway Curve: SUT Follows Curve While Consensus Drifts Off-Lane (video_0320_15, Frames 404 -> 419)",
    },
    {
        "video": "video_0284_15",
        "start_frame": 267,
        "slug": "3_video_0284_frame267_to_282_stationary_zero_warp",
        "title": "Stationary Red-Light Stop: Zero Closed-Loop Divergence (video_0284_15, Frames 267 -> 282)",
    },
    {
        "video": "video_0869_15",
        "start_frame": 222,
        "slug": "4_video_0869_frame222_to_237_micro_jitter_stability",
        "title": "Highway Micro-Jitter: Closed-Loop Camera Remains Stable (video_0869_15, Frames 222 -> 237)",
    },
]


def make_three_way_panel(
    open_loop_img: np.ndarray,
    consensus_img: np.ndarray,
    sut_img: np.ndarray,
    header_title: str,
) -> np.ndarray:
    """
    Stitches 3 frames horizontally (Open-Loop Human vs. Consensus Closed-Loop vs. SUT Closed-Loop)
    at 50% scale (964x604 each -> 2916x684 total) for crisp presentation viewing.
    """
    scale = 0.5
    h, w = open_loop_img.shape[:2]
    sw, sh = int(w * scale), int(h * scale)

    img1 = cv2.resize(open_loop_img, (sw, sh), interpolation=cv2.INTER_AREA)
    img2 = cv2.resize(consensus_img, (sw, sh), interpolation=cv2.INTER_AREA)
    img3 = cv2.resize(sut_img, (sw, sh), interpolation=cv2.INTER_AREA)

    banner_h = 70
    sep = 8
    total_w = sw * 3 + sep * 2
    panel = np.zeros((sh + banner_h, total_w, 3), dtype=np.uint8)
    panel[:banner_h, :] = (28, 28, 35)
    panel[banner_h:, :sw] = img1
    panel[banner_h:, sw : sw + sep] = (200, 200, 200)
    panel[banner_h:, sw + sep : sw * 2 + sep] = img2
    panel[banner_h:, sw * 2 + sep : sw * 2 + sep * 2] = (200, 200, 200)
    panel[banner_h:, sw * 2 + sep * 2 :] = img3

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(panel, header_title, (30, 46), font, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return panel


def make_progression_grid(rows: list[np.ndarray]) -> np.ndarray:
    """
    Stacks multi-step 3-way panels vertically (k = 5, 10, 15 frames) into a single
    closed-loop rollout timeline figure.
    """
    sep_h = 8
    w = rows[0].shape[1]
    sep_bar = np.full((sep_h, w, 3), 180, dtype=np.uint8)
    blocks = []
    for idx, r in enumerate(rows):
        if idx > 0:
            blocks.append(sep_bar)
        blocks.append(r)
    return np.concatenate(blocks, axis=0)


def main():
    out_dir = os.path.join(current_dir, "phase2_results", "1_closed_loop_warped_frames")
    os.makedirs(out_dir, exist_ok=True)

    loaded_videos = {}
    steps = [5, 10, 15]

    for case in CASE_STUDIES:
        video = case["video"]
        start_f = case["start_frame"]
        slug = case["slug"]

        if video not in loaded_videos:
            dl = DataLoader(filename=video, bypass_checks=True)
            dl.load_data(terminal_print=False)
            dl.load_trajectory_data()
            loaded_videos[video] = dl
        dl = loaded_videos[video]

        needed_fids = [start_f + k for k in steps]
        print(f"Fetching target frames {needed_fids} for {video}...")
        raw_frames = fetch_remote_video_frames(
            video,
            needed_fids,
            steering_cache_dir=dl.cache_dir,
            telemetry_cache_dir=os.path.join(os.path.dirname(dl.cache_dir), "cache_telemetry"),
            frame_cache_dir=os.path.join(os.path.dirname(dl.cache_dir), "cache_frames"),
        )

        progression_rows = []
        for k in steps:
            target_f = start_f + k
            raw_img = raw_frames[target_f]
            speed_mps = float(dl.telemetry["frame_speeds"][target_f])

            # 1. Open-Loop (Human Ground-Truth Camera)
            ol_annot = annotate_warped_frame(
                raw_img,
                title="1. Open-Loop Recorded Camera (Human Path)",
                delta_y_m=0.0,
                delta_yaw_deg=0.0,
                speed_mps=speed_mps,
                frame_id=target_f,
                lookahead_k=k,
                accent_color=(200, 220, 255),
            )

            # 2. Consensus (Median of AV1..AV4) Closed-Loop Warped Camera vs Human
            cons_dy = float(np.nanmedian(dl.pose_divergence_human["delta_y"][:4, start_f, k]))
            cons_dyaw = float(np.nanmedian(dl.pose_divergence_human["delta_yaw"][:4, start_f, k]))
            cons_warped = warp_camera_frame(raw_img, delta_y_m=cons_dy, delta_yaw_rad=cons_dyaw)
            cons_annot = annotate_warped_frame(
                cons_warped,
                title="2. Consensus (AV1-AV4) Closed-Loop Camera",
                delta_y_m=cons_dy,
                delta_yaw_deg=float(np.degrees(cons_dyaw)),
                speed_mps=speed_mps,
                frame_id=target_f,
                lookahead_k=k,
                accent_color=(140, 255, 170),
            )

            # 3. SUT (2023_06 / AV5) Closed-Loop Warped Camera vs Human
            sut_dy = float(dl.pose_divergence_human["delta_y"][4, start_f, k])
            sut_dyaw = float(dl.pose_divergence_human["delta_yaw"][4, start_f, k])
            sut_warped = warp_camera_frame(raw_img, delta_y_m=sut_dy, delta_yaw_rad=sut_dyaw)
            sut_annot = annotate_warped_frame(
                sut_warped,
                title="3. SUT (2023_06) Closed-Loop Camera",
                delta_y_m=sut_dy,
                delta_yaw_deg=float(np.degrees(sut_dyaw)),
                speed_mps=speed_mps,
                frame_id=target_f,
                lookahead_k=k,
                accent_color=(110, 130, 255),
            )

            if k == 15:
                # Save full-res +1.0s comparison panel and individual warped frames
                cv2.imwrite(os.path.join(out_dir, f"{slug}_k15_sut_warped.png"), sut_annot)
                cv2.imwrite(os.path.join(out_dir, f"{slug}_k15_consensus_warped.png"), cons_annot)

            row_panel = make_three_way_panel(
                ol_annot,
                cons_annot,
                sut_annot,
                header_title=f"{case['title']}  -  Step +{k} Frames (+{k/15.0:.2f}s)",
            )
            progression_rows.append(row_panel)
            if k == 15:
                cv2.imwrite(os.path.join(out_dir, f"{slug}_k15_three_way.png"), row_panel)

        grid_img = make_progression_grid(progression_rows)
        cv2.imwrite(os.path.join(out_dir, f"{slug}_rollout_progression.png"), grid_img)
        print(f"Saved rollout progression for {slug}")

    print(f"\nAll Phase 2 closed-loop visualizations saved to: {out_dir}")


if __name__ == "__main__":
    main()
