"""
CL_DIFFTEST4AV Phase 2 Extension: Closed-Loop Camera Frame Warping
Synthesizes closed-loop camera frames I_{t+k} by applying Inverse Perspective Mapping (IPM)
and yaw rotation based on the physical bicycle trajectory divergence (delta_y, delta_yaw)
computed in Phase 1.

Developed for the DIFFTEST4AV extension prototype deliverable for the LESS Lab at UVA in 2026
Developed by Claudio Vincenzo Catalano Leiva.
"""

import cv2
import numpy as np
from trajectory import rollout_window_trajectories


def compute_relative_pose_divergence(
    system_trajectories: dict,
    reference_trajectories: dict = None,
) -> dict:
    """
    Computes the relative pose divergence (delta_x, delta_y, delta_yaw) at every
    frame t and lookahead step k (0 .. window_frames) for each system relative to a
    reference trajectory.
    """
    sys_x = system_trajectories["x"]
    sys_y = system_trajectories["y"]
    sys_yaw = system_trajectories["yaw"]

    if reference_trajectories is None:
        ref_x = np.nanmedian(sys_x, axis=0, keepdims=True)
        ref_y = np.nanmedian(sys_y, axis=0, keepdims=True)
        ref_yaw = np.nanmedian(sys_yaw, axis=0, keepdims=True)
    else:
        ref_x = reference_trajectories["x"]
        ref_y = reference_trajectories["y"]
        ref_yaw = reference_trajectories["yaw"]
        if ref_x.ndim == 2:
            ref_x = ref_x[np.newaxis, :, :]
            ref_y = ref_y[np.newaxis, :, :]
            ref_yaw = ref_yaw[np.newaxis, :, :]

    return {
        "delta_x": sys_x - ref_x,
        "delta_y": sys_y - ref_y,
        "delta_yaw": sys_yaw - ref_yaw,
    }


def rollout_human_reference_trajectory(
    human_steers_deg: np.ndarray,
    speeds_mps: np.ndarray,
    dt: float = 1.0 / 15.0,
    window_frames: int = 15,
) -> dict:
    """
    Rolls out the human CAN steering angle ground-truth over `window_frames` steps
    using the same kinematic bicycle model as the OpenPilot systems.
    """
    human_2d = np.asarray(human_steers_deg, dtype=np.float64)[np.newaxis, :]
    return rollout_window_trajectories(
        human_2d, speeds_mps, dt=dt, window_frames=window_frames
    )


def compute_warp_maps(
    img_width: int,
    img_height: int,
    delta_y_m: float,
    delta_yaw_rad: float,
    cam_height_m: float = 1.22,
    focal_native: float = 910.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes the OpenCV `cv2.remap` source coordinate arrays (map_u, map_v) for a
    given lateral displacement `delta_y_m` (meters, + left) and heading change
    `delta_yaw_rad` (radians, + CCW/left).

    Mathematical Derivation:
      A road point at original lateral coordinate Y_src lies at Y' = Y_src - delta_y_m
      in the shifted ego frame, projecting to target pixel:
          u' = u_src + f_x * tan(delta_yaw_rad) + f_x * (delta_y_m / Z(v'))
      Solving for the source pixel `u_src` sampled by `cv2.remap` at target pixel `(u', v')`:
          u_src(u', v') = u' - f_x * tan(delta_yaw_rad) - f_x * (delta_y_m / Z(v'))
      where 1 / Z(v') = max(0, v' - c_y) / (f_y * cam_height_m) with a smooth transition
      across the road horizon `c_y`.
    """
    fx = focal_native * (img_width / 1164.0)
    fy = focal_native * (img_height / 874.0)
    # True road horizon vanishing point in comma2k19 (1928x1208) is slightly above center (~565 px)
    cy = (img_height / 2.0) - 28.0 * (img_height / 874.0)

    u_grid, v_grid = np.meshgrid(
        np.arange(img_width, dtype=np.float32),
        np.arange(img_height, dtype=np.float32),
    )

    # Smooth ramp below the horizon to avoid a sharp geometric kink at v = cy,
    # while remaining exactly 0 well above the horizon.
    dv = v_grid - cy
    v_below_horizon = np.where(
        dv <= 0.0,
        0.0,
        (dv * dv) / (dv + 35.0),
    ).astype(np.float32)

    yaw_shift_px = float(-fx * np.tan(delta_yaw_rad))
    lat_shift_px = float(-delta_y_m * (fx / (fy * cam_height_m))) * v_below_horizon

    map_u = (u_grid + yaw_shift_px + lat_shift_px).astype(np.float32)
    map_v = v_grid.astype(np.float32)
    return map_u, map_v


def warp_camera_frame(
    img: np.ndarray,
    delta_y_m: float,
    delta_yaw_rad: float,
    cam_height_m: float = 1.22,
    focal_native: float = 910.0,
    keep_hood: bool = True,
    border_mode: int = cv2.BORDER_CONSTANT,
) -> np.ndarray:
    """
    Synthesizes the closed-loop camera frame given a recorded frame `img` and the
    relative vehicle pose offset (`delta_y_m`, `delta_yaw_rad`).

    If `keep_hood=True`, preserves the ego vehicle's hood/dashboard at the bottom of the
    camera view (which moves with the ego vehicle rather than with the road surface).
    """
    if abs(delta_y_m) < 1e-7 and abs(delta_yaw_rad) < 1e-7:
        return img.copy()

    h, w = img.shape[:2]
    map_u, map_v = compute_warp_maps(
        img_width=w,
        img_height=h,
        delta_y_m=delta_y_m,
        delta_yaw_rad=delta_yaw_rad,
        cam_height_m=cam_height_m,
        focal_native=focal_native,
    )

    warped = cv2.remap(
        img,
        map_u,
        map_v,
        interpolation=cv2.INTER_LINEAR,
        borderMode=border_mode,
        borderValue=(0, 0, 0),
    )

    if keep_hood:
        hood_start_y = int(round(0.84 * h))
        hood_full_y = int(round(0.88 * h))
        alpha = np.zeros((h, 1, 1), dtype=np.float32)
        ramp_len = max(1, hood_full_y - hood_start_y)
        alpha[hood_start_y:hood_full_y, 0, 0] = np.linspace(0.0, 1.0, ramp_len, dtype=np.float32)
        alpha[hood_full_y:, 0, 0] = 1.0
        warped = (warped.astype(np.float32) * (1.0 - alpha) + img.astype(np.float32) * alpha).astype(
            np.uint8
        )

    return warped


def annotate_warped_frame(
    img: np.ndarray,
    title: str,
    delta_y_m: float,
    delta_yaw_deg: float,
    speed_mps: float,
    frame_id: int,
    lookahead_k: int,
    accent_color: tuple = (140, 255, 190),
) -> np.ndarray:
    """
    Draws a clean lane-center crosshair and closed-loop state HUD on a warped frame.
    """
    out = img.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Draw ego camera center reference line on the road
    cx = w // 2
    cy = int((h / 2.0) - 28.0 * (h / 874.0))
    hood_y = int(0.84 * h)
    cv2.line(out, (cx, cy + 50), (cx, hood_y), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, "Ego Center", (cx - 65, hood_y + 28), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    # Top HUD bar
    overlay = out.copy()
    cv2.rectangle(overlay, (25, 25), (1180, 155), (20, 20, 25), -1)
    out = cv2.addWeighted(overlay, 0.80, out, 0.20, 0)
    cv2.rectangle(out, (25, 25), (1180, 155), accent_color, 2)

    t_sec = lookahead_k / 15.0
    cv2.putText(out, title, (45, 70), font, 0.95, accent_color, 2, cv2.LINE_AA)
    sub_txt = (
        f"Frame {frame_id} (+{lookahead_k} frames / +{t_sec:.2f}s)  |  "
        f"Speed: {speed_mps*3.6:.1f} km/h  |  "
        f"dY = {delta_y_m:+.3f} m  |  dYaw = {delta_yaw_deg:+.2f} deg"
    )
    cv2.putText(out, sub_txt, (45, 125), font, 0.78, (240, 240, 240), 2, cv2.LINE_AA)
    return out
