"""
CL_DIFFTEST4AV Phase 1 Extension: Kinematic Bicycle Trajectory Model
Converts steering wheel angles (degrees) and vehicle speeds (m/s) into:
  1. Single-frame lookahead lateral displacements (Mode 1: Horizon)
  2. Multi-frame rolling trajectories (x, y, yaw) (Mode 2: Window / Phase 2 Warper Pose)
Developed for the DIFFTEST4AV extension prototype deliverable for the LESS Lab at UVA in 2026
Developed by Claudio Vincenzo Catalano Leiva.
"""

import numpy as np
DEFAULT_WHEELBASE = 2.70   # meters (Honda Civic / Acura ILX in comma2k19)
DEFAULT_STEER_RATIO = 15.0 # steering wheel angle to road wheel angle ratio (from bridge_video.py)
DEFAULT_SPEED_MPS = 50.0 / 3.6  # 13.89 m/s fallback for datasets without CAN speed

def steering_deg_to_tire_radians(steering_deg: np.ndarray, steer_ratio: float = DEFAULT_STEER_RATIO) -> np.ndarray:
    """
    Converts the steering wheel angle in degrees to the road wheel angle in radians.
    """
    return np.deg2rad(steering_deg / steer_ratio)

def compute_horizon_lateral_displacement(
    readings_deg: np.ndarray,
    frame_speeds: np.ndarray,
    horizon_sec: float = 1.0,
    wheelbase: float = DEFAULT_WHEELBASE,
    steer_ratio: float = DEFAULT_STEER_RATIO,
) -> np.ndarray:
    """
    Mode 1: Single-Frame lookahead horizon, where we will compute the lateral displacement
    y (in meters) after `horizon_sec` seconds if each system holds its steering angle and current
    speed constant.

    Args:
        readings_deg: 2D array of shape (num_systems, num_frames) in degrees
        frame_speeds: 1D array of shape (num_frames,) in m/s
        horizon_sec: Lookahead time tau_H in seconds with a default of 1.0s.

    Returns:
        last_disp: 2D array of shape (num_systems, num_frames) in meters
    """
    delta = steering_deg_to_tire_radians(readings_deg, steer_ratio = steer_ratio)
    # This will broadcast frame_speeds to (1, num_frames) so it multiplies cleanly with (num_systems, num_frames)
    v = np.asarray(frame_speeds)[np.newaxis, :]

    # We also get the curvature kappa which is tan(delta) / L
    kappa = np.tan(delta) / wheelbase
    # We get the arc length s = v * tau_H
    s = v * horizon_sec

    # Exact circular arc lateral displacement, with Taylor fallback for straight driving (|kappa| <= 1e-6)
    safe_kappa = np.where(np.abs(kappa) > 1e-6, kappa, 1.0)
    lat_disp = np.where(
        np.abs(kappa) > 1e-6,
        (1.0 - np.cos(safe_kappa * s)) / safe_kappa,
        0.5 * kappa * (s ** 2),
    )
    return lat_disp

def rollout_window_trajectories(
    readings_deg: np.ndarray,
    frame_speeds: np.ndarray,
    dt: float = 1.0 / 15.0,
    window_frames: int = 15,
    wheelbase: float = DEFAULT_WHEELBASE,
    steer_ratio: float = DEFAULT_STEER_RATIO,
) -> np.ndarray:
    """
    Mode 2 (Multi-Frame Rolling Window Integration):
    For every starting frame t, integrates the kinematic bicycle model forward
    for `window_frames` steps using the actual sequence of steering commands and speeds.
    Returns a dictionary containing:
        'x':         (num_systems, num_frames, window_frames + 1) longitudinal positions (m)
        'y':         (num_systems, num_frames, window_frames + 1) lateral positions (m)
        'yaw':       (num_systems, num_frames, window_frames + 1) heading angles (rad)
        'final_y':   (num_systems, num_frames) lateral position at the end of the window (m)
    """
    num_systems, num_frames = readings_deg.shape
    delta =  steering_deg_to_tire_radians(readings_deg, steer_ratio = steer_ratio)
    v = np.asarray(frame_speeds)

    x_trajectory = np.zeros((num_systems, num_frames, window_frames + 1), dtype = np.float64)
    y_trajectory = np.zeros((num_systems, num_frames, window_frames + 1), dtype = np.float64)
    yaw_trajectory = np.zeros((num_systems, num_frames, window_frames + 1), dtype = np.float64)

    for step in range(window_frames):
        # We will shift index by `step` clamping at the last frame so the array shapes stay
        index = np.minimum(np.arange(num_frames) + step, num_frames - 1)
        v_step = v[index][np.newaxis, :] # So shape will be (1, num_frames)
        delta_step = delta[:, index] # So shape will be (num_systems, num_frames)

        curvature_x = x_trajectory[:, :, step]
        curvature_y = y_trajectory[:, :, step]
        curvature_yaw = yaw_trajectory[:, :, step]

        x_trajectory[:, :, step + 1] = curvature_x + v_step * np.cos(curvature_yaw) * dt
        y_trajectory[:, :, step + 1] = curvature_y + v_step * np.sin(curvature_yaw) * dt
        yaw_trajectory[:, :, step + 1] = curvature_yaw + (v_step / wheelbase) * np.tan(delta_step) * dt
    
    return {
        "x": x_trajectory,
        "y": y_trajectory,
        "yaw": yaw_trajectory,
        "final_y": y_trajectory[:, :, -1],
    }
