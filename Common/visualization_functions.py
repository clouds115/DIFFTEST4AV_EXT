"""
Extended for the DIFFTEST4AV extension prototype deliverable for the LESS Lab at UVA in 2026
Extended by Claudio Vincenzo Catalano Leiva.
"""

import cv2
import math
import numpy as np


def calculate_endpoint(starting_point, length, rotation):
    radians = math.radians(90-rotation)
    x = int(starting_point[0] + length * math.cos(radians))
    y = int(starting_point[1] - length * math.sin(radians))
    return [x, y]


def rotate_point(center, point, angle):
    """
    Rotate a point around a circle centered at 'center' by 'angle' degrees.

    Args:
        center: An tuple (x,y) which represents the center of the circle
        point: An tuple (x,y) which represents the point
        angle: The angle in degrees describing how much to rotate the point (negative is right, positive left)

    Returns:
        new_x: The rotated point x value
        new_y: The rotated point y value
    """
    cx, cy = center
    px, py = point

    # Convert angle from degrees to radians
    angle_rad = math.radians(-angle)

    # Calculate the new position of the point
    new_x = cx + math.cos(angle_rad) * (px - cx) - math.sin(angle_rad) * (py - cy)
    new_y = cy + math.sin(angle_rad) * (px - cx) + math.cos(angle_rad) * (py - cy)

    # Make sure they are rounded to integers
    new_x = int(round(new_x, 0))
    new_y = int(round(new_y, 0))

    return new_x, new_y

def show_steering(img, steering_angles, colors, labels=None, CLIPPING_DEGREE=90, frame_id=None):

    # Make sure everything adds up
    assert(np.shape(steering_angles)[0] == len(colors))

    steering_angles_clipped = np.clip(steering_angles, -CLIPPING_DEGREE+2, CLIPPING_DEGREE-2)

    # Add the label
    if labels is not None:
        assert(len(labels) == len(colors))
        for i in range(len(labels)):
            # Add text to the frame
            if steering_angles_clipped[i] >= 0:
                text = "{}: +{:.2f} deg".format(labels[i], np.round(steering_angles_clipped[i],2))
            else:
                text = "{}: {:.2f} deg".format(labels[i], np.round(steering_angles_clipped[i],2))
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 3.0
            color = colors[i]
            thickness = 7
            org = (75, 75+(100*i))

            # Place the steering angle
            img = cv2.putText(img, text, org, font, font_scale, (0,0,0), thickness + 10, cv2.LINE_AA)
            img = cv2.putText(img, text, org, font, font_scale, color, thickness, cv2.LINE_AA)


    middle_x = int(round(np.shape(img)[1]/2, 0))
    middle_y = int(round(np.shape(img)[0]/2, 0))
    bottom_y = int(round(np.shape(img)[0], 0))

    for i in range(len(labels)):
        # Define the starting and ending points for the arrow
        start_point = (middle_x, bottom_y)
        end_point = (middle_x, middle_y)

        # Rotate the end point by steering angle
        end_point = rotate_point(start_point, end_point, steering_angles_clipped[i])

        # Set the color and thickness of the arrow
        color = colors[i]
        thickness = 20

        # Draw the arrow on the frame
        img = cv2.arrowedLine(img, start_point, end_point, color, thickness)

    if frame_id is not None:
        pos = (1550, 40)
        img = cv2.putText(img, "Frame ID: {:08d}".format(frame_id), pos, font, font_scale//1.75, (255,255,255), 4, cv2.LINE_AA)
        img = cv2.putText(img, "Frame ID: {:08d}".format(frame_id), pos, font, font_scale//1.75, (0,0,0), 2, cv2.LINE_AA)


    return img


def project_trajectory_to_image(
    traj_x: np.ndarray,
    traj_y: np.ndarray,
    img_width: int = 1928,
    img_height: int = 1208,
    cam_height_m: float = 1.22,
    hood_offset_m: float = 4.2,
    focal_native: float = 910.0,
) -> np.ndarray:
    """
    Projects a physical 2D ground-plane vehicle trajectory (traj_x forward in meters,
    traj_y left in meters) onto the comma.ai EON road camera image plane (u, v) in pixels.

    Uses the pinhole perspective model:
        u = c_x - f_x * (Y_left / Z_depth)
        v = c_y + f_y * (cam_height_m / Z_depth)
    where Z_depth = traj_x + hood_offset_m.
    """
    fx = focal_native * (img_width / 1164.0)
    fy = focal_native * (img_height / 874.0)
    cx = img_width / 2.0
    cy = (img_height / 2.0) + 35.0 * (img_height / 874.0)

    z_depth = np.maximum(traj_x + hood_offset_m, 1.0)
    u = cx - fx * (traj_y / z_depth)
    v = cy + fy * (cam_height_m / z_depth)

    pts = np.stack([np.round(u), np.round(v)], axis=-1).astype(np.int32)
    return pts


def draw_bev_inset(
    img: np.ndarray,
    traj_x_all: np.ndarray,
    traj_y_all: np.ndarray,
    colors: list,
    labels: list = None,
    max_x_m: float = None,
    max_y_m: float = 2.0,
) -> np.ndarray:
    """
    Draws a semi-transparent Bird's-Eye View (BEV) metric trajectory inset in the
    top-right corner of the image.
    """
    h, w = img.shape[:2]
    inset_w, inset_h = 460, 520
    x0, y0 = w - inset_w - 35, 70
    x1, y1 = x0 + inset_w, y0 + inset_h

    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 20, 25), -1)
    img = cv2.addWeighted(overlay, 0.78, img, 0.22, 0)
    cv2.rectangle(img, (x0, y0), (x1, y1), (200, 200, 200), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        img,
        "Bird's-Eye View (1.0s Rollout)",
        (x0 + 20, y0 + 35),
        font,
        0.75,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )

    plot_x0, plot_y0 = x0 + 55, y0 + 55
    plot_x1, plot_y1 = x1 - 25, y1 - 45
    plot_w = plot_x1 - plot_x0
    plot_h = plot_y1 - plot_y0
    mid_u = (plot_x0 + plot_x1) // 2

    if max_x_m is None:
        finite_x = np.nanmax(traj_x_all) if np.any(np.isfinite(traj_x_all)) else 25.0
        max_x_m = max(10.0, float(np.ceil(finite_x / 5.0) * 5.0))

    finite_y = np.nanmax(np.abs(traj_y_all)) if np.any(np.isfinite(traj_y_all)) else 1.0
    max_y_m = max(max_y_m, float(np.ceil(finite_y * 2.0) / 2.0))

    # Draw metric grid lines
    for y_grid in [-max_y_m, -max_y_m / 2.0, 0.0, max_y_m / 2.0, max_y_m]:
        u_grid = int(round(mid_u - (y_grid / max_y_m) * (plot_w / 2.0)))
        col = (110, 110, 110) if y_grid == 0.0 else (65, 65, 70)
        cv2.line(img, (u_grid, plot_y0), (u_grid, plot_y1), col, 1, cv2.LINE_AA)
        lbl = f"{y_grid:+.1f}m" if y_grid != 0 else "0m"
        cv2.putText(
            img, lbl, (u_grid - 24, plot_y1 + 25), font, 0.48, (190, 190, 190), 1, cv2.LINE_AA
        )

    for frac in [0.0, 0.5, 1.0]:
        v_grid = int(round(plot_y1 - frac * plot_h))
        cv2.line(img, (plot_x0, v_grid), (plot_x1, v_grid), (65, 65, 70), 1, cv2.LINE_AA)
        x_val = frac * max_x_m
        cv2.putText(
            img, f"{x_val:.0f}m", (x0 + 8, v_grid + 5), font, 0.48, (190, 190, 190), 1, cv2.LINE_AA
        )

    # Plot each system's (x, y) curve in BEV
    num_sys = traj_x_all.shape[0]
    for s in range(num_sys):
        tx = traj_x_all[s]
        ty = traj_y_all[s]
        if np.any(np.isnan(tx)) or np.any(np.isnan(ty)):
            continue
        u_pts = np.round(mid_u - (ty / max_y_m) * (plot_w / 2.0)).astype(np.int32)
        v_pts = np.round(plot_y1 - (tx / max_x_m) * plot_h).astype(np.int32)
        pts = np.stack([np.clip(u_pts, plot_x0, plot_x1), np.clip(v_pts, plot_y0, plot_y1)], axis=-1)
        thickness = 5 if s == num_sys - 1 else 3
        cv2.polylines(img, [pts], isClosed=False, color=colors[s], thickness=thickness, lineType=cv2.LINE_AA)
        cv2.circle(img, tuple(pts[-1]), 6 if s == num_sys - 1 else 4, colors[s], -1, cv2.LINE_AA)

    return img


def show_trajectories(
    img: np.ndarray,
    steering_angles: np.ndarray,
    traj_x_all: np.ndarray,
    traj_y_all: np.ndarray,
    horizon_disp: np.ndarray,
    window_disp: np.ndarray,
    speed_mps: float,
    colors: list,
    labels: list = None,
    frame_id: int = None,
    horizon_summary: dict = None,
    window_summary: dict = None,
) -> np.ndarray:
    """
    Renders physical 3D ground-projected bicycle trajectories for all OpenPilot versions
    onto the camera frame, along with a top-down Bird's-Eye View (BEV) inset and a
    telemetry/severity HUD panel.
    """
    img = img.copy()
    h, w = img.shape[:2]
    num_sys = len(colors)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # 1. Draw 3D ground-projected trajectory ribbons on the road
    # Draw SUT (last index) last so it sits clearly on top
    for s in range(num_sys):
        tx = traj_x_all[s]
        ty = traj_y_all[s]
        if np.any(np.isnan(tx)) or np.any(np.isnan(ty)):
            continue
        pts = project_trajectory_to_image(tx, ty, img_width=w, img_height=h)
        thickness = 12 if s == num_sys - 1 else 7
        # Black outline for high contrast against road pavement
        cv2.polylines(img, [pts], isClosed=False, color=(0, 0, 0), thickness=thickness + 4, lineType=cv2.LINE_AA)
        cv2.polylines(img, [pts], isClosed=False, color=colors[s], thickness=thickness, lineType=cv2.LINE_AA)
        cv2.circle(img, tuple(pts[-1]), 11 if s == num_sys - 1 else 8, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(pts[-1]), 9 if s == num_sys - 1 else 6, colors[s], -1, cv2.LINE_AA)

    # 2. Draw Bird's-Eye View (BEV) inset on top-right
    img = draw_bev_inset(img, traj_x_all, traj_y_all, colors, labels=labels)

    # 3. Draw Telemetry & System Readings HUD panel on top-left
    hud_w = 880
    hud_h = 120 + num_sys * 52 + (95 if (horizon_summary or window_summary) else 0)
    overlay = img.copy()
    cv2.rectangle(overlay, (30, 30), (30 + hud_w, 30 + hud_h), (20, 20, 25), -1)
    img = cv2.addWeighted(overlay, 0.78, img, 0.22, 0)
    cv2.rectangle(img, (30, 30), (30 + hud_w, 30 + hud_h), (200, 200, 200), 2)

    speed_kph = speed_mps * 3.6
    header_txt = f"CAN Speed: {speed_mps:.2f} m/s ({speed_kph:.1f} km/h)"
    if frame_id is not None:
        header_txt += f"  |  Frame: {frame_id:04d}"
    cv2.putText(img, header_txt, (55, 78), font, 0.95, (255, 255, 255), 2, cv2.LINE_AA)

    col_hdr = "Version     Steer(deg)   Mode1(Horizon)   Mode2(Window)"
    cv2.putText(img, col_hdr, (55, 122), font, 0.72, (190, 200, 215), 2, cv2.LINE_AA)
    cv2.line(img, (50, 134), (30 + hud_w - 20, 134), (100, 100, 110), 1)

    for i in range(num_sys):
        lbl = labels[i] if labels is not None else f"AV{i+1}"
        ang = steering_angles[i]
        h_m = horizon_disp[i]
        w_m = window_disp[i]
        row_txt = f"{lbl:<9}  {ang:+8.2f} deg     {h_m:+8.3f} m       {w_m:+8.3f} m"
        y_pos = 175 + i * 50
        cv2.putText(img, row_txt, (55, y_pos), font, 0.80, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, row_txt, (55, y_pos), font, 0.80, colors[i], 2, cv2.LINE_AA)

    if horizon_summary or window_summary:
        y_base = 175 + num_sys * 50 + 10
        cv2.line(img, (50, y_base - 22), (30 + hud_w - 20, y_base - 22), (100, 100, 110), 1)
        if horizon_summary:
            h_txt = (
                f"Mode 1 (Horizon): Gap = {horizon_summary['gap']:.3f} m | "
                f"Conf = {horizon_summary['conf']*100:.2f}% | "
                f"SUT Outlier = {horizon_summary['sut_outlier']}"
            )
            cv2.putText(img, h_txt, (55, y_base + 12), font, 0.70, (140, 235, 255), 2, cv2.LINE_AA)
        if window_summary:
            w_txt = (
                f"Mode 2 (Window):  Gap = {window_summary['gap']:.3f} m | "
                f"Conf = {window_summary['conf']*100:.2f}% | "
                f"SUT Outlier = {window_summary['sut_outlier']}"
            )
            cv2.putText(img, w_txt, (55, y_base + 50), font, 0.70, (140, 255, 170), 2, cv2.LINE_AA)

    return img


def create_comparison_panel(
    raw_frame: np.ndarray,
    steering_angles: np.ndarray,
    traj_x_all: np.ndarray,
    traj_y_all: np.ndarray,
    horizon_disp: np.ndarray,
    window_disp: np.ndarray,
    speed_mps: float,
    colors: list,
    labels: list,
    frame_id: int,
    video_name: str = "",
    angle_summary: dict = None,
    horizon_summary: dict = None,
    window_summary: dict = None,
) -> np.ndarray:
    """
    Creates a side-by-side comparison image:
      - Left:  Original DIFFTEST4AV (`show_steering` - straight 2D angle arrows, speed-agnostic)
      - Right: Phase 1 CL_DIFFTEST4AV (`show_trajectories` - 3D road-projected bicycle trajectories + BEV)
    """
    left_img = show_steering(
        raw_frame.copy(), steering_angles, colors, labels=labels, CLIPPING_DEGREE=90, frame_id=frame_id
    )
    if angle_summary is not None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        a_txt = (
            f"Original Angle Mode: Gap = {angle_summary['gap']:.2f} deg | "
            f"Conf = {angle_summary['conf']*100:.2f}% | "
            f"SUT Outlier = {angle_summary['sut_outlier']}"
        )
        cv2.rectangle(left_img, (45, 1115), (1250, 1185), (20, 20, 25), -1)
        cv2.putText(left_img, a_txt, (65, 1160), font, 0.85, (255, 220, 120), 2, cv2.LINE_AA)

    right_img = show_trajectories(
        raw_frame.copy(),
        steering_angles=steering_angles,
        traj_x_all=traj_x_all,
        traj_y_all=traj_y_all,
        horizon_disp=horizon_disp,
        window_disp=window_disp,
        speed_mps=speed_mps,
        colors=colors,
        labels=labels,
        frame_id=frame_id,
        horizon_summary=horizon_summary,
        window_summary=window_summary,
    )

    # Add top title banner to both panels
    banner_h = 75
    h, w = left_img.shape[:2]
    panel = np.zeros((h + banner_h, w * 2 + 12, 3), dtype=np.uint8)
    panel[:banner_h, :] = (30, 30, 38)
    panel[banner_h:, :w] = left_img
    panel[banner_h:, w : w + 12] = (220, 220, 220)
    panel[banner_h:, w + 12 :] = right_img

    font = cv2.FONT_HERSHEY_SIMPLEX
    left_title = f"Original DIFFTEST4AV (Steering Angle Only)  -  {video_name} (Frame {frame_id})"
    right_title = f"Phase 1 CL_DIFFTEST4AV (Speed-Weighted Bicycle Trajectory)  -  v = {speed_mps*3.6:.1f} km/h"
    cv2.putText(panel, left_title, (45, 50), font, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, right_title, (w + 55, 50), font, 1.1, (140, 255, 190), 2, cv2.LINE_AA)

    return panel
