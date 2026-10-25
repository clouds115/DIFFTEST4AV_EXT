"""
CL_DIFFTEST4AV Phase 1 Extension: Trajectory-aware Severity Calculation
This helper file will be used to obtain each of the video's telemetry data, such as
frame speeds, positions, ...
Developed for the DIFFTEST4AV extension prototype deliverable for the LESS Lab at UVA in 2026
Developed by Claudio Vincenzo Catalano Leiva.
"""

import io
import numpy as np
from remotezip import RemoteZip
from tqdm import tqdm
import os
import pickle

# Our template to download the 10 raw comma2k19 data chunks from HuggingFace
CHUNK_URL_TEMPLATE = (
    "https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/Chunk_{}.zip"
)

# The exact order in which Linux ext4 `find` traversed the 10 unzipped Chunk folders
CHUNK_ORDER = [10, 2, 4, 1, 3, 5, 7, 6, 9, 8]
CHUNK_COUNTS = [210, 194, 205, 188, 202, 211, 201, 206, 210, 208]


def read_npy_from_zip(zip_file: RemoteZip, internal_path: str) -> np.ndarray:
    """
    We will fetch only the byte range of 'internal path' from the remote ZIP archive
    and then load it as a NumPy array in memory without saving it to disk
    """
    raw_bytes = zip_file.read(internal_path)
    return np.load(io.BytesIO(raw_bytes))

def list_segments_in_chunk(zip_file: RemoteZip):
    """
    We will find all 1-minute driving segments inside an open RemoteZip archive.
    Every segment will contain a 'video.hevc' file, e.g.:
        'Chunk_1/b0c9d2329ad1606b|2018-07-27--06-03-57/3/video.hevc'
    With this, we will return a list of segment folder prefixes, e.g.:
        ['Chunk_1/b0c9d2329ad1606b|2018-07-27--06-03-57/3/', 'Chunk_2/...']
    """
    all_files = zip_file.namelist()
    segments = [
        path[:-len("video.hevc")]
        for path in all_files
        if path.endswith("video.hevc")
    ]
    return segments

def interpolate_raw_telemetry(raw_seg: dict, target_num_frames: int = 901) -> dict:
    """
    Interpolates a segment's raw CAN speed and steering arrays onto `target_num_frames`.
    """
    frame_times = raw_seg["frame_times"]
    raw_num_frames = len(frame_times)

    if target_num_frames == raw_num_frames:
        eval_times = frame_times
    else:
        eval_times = np.linspace(frame_times[0], frame_times[-1], target_num_frames)

    frame_speeds = np.interp(eval_times, raw_seg["speed_t"], raw_seg["speed_val"])
    frame_human_steers = np.interp(eval_times, raw_seg["steer_t"], raw_seg["steer_val"])
    dt = float(np.median(np.diff(eval_times)))

    return {
        "segment_prefix": raw_seg["segment_prefix"],
        "raw_num_frames": raw_num_frames,
        "expected_15fps_frames": raw_seg["expected_15fps_frames"],
        "frame_times": eval_times,
        "frame_speeds": frame_speeds,             # (target_num_frames,) in m/s
        "frame_human_steers": frame_human_steers, # (target_num_frames,) in degrees
        "dt": dt,
    }

def extract_segment_telemetry(
    zip_file: RemoteZip, segment_prefix: str, target_num_frames: int = 901
) -> dict:
    """
    We will extract and time-align the vehicle speed (m/s) and timestamps for a single segment then interpolate it to match our 'target_num_frames' (901 for 15 FPS mp4, or 1200 for 20 FPS hevc).
    """
    frame_times = read_npy_from_zip(zip_file, segment_prefix + "global_pose/frame_times")
    speed_t = read_npy_from_zip(zip_file, segment_prefix + "processed_log/CAN/speed/t")

    # Since speed_val has a shape of (N, 1), we will flatten it to a 1D array of shape (N,)
    speed_val = read_npy_from_zip(
        zip_file, segment_prefix + "processed_log/CAN/speed/value"
    ).flatten()

    # We will also read the human ground-truth steering wheel angle (in degrees) from CAN bus
    steer_t = read_npy_from_zip(zip_file, segment_prefix + "processed_log/CAN/steering_angle/t")
    steer_val = read_npy_from_zip(
        zip_file, segment_prefix + "processed_log/CAN/steering_angle/value"
    ).flatten()

    raw_num_frames = len(frame_times)
    # Expected 15 FPS frame count after ffmpeg `setpts=1.25*PTS -r 15`
    expected_15fps_frames = int(round(raw_num_frames * 0.75)) + 1

    # We create the target timestamps for matching the video frames
    if target_num_frames == len(frame_times):
        eval_times = frame_times
    else:
        eval_times = np.linspace(frame_times[0], frame_times[-1], target_num_frames)

    # We will linearly interpolate CAN speed onto each video's frame's timestamp
    frame_speeds = np.interp(eval_times, speed_t, speed_val)
    frame_human_steers = np.interp(eval_times, steer_t, steer_val)

    # We compute the time step dt between consecutive frames (Approx 1/15 = 0.0667s for 901 frames)
    dt = float(np.median(np.diff(eval_times)))

    return {
        "segment_prefix": segment_prefix,
        "raw_num_frames": raw_num_frames,
        "expected_15fps_frames": expected_15fps_frames,
        "frame_times": eval_times,
        "frame_speeds": frame_speeds,             # (target_num_frames,) in m/s
        "frame_human_steers": frame_human_steers, # (target_num_frames,) in degrees
        "dt": dt,
    }

def get_chunk_video_range(chunk_id: int) -> tuple[int, int]:
    """
    Returns the (start_video_idx, end_video_idx_exclusive) in `video_0000..video_2034`
    that belong to `chunk_id`.
    """
    start_idx = 0
    for cid, count in zip(CHUNK_ORDER, CHUNK_COUNTS):
        if cid == chunk_id:
            return start_idx, start_idx + count
        start_idx += count
    raise ValueError(f"Unknown chunk_id: {chunk_id}")

def get_chunk_id_for_video(video_idx: int) -> int:
    """
    Returns which chunk_id (1..10) owns `video_idx` (0..2034).
    """
    for cid in CHUNK_ORDER:
        start_idx, end_idx = get_chunk_video_range(cid)
        if start_idx <= video_idx < end_idx:
            return cid
    raise ValueError(f"video_idx {video_idx} out of range (0..2034)")

def cache_entire_chunk(
    chunk_id: int,
    steering_cache_dir: str = "./3_Process/cache",
    telemetry_cache_dir: str = "./3_Process/cache_telemetry",
    force_refresh: bool = False,
) -> None:
    """
    Downloads all ~200 segments in `Chunk_{chunk_id}.zip` ONCE into memory, then
    matches and caches `video_XXXX_15_telemetry.pkl` for every video in that chunk.
    """
    os.makedirs(telemetry_cache_dir, exist_ok=True)
    start_idx, end_idx = get_chunk_video_range(chunk_id)
    # Check which videos in this chunk still need caching
    missing_indices = [
        v_idx
        for v_idx in range(start_idx, end_idx)
        if force_refresh
        or not os.path.exists(
            os.path.join(telemetry_cache_dir, f"video_{v_idx:04d}_15_telemetry.pkl")
        )
    ]
    if not missing_indices:
        return
    url = CHUNK_URL_TEMPLATE.format(chunk_id)
    print(f"Downloading telemetry for Chunk_{chunk_id}.zip ({len(missing_indices)} videos to cache)...")
    raw_segments = []
    with RemoteZip(url) as zip_file:
        segments = list_segments_in_chunk(zip_file)
        for seg_prefix in tqdm(segments, desc=f"Fetching Chunk {chunk_id}"):
            frame_times = read_npy_from_zip(zip_file, seg_prefix + "global_pose/frame_times")
            speed_t = read_npy_from_zip(zip_file, seg_prefix + "processed_log/CAN/speed/t")
            speed_val = read_npy_from_zip(
                zip_file, seg_prefix + "processed_log/CAN/speed/value"
            ).flatten()
            steer_t = read_npy_from_zip(
                zip_file, seg_prefix + "processed_log/CAN/steering_angle/t"
            )
            steer_val = read_npy_from_zip(
                zip_file, seg_prefix + "processed_log/CAN/steering_angle/value"
            ).flatten()
            raw_segments.append({
                "segment_prefix": seg_prefix,
                "frame_times": frame_times,
                "expected_15fps_frames": int(round(len(frame_times) * 0.75)) + 1,
                "speed_t": speed_t,
                "speed_val": speed_val,
                "steer_t": steer_t,
                "steer_val": steer_val,
            })
    # Match all missing videos in this chunk in memory
    for v_idx in tqdm(missing_indices, desc=f"Matching Chunk {chunk_id} videos"):
        video_filename = f"video_{v_idx:04d}_15"
        pkl_path = os.path.join(steering_cache_dir, f"{video_filename}.pkl")
        with open(pkl_path, "rb") as f:
            op_readings = pickle.load(f)
        num_frames = op_readings.shape[1]
        op_median = np.nanmedian(op_readings, axis=0)
        op_slice = op_median[30:-10]
        op_centered = op_slice - np.nanmean(op_slice)
        best_mae = float("inf")
        best_tel = None
        for raw_seg in raw_segments:
            if abs(raw_seg["expected_15fps_frames"] - num_frames) > 2:
                continue
            tel = interpolate_raw_telemetry(raw_seg, target_num_frames=num_frames)
            human_slice = tel["frame_human_steers"][30:-10]
            human_centered = human_slice - np.nanmean(human_slice)
            mae = float(np.nanmean(np.abs(op_centered - human_centered)))
            if mae < best_mae:
                best_mae = mae
                best_tel = tel
        best_tel["video_filename"] = video_filename
        best_tel["chunk_id"] = chunk_id
        best_tel["match_mae_deg"] = best_mae
        cache_path = os.path.join(telemetry_cache_dir, f"{video_filename}_telemetry.pkl")
        with open(cache_path, "wb") as f:
            pickle.dump(best_tel, f)

def match_video_to_chunk_segments(
    video_filename: str,
    steering_cache_dir: str = "./3_Process/cache",
    telemetry_cache_dir: str = "./3_Process/cache_telemetry",
    force_refresh: bool = False,
) -> dict:
    """
    Returns the telemetry dictionary for `video_filename` (e.g., 'video_0284_15').
    If not yet cached on disk, caches the entire chunk it belongs to first.
    """
    cache_path = os.path.join(telemetry_cache_dir, f"{video_filename}_telemetry.pkl")
    if os.path.exists(cache_path) and not force_refresh:
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    video_idx = int(os.path.basename(video_filename).split("_")[1])
    chunk_id = get_chunk_id_for_video(video_idx)
    cache_entire_chunk(
        chunk_id,
        steering_cache_dir=steering_cache_dir,
        telemetry_cache_dir=telemetry_cache_dir,
        force_refresh=force_refresh,
    )
    with open(cache_path, "rb") as f:
        return pickle.load(f)
