"""
CL_DIFFTEST4AV Phase 1 Extension: Trajectory-aware Severity Calculation
This helper file will be used to obtain each of the video's telemetry data, such as
frame speeds, positions, ...
Developed for the DIFFTEST4AV extension prototype deliverable for the LESS Lab at UVA in 2026
Developed by Claudio Vincenzo Catalano Leiva.
"""

import io
import os
import pickle
import struct
import time
import threading
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests
from remotezip import RemoteZip
from tqdm import tqdm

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

    raw_seg = {
        "segment_prefix": segment_prefix,
        "frame_times": frame_times,
        "expected_15fps_frames": int(round(len(frame_times) * 0.75)) + 1,
        "speed_t": speed_t,
        "speed_val": speed_val,
        "steer_t": steer_t,
        "steer_val": steer_val,
    }
    return interpolate_raw_telemetry(raw_seg, target_num_frames=target_num_frames)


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


def _decode_npy_from_zip_buffer(buf: bytes, range_start: int, info: zipfile.ZipInfo) -> np.ndarray:
    """
    Decodes a single ZipInfo member from a raw HTTP Range byte buffer covering
    [range_start, range_end] without needing a separate HTTP request per file.
    """
    pos = info.header_offset - range_start
    fn_len, ex_len = struct.unpack("<HH", buf[pos + 26 : pos + 30])
    data_start = pos + 30 + fn_len + ex_len
    raw = buf[data_start : data_start + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(raw, -15)
    else:
        payload = raw
    return np.load(io.BytesIO(payload))


def cache_entire_chunk(
    chunk_id: int,
    steering_cache_dir: str = "./3_Process/cache",
    telemetry_cache_dir: str = "./3_Process/cache_telemetry",
    force_refresh: bool = False,
    max_workers: int = 8,
) -> None:
    """
    Downloads all ~200 segments in `Chunk_{chunk_id}.zip` ONCE into memory using
    coalesced HTTP Range requests, then matches and caches `video_XXXX_15_telemetry.pkl`
    for every video in that chunk.
    """
    os.makedirs(telemetry_cache_dir, exist_ok=True)
    start_idx, end_idx = get_chunk_video_range(chunk_id)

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

    telemetry_keys = [
        "global_pose/frame_times",
        "processed_log/CAN/speed/t",
        "processed_log/CAN/speed/value",
        "processed_log/CAN/steering_angle/t",
        "processed_log/CAN/steering_angle/value",
    ]

    with RemoteZip(url, initial_buffer_size=2 * 1024 * 1024) as zip_file:
        segments = list_segments_in_chunk(zip_file)
        seg_infos = {
            seg: {k: zip_file.getinfo(seg + k) for k in telemetry_keys}
            for seg in segments
        }

    thread_local = threading.local()

    def fetch_one_segment(seg_prefix: str) -> dict:
        infos_by_key = seg_infos[seg_prefix]
        sorted_items = sorted(infos_by_key.items(), key=lambda kv: kv[1].header_offset)

        # Group adjacent ZIP entries (within 512 KB) into a single HTTP Range request
        groups = []
        for k, info in sorted_items:
            lo = info.header_offset
            hi = info.header_offset + info.compress_size + 256
            if groups and lo - groups[-1]["hi"] < 512 * 1024:
                groups[-1]["hi"] = max(groups[-1]["hi"], hi)
                groups[-1]["items"].append((k, info))
            else:
                groups.append({"lo": lo, "hi": hi, "items": [(k, info)]})

        arrays = {}
        for grp in groups:
            lo, hi = grp["lo"], grp["hi"]
            for attempt in range(6):
                try:
                    if not hasattr(thread_local, "session"):
                        thread_local.session = requests.Session()
                    resp = thread_local.session.get(
                        url, headers={"Range": f"bytes={lo}-{hi}"}, timeout=30
                    )
                    if resp.status_code == 429:
                        wait_s = 30 * (attempt + 1)
                        time.sleep(wait_s)
                        continue
                    resp.raise_for_status()
                    buf = resp.content
                    for k, info in grp["items"]:
                        arrays[k] = _decode_npy_from_zip_buffer(buf, lo, info)
                    break
                except Exception as e:
                    if hasattr(thread_local, "session"):
                        delattr(thread_local, "session")
                    if attempt == 5:
                        raise e
                    time.sleep(2.0 * (attempt + 1))

        frame_times = arrays["global_pose/frame_times"]
        return {
            "segment_prefix": seg_prefix,
            "frame_times": frame_times,
            "expected_15fps_frames": int(round(len(frame_times) * 0.75)) + 1,
            "speed_t": arrays["processed_log/CAN/speed/t"],
            "speed_val": arrays["processed_log/CAN/speed/value"].flatten(),
            "steer_t": arrays["processed_log/CAN/steering_angle/t"],
            "steer_val": arrays["processed_log/CAN/steering_angle/value"].flatten(),
        }

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        raw_segments = list(
            tqdm(
                executor.map(fetch_one_segment, segments),
                total=len(segments),
                desc=f"Fetching Chunk {chunk_id}",
            )
        )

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

        candidates = [
            s for s in raw_segments if abs(s["expected_15fps_frames"] - num_frames) <= 5
        ] or raw_segments

        for raw_seg in candidates:
            tel = interpolate_raw_telemetry(raw_seg, target_num_frames=num_frames)
            human_slice = tel["frame_human_steers"][30:-10]
            human_centered = human_slice - np.nanmean(human_slice)
            mae = float(np.nanmean(np.abs(op_centered - human_centered)))
            if mae < best_mae or best_tel is None:
                best_mae = mae
                best_tel = tel
        best_tel["video_filename"] = video_filename
        best_tel["chunk_id"] = chunk_id
        best_tel["match_mae_deg"] = best_mae
        cache_path = os.path.join(telemetry_cache_dir, f"{video_filename}_telemetry.pkl")
        with open(cache_path, "wb") as f:
            pickle.dump(best_tel, f)


def cache_all_chunks(
    steering_cache_dir: str = "./3_Process/cache",
    telemetry_cache_dir: str = "./3_Process/cache_telemetry",
    force_refresh: bool = False,
    max_workers: int = 8,
) -> None:
    """
    Ensures all 10 comma2k19 chunks (all 2,035 videos) are matched and cached locally.
    """
    for chunk_id in CHUNK_ORDER:
        cache_entire_chunk(
            chunk_id,
            steering_cache_dir=steering_cache_dir,
            telemetry_cache_dir=telemetry_cache_dir,
            force_refresh=force_refresh,
            max_workers=max_workers,
        )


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


def fetch_remote_video_frame(
    video_filename: str,
    frame_id: int,
    steering_cache_dir: str = "./3_Process/cache",
    telemetry_cache_dir: str = "./3_Process/cache_telemetry",
    frame_cache_dir: str = "./3_Process/cache_frames",
) -> np.ndarray:
    """
    Streams the matched `video.hevc` for `video_filename` from HuggingFace Chunk_X.zip,
    extracts the frame corresponding to 15-FPS `frame_id`, resizes to (1928, 1208) to match
    Process_OpenPilot_2k19.sh, and caches the lossless PNG in `frame_cache_dir`.
    """
    import tempfile
    import cv2

    os.makedirs(frame_cache_dir, exist_ok=True)
    cached_png = os.path.join(frame_cache_dir, f"{video_filename}_raw_frame{frame_id:04d}.png")
    if os.path.exists(cached_png):
        return cv2.imread(cached_png)

    tel = match_video_to_chunk_segments(
        video_filename,
        steering_cache_dir=steering_cache_dir,
        telemetry_cache_dir=telemetry_cache_dir,
    )
    chunk_id = tel["chunk_id"]
    seg_prefix = tel["segment_prefix"]
    raw_num_frames = tel["raw_num_frames"]
    num_15fps_frames = len(tel["frame_speeds"])

    raw_idx = int(round(frame_id * (raw_num_frames - 1) / max(1, num_15fps_frames - 1)))
    url = CHUNK_URL_TEMPLATE.format(chunk_id)

    with RemoteZip(url, initial_buffer_size=2 * 1024 * 1024) as zf:
        hevc_bytes = zf.read(seg_prefix + "video.hevc")

    with tempfile.NamedTemporaryFile(suffix=".hevc", delete=False) as tf:
        tf.write(hevc_bytes)
        temp_hevc = tf.name

    try:
        cap = cv2.VideoCapture(temp_hevc)
        frame = None
        for _ in range(raw_idx + 1):
            ret, f = cap.read()
            if not ret:
                break
            frame = f
        cap.release()
    finally:
        if os.path.exists(temp_hevc):
            os.remove(temp_hevc)

    if frame is None:
        return np.zeros((1208, 1928, 3), dtype=np.uint8)

    frame_resized = cv2.resize(frame, (1928, 1208), interpolation=cv2.INTER_LINEAR)
    cv2.imwrite(cached_png, frame_resized)
    return frame_resized



def fetch_remote_video_frames(
    video_filename: str,
    frame_ids: list[int],
    steering_cache_dir: str = "./3_Process/cache",
    telemetry_cache_dir: str = "./3_Process/cache_telemetry",
    frame_cache_dir: str = "./3_Process/cache_frames",
) -> dict[int, np.ndarray]:
    """
    Streams `video.hevc` once and extracts multiple 15-FPS `frame_ids` in a single pass.
    """
    import tempfile
    import cv2

    os.makedirs(frame_cache_dir, exist_ok=True)
    result = {}
    missing_ids = []
    for fid in frame_ids:
        cached_png = os.path.join(frame_cache_dir, f"{video_filename}_raw_frame{fid:04d}.png")
        if os.path.exists(cached_png):
            result[fid] = cv2.imread(cached_png)
        else:
            missing_ids.append(fid)

    if not missing_ids:
        return result

    tel = match_video_to_chunk_segments(
        video_filename,
        steering_cache_dir=steering_cache_dir,
        telemetry_cache_dir=telemetry_cache_dir,
    )
    chunk_id = tel["chunk_id"]
    seg_prefix = tel["segment_prefix"]
    raw_num_frames = tel["raw_num_frames"]
    num_15fps_frames = len(tel["frame_speeds"])

    raw_to_fids = {}
    for fid in missing_ids:
        r_idx = int(round(fid * (raw_num_frames - 1) / max(1, num_15fps_frames - 1)))
        raw_to_fids.setdefault(r_idx, []).append(fid)

    max_raw_idx = max(raw_to_fids.keys())
    url = CHUNK_URL_TEMPLATE.format(chunk_id)

    with RemoteZip(url, initial_buffer_size=2 * 1024 * 1024) as zf:
        hevc_bytes = zf.read(seg_prefix + "video.hevc")

    with tempfile.NamedTemporaryFile(suffix=".hevc", delete=False) as tf:
        tf.write(hevc_bytes)
        temp_hevc = tf.name

    try:
        cap = cv2.VideoCapture(temp_hevc)
        for cur_raw in range(max_raw_idx + 1):
            ret, f = cap.read()
            if not ret:
                break
            if cur_raw in raw_to_fids:
                resized = cv2.resize(f, (1928, 1208), interpolation=cv2.INTER_LINEAR)
                for fid in raw_to_fids[cur_raw]:
                    cached_png = os.path.join(frame_cache_dir, f"{video_filename}_raw_frame{fid:04d}.png")
                    cv2.imwrite(cached_png, resized)
                    result[fid] = resized
        cap.release()
    finally:
        if os.path.exists(temp_hevc):
            os.remove(temp_hevc)

    for fid in missing_ids:
        if fid not in result:
            result[fid] = np.zeros((1208, 1928, 3), dtype=np.uint8)

    return result
