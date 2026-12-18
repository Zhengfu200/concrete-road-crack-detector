"""Prepare a MarsLogger recording and invoke the upstream panorama commands."""
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import zipfile

import cv2 as cv
import numpy as np

from .visual_stitch import Panorama, View


VENDOR = Path(__file__).resolve().parents[1] / "road_panorama"
RECORDING_FILES = {"movie.mp4", "frame_timestamps.txt", "gyro_accel.csv", "movie_metadata.csv"}


def extract_recording(archive_path, target, required=RECORDING_FILES):
    """Copy only known files under a single ZIP directory into fixed destinations."""
    with zipfile.ZipFile(archive_path) as archive:
        matching = {}
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename.replace("\\", "/"))
            if entry.is_dir() or path.name not in required:
                continue
            if (path.is_absolute() or ".." in path.parts or ":" in str(path)
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError("录制 ZIP 包含无效的文件路径。")
            if path.name in matching:
                raise ValueError(f"录制 ZIP 中有多个 {path.name}。请每次打包一段录制。")
            matching[path.name] = (path.parent, entry)
        missing = required - matching.keys()
        if missing:
            raise ValueError("录制 ZIP 缺少 " + "、".join(sorted(missing)))
        if len({parent for parent, _ in matching.values()}) != 1:
            raise ValueError("录制文件应位于 ZIP 中的同一目录。")
        size = sum(entry.file_size for _, entry in matching.values())
        target.mkdir()
        if size > shutil.disk_usage(target).free:
            raise ValueError("剩余磁盘空间不足，无法解压录制。")
        for name, (_, entry) in matching.items():
            with archive.open(entry) as source, (target / name).open("wb") as output:
                shutil.copyfileobj(source, output)


def run_upstream(script, arguments, log, on_line):
    command = [sys.executable, "-X", "utf8", "-u", str(VENDOR / script), *map(str, arguments)]
    with subprocess.Popen(command, cwd=VENDOR, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                          errors="replace") as process, log.open("w", encoding="utf-8") as record:
        for line in process.stdout:
            record.write(line)
            on_line(line.strip())
        return process.wait()


def convert(folder, progress):
    incoming = folder / "input"
    session = folder / "road"
    extract_recording(incoming / "recording.zip", session)
    if (incoming / "checkerboard.zip").exists():
        progress("prepare", "正在读取棋盘格并标定相机与 IMU", .3)
        checkerboard = folder / "checkerboard"
        extract_recording(incoming / "checkerboard.zip", checkerboard,
                          {"movie.mp4", "frame_timestamps.txt", "gyro_accel.csv"})
        calibration = folder / "calibration"
        result = run_upstream("calibrate.py", ["--session", checkerboard, "--output", calibration],
                              folder / "calibration.log", lambda _: None)
        if result:
            raise ValueError("棋盘格标定未通过。请检查角点可见性和多轴转动，或改用已验证的标定文件。")
        intrinsics = calibration / "camera-calibration" / "intrinsics.json"
        joint = calibration / "uni-calibration" / "joint.json"
    else:
        intrinsics = incoming / "intrinsics.json"
        joint = incoming / "joint.json"
    output = folder / "projection"
    progress("validate", "正在检查录制尺寸、时间戳及标定参数", 0.)
    progress("stitch", "正在配准路面并生成正投影", None)

    def on_line(line):
        if line.startswith("CUDA enabled"):
            progress("stitch", "已启用 CUDA，正在配准路面", None)
        elif line.startswith("Using CPU") or ", continuing on CPU" in line:
            progress("stitch", "正在使用 CPU 配准并绘制长图", None)
        elif ": spacing " in line or "connected views" in line:
            progress("stitch", "正在检查关键帧连接和重复经过路段", None)
        elif "constraints " in line:
            progress("stitch", "正在优化路面配准并绘制长图", None)

    code = run_upstream("panorama.py", ["--input", folder, "--session", session.name,
                        "--output", output, "--intrinsics", intrinsics, "--joint", joint,
                        "--orientation", "vertical", "--device", "auto"],
                        folder / "projection.log", on_line)
    products = output / session.name
    metadata = products / "metadata.json"
    if code not in (0, 2) or not metadata.is_file():
        log = (folder / "projection.log").read_text(encoding="utf-8").splitlines()
        detail = log[-1] if log else f"转换进程退出码 {code}"
        raise ValueError(f"正投影生成失败。请检查视频与标定是否配套。{detail[:300]}")
    report = json.loads(metadata.read_text(encoding="utf-8"))
    image = cv.imdecode(np.fromfile(products / "panorama.png", dtype=np.uint8), cv.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        raise ValueError("正投影未生成可读取的透明长图。")
    # The renderer writes frame transforms in zero-based, original encoded coordinates.
    frames = sorted(report["frames"], key=lambda item: item["frame"])
    if not frames:
        raise ValueError("正投影没有可用于裂缝定位的关键帧。")
    with (session / "frame_timestamps.txt").open(encoding="utf-8-sig") as timestamps:
        next(timestamps)
        origin = int(next(timestamps))
    views = [View(frame["frame"], (frame["timestamp_ns"] - origin) / 1e9,
                  np.array(frame["H_undistorted_original_px_to_png"], dtype=np.float64))
             for frame in frames if frame["support_fraction_of_roi"] > 0]
    if not views:
        raise ValueError("正投影没有可用于裂缝定位的有效路面。")
    camera = (np.array(report["camera"]["K_original"]), np.array(report["camera"]["dist"]))
    partial = report["registration_status"] == "partial"
    return session / "movie.mp4", Panorama(
        image, views, partial, views[-1].seconds, camera,
        accelerator=report.get("accelerator"),
    )
