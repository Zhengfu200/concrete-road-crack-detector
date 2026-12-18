"""Serve the workbench on loopback and process one video job at a time."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import threading
from uuid import uuid4
import webbrowser
import zipfile

import cv2 as cv
from flask import Flask, abort, jsonify, request, send_from_directory

from common import ROOT, digest, read_json
from inference import Detector
from preprocessing import predict_frame
from run_frozen_video import validate_contract

from . import cracks, mars, visual_stitch


CONTRACT = ROOT / "configs" / "panorama-localization-20261217.json"
ARTIFACTS = {
    "panorama.png": "路面原图.png",
    "annotated.png": "裂缝标注长图.png",
    "overview.png": "长图导航.png",
    "cracks.json": "裂缝位置.json",
}
UPLOADS = {
    "video": (("video", "video.mp4"),),
    "mars": (("recording", "recording.zip"),),
}
TERMINAL = {"complete", "partial", "failed"}


def save_png(folder, name, image):
    ok, encoded = cv.imencode(".png", image, [cv.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError("无法编码输出 PNG。")
    encoded.tofile(folder / name)


def process(folder, mode, progress):
    progress("prepare", "正在核对冻结模型与运行环境", 0.)
    contract = read_json(CONTRACT)
    weights, thresholds = validate_contract(contract)
    if mode == "mars":
        video, panorama = mars.convert(folder, progress)
    else:
        video = folder / "input" / "video.mp4"
        progress("stitch", "正在匹配相邻画面的路面纹理", 0.)
        panorama = visual_stitch.stitch(video, progress)

    progress("detect", "正在加载 GPU 裂缝模型", 0.)
    device = contract["device"]
    detector = Detector(weights, device=device, imgsz=contract["imgsz"], allow_unvalidated=True,
                        nms_iou=contract["nms_iou"], thresholds=thresholds)
    if detector.thresholds != {0: contract["confidence"]}:
        raise ValueError("加载的裂缝阈值与冻结配置不匹配。")

    def infer(frame):
        return predict_frame(detector.model, frame, detector.imgsz, detector.device,
                             conf=detector.thresholds[0], nms_iou=detector.nms_iou, tta=detector.tta)

    detections = cracks.locate(panorama.image, infer, progress)
    progress("export", "正在绘制标注并保存 PNG", 0.)
    annotated, records = cracks.annotate(panorama.image, detections)
    save_png(folder, "panorama.png", panorama.image)
    save_png(folder, "annotated.png", annotated)
    height, width = annotated.shape[:2]
    scale = min(1., 200 / width, 1400 / height)
    overview = cv.resize(annotated, (max(1, round(width * scale)), max(1, round(height * scale))),
                         interpolation=cv.INTER_AREA)
    save_png(folder, "overview.png", overview)

    validate_contract(contract)
    result = dict(width=width, height=height, count=len(records), frames=len(panorama.views),
                  partial=panorama.partial, end_seconds=round(panorama.end_seconds, 3))
    report = dict(**result, mode=mode, video_sha256=digest(video),
                  model=weights.parent.parent.name, model_sha256=digest(weights),
                  confidence_threshold=detector.thresholds[0], nms_iou=detector.nms_iou,
                  formal_acceptance=False, pixel_origin="top_left", frames_zero_based=True,
                  detection_method="panorama_tiles", tile_size=cracks.TILE_SIZE,
                  tile_stride=cracks.TILE_STRIDE, refinement="centered_line_recheck",
                  branch_merge="connected_dark_lines",
                  detections=records)
    if panorama.accelerator is not None:
        report["panorama_accelerator"] = panorama.accelerator
    write_json(folder / "cracks.json", report)
    return result


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def create_app(output=None, processor=process):
    app = Flask(__name__)
    app.config.update(TRUSTED_HOSTS=["127.0.0.1", "localhost"], MAX_FORM_PARTS=12)
    output = Path(output if output is not None else ROOT / "outputs" / "road-workbench").resolve()
    output.mkdir(parents=True, exist_ok=True)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="road")
    lock = threading.RLock()
    active = set()

    def read(folder):
        path = folder / "job.json"
        if not path.is_file():
            abort(404)
        with lock:
            return json.loads(path.read_text(encoding="utf-8"))

    def update(folder, **changes):
        with lock:
            data = read(folder)
            data.update(changes)
            write_json(folder / "job.json", data)

    def run(folder, mode):
        def progress(stage, message, fraction):
            update(folder, status="running", stage=stage, message=message, fraction=fraction)

        try:
            result = processor(folder, mode, progress)
            status = "partial" if result["partial"] else "complete"
            update(folder, status=status, stage="export", message="长图已生成", fraction=1, result=result)
        except (ValueError, zipfile.BadZipFile, OSError) as error:
            app.logger.exception("Road job %s failed", folder.name)
            message = ("无法打开录制 ZIP。请检查压缩文件是否完整。"
                       if isinstance(error, zipfile.BadZipFile) else str(error))
            update(folder, status="failed", message=message)
        except Exception:
            app.logger.exception("Road job %s failed", folder.name)
            update(folder, status="failed", message="处理失败。请查看启动窗口中的错误信息，或重新导入视频。")
        finally:
            with lock:
                active.discard(folder.name)

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.post("/api/jobs")
    def create_job():
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            abort(403)
        mode = request.form.get("mode")
        if mode not in UPLOADS:
            return jsonify(message="请选择普通 MP4 或 MarsLogger 录制。"), 400
        entries = UPLOADS[mode]
        if mode == "mars":
            if request.form.get("calibration") == "checkerboard":
                entries += (("checkerboard", "checkerboard.zip"),)
            else:
                entries += (("intrinsics", "intrinsics.json"), ("joint", "joint.json"))
        uploads = []
        for field, name in entries:
            item = request.files.get(field)
            if not item or Path(item.filename).suffix.lower() != Path(name).suffix:
                return jsonify(message=f"请选择有效的 {name} 文件。"), 400
            uploads.append((item, name))
        job_id = uuid4().hex
        folder = output / job_id
        (folder / "input").mkdir(parents=True, exist_ok=False)
        try:
            for item, name in uploads:
                item.save(folder / "input" / name)
            filename = Path(uploads[0][0].filename.replace("\\", "/")).name
            job = dict(id=job_id, mode=mode, source=filename, status="queued",
                       stage="prepare", message="等待本机处理", fraction=None)
            write_json(folder / "job.json", job)
            with lock:
                active.add(job_id)
                executor.submit(run, folder, mode)
        except OSError:
            shutil.rmtree(folder, ignore_errors=True)
            app.logger.exception("Unable to save upload")
            return jsonify(message="保存录制失败。请检查剩余磁盘空间。"), 500
        return jsonify(job), 202

    def job_folder(job_id):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id):
            abort(404)
        return output / job_id

    @app.get("/api/jobs/<job_id>")
    def get_job(job_id):
        with lock:
            data = read(job_folder(job_id))
            if data["status"] not in TERMINAL and job_id not in active:
                data.update(status="failed", message="上次处理因工作台关闭而中断。请重新导入视频。")
        response = jsonify(data)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/jobs/<job_id>/files/<name>")
    def get_artifact(job_id, name):
        folder = job_folder(job_id)
        if name not in ARTIFACTS or read(folder)["status"] not in {"complete", "partial"}:
            abort(404)
        return send_from_directory(folder, name, as_attachment=request.args.get("download") == "1",
                                   download_name=ARTIFACTS[name], max_age=3600)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(2)
    app = create_app()
    if not args.no_browser:
        threading.Timer(.8, webbrowser.open, args=(f"http://127.0.0.1:{args.port}/",)).start()
    app.run(host="127.0.0.1", port=args.port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
