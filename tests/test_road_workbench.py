import hashlib
from io import BytesIO
import json
import time
from zipfile import ZipFile

import cv2 as cv
import numpy as np
import pytest

from road_workbench import mars, visual_stitch
from road_workbench.cracks import Detection, annotate, deduplicate, locate, project_box
from road_workbench.server import create_app


def make_video(path, blank_tail=0):
    random = np.random.default_rng(28)
    texture = random.integers(60, 215, (620, 240), dtype=np.uint8)
    texture = cv.GaussianBlur(texture, (3, 3), 0)
    height, width, fps, frames = 240, 240, 30, 49
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for frame in range(frames):
            top = frame * 6
            section = texture[top:top + height]
            writer.write(cv.cvtColor(section, cv.COLOR_GRAY2BGR))
        for _ in range(blank_tail):
            writer.write(np.zeros((height, width, 3), dtype=np.uint8))
    finally:
        writer.release()
    return frames, fps


def test_visual_stitch_and_disconnection(tmp_path):
    video = tmp_path / "road.mp4"
    make_video(video, blank_tail=10)
    result = visual_stitch.stitch(video, lambda *_: None)
    assert result.partial
    assert result.views[-1].index == 48
    assert result.image.shape[0] > result.image.shape[1] * 1.5
    assert np.any(result.image[:, :, 3] == 0)
    assert np.any(result.image[:, :, 3] == 255)
    # The same world point appears six pixels higher per successive video frame.
    first, second = result.views[0], result.views[1]
    a = cv.perspectiveTransform(np.float64([[[100, 180]]]), first.matrix)
    b = cv.perspectiveTransform(np.float64([[[100, 180 - second.index * 6]]]), second.matrix)
    np.testing.assert_allclose(a, b, atol=2)


def test_project_filter_deduplicate_and_preserve_alpha():
    image = np.zeros((200, 100, 4), dtype=np.uint8)
    image[20:180, 10:90, 3] = 255
    coverage = image[:, :, 3].copy()
    shift = np.float64([[1, 0, 10], [0, 1, 20], [0, 0, 1]])
    camera = (np.float64([[90, 0, 50], [0, 90, 100], [0, 0, 1]]), np.zeros(5))
    low = project_box((12, 30, 43, 62), shift, coverage, camera)
    high = project_box((13, 31, 44, 63), shift, coverage)
    other = project_box((14, 95, 43, 119), shift, coverage)
    assert project_box((0, 0, 7, 10), np.eye(3), coverage) is None
    np.testing.assert_allclose(low.min(axis=0), [22, 50])
    kept = deduplicate([Detection(low, 1, .1, .4), Detection(high, 2, .2, .8),
                        Detection(other, 3, .3, .9)])
    assert [hit.frame for hit in kept] == [2, 3]
    rendered, records = annotate(image, kept)
    np.testing.assert_array_equal(rendered[:, :, 3], coverage)
    assert [item["id"] for item in records] == [1, 2]
    assert np.any(rendered[:, :, 2] > 0)


def test_deduplicate_prefers_a_confirmed_tight_box_to_an_unsupported_broad_box():
    def hit(frame, confidence, left, top, right, bottom, nearly_full_frame=False):
        polygon = np.float32([[left, top], [right, top], [right, bottom], [left, bottom]])
        return Detection(polygon, frame, frame / 30, confidence, nearly_full_frame)

    tight = hit(10, .58, 10, 24, 110, 32)
    repeat = hit(15, .55, 10, 26, 110, 34)
    broad = hit(15, .74, 8, 20, 115, 96)
    crossing = hit(20, .8, 15, 10, 22, 50)
    full_frame_noise = hit(30, .51, 4, 121, 120, 235, nearly_full_frame=True)
    full_frame_supported = hit(40, .7, 4, 260, 120, 375, nearly_full_frame=True)
    full_frame_repeat = hit(45, .6, 3, 265, 115, 371)

    assert [item.frame for item in deduplicate([tight, broad])] == [10, 15]
    assert [item.frame for item in deduplicate([
        tight, repeat, broad, crossing, full_frame_noise, full_frame_supported, full_frame_repeat
    ])] == [10, 20, 40]


def test_panorama_detection_filters_transparency_and_deduplicates_tiles():
    image = np.zeros((960, 1680, 4), dtype=np.uint8)
    image[:, :, 3] = 255
    image[:100, :100, 3] = 0
    calls = []

    def predict(tile):
        calls.append(tile.copy())
        if len(calls) == 1:
            return [[0, 10, 10, 90, 90, .9], [0, 750, 200, 850, 300, .8]]
        if len(calls) == 2:
            return [[0, 270, 200, 370, 300, .7], [0, 0, 400, 90, 500, .9]]
        return [[0, 30, 200, 130, 300, .6], [0, 870, 500, 960, 600, .8]]

    hits = locate(image, predict, lambda *_: None)
    assert len(calls) == 3
    assert calls[0][0, 0].tolist() == [114, 114, 114]
    assert len(hits) == 2
    _, records = annotate(image, hits)
    assert all(hit["frame"] is None and hit["seconds"] is None for hit in records)
    assert records[0]["polygon"] == [[750, 200], [850, 200], [850, 300], [750, 300]]
    assert records[0]["confidence"] == .8
    assert records[1]["polygon"] == [[1590, 500], [1680, 500], [1680, 600], [1590, 600]]


def test_complementary_tile_fragments_recover_one_box_and_preserve_parallel_cracks():
    image = np.full((320, 1440, 4), 255, dtype=np.uint8)
    predictions = iter([
        [[0, 270, 70, 960, 93, .74], [0, 295, 135, 960, 165, .70]],
        [[0, 0, 69, 700, 91, .67], [0, 0, 135, 710, 164, .55]],
    ])
    hits = locate(image, lambda tile: next(predictions), lambda *_: None)
    assert len(hits) == 2
    assert hits[0].polygon[[0, 2]].tolist() == [[270, 69], [1180, 93]]
    assert hits[1].polygon[[0, 2]].tolist() == [[295, 135], [1190, 165]]


def test_recheck_requires_model_confirmation_and_combines_overlapping_branches(monkeypatch):
    image = np.full((1200, 600, 4), 255, dtype=np.uint8)
    regions = [(130, 230, 320, 400), (280, 300, 420, 355), (420, 10, 580, 150)]
    monkeypatch.setattr("road_workbench.cracks.refinement_regions", lambda _: regions)
    predictions = iter([[], [], [[0, 0, 0, 320, 320, .64]], [[0, 25, 30, 300, 300, .72]], []])
    hits = locate(image, lambda tile: next(predictions), lambda *_: None)
    assert len(hits) == 1
    assert hits[0].polygon[[0, 2]].tolist() == [[130, 230], [420, 400]]
    assert hits[0].confidence == .72


def test_recheck_recovers_dark_line_in_broad_clipped_box(monkeypatch):
    image = np.full((1500, 450, 4), 255, dtype=np.uint8)
    cv.line(image, (45, 603), (405, 637), (20, 20, 20, 255), 8)
    monkeypatch.setattr("road_workbench.cracks.refinement_regions", lambda _: [])
    predictions = iter([[[0, 10, 200, 440, 960, .37]], [], [], [[0, 14, 147, 373, 246, .6]]])
    hits = locate(image, lambda tile: next(predictions), lambda *_: None)
    assert len(hits) == 1
    assert hits[0].polygon[0, 1] < 603 < 637 < hits[0].polygon[2, 1]


def test_complete_crack_takes_priority_over_refinement_fragments(monkeypatch):
    image = np.full((1200, 600, 4), 255, dtype=np.uint8)
    monkeypatch.setattr("road_workbench.cracks.refinement_regions",
                        lambda _: [(80, 200, 220, 240), (280, 190, 420, 255)])
    predictions = iter([[[0, 30, 170, 525, 270, .9]], []])
    hits = locate(image, lambda tile: next(predictions), lambda *_: None)
    assert len(hits) == 1
    assert hits[0].polygon[[0, 2]].tolist() == [[30, 170], [525, 270]]


def test_branch_group_is_not_lost_to_a_slightly_stronger_nested_fragment():
    image = np.full((420, 420, 4), 255, dtype=np.uint8)
    boxes = [[0, 110, 15, 130, 400, .64], [0, 106, 10, 381, 401, .60]]
    hits = locate(image, lambda _: boxes, lambda *_: None)
    assert len(hits) == 1
    assert hits[0].polygon[[0, 2]].tolist() == [[106, 10], [381, 401]]


def test_join_branch_boxes_requires_connected_pixels():
    image = np.full((420, 420, 4), 255, dtype=np.uint8)
    boxes = [[0, 80, 20, 120, 390, .72], [0, 80, 170, 390, 210, .54]]
    cv.line(image, (100, 20), (100, 389), (40, 40, 40, 255), 3)
    cv.line(image, (160, 190), (389, 190), (40, 40, 40, 255), 3)
    assert len(locate(image, lambda _: boxes, lambda *_: None)) == 2

    cv.line(image, (100, 190), (160, 190), (40, 40, 40, 255), 3)
    hits = locate(image, lambda _: boxes, lambda *_: None)
    assert len(hits) == 1
    assert hits[0].polygon[[0, 2]].tolist() == [[80, 20], [390, 390]]


def test_nested_branch_requires_visual_support_for_lower_score():
    image = np.full((420, 420, 4), 255, dtype=np.uint8)
    boxes = [[0, 90, 20, 110, 390, .8], [0, 80, 20, 390, 390, .48]]
    cv.line(image, (100, 20), (100, 389), (40, 40, 40, 255), 3)
    before = locate(image, lambda _: boxes, lambda *_: None)
    assert before[0].polygon[2, 0] == 110
    cv.line(image, (100, 190), (389, 190), (40, 40, 40, 255), 3)
    after = locate(image, lambda _: boxes, lambda *_: None)
    assert len(after) == 1
    assert after[0].polygon[2, 0] == 390


def make_mars_job(folder):
    incoming = folder / "input"
    incoming.mkdir(parents=True)
    video = folder / "fixture.mp4"
    frames, fps = make_video(video)
    origin = 1_800_000_000_000_000_000
    timestamp = "\n".join(str(origin + round(index * 1e9 / fps)) for index in range(frames))
    imu = "\n".join(f"{origin + step * 10_000_000},0,0,0,0,0,-9.81"
                    for step in range(-10, 180))
    with ZipFile(incoming / "recording.zip", "w") as archive:
        archive.write(video, "recording/movie.mp4")
        archive.writestr("recording/frame_timestamps.txt", "Timestamp\n" + timestamp)
        archive.writestr("recording/gyro_accel.csv", "Timestamp,gx,gy,gz,ax,ay,az\n" + imu)
        archive.writestr("recording/movie_metadata.csv", "Timestamp[nanosec]\n")
    intrinsics = dict(K=[[230, 0, 119.5], [0, 230, 119.5], [0, 0, 1]],
                      dist=[0, 0, 0, 0, 0], image_size=[240, 240], validated=True)
    raw = json.dumps(intrinsics).encode()
    (incoming / "intrinsics.json").write_bytes(raw)
    joint = dict(rotation_validated=True, time_offset_validated=True, gravity_direction_validated=True,
                 time_offset_camera_minus_imu_s=0., rotation_imu_to_camera=np.eye(3).tolist(),
                 gyro_bias_imu_rad_s=[0., 0., 0.], input_sha256={"intrinsics.json": hashlib.sha256(raw).hexdigest()})
    (incoming / "joint.json").write_text(json.dumps(joint), encoding="utf-8")


def test_mars_upstream_projection_and_calibration_mismatch(tmp_path):
    make_mars_job(tmp_path)
    video, result = mars.convert(tmp_path, lambda *_: None)
    assert video.is_file()
    assert not result.partial
    assert result.camera is not None
    assert result.views[0].index == 0
    assert result.views[-1].index == 48
    assert result.image.shape[0] > result.image.shape[1]
    assert np.any(result.image[:, :, 3] == 255)

    wrong = tmp_path / "wrong"
    make_mars_job(wrong)
    intrinsics = wrong / "input" / "intrinsics.json"
    intrinsics.write_text(intrinsics.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="different intrinsics"):
        mars.convert(wrong, lambda *_: None)


def test_missing_and_unsafe_mars_archive(tmp_path):
    archive_path = tmp_path / "missing.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("movie.mp4", "sample")
    with pytest.raises(ValueError, match="缺少"):
        mars.extract_recording(archive_path, tmp_path / "recording")
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("../movie.mp4", "sample")
    with pytest.raises(ValueError, match="路径"):
        mars.extract_recording(archive_path, tmp_path / "recording")


def test_job_submission_status_and_download(tmp_path):
    def processor(folder, mode, progress):
        assert mode == "video"
        assert (folder / "input" / "video.mp4").read_bytes() == b"video"
        progress("stitch", "testing", .5)
        (folder / "annotated.png").write_bytes(b"png")
        return dict(partial=False, count=3)

    client = create_app(tmp_path, processor).test_client()
    assert client.post("/api/jobs", data={"mode": "video"}).status_code == 400
    created = client.post("/api/jobs", data={"mode": "video", "video": (BytesIO(b"video"), "road.mp4")})
    assert created.status_code == 202
    url = "/api/jobs/" + created.json["id"]
    for _ in range(40):
        response = client.get(url)
        assert response.status_code == 200
        if response.json["status"] == "complete":
            break
        time.sleep(.025)
    assert response.json["result"]["count"] == 3
    with client.get(url + "/files/annotated.png?download=1") as downloaded:
        assert downloaded.data == b"png"
        assert downloaded.headers["Content-Disposition"].startswith("attachment;")
    assert client.get(url + "/files/job.json").status_code == 404
