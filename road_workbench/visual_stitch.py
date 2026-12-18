"""Frame registration and rendering for road videos without sensor logs."""
from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np


MAX_SIDE = 28_000
MAX_PIXELS = 32_000_000


@dataclass
class View:
    index: int
    seconds: float
    matrix: np.ndarray


@dataclass
class Panorama:
    image: np.ndarray
    views: list[View]
    partial: bool
    end_seconds: float
    camera: tuple[np.ndarray, np.ndarray] | None = None
    accelerator: dict[str, str | None] | None = None


def open_video(path, encoded=False):
    capture = cv.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError("无法打开视频。请检查文件是否完整，或重新导出为 H.264 MP4。")
    capture.set(cv.CAP_PROP_ORIENTATION_AUTO, int(not encoded))
    return capture


def features(frame, size, sift, mask):
    gray = cv.cvtColor(cv.resize(frame, size, interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
    keys, descriptors = sift.detectAndCompute(gray, mask)
    points = np.float32([key.pt for key in keys]).reshape(-1, 2)
    return points, descriptors


def estimate(previous, current, size, matcher):
    """Fit a similarity with overlap and inlier checks to limit perspective drift."""
    old, old_desc = previous
    new, new_desc = current
    if old_desc is None or new_desc is None or min(len(old), len(new)) < 16:
        return None
    matches = []
    for pair in matcher.knnMatch(new_desc, old_desc, k=2):
        if len(pair) == 2 and pair[0].distance < .75 * pair[1].distance:
            matches.append(pair[0])
    if len(matches) < 16:
        return None
    # A feature in the anchor frame can provide only one observation.
    unique = {}
    for match in sorted(matches, key=lambda item: item.distance):
        unique.setdefault(match.trainIdx, match)
    matches = list(unique.values())
    if len(matches) < 16:
        return None
    src = np.float32([new[match.queryIdx] for match in matches])
    dst = np.float32([old[match.trainIdx] for match in matches])
    affine, inliers = cv.estimateAffinePartial2D(src, dst, ransacReprojThreshold=3.0)
    if affine is None:
        return None
    good = inliers.ravel().astype(bool)
    if good.sum() < 12 or good.mean() < .45:
        return None
    width, height = size
    span = np.ptp(src[good], axis=0)
    scale = np.linalg.norm(affine[:, 0])
    angle = math.atan2(affine[1, 0], affine[0, 0])
    center = np.float64([width / 2, height * .65, 1])
    displacement = np.linalg.norm(affine @ center - center[:2])
    if (np.any(span < np.array(size) * .1) or not .78 <= scale <= 1.28
            or abs(angle) > math.radians(25) or displacement > min(size) * .58):
        return None
    return np.vstack([affine, [0, 0, 1]])


def frame_time(capture, index, fps, start):
    pts = capture.get(cv.CAP_PROP_POS_MSEC) / 1000
    return pts - start if np.isfinite(pts) and pts > start else index / fps


def register(path, progress):
    capture = open_video(path)
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError("视频中没有可解码的画面。")
        height, width = frame.shape[:2]
        if min(width, height) < 64:
            raise ValueError("视频画面太小，无法可靠匹配路面纹理。")
        fps = capture.get(cv.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else 30
        expected = int(capture.get(cv.CAP_PROP_FRAME_COUNT))
        start = capture.get(cv.CAP_PROP_POS_MSEC) / 1000
        factor = min(1, 720 / max(width, height))
        size = (round(width * factor), round(height * factor))
        mask = np.zeros(size[::-1], dtype=np.uint8)
        mask[round(size[1] * .35):] = 255
        sift = cv.SIFT_create(nfeatures=1300, contrastThreshold=.018)
        matcher = cv.BFMatcher()
        anchor = features(frame, size, sift, mask)
        views = [View(0, 0., np.eye(3))]
        stride = max(2, min(8, round(fps / 6)))
        buffered = [None]
        index = 0
        ended = False
        partial = False
        while True:
            last = views[-1]
            while index - last.index < stride and not ended:
                ok, frame = capture.read()
                if ok:
                    index += 1
                    buffered.append((frame_time(capture, index, fps, start),
                                     cv.resize(frame, size, interpolation=cv.INTER_AREA)))
                else:
                    ended = True
            gap = index - last.index
            if gap == 0:
                partial = expected > index + 2
                break
            distances = sorted({gap, max(1, gap // 2), 1}, reverse=True)
            for distance in distances:
                seconds, small = buffered[distance]
                current = features(small, size, sift, mask)
                transform = estimate(anchor, current, size, matcher)
                if transform is None:
                    continue
                matrix = last.matrix @ transform
                if not .4 <= np.linalg.norm(matrix[:2, 0]) <= 2.5:
                    continue
                views.append(View(last.index + distance, seconds, matrix))
                buffered = [None] + buffered[distance + 1:]
                anchor = current
                break
            else:
                partial = True
                break
            if len(views) % 10 == 0:
                progress("stitch", f"已配准至 {views[-1].seconds:.1f} 秒",
                         .55 * min(1., index / max(expected - 1, index)))
        if len(views) < 2:
            raise ValueError("找不到足够的相邻路面纹理。请选择画面连续、重叠清晰的近地视频。")
        return views, size, (width, height), partial
    finally:
        capture.release()


def geometry(views, working, original):
    width, height = working
    center = np.array([width / 2, height * .65, 1.])
    centers = np.array([(view.matrix @ center)[:2] for view in views])
    displacement = np.linalg.norm(centers - centers[0], axis=1)
    if displacement.max() < min(working) * .12:
        raise ValueError("画面中的路面移动距离太短。请使用沿道路连续移动的录制。")
    travel = centers[displacement.argmax()] - centers[0]
    angle = math.atan2(travel[0], travel[1])
    cosine, sine = math.cos(angle), math.sin(angle)
    rotate = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1.]])
    terrain = np.float32([[0, height * .35], [width - 1, height * .35],
                          [width - 1, height - 1], [0, height - 1]])
    bounds = np.concatenate([
        cv.perspectiveTransform(terrain[None], rotate @ view.matrix)[0] for view in views
    ])
    low = bounds.min(axis=0)
    extent = np.maximum(bounds.max(axis=0) - low, 1)
    padded = extent + 6
    scale = min(original[0] / width, 1280 / max(working), (MAX_SIDE - 4) / padded.max(),
                math.sqrt((MAX_PIXELS - 2 * MAX_SIDE) / padded.prod()))
    canvas = np.array([[scale, 0, 2 - scale * low[0]],
                       [0, scale, 2 - scale * low[1]], [0, 0, 1.]])
    dimensions = tuple(np.ceil(extent * scale + 5).astype(int))
    shrink_x, shrink_y = np.divide(working, original)
    shrink = np.array([[shrink_x, 0, (shrink_x - 1) / 2],
                       [0, shrink_y, (shrink_y - 1) / 2], [0, 0, 1.]])
    mapped = [View(view.index, view.seconds, canvas @ rotate @ view.matrix @ shrink)
              for view in views]
    return mapped, dimensions


def read_views(path, views, encoded=False):
    capture = open_video(path, encoded)
    try:
        current = -1
        for view in views:
            while current < view.index:
                if not capture.grab():
                    raise ValueError(f"读取视频第 {view.index} 帧时提前结束。")
                current += 1
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError(f"无法解码视频第 {view.index} 帧。")
            yield view, frame
    finally:
        capture.release()


def render(path, views, dimensions, original, progress):
    width, height = original
    canvas_width, canvas_height = dimensions
    canvas = np.zeros((canvas_height, canvas_width, 4), dtype=np.uint8)
    best = np.zeros(canvas.shape[:2], dtype=np.uint8)
    start = round(height * .35)
    terrain = np.float32([[0, start], [width - 1, start], [width - 1, height - 1], [0, height - 1]])
    mask = np.zeros((height + 2, width + 2), dtype=np.uint8)
    mask[start + 1:height + 1, 1:width + 1] = 255
    distance = cv.distanceTransform(mask, cv.DIST_L2, 3)[1:-1, 1:-1]
    score = np.uint8(np.minimum(distance * (255 / max(distance.max(), 1)), 255))
    score[start:] = np.maximum(score[start:], 1)
    for number, (view, image) in enumerate(read_views(path, views), 1):
        points = cv.perspectiveTransform(terrain[None], view.matrix)[0]
        left, top = np.maximum(0, np.floor(points.min(axis=0)).astype(int))
        right, bottom = np.minimum(dimensions, np.ceil(points.max(axis=0)).astype(int) + 1)
        shift = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1.]])
        transform = (shift @ view.matrix)[:2]
        size = (int(right - left), int(bottom - top))
        quality = cv.warpAffine(score, transform, size, flags=cv.INTER_NEAREST)
        region = np.s_[top:bottom, left:right]
        previous = best[region]
        take = quality > previous
        if np.any(take):
            warped = cv.warpAffine(image, transform, size, flags=cv.INTER_LINEAR)
            cropped = canvas[region]
            cropped[take, :3] = warped[take]
            cropped[take, 3] = 255
            previous[take] = quality[take]
        if number % 10 == 0 or number == len(views):
            progress("stitch", f"绘制长图 {number}/{len(views)} 帧", .55 + .45 * number / len(views))
    return canvas


def stitch(path, progress):
    views, working, original, partial = register(path, progress)
    views, dimensions = geometry(views, working, original)
    image = render(path, views, dimensions, original, progress)
    return Panorama(image, views, partial, views[-1].seconds)
