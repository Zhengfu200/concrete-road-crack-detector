"""Detect cracks on overlapping tiles of the delivered panorama."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .refinement import connected_branches, likely_joint, refinement_regions


TILE_SIZE = 960
TILE_STRIDE = 480


@dataclass
class Detection:
    polygon: np.ndarray
    frame: int | None
    seconds: float | None
    confidence: float
    nearly_full_frame: bool = False


def project_box(box, matrix, coverage, camera=None):
    x1, y1, x2, y2 = box
    center = ((x1 + x2) / 2, (y1 + y2) / 2)
    corners = np.float64([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    # Sample edges so radial distortion has a sensible polygon approximation.
    edges = []
    for beginning, ending in zip(corners, np.roll(corners, -1, axis=0)):
        edges.extend(np.linspace(beginning, ending, num=5, endpoint=False))
    points = np.float64([center, *edges]).reshape(-1, 1, 2)
    if camera is not None:
        intrinsics, distortion = camera
        points = cv.undistortPoints(points, intrinsics, distortion, P=intrinsics)
    coordinates = points.reshape(-1, 2)
    denominator = coordinates @ matrix[2, :2] + matrix[2, 2]
    if (not np.isfinite(denominator).all() or np.any(np.abs(denominator) < 1e-7)
            or np.any(np.sign(denominator) != np.sign(denominator[0]))):
        return None
    projected = cv.perspectiveTransform(points, matrix).reshape(-1, 2)
    if not np.isfinite(projected).all() or np.abs(projected).max() > 1e7:
        return None
    height, width = coverage.shape
    cx, cy = np.rint(projected[0]).astype(int)
    if not (0 <= cx < width and 0 <= cy < height and coverage[cy, cx]):
        return None
    hull = cv.convexHull(projected[1:].astype(np.float32)).reshape(-1, 2)
    area = cv.contourArea(hull)
    if area <= 1:
        return None
    boundary = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    visible_area, clipped = cv.intersectConvexConvex(hull, boundary)
    if clipped is None or visible_area < .5 * area:
        return None
    clipped = clipped.reshape(-1, 2)
    left, top = np.floor(clipped.min(axis=0)).astype(int).clip(0)
    right, bottom = np.minimum((width, height), np.ceil(clipped.max(axis=0)).astype(int) + 1)
    mask = np.zeros((bottom - top, right - left), dtype=np.uint8)
    local = np.round(clipped - [left, top]).astype(np.int32)
    cv.fillConvexPoly(mask, local, 255)
    supported = cv.countNonZero(cv.bitwise_and(mask, coverage[top:bottom, left:right]))
    return clipped if supported >= .5 * cv.countNonZero(mask) else None


def image_cells(polygon):
    left, top = (polygon.min(axis=0) // 256).astype(int)
    right, bottom = (polygon.max(axis=0) // 256).astype(int)
    return [(x, y) for x in range(left, right + 1) for y in range(top, bottom + 1)]


def deduplicate(detections, threshold=.45):
    # Group ordinary cross-frame duplicates by polygon IoU, in confidence order.
    grid = {}
    kept = []
    confirmed = set()
    for item in sorted(detections, key=lambda hit: (-hit.confidence, hit.frame)):
        cells = image_cells(item.polygon)
        neighbors = {index for cell in cells for index in grid.get(cell, ())}
        area = cv.contourArea(item.polygon)
        for index in sorted(neighbors):
            other, other_area = kept[index]
            if other.frame == item.frame:
                continue
            overlap, _ = cv.intersectConvexConvex(item.polygon, other.polygon)
            if overlap / (area + other_area - overlap) >= threshold:
                confirmed.add(index)
                break
        else:
            index = len(kept)
            kept.append((item, area))
            for cell in cells:
                grid.setdefault(cell, []).append(index)

    retained = []
    for index, (item, area) in enumerate(kept):
        if index in confirmed:
            retained.append(item)
            continue
        if item.nearly_full_frame:
            continue
        # A broad single-frame box may fully cover a tighter, repeatable detection
        # while having too little IoU to be grouped with it.
        neighbors = {other for cell in image_cells(item.polygon) for other in grid[cell]}
        for other_index in neighbors & confirmed:
            other, other_area = kept[other_index]
            if area >= 3 * other_area:
                overlap, _ = cv.intersectConvexConvex(item.polygon, other.polygon)
                if overlap >= .9 * other_area:
                    break
        else:
            retained.append(item)
    return sorted(retained, key=lambda hit: (hit.polygon[:, 1].mean(), hit.frame))


def _join_branches(image, detections):
    """Join intersecting arms before confidence sorting can discard a branch."""
    groups = []
    for hit in sorted(detections, key=lambda item: -item.confidence):
        box = hit.polygon[[0, 2]].ravel()
        for index in reversed(range(len(groups))):
            other = groups[index]
            previous = other.polygon[[0, 2]].ravel()
            dx, dy = _overlap(box, previous)
            if dx <= 0 or dy <= 0:
                continue
            width, height = box[2:] - box[:2]
            ow, oh = previous[2:] - previous[:2]
            # Only compare intersecting arms with different orientations or
            # a much larger enclosing prediction. Leave ordinary repeats to NMS.
            small, large = sorted((width * height, ow * oh))
            nested = dx * dy >= .8 * small and large > 2 * small
            crossing = (width >= 2 * height and oh >= 2 * ow) or (height >= 2 * width and ow >= 2 * oh)
            if not crossing and not nested:
                continue
            if not connected_branches(image, box, previous):
                continue
            groups.pop(index)
            box = np.concatenate((np.minimum(box[:2], previous[:2]), np.maximum(box[2:], previous[2:])))
            hit = _detection(box, max(hit.confidence, other.confidence))
        groups.append(hit)
    return groups


def deduplicate_tiles(detections):
    """Prefer a full branch group over a similarly scored fragment it contains."""
    kept = []
    for item in sorted(detections, key=lambda hit: -hit.confidence):
        area = cv.contourArea(item.polygon)
        fragments = []
        for index, other in enumerate(kept):
            other_area = cv.contourArea(other.polygon)
            overlap, _ = cv.intersectConvexConvex(item.polygon, other.polygon)
            if overlap <= 0:
                continue
            iou = overlap / (area + other_area - overlap)
            contained = overlap / min(area, other_area)
            if contained >= .8 and area > 2 * other_area and item.confidence >= .8 * other.confidence:
                fragments.append(index)
            elif iou >= .3 or contained >= .8:
                break
        else:
            for index in reversed(fragments):
                kept.pop(index)
            kept.append(item)
    return sorted(kept, key=lambda hit: (hit.polygon[:, 1].mean(), hit.polygon[:, 0].mean()))


def _predict_tile(image, x, y, size, predict):
    tile = image[y:y+size, x:x+size]
    height, width = tile.shape[:2]
    frame = tile[:, :, :3].copy()
    frame[tile[:, :, 3] == 0] = 114
    for category, x1, y1, x2, y2, confidence in predict(frame):
        if category != 0:
            continue
        left, top = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
        right, bottom = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
        if right <= left or bottom <= top:
            continue
        coverage = tile[top:bottom, left:right, 3]
        if np.count_nonzero(coverage) < .9 * coverage.size:
            continue
        edges = set()
        if x > 0 and left <= 8:
            edges.add("left")
        if y > 0 and top <= 8:
            edges.add("top")
        if x + width < image.shape[1] and right >= width - 8:
            edges.add("right")
        if y + height < image.shape[0] and bottom >= height - 8:
            edges.add("bottom")
        yield (x + left, y + top, x + right, y + bottom), confidence, edges


def _detection(box, confidence):
    x1, y1, x2, y2 = box
    polygon = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    return Detection(polygon, None, None, confidence)


def _overlap(a, b):
    return (max(0, min(a[2], b[2]) - max(a[0], b[0])),
            max(0, min(a[3], b[3]) - max(a[1], b[1])))


def _tile_consensus(candidates):
    # A clipped box can be recovered when a second tile sees its missing
    # end. Two copies cut off at the same edge do not confirm that end.
    for index, (box, score, edges, origin) in enumerate(candidates):
        if not edges:
            yield _detection(box, score)
            continue
        w, h = box[2] - box[0], box[3] - box[1]
        for other, other_score, other_edges, other_origin in candidates[index+1:]:
            if origin == other_origin or not other_edges or edges & other_edges:
                continue
            ow, oh = other[2] - other[0], other[3] - other[1]
            dx, dy = _overlap(box, other)
            if dx < .4 * min(w, ow) or dy < .4 * min(h, oh):
                continue
            if max(w, ow) > 2 * min(w, ow) or max(h, oh) > 2 * min(h, oh):
                continue
            merged = (min(box[0], other[0]), min(box[1], other[1]),
                      max(box[2], other[2]), max(box[3], other[3]))
            yield _detection(merged, max(score, other_score))


def _recheck_broad(image, box, predict):
    """Center a smaller view on the strongest band inside a truncated large box."""
    x1, y1, x2, y2 = box
    tile = image[y1:y2, x1:x2]
    gray = cv.GaussianBlur(cv.cvtColor(tile, cv.COLOR_BGRA2GRAY), (5, 5), 1)
    dark = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, cv.getStructuringElement(cv.MORPH_ELLIPSE, (35, 35)))
    dark[cv.erode(tile[:, :, 3], np.ones((45, 45), np.uint8)) == 0] = 0
    # Sum along the short axis so the next crop spans the road in narrow views.
    horizontal = gray.shape[0] >= gray.shape[1]
    profile = np.count_nonzero(dark > 40, axis=int(horizontal))
    support = np.convolve(profile, np.ones(60), mode="same")
    if support.max() < min(gray.shape) * 2:
        return
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    if horizontal:
        cy = y1 + int(support.argmax())
    else:
        cx = x1 + int(support.argmax())
    size = 384
    x = max(0, min(image.shape[1] - size, cx - size // 2))
    y = max(0, min(image.shape[0] - size, cy - size // 2))
    for refined, score, clipped in _predict_tile(image, x, y, size, predict):
        dx, dy = _overlap(box, refined)
        if not clipped and dx * dy > 0 and dx * dy < .5 * size ** 2:
            yield _detection(refined, score)


def _refine(image, region, predict):
    x1, y1, x2, y2 = region
    w, h = x2 - x1, y2 - y1
    size = max(320, int(1.5 * max(w, h)))
    x = max(0, min(image.shape[1] - size, x1 + (w - size) // 2))
    y = max(0, min(image.shape[0] - size, y1 + (h - size) // 2))
    for box, confidence, _ in _predict_tile(image, x, y, size, predict):
        dx, dy = _overlap(region, box)
        if dx * dy >= .5 * w * h:
            # The centered crop can still clip a long prediction. Use the
            # connected line for localization and YOLO for confirmation.
            return _detection(region, confidence)


def _merge_regions(hits):
    # A branching line can produce several nearby components when contrast
    # disappears briefly. Join them only if their local rechecks overlap.
    merged = []
    for hit in hits:
        left, top, right, bottom = hit.polygon[[0, 2]].ravel()
        score = hit.confidence
        for index in reversed(range(len(merged))):
            other = merged[index]
            x1, y1, x2, y2 = other.polygon[[0, 2]].ravel()
            dx, dy = _overlap((left, top, right, bottom), (x1, y1, x2, y2))
            if dx < .25 * min(right-left, x2-x1) or dy < .25 * min(bottom-top, y2-y1):
                continue
            merged.pop(index)
            left, top = min(left, x1), min(top, y1)
            right, bottom = max(right, x2), max(bottom, y2)
            score = max(score, other.confidence)
        merged.append(_detection((left, top, right, bottom), score))
    return merged


def _covered(image, hit):
    (x1, y1), (x2, y2) = hit.polygon[[0, 2]].astype(int)
    mask = image[y1:y2, x1:x2, 3]
    return np.count_nonzero(mask) >= .9 * mask.size


def _already_detected(region, hits):
    x1, y1, x2, y2 = region
    for hit in hits:
        dx, dy = _overlap(region, hit.polygon[[0, 2]].ravel())
        if dx * dy >= .8 * (x2 - x1) * (y2 - y1):
            return True
    return False


def locate(image, predict, progress):
    """Detect on overlapping tiles and recheck small irregular lines at higher resolution."""
    height, width = image.shape[:2]

    def origins(length):
        end = max(0, length - TILE_SIZE)
        return sorted(set(range(0, end + 1, TILE_STRIDE)) | {end})

    origins_xy = [(x, y) for y in origins(height) for x in origins(width)]
    candidates = []
    broad = []
    total = len(origins_xy)
    for done, (x, y) in enumerate(origins_xy, 1):
        for box, score, clipped in _predict_tile(image, x, y, TILE_SIZE, predict):
            area = (box[2] - box[0]) * (box[3] - box[1])
            if clipped and area > .25 * TILE_SIZE ** 2:
                broad.append(box)
            else:
                candidates.append((box, score, clipped, (x, y)))
        if done % 5 == 0 or done == total:
            progress("detect", f"已检测 {done}/{total} 个长图区域", .7 * done / total)

    hits = [hit for hit in _tile_consensus(candidates) if _covered(image, hit)]
    if total == 1:
        progress("detect", "已完成单块检测", 1.)
        return deduplicate_tiles(_join_branches(image, hits))
    progress("detect", "正在定位细小纹路", .72)
    for box in broad:
        hits.extend(_recheck_broad(image, box, predict))
    refined = []
    hits = [hit for hit in hits if not likely_joint(image, hit)]
    regions = [region for region in refinement_regions(image) if not _already_detected(region, hits)]
    for done, region in enumerate(regions, 1):
        hit = _refine(image, region, predict)
        if hit is not None:
            refined.append(hit)
        if done % 5 == 0:
            progress("detect", f"已放大复检 {done}/{len(regions)} 处纹路", .8 + .2 * done / len(regions))
    progress("detect", "正在合并跨分块标记", 1.)
    hits.extend(hit for hit in _merge_regions(refined) if _covered(image, hit))
    return deduplicate_tiles(_join_branches(image, hits))


def annotate(image, detections):
    annotated = image.copy()
    alpha = image[:, :, 3]
    thickness = max(2, min(7, round(min(image.shape[:2]) / 170)))
    records = []
    for index, hit in enumerate(detections, 1):
        contour = np.rint(hit.polygon).astype(np.int32)
        cv.polylines(annotated, [contour], True, (47, 46, 41, 255), thickness + 2, cv.LINE_AA)
        cv.polylines(annotated, [contour], True, (54, 170, 255, 255), thickness, cv.LINE_AA)
        left, top = contour.min(axis=0)
        font_scale = max(.38, thickness * .19)
        label = str(index)
        (text_width, text_height), baseline = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        x = min(left, max(0, image.shape[1] - text_width - 8))
        y = min(top, max(0, image.shape[0] - text_height - baseline - 6))
        cv.rectangle(annotated, (x, y), (x + text_width + 7, y + text_height + baseline + 5),
                     (54, 170, 255, 255), -1)
        cv.putText(annotated, label, (x + 4, y + text_height + 2), cv.FONT_HERSHEY_SIMPLEX,
                   font_scale, (35, 34, 31, 255), 1, cv.LINE_AA)
        records.append(dict(id=index, frame=hit.frame, seconds=None if hit.seconds is None else round(hit.seconds, 3),
                            confidence=round(hit.confidence, 5), polygon=hit.polygon.round(2).tolist()))
    annotated[:, :, 3] = alpha
    return annotated, records
