"""Find small oblique or branching dark lines for a second, centered YOLO pass."""
import cv2 as cv
import numpy as np


def _line_response(gray):
    # Compare a short line with both its flanks. A single brightness step
    # (e.g. the edge of a shadow) should not trigger a recheck.
    axial = np.zeros_like(gray)
    oblique = np.zeros_like(gray)
    for direction in range(12):
        angle = direction * np.pi / 12
        dx, dy = np.cos(angle), np.sin(angle)
        x, y = round(15 * dx), round(15 * dy)
        kernel = np.zeros((31, 31), np.float32)
        cv.line(kernel, (15 - x, 15 - y), (15 + x, 15 + y), 1)
        mean = cv.filter2D(gray, -1, kernel / kernel.sum())
        offset = (round(5 * dx), round(-5 * dy))
        flank = np.minimum(np.roll(mean, offset, (0, 1)),
                           np.roll(mean, (-offset[0], -offset[1]), (0, 1)))
        response = cv.subtract(flank, mean)
        target = axial if direction in (0, 6) else oblique
        np.maximum(target, response, out=target)

    # Avoid scheduling extra crops along straight slab joints. The regular
    # detector still sees horizontal and vertical cracks.
    oblique[cv.dilate(axial, np.ones((5, 5), np.uint8)) >= oblique] = 0
    oblique[cv.subtract(cv.blur(gray, (45, 45)), gray) < 12] = 0
    oblique[:5] = oblique[-5:] = 0
    oblique[:, :5] = oblique[:, -5:] = 0
    return oblique >= 13


def connected_branches(image, first, second):
    """Check for one sparse dark component extending through both proposed arms."""
    a, b = first.astype(int), second.astype(int)
    left, top = np.minimum(a[:2], b[:2])
    right, bottom = np.maximum(a[2:], b[2:])
    crop = image[top:bottom, left:right]
    if np.count_nonzero(crop[:, :, 3]) < .9 * crop.shape[0] * crop.shape[1]:
        return False
    gray = cv.GaussianBlur(cv.cvtColor(crop, cv.COLOR_BGRA2GRAY), (3, 3), .8)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15))
    dark = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, kernel)
    valid = cv.erode(crop[:, :, 3], kernel)
    mask = ((dark >= 24) & (valid > 0)).astype(np.uint8)
    joined = cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
    _, labels, stats, _ = cv.connectedComponentsWithStats(joined)
    # A component must pass through the intersection. Reject dense texture
    # and components that only follow one of the two boxes.
    x, y = np.maximum(a[:2], b[:2]) - (left, top)
    r, s = np.minimum(a[2:], b[2:]) - (left, top)
    for index in np.unique(labels[y:s, x:r]):
        if index == 0:
            continue
        _, _, width, height, area = stats[index]
        if (width >= .8 * crop.shape[1] and height >= .8 * crop.shape[0]
                and area <= .35 * width * height):
            return True
    return False


def likely_joint(image, hit):
    """Flag weak long boxes whose dark pixels follow a ruler-straight line."""
    (x1, y1), (x2, y2) = hit.polygon[[0, 2]].astype(int)
    w, h = x2 - x1, y2 - y1
    if hit.confidence >= .35 or max(w, h) < 300 or max(w, h) < 3 * min(w, h):
        return False
    crop = image[y1:y2, x1:x2]
    if h > w:
        crop = crop.transpose(1, 0, 2)
    gray = cv.GaussianBlur(cv.cvtColor(crop, cv.COLOR_BGRA2GRAY), (5, 5), 1)
    dark = cv.subtract(cv.blur(gray, (5, 21)), gray)
    dark[cv.erode(crop[:, :, 3], np.ones((11, 11), np.uint8)) == 0] = 0
    columns = np.flatnonzero(dark.max(axis=0) >= 14)
    if len(columns) < .6 * gray.shape[1]:
        return False
    rows = dark[:, columns].argmax(axis=0)
    points = np.column_stack((columns, rows)).astype(np.float32)
    dx, dy, x, y = cv.fitLine(points, cv.DIST_L1, 0, .01, .01).ravel()
    distance = np.abs((columns - x) * dy - (rows - y) * dx)
    return np.count_nonzero(distance < 4) >= .6 * gray.shape[1]


def refinement_regions(image):
    """Return candidate bounds, never final detections, in panorama pixels."""
    height, width = image.shape[:2]
    # Process overlapping bands to bound the memory used by convolution and
    # connected components. Only the band owning the center emits a region.
    band = max(960, 5_000_000 // width)
    for start in range(0, height, band):
        top = max(0, start - 480)
        strip = image[top:start + band + 480]
        gray = cv.GaussianBlur(cv.cvtColor(strip, cv.COLOR_BGRA2GRAY), (5, 5), 1)
        valid = cv.erode(strip[:, :, 3], np.ones((101, 101), np.uint8))
        ridge = _line_response(gray) & (valid > 0)
        joined = cv.dilate(ridge.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (21, 21)))
        _, labels, stats, _ = cv.connectedComponentsWithStats(joined)
        for index, stat in enumerate(stats[1:], 1):
            x, y, w, h, area = map(int, stat)
            if not start <= top + y + h // 2 < start + band:
                continue
            # Skip short flecks, busy textures and panorama-scale structures.
            span = max(w, h)
            if not 115 <= span <= 640 or area > .48 * w * h:
                continue
            roi = np.s_[y:y+h, x:x+w]
            pixels = ridge[roi] & (labels[roi] == index)
            if np.count_nonzero(pixels) < span:
                continue
            # Painted stripes can contain dense dark but very bright grooves.
            surroundings = gray[max(0, y-100):y+h+100, max(0, x-100):x+w+100]
            if np.median(gray[roi][pixels]) > np.median(surroundings) - 18:
                continue
            yield x, y + top, x + w, y + top + h
