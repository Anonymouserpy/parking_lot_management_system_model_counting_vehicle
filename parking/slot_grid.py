"""Capacity grid shape helper for the 2D layout, plus legacy helpers.

The old ParkingSpace helpers stay at the bottom for detector.py.
"""

import json
import math

import numpy as np

DEFAULT_GRID_ROWS = 2


def grid_shape(total, grid_rows=0, grid_cols=0):
    """Return (rows, cols) for one lot's slot grid.

    Default is 2 rows x N cols (6 -> 2x3, 8 -> 2x4, 10 -> 2x5).
    grid_rows and grid_cols override the default when set.
    """
    total = max(0, int(total or 0))
    if total <= 0:
        return 0, 0
    rows = int(grid_rows or 0)
    cols = int(grid_cols or 0)
    if rows > 0 and cols > 0:
        # Always have enough cells for every space.
        rows = max(rows, int(math.ceil(total / float(cols))))
        return rows, cols
    if rows > 0:
        return rows, int(math.ceil(total / float(rows)))
    if cols > 0:
        return int(math.ceil(total / float(cols))), cols
    rows = DEFAULT_GRID_ROWS
    cols = int(math.ceil(total / float(rows)))
    return rows, cols


# ROI coordinates saved by detector.py are assumed to use this resolution,
# unless they are larger than it.
ROI_REFERENCE_WIDTH = 1280
ROI_REFERENCE_HEIGHT = 720

# Known placeholder polygon that must not be used as a real slot.
PLACEHOLDER_ROI = [[100, 200], [400, 200], [400, 500], [100, 500]]

MARGIN_X_RATIO = 0.04
MARGIN_Y_RATIO = 0.05
LANE_GAP_RATIO = 0.08
# Grid fallback covers the middle floor area where the toy vehicles sit.
FLOOR_TOP_RATIO = 0.30
FLOOR_BOTTOM_RATIO = 0.92


def _parse_roi(space):
    """Return a list of [x, y] floats from space.roi_coords, or None."""
    try:
        raw = space.get_roi()
    except (ValueError, TypeError, AttributeError):
        return None
    if not raw or len(raw) < 3:
        return None
    points = []
    for point in raw:
        try:
            x, y = point[0], point[1]
            points.append([float(x), float(y)])
        except (TypeError, ValueError, IndexError):
            return None
    return points


def _roi_key(points):
    return tuple((round(x, 1), round(y, 1)) for x, y in points)


def _is_placeholder(points):
    if len(points) != len(PLACEHOLDER_ROI):
        return False
    return _roi_key(points) == _roi_key(PLACEHOLDER_ROI)


def _usable_rois(spaces):
    """Return {space_id: points} for unique, non-placeholder ROIs only."""
    parsed = {}
    counts = {}
    for space in spaces:
        points = _parse_roi(space)
        if points is None:
            continue
        key = _roi_key(points)
        counts[key] = counts.get(key, 0) + 1
        parsed[space.space_id] = (key, points)

    usable = {}
    for space_id, (key, points) in parsed.items():
        if counts.get(key, 0) > 1:
            continue  # Duplicate ROI shared by several spaces: ignore it.
        if _is_placeholder(points):
            continue
        usable[space_id] = points
    return usable


def _scale_roi(points, frame_w, frame_h):
    """Fit a saved ROI polygon to the current frame size."""
    max_x = max(x for x, _ in points)
    max_y = max(y for _, y in points)
    if max_x <= frame_w and max_y <= frame_h:
        # ROI already fits this frame: use it as-is.
        ref_w, ref_h = float(frame_w), float(frame_h)
    else:
        # ROI is larger than the frame: scale it down proportionally.
        ref_w = max(float(ROI_REFERENCE_WIDTH), max_x)
        ref_h = max(float(ROI_REFERENCE_HEIGHT), max_y)
    sx = frame_w / ref_w
    sy = frame_h / ref_h
    polygon = []
    for x, y in points:
        nx = max(0, min(frame_w - 1, int(round(x * sx))))
        ny = max(0, min(frame_h - 1, int(round(y * sy))))
        polygon.append([nx, ny])
    return polygon


def compute_grid_polygon(row_number, column_index, max_row, max_col, frame_w, frame_h):
    """Compute one slot box from 1-indexed row (top-down) and column (left-right)."""
    rows = max(1, int(max_row))
    cols = max(1, int(max_col))
    row = max(1, min(rows, int(row_number or 1))) - 1
    col = max(1, min(cols, int(column_index or 1))) - 1

    margin_x = max(4.0, frame_w * MARGIN_X_RATIO)
    # Horizontal driving lane gap between rows.
    lane_gap = frame_h * LANE_GAP_RATIO if rows > 1 else 0.0
    floor_top = frame_h * FLOOR_TOP_RATIO
    floor_bottom = frame_h * FLOOR_BOTTOM_RATIO

    usable_w = frame_w - 2.0 * margin_x
    usable_h = (floor_bottom - floor_top) - lane_gap * (rows - 1)
    usable_h = max(1.0, usable_h)
    cell_w = usable_w / cols
    cell_h = usable_h / rows
    # No inner gap: adjacent slots share edges and cover the whole floor band.
    pad_x = 0.0
    pad_y = 0.0

    x1 = margin_x + col * cell_w + pad_x
    x2 = margin_x + (col + 1) * cell_w - pad_x
    y1 = floor_top + row * (cell_h + lane_gap) + pad_y
    y2 = floor_top + row * (cell_h + lane_gap) + cell_h - pad_y

    x1 = max(0, min(frame_w - 1, int(round(x1))))
    x2 = max(0, min(frame_w - 1, int(round(x2))))
    y1 = max(0, min(frame_h - 1, int(round(y1))))
    y2 = max(0, min(frame_h - 1, int(round(y2))))
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def build_grid_slots(spaces, frame_w, frame_h):
    """Build slot dicts for ALL spaces using row/column grid or unique ROI."""
    spaces = list(spaces)
    items = []
    if not spaces or frame_w <= 0 or frame_h <= 0:
        return items

    max_row = max(max(1, int(s.row_number or 1)) for s in spaces)
    max_col = max(max(1, int(s.column_index or 1)) for s in spaces)
    usable_rois = _usable_rois(spaces)

    for space in spaces:
        if space.space_id in usable_rois:
            polygon = _scale_roi(usable_rois[space.space_id], frame_w, frame_h)
            source = "roi"
        else:
            polygon = compute_grid_polygon(
                space.row_number, space.column_index,
                max_row, max_col, frame_w, frame_h,
            )
            source = "grid"
        contour = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
        items.append({
            "space": space,
            "label": space.slot_label or f"S{space.space_id}",
            "row_number": max(1, int(space.row_number or 1)),
            "column_index": max(1, int(space.column_index or 1)),
            "polygon": polygon,
            "contour": contour,
            "source": source,
        })
    return items
