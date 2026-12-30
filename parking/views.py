import csv
import math
import os
import threading
import time
import urllib.request
from urllib.parse import urlencode
from datetime import datetime, timedelta

import cv2
import numpy as np
from django.conf import settings
from django.contrib import messages
from django.contrib.auth import get_user_model
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import AuthenticationForm
from django.contrib.auth.views import LoginView, LogoutView
from django.core.exceptions import ValidationError
from django.db import close_old_connections
from django.utils import timezone
from django.http import Http404, HttpResponse, JsonResponse, StreamingHttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_POST
from .decorators import admin_or_redirect
from .forms import ParkingLotForm, UserForm
from .models import (
    ParkingLot, LotOccupancyLog, UserProfile,
    get_user_profile, is_guard, is_system_admin, visible_lots_for,
)

User = get_user_model()


# COCO vehicle class IDs: car=2, motorcycle=3, bus=5, truck=7
VEHICLE_CLASSES = [2, 3, 5, 7]
# Custom best.pt (v3) classes: 0 = Excavator, 1 = Motor, 2 = truck, 3 = car
CLASSES = [0, 1, 2, 3]  # Excavator, Motor, truck, car
CUSTOM_CLASSES = CLASSES
CONF_FLOOR = 0.22  # YOLO confidence floor for best.pt (per-class filter below)
# Per-class confidence thresholds for best.pt, applied after YOLO.
CLASS_CONF = {"Excavator": 0.55, "Motor": 0.60, "truck": 0.50, "car": 0.20}
# Geometry/window post-classifier (shape only, no color rules; never drops boxes).
GEOM_ENABLED = True  # Run geometry label rules per tracked box
GEOM_MIN_BOX_DIM = 24  # Run geometry only when min(w, h) >= 24 px
GEOM_RADIUS_MIN_FACTOR = 0.05  # HoughCircles minRadius = 5% of min side
GEOM_RADIUS_MAX_FACTOR = 0.40  # HoughCircles maxRadius = 40% of min side
GEOM_PARAM1 = 80  # HoughCircles edge threshold
GEOM_PARAM2 = 20  # HoughCircles accumulator threshold
GEOM_MAX_CROP_SIDE = 96  # Downscale the crop to this longest side (speed)
WHEEL_RATIO_SMALL = 0.20  # Small wheels: median radius ratio below this = car
WHEEL_RATIO_BIG = 0.24  # Big wheels: median radius ratio at/above this = truck
WHEEL_MIN_COUNT = 2  # Need 2+ wheel circles for car/truck rules
WINDOW_COUNT_CAR = 2  # Car needs 2+ window-like rectangles
GEOM_WINDOW_AREA_MIN = 0.02  # Window contour area / box area lower bound
GEOM_WINDOW_AREA_MAX = 0.15  # Window contour area / box area upper bound
GEOM_WINDOW_ASPECT_MIN = 0.8  # Window width/height lower bound
GEOM_WINDOW_ASPECT_MAX = 2.5  # Window width/height upper bound
GEOM_WINDOW_UPPER_RATIO = 0.60  # Search only the top 60% of the crop
GEOM_WINDOW_MIN_AREA_PX = 12  # Ignore tiny noise contours
GEOM_WINDOW_MIN_RECT_FILL = 0.55  # Contour area / bounding rect = rectangular
GEOM_WINDOW_CANNY_LOW = 60  # Grayscale Canny edge lower threshold
GEOM_WINDOW_CANNY_HIGH = 160  # Grayscale Canny edge upper threshold
MOTOR_WHEEL_COUNT = 2  # Exactly 2 wheels = Motor candidate
OVERHANG_SPAN_RATIO = 0.60  # Wheel span / box width below this = overhang
GEOM_OVERHANG_MARGIN = 0.02  # Body must pass wheel edge by this fraction of width
GEOM_BODY_DIFF_THRESHOLD = 25  # Grayscale diff from border background = body
GEOM_MAX_CONF = 0.60  # Never relabel a YOLO box at or above this confidence
# Two-band split: only when one merged box clearly holds 2 vehicles.
# No aspect-ratio split: one vehicle must never make 2+ boxes.
BAND_SPLIT_ENABLED = True  # Allow the 2-band rescue split
BAND_MIN_LONG_SIDE = 60  # Box must be this long before a split is tried
BAND_MAX_CROP_SIDE = 96  # Downscale the crop for the projection
BAND_MIN_PEAK_RATIO = 0.35  # Each band must be this strong (full-height bands)
BAND_MAX_DIP_RATIO = 0.55  # Dip value / smaller side peak upper bound
BAND_MIN_PART_RATIO = 0.25  # Each part must be at least this part of the box
SPLIT_CONF_SCALE = 0.90  # Each part confidence = parent * scale
BAND_MAX_PARENT_CONF = 0.65  # Never split a box at or above this confidence
BAND_MAX_PARTS = 3  # Up to 3 stacked sub-boxes from 3 clear bands
BAND_ROW_MIN_ASPECT = 1.2  # Try the row (y) projection when h > 1.2 x w
STACK_DIP_RATIO = 0.40  # Row split of a short box needs a deep dip
BAND_TYPICAL_CAR_AREA = 12000  # Rough car box area in original frame pixels
BAND_LARGE_AREA_FACTOR = 2.0  # Split only when area > 2 x typical car area
BAND_MIN_ASPECT = 1.6  # ... or max side >= 1.6 x min side
SPLIT_MERGE_IOU = 0.35  # Sub-boxes above this IoU merge back to one box
SPLIT_DEDUP_IOU = 0.30  # Sub-boxes of one split drop at this IoU (any class)
IOU = 0.45  # YOLO NMS IoU threshold
# CLAHE brightness correction before YOLO; the display keeps the natural frame.
CLAHE_ENABLED = True
CLAHE_CLIP = 3.0
CLAHE_TILE_GRID_SIZE = (8, 8)
VEHICLE_CONF = 0.20  # Confidence threshold (0.20-0.25) for pretrained COCO
MIN_VEHICLE_AREA_RATIO = 0.0015  # Keep small/far boxes for COCO model
MIN_BOX_AREA = 100  # Ignore boxes smaller than 100 px^2
TOP_ZONE_RATIO = 0.25  # Upper part of the frame often holds wall/road edge
TOP_ZONE_MIN_CONF = 0.45  # Weak detections in that part are dropped
TEMPORAL_CONFIRM_COUNT = 2  # Require the same class in 2 YOLO passes
TEMPORAL_MISS_TOLERANCE = 3  # Allow 3 missed passes; count is kept, not reset
TEMPORAL_MATCH_IOU = 0.30  # Same-object IoU across frames (confirmer)
# Strong deduplication before counting, tracking, drawing and coloring.
DEDUP_IOU_SAME = 0.25  # Same-class IoU above this = duplicate
DEDUP_CONTAIN = 0.40  # Same-class overlap/min-area or containment above this = duplicate
DEDUP_IOU_CROSS = 0.60  # Cross-class overlap/min-area above this = duplicate
DEDUP_CENTER = 0.55  # Duplicate when center distance < factor * smaller-box max side
# Close-vehicle guard: never merge two same-class boxes that are far apart.
CLOSE_GUARD_FACTOR = 0.55  # Far apart when dist > factor * smaller max side
CLOSE_GUARD_MIN_CONF = 0.08  # Guard applies when both boxes have this confidence
# Two same-class boxes stacked one above the other are two vehicles.
STACK_CY_FACTOR = 0.5  # |cy difference| > factor * min box height = stacked
# Temporal tracker matching.
TRACK_IOU = 0.25  # IoU above this = same track
TRACK_CENTER_DIST = 40.0  # Center distance below this (px) = same track
INFER_IMGSZ = 800  # Live-stream inference size
DEBUG = False  # Print raw YOLO class+conf, geometry result, final label, and count
DEBUG_YOLO_BOXES = False  # Legacy alias for raw YOLO class + conf prints
DETECT_RESIZE_WIDTH = 800  # Resize frame to this width before CLAHE + YOLO
YOLO_EVERY_N_FRAMES = 2  # Run YOLO every 2 camera frames
SMOOTH_ALPHA = 0.8  # Box smoothing: 0.8 * detected + 0.2 * old
SMOOTH_WINDOW_SECONDS = 0.4  # Keep a new vehicle count stable before saving
# Over-capacity display. TOTAL_SLOTS is the fallback when a lot has no spaces.
TOTAL_SLOTS = 10
NORMAL_BOX_COLOR = (0, 255, 255)  # Yellow boxes
OVER_CAPACITY_BOX_COLOR = (0, 0, 255)  # Red boxes for extra vehicles
# Model lookup order: custom best.pt first, then pretrained fallbacks.
YOLO_MODEL_FILES = ('best.pt', 'yolov8s.pt', 'yolov8n.pt')
YOLO_CUSTOM_MODEL_FILE = 'best.pt'
PRETRAINED_MODEL_FILES = ('yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt',
                          'yolov8l.pt', 'yolov8x.pt', 'yolo11n.pt')
GROUND_ROI_TOP_RATIO = 0.35  # Ground crop starts below the wall
GROUND_ROI_SCALE = 1.5  # Upscale the ground crop for small/occluded toys
# Weighted Box Fusion thresholds (same object merge).
WBF_IOU = 0.20  # Same-class boxes with IoU >= 0.20 merge as one object
TRACK_GRACE_SECONDS = 1.5  # Keep a briefly missed object in the count
YOLO_FALLBACK_MODEL_FILES = ('yolov8s.pt', 'yolov8m.pt')
STREAM_FPS_DELAY = 0.033  # ~30 FPS MJPEG output
DETECT_INTERVAL = 0.05  # Detection loop pacing; YOLO cadence is YOLO_EVERY_N_FRAMES
JPEG_QUALITY = 70
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_RETRY_DELAY = 2.0  # Retry an offline camera every 2 seconds
STREAM_IDLE_TIMEOUT = 30.0  # Stop camera threads after 30s with no viewers
LOW_LIGHT_THRESHOLD = 5.0  # Only a near-black frame (for example 0 brightness) is low light
BRIGHTEN_THRESHOLD = 35.0  # Mild brightening only when average gray is below this
DEBOUNCE_SECONDS = SMOOTH_WINDOW_SECONDS  # Count smoothing window
FALLBACK_CAMERA_SOURCE = "http://192.168.100.184:8080/video"

# Lazy singletons so each YOLO model loads once per process.
_yolo_model = None
_yolo_model_path = None
_yolo_model_is_custom = False
_yolo_fallback_model = None
_yolo_fallback_tried = False
_yolo_lock = threading.Lock()

# One stream manager per lot_id. Each manager owns one camera reader thread
# and one detection thread, shared by every browser tab.
# NOTE: Run ONLY Django (python manage.py runserver) during web monitoring.
# Do not run detector.py at the same time: both would open the same IP Webcam
# connection and fight over it.
stream_managers = {}
stream_managers_lock = threading.Lock()


# ----- capacity helpers ---------------------------------------------------
# These helpers build capacity-only data from total_spaces and occupied_count.
# The pill/row numbering is only a capacity visualization, not a physical map.
def _grid_shape(total):
    """Return (rows, cols) used to lay out the capacity pills."""
    total = max(0, int(total or 0))
    if total <= 0:
        return 0, 0
    rows = 2
    return rows, int(math.ceil(total / float(rows)))


def _normalized_occupied_slots(lot):
    """Return capacity slot numbers 1..occupied for a lot (visualization only)."""
    total = max(0, int(lot.total_spaces or 0))
    occupied = min(max(0, int(lot.occupied_count or 0)), total)
    return set(range(1, occupied + 1))


def _resolve_total_slots(lot):
    """Use the lot's total_spaces, or TOTAL_SLOTS when it is not set."""
    total = max(0, int(getattr(lot, 'total_spaces', 0) or 0))
    return total if total > 0 else TOTAL_SLOTS


def _capacity_layout(lot):
    """Build the capacity summary for one lot from its lot-level count."""
    total = _resolve_total_slots(lot)
    rows_count, cols = _grid_shape(total)
    occupied = max(0, int(lot.occupied_count or 0))
    available = max(0, total - occupied)
    over_capacity = occupied > total
    percent = round((occupied / float(total)) * 100.0) if total else 0
    if percent > 100:
        percent = 100
    rows = []
    for row_index in range(1, rows_count + 1):
        slots = []
        for col in range(1, cols + 1):
            number = (row_index - 1) * cols + col
            if number > total:
                break
            is_occupied = number <= occupied
            slots.append({
                "space_id": number,
                "slot_label": f"#{number}",
                "row_number": row_index,
                "column_index": col,
                "status": "occupied" if is_occupied else "vacant",
            })
        rows.append({
            "row_number": row_index,
            "row_label": f"Row {row_index}",
            "slots": slots,
            "available": sum(1 for s in slots if s["status"] == "vacant"),
        })
    return {
        "id": lot.pk,
        "name": lot.name,
        "rows": rows,
        "total": total,
        "available": available,
        "occupied": occupied,
        "percent": percent,
        "over_capacity": over_capacity,
        "status": ("over" if over_capacity
                   else ("full" if available <= 0 else "available")),
    }


def build_layout(lot_id=None):
    """Build capacity summaries for lots (filtered by lot_id when given)."""
    lots = ParkingLot.objects.all().order_by('name')
    if lot_id is not None:
        lots = lots.filter(pk=lot_id)
    return [_capacity_layout(lot) for lot in lots]


def _lot_layout(lot_id):
    """Return one lot's capacity summary dict."""
    for item in build_layout(lot_id=lot_id):
        if item["id"] == lot_id:
            return item
    return None


@login_required
def api_layout(request):
    """API: JSON capacity summaries for visible lots."""
    visible_ids = set(visible_lots_for(request.user).values_list('pk', flat=True))
    return JsonResponse({
        "lots": [item for item in build_layout() if item["id"] in visible_ids],
    })


def _confidence_pct(confidence):
    """Convert a stored confidence value (0..1 or 0..100) to a whole percent."""
    if confidence is None:
        return None
    try:
        value = float(confidence)
    except (TypeError, ValueError):
        return None
    if value <= 1.0:
        value *= 100.0
    return int(round(value))


def _lot_history(lot, limit=50):
    """Return recent lot-level occupancy count changes as template/JSON dicts."""
    total = _resolve_total_slots(lot)
    history = []
    logs = LotOccupancyLog.objects.filter(lot_id=lot.pk)
    logs = logs.select_related('lot').order_by('-detected_at')[:limit]
    for log in logs:
        history.append({
            "slot_label": f"Occupied {log.occupied_count} / {total}",
            "lot_name": lot.name,
            "status": log.status,
            "confidence": log.confidence,
            "confidence_pct": _confidence_pct(log.confidence),
            "occupied_count": log.occupied_count,
            "available_count": log.available_count,
            "detected_at": log.detected_at.isoformat() if log.detected_at else None,
            "detected_at_iso": log.detected_at.isoformat() if log.detected_at else None,
            "detected_at_display": log.detected_at,
        })
    return history


@login_required
def api_lot_status(request, lot_id):
    """API: JSON capacity summary and recent history for one lot."""
    lot = visible_lots_for(request.user).filter(pk=lot_id).first()
    if lot is None:
        return JsonResponse({"error": "Parking lot not found"}, status=404)
    layout = _lot_layout(lot_id) or {
        "id": lot.pk, "name": lot.name, "rows": [],
        "total": 0, "available": 0, "occupied": 0, "percent": 0,
        "over_capacity": False, "status": "full",
    }
    return JsonResponse({"lot": layout, "history": _lot_history(lot, limit=50)})


# Cache camera reachability checks for a few seconds to avoid probing on every poll.
_camera_probe_cache = {}


def _camera_source_online(source):
    """Best-effort check that a lot's configured camera source is reachable."""
    source = (source or '').strip()
    if not source:
        return False
    now = time.time()
    cached = _camera_probe_cache.get(source)
    if cached and now - cached[0] < 5.0:
        return cached[1]
    online = False
    try:
        if os.path.isfile(source):
            online = True
        elif source.isdigit():
            online = True
        elif source.lower().startswith(('http://', 'https://')):
            request_obj = urllib.request.Request(source, method='GET')
            with urllib.request.urlopen(request_obj, timeout=2.5) as response:
                response.read(64)
                online = getattr(response, 'status', 200) < 400
        else:
            online = os.path.exists(source)
    except Exception:
        online = False
    _camera_probe_cache[source] = (now, online)
    return online


@login_required
def api_lot_camera_status(request, lot_id):
    """API: JSON camera reachability and lot-level counts for one lot."""
    lot = visible_lots_for(request.user).filter(pk=lot_id).first()
    if lot is None:
        return JsonResponse({"error": "Parking lot not found"}, status=404)
    source = (lot.camera_source or '').strip()
    # Reuse the running stream manager state. Do not open a second camera
    # connection while the MJPEG stream is active.
    with stream_managers_lock:
        manager = stream_managers.get(lot.pk)
    total_spaces = _resolve_total_slots(lot)
    occupied_count = max(0, int(lot.occupied_count or 0))
    available_count = max(0, total_spaces - occupied_count)
    detected_count = occupied_count
    over_capacity = occupied_count > total_spaces
    low_light = False
    if (manager is not None and manager.is_alive()
            and manager.source == source):
        snap = manager.snapshot()
        online = snap["online"]
        fps = snap["fps"]
        low_light = snap["low_light"]
        detected_count = snap.get("detected_count", 0)
        occupied_count = snap.get("occupied", occupied_count)
        available_count = snap.get("available", available_count)
        total_spaces = snap.get("total", total_spaces)
        over_capacity = bool(snap.get("over_capacity", over_capacity))
    else:
        online = _camera_source_online(source)
        fps = 0.0
    return JsonResponse({
        "lot_id": lot.pk,
        "online": online,
        "source": source,
        "fps": round(float(fps or 0.0), 1),
        "low_light": low_light,
        "detected_count": detected_count,
        "occupied_count": occupied_count,
        "available_count": available_count,
        "total_spaces": total_spaces,
        "over_capacity": over_capacity,
        # Legacy keys kept for older dashboard pages.
        "yellow_detected": bool(detected_count),
        "yellow_slot_count": detected_count,
        "yellow_registered_count": occupied_count,
        "yellow_unregistered_count": 0,
    })


# ----- YOLO / detection helpers -------------------------------------------
def _project_path(path):
    """Resolve relative model paths against the project root (manage.py dir)."""
    if not path:
        return ''
    if os.path.isabs(path) or os.path.isfile(path):
        return path
    base = getattr(settings, 'BASE_DIR', None) or os.getcwd()
    candidate = os.path.join(str(base), path)
    return candidate if os.path.isfile(candidate) else path


def _is_pretrained_coco_model(model, model_path):
    """Return True when the model looks like a standard 80-class COCO model."""
    base = os.path.basename(str(model_path or '')).lower()
    if base in PRETRAINED_MODEL_FILES:
        return True
    if base == YOLO_CUSTOM_MODEL_FILE:
        return False
    names = getattr(model, 'names', None) or {}
    try:
        count = len(names)
    except TypeError:
        count = 0
    name_values = set()
    if isinstance(names, dict):
        name_values = {str(v).lower() for v in names.values()}
    elif isinstance(names, (list, tuple)):
        name_values = {str(v).lower() for v in names}
    if count >= 80 and 'car' in name_values and 'truck' in name_values:
        return True
    return False


def is_custom_yolo_model():
    """True when a custom-trained model (for example best.pt) is loaded."""
    return bool(_yolo_model_is_custom)


def get_yolo_model():
    """Load the YOLO model once (lazy singleton). Returns None if unavailable.

    Lookup order: YOLO_MODEL env/setting, best.pt, yolov8s.pt, yolov8n.pt.
    If best.pt is used, all classes are accepted. With a pretrained COCO
    model, only car, motorcycle, bus and truck classes are kept.
    """
    global _yolo_model, _yolo_model_path, _yolo_model_is_custom
    if _yolo_model is not None:
        return _yolo_model
    with _yolo_lock:
        if _yolo_model is None:
            try:
                from ultralytics import YOLO
            except ImportError:
                print("WARNING: ultralytics is not installed. Run: pip install ultralytics")
                return None
            candidates = []
            configured = (
                os.environ.get('YOLO_MODEL')
                or getattr(settings, 'YOLO_MODEL', '')
            )
            if configured:
                candidates.append(_project_path(configured))
            for name in YOLO_MODEL_FILES:
                candidates.append(_project_path(name))
            for model_path in candidates:
                if not os.path.isfile(model_path):
                    continue
                try:
                    loaded = YOLO(model_path)
                except Exception as exc:
                    print(f"WARNING: Could not load YOLO model ({model_path}): {exc}")
                    continue
                _yolo_model = loaded
                _yolo_model_path = model_path
                _yolo_model_is_custom = not _is_pretrained_coco_model(
                    loaded, model_path)
                kind = 'custom' if _yolo_model_is_custom else 'pretrained COCO'
                print(f"INFO: Loaded YOLO model: {model_path} ({kind})")
                break
            if _yolo_model is None:
                print("WARNING: No local YOLO model file found.")
                return None
    return _yolo_model


def get_yolo_fallback_model():
    """Load a larger local YOLO model for hard frames, if one is present.

    Place yolov8s.pt or yolov8m.pt in the project folder, or set
    YOLO_FALLBACK_MODEL. No model is downloaded automatically.
    """
    global _yolo_fallback_model, _yolo_fallback_tried
    if _yolo_fallback_tried:
        return _yolo_fallback_model
    with _yolo_lock:
        if _yolo_fallback_tried:
            return _yolo_fallback_model
        _yolo_fallback_tried = True
        # A custom best.pt model is reliable on its own; no second model.
        if is_custom_yolo_model():
            return None
        candidates = []
        configured = (
            os.environ.get('YOLO_FALLBACK_MODEL')
            or getattr(settings, 'YOLO_FALLBACK_MODEL', '')
        )
        if configured:
            candidates.append(_project_path(configured))
        for name in YOLO_FALLBACK_MODEL_FILES:
            candidates.append(_project_path(name))
        try:
            from ultralytics import YOLO
        except ImportError:
            return None
        for model_path in candidates:
            if not os.path.isfile(model_path):
                continue
            try:
                _yolo_fallback_model = YOLO(model_path)
                print(f"INFO: Loaded YOLO fallback model: {model_path}")
                break
            except Exception as exc:
                print(f"WARNING: Could not load YOLO fallback ({model_path}): {exc}")
    return _yolo_fallback_model


def _lot_camera_source(lot):
    """Return the camera source for one lot only (no cross-lot fallback)."""
    if lot is None:
        return ''
    return (lot.camera_source or '').strip()


def _resolve_legacy_camera_source():
    """Camera source for the old /camera/ URL: first lot with a camera, else settings."""
    lot = ParkingLot.objects.exclude(camera_source='').order_by('id').first()
    if lot and lot.camera_source:
        return lot.camera_source
    return getattr(settings, "CAMERA_SOURCE", FALLBACK_CAMERA_SOURCE) or FALLBACK_CAMERA_SOURCE


# Gamma lookup tables for mild dark-frame brightening (one per exponent).
_DARK_GAMMA_TABLES = {}


def _dark_gamma_table(exponent):
    key = round(float(exponent), 2)
    table = _DARK_GAMMA_TABLES.get(key)
    if table is None:
        table = np.array(
            [((i / 255.0) ** key) * 255 for i in range(256)],
            dtype=np.uint8,
        )
        _DARK_GAMMA_TABLES[key] = table
    return table


def _prepare_frame(frame):
    """Return (frame_for_display_or_detection, raw_mean_brightness).

    Normal and bright frames are returned unchanged: no contrast boost,
    no sharpening, so colors and exposure stay natural and sensor noise is
    not amplified. Only a truly dark frame (average gray < 35) gets a mild
    gamma brightening. CLAHE is applied only for YOLO detection, in
    _apply_clahe (called from _detect_vehicles).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    if brightness >= BRIGHTEN_THRESHOLD:
        return frame, brightness
    if brightness < LOW_LIGHT_THRESHOLD:
        return frame, brightness
    # Mild lift: exponent 0.60 near black, 0.75 at brightness 34 (>1 lifts shadows).
    exponent = 0.60 + 0.15 * min(1.0, brightness / max(BRIGHTEN_THRESHOLD, 1.0))
    return cv2.LUT(frame, _dark_gamma_table(exponent)), brightness


def _apply_clahe(frame):
    """Boost local contrast (LAB L channel) so shadowed toys are visible.

    Used for YOLO detection only. The color frame is kept for YOLO. The
    live stream still displays the natural frame from _prepare_frame.
    """
    if not CLAHE_ENABLED:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE_GRID_SIZE)
    l_chan = clahe.apply(l_chan)
    merged = cv2.merge((l_chan, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _smooth_box(old_box, new_box, alpha=SMOOTH_ALPHA):
    """Exponential smoothing: smooth = alpha * detected + (1 - alpha) * old."""
    return tuple(
        alpha * float(new_box[i]) + (1.0 - alpha) * float(old_box[i])
        for i in range(4)
    )


def _box_overlap(box_a, box_b):
    """Return (IoU, overlap/min-area) for two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = max(1.0, float((ax2 - ax1) * (ay2 - ay1)))
    area_b = max(1.0, float((bx2 - bx1) * (by2 - by1)))
    union = area_a + area_b - inter
    return (inter / union if union > 0 else 0.0), (inter / min(area_a, area_b))


def _is_far_apart(box_a, box_b, conf_a, conf_b):
    """Close-vehicle guard: True when two boxes are clearly two vehicles.

    Uses only box geometry and confidence. Two confident same-class boxes
    whose centres are farther apart than CLOSE_GUARD_FACTOR * the max side
    of the smaller box are never merged or deduplicated.
    """
    try:
        if float(conf_a) < CLOSE_GUARD_MIN_CONF or float(conf_b) < CLOSE_GUARD_MIN_CONF:
            return False
    except (TypeError, ValueError):
        return False
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    side_a = max(abs(float(ax2) - float(ax1)), abs(float(ay2) - float(ay1)))
    side_b = max(abs(float(bx2) - float(bx1)), abs(float(by2) - float(by1)))
    acx = (float(ax1) + float(ax2)) / 2.0
    acy = (float(ay1) + float(ay2)) / 2.0
    bcx = (float(bx1) + float(bx2)) / 2.0
    bcy = (float(by1) + float(by2)) / 2.0
    dist = math.hypot(acx - bcx, acy - bcy)
    return dist > CLOSE_GUARD_FACTOR * min(side_a, side_b)


def _is_stacked_apart(box_a, box_b, conf_a, conf_b):
    """Stacked-vehicle guard: True when two boxes sit one above the other.

    Two confident same-class boxes whose vertical centres differ by more
    than STACK_CY_FACTOR * the smaller box height are two separate
    vehicles, even when they touch. Only geometry and confidence are used.
    """
    try:
        if float(conf_a) < CLOSE_GUARD_MIN_CONF or float(conf_b) < CLOSE_GUARD_MIN_CONF:
            return False
    except (TypeError, ValueError):
        return False
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    acy = (float(ay1) + float(ay2)) / 2.0
    bcy = (float(by1) + float(by2)) / 2.0
    ah = max(1.0, abs(float(ay2) - float(ay1)))
    bh = max(1.0, abs(float(by2) - float(by1)))
    return abs(acy - bcy) > STACK_CY_FACTOR * min(ah, bh)


def _should_merge_boxes(box_a, box_b, class_a=None, class_b=None,
                        conf_a=0.0, conf_b=0.0):
    """Return True when two boxes are same-class duplicates (IoU >= 0.20).

    Only box geometry and confidence are used. Classes differ -> never
    merge. Two confident boxes far apart are two vehicles -> never merge.
    """
    if str(class_a or "").lower() != str(class_b or "").lower():
        return False
    if _is_far_apart(box_a, box_b, conf_a, conf_b):
        return False
    if _is_stacked_apart(box_a, box_b, conf_a, conf_b):
        return False
    iou, _ = _box_overlap(box_a, box_b)
    return iou >= WBF_IOU


def _wbf_fuse(cluster):
    """Weighted Box Fusion: average box coords weighted by confidence."""
    if len(cluster) == 1:
        return cluster[0]
    weights = []
    for vehicle in cluster:
        try:
            w = max(0.01, float(vehicle.get("conf") or 0.0))
        except (TypeError, ValueError):
            w = 0.01
        weights.append(w)
    total_w = sum(weights)
    coords = []
    for index in range(4):
        weighted = sum(
            float(v["box"][index]) * w
            for v, w in zip(cluster, weights)
        ) / total_w
        coords.append(weighted)
    x1, y1, x2, y2 = coords
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    # Prefer YOLO metadata when present, else highest-confidence member.
    yolo_members = [v for v in cluster if v.get("source") == "yolo"]
    lead = max(yolo_members or cluster,
               key=lambda v: float(v.get("conf") or 0.0))
    fused_conf = min(0.99, total_w / float(len(cluster)))
    return {
        "box": coords,
        "center": ((coords[0] + coords[2]) / 2.0,
                   (coords[1] + coords[3]) / 2.0),
        "conf": round(float(fused_conf), 2),
        "class_name": lead.get("class_name") or "vehicle",
        "source": lead.get("source") or "yolo",
    }


def _merge_vehicles(vehicles):
    """WBF-style deduplication of same-class YOLO boxes.

    Boxes of the same object (IoU >= 0.20) are fused into one
    weighted-average box. Two separate vehicles side-by-side stay
    separate. Only box geometry, class and confidence are used; no color.
    """
    filtered = [dict(vehicle) for vehicle in (vehicles or [])]
    if not filtered:
        return []

    count = len(filtered)
    parent = list(range(count))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(count):
        for j in range(i + 1, count):
            a, b = filtered[i], filtered[j]
            if _should_merge_boxes(
                    a["box"], b["box"],
                    a.get("class_name"), b.get("class_name"),
                    a.get("conf"), b.get("conf")):
                union(i, j)

    clusters = {}
    for index, vehicle in enumerate(filtered):
        clusters.setdefault(find(index), []).append(vehicle)
    fused = [_wbf_fuse(cluster) for cluster in clusters.values()]
    fused.sort(key=lambda v: float(v.get("conf") or 0.0), reverse=True)
    return fused


def _yolo_predict(model, image, offset_x=0.0, offset_y=0.0, scale=1.0,
                  imgsz=INFER_IMGSZ):
    """Run one YOLO pass and map boxes back to original frame coordinates."""
    if model is None:
        return []
    # Custom-trained model: only the 4 trained classes
    # (Excavator, Motor, truck, car).
    # Pretrained COCO model: only car, motorcycle, bus and truck.
    custom = is_custom_yolo_model()
    classes = CLASSES if custom else VEHICLE_CLASSES
    conf = CONF_FLOOR if custom else VEHICLE_CONF
    try:
        results = model(
            image, verbose=False, classes=classes,
            conf=conf, iou=IOU, imgsz=imgsz, agnostic_nms=False,
        )[0]
    except Exception as exc:
        print(f"WARNING: YOLO detection failed: {exc}")
        return []
    scale = float(scale) if scale else 1.0
    img_h, img_w = image.shape[:2]
    vehicles = []
    for box in results.boxes:
        raw = box.xyxy[0]
        rx1, ry1, rx2, ry2 = (float(raw[0]), float(raw[1]),
                              float(raw[2]), float(raw[3]))
        x1 = int(round(rx1 / scale + offset_x))
        y1 = int(round(ry1 / scale + offset_y))
        x2 = int(round(rx2 / scale + offset_x))
        y2 = int(round(ry2 / scale + offset_y))
        try:
            cls_id = int(box.cls[0])
        except Exception:
            cls_id = -1
        try:
            class_name = str(model.names[cls_id])
        except (KeyError, IndexError, TypeError):
            class_name = str(cls_id)
        if DEBUG or DEBUG_YOLO_BOXES:
            print(f"[YOLO] raw class={class_name} conf={float(box.conf[0]):.3f} "
                  f"box=({x1}, {y1}, {x2}, {y2})")
        # Geometry/wheel check must NEVER reject or drop a YOLO detection.
        vehicles.append({
            "box": (x1, y1, x2, y2),
            "center": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            "conf": round(float(box.conf[0]), 2),
            "class_name": class_name,
            "source": "yolo",
        })
    return vehicles


def _detect_wheel_circles_geo(crop):
    """Return HoughCircles as (cx, cy, r) tuples for a grayscale crop."""
    if crop is None or crop.size == 0:
        return []
    crop_h, crop_w = crop.shape[:2]
    min_dim = min(crop_h, crop_w)
    if min_dim < 6:
        return []
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(crop, (5, 5), 0)
    min_r = max(3, int(min_dim * GEOM_RADIUS_MIN_FACTOR))
    max_r = max(min_r + 1, int(min_dim * GEOM_RADIUS_MAX_FACTOR))
    try:
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=min_r * 1.5,
            param1=GEOM_PARAM1,
            param2=GEOM_PARAM2,
            minRadius=min_r,
            maxRadius=max_r,
        )
    except cv2.error:
        return []
    if circles is None or len(circles[0]) == 0:
        return []
    return [(float(c[0]), float(c[1]), float(c[2])) for c in circles[0]]


def _median_radius_ratio(circles, min_dim):
    if not circles or min_dim <= 0:
        return 0.0
    radii = sorted(c[2] for c in circles)
    mid = len(radii) // 2
    if len(radii) % 2:
        median = radii[mid]
    else:
        median = (radii[mid - 1] + radii[mid]) / 2.0
    return median / float(min_dim)


def _count_windows(crop):
    """Count window-like rectangles in the upper 60% of a grayscale crop.

    Geometry only: Canny edges on the grayscale pixels (no color and no
    brightness threshold). A closed rectangular contour counts when its
    area is 2%-15% of the box and its aspect is 0.8-2.5.
    """
    if crop is None or crop.size == 0:
        return 0
    crop_h, crop_w = crop.shape[:2]
    if crop_h < 8 or crop_w < 8:
        return 0
    box_area = float(crop_w * crop_h)
    upper_h = max(2, int(round(crop_h * GEOM_WINDOW_UPPER_RATIO)))
    if crop.ndim == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop
    upper = cv2.GaussianBlur(gray[:upper_h, :], (5, 5), 0)
    edges = cv2.Canny(upper, GEOM_WINDOW_CANNY_LOW, GEOM_WINDOW_CANNY_HIGH)
    contours, hierarchy = cv2.findContours(
        edges, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    hierarchy = hierarchy[0]
    count = 0
    for index, contour in enumerate(contours):
        # A closed window frame has a child contour (the enclosed hole).
        if hierarchy[index][2] == -1:
            continue
        _, _, cw, ch = cv2.boundingRect(contour)
        if cw <= 0 or ch <= 0:
            continue
        rect_area = float(cw * ch)
        if rect_area < GEOM_WINDOW_MIN_AREA_PX:
            continue
        area_ratio = rect_area / box_area
        if not (GEOM_WINDOW_AREA_MIN <= area_ratio <= GEOM_WINDOW_AREA_MAX):
            continue
        aspect = cw / float(ch)
        if not (GEOM_WINDOW_ASPECT_MIN <= aspect <= GEOM_WINDOW_ASPECT_MAX):
            continue
        # A window frame is a filled rectangle, not a random edge region.
        if (cv2.contourArea(contour) / rect_area) < GEOM_WINDOW_MIN_RECT_FILL:
            continue
        count += 1
    return count


def _count_windows_grayscale(crop):
    """Thin alias: geometry always runs on the grayscale crop."""
    return _count_windows(crop)


def _motor_has_overhang(crop, circles):
    """True when wheels sit inside a body that extends past the wheel span.

    `crop` may be a grayscale crop. Structure only; no color.
    """
    if crop is None or crop.size == 0 or not circles:
        return False
    crop_h, crop_w = crop.shape[:2]
    if crop_w <= 0:
        return False
    left = min(c[0] - c[2] for c in circles)
    right = max(c[0] + c[2] for c in circles)
    left = max(0.0, left)
    right = min(float(crop_w), right)
    wheel_span = max(0.0, right - left)
    if wheel_span <= 0:
        return False
    if (wheel_span / float(crop_w)) >= OVERHANG_SPAN_RATIO:
        return False
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([
        gray[0, :].ravel(), gray[-1, :].ravel(),
        gray[:, 0].ravel(), gray[:, -1].ravel(),
    ])
    bg = float(np.median(border))
    diff = np.abs(gray.astype(np.float32) - bg)
    fg = diff > GEOM_BODY_DIFF_THRESHOLD
    cols = np.where(fg.sum(axis=0) >= 2)[0]
    if len(cols) == 0:
        return False
    body_left = float(cols.min())
    body_right = float(cols.max())
    margin = GEOM_OVERHANG_MARGIN * float(crop_w)
    return (body_left < left - margin) or (body_right > right + margin)


def _classify_geometry(box, frame):
    """Run wheel/window geometry rules once for a box (shape only).

    Returns (new_class_or_None, debug_info). Never drops/rejects a box.
    - Skips if min(w, h) < GEOM_MIN_BOX_DIM (24px).
    - Works on the grayscale crop, downscaled to GEOM_MAX_CROP_SIDE for
      speed: GaussianBlur(5, 5), HoughCircles for wheels, rectangular edge
      contours for windows. No color is used.
    - Geometry evidence is a tie-breaker for weak YOLO labels only.
      A prediction at conf >= GEOM_MAX_CONF is never relabeled.
    """
    if frame is None or not box:
        return None, "skipped:no_frame"
    try:
        x1, y1, x2, y2 = box
        frame_h, frame_w = frame.shape[:2]
        bx1 = max(0, min(frame_w, int(round(x1))))
        by1 = max(0, min(frame_h, int(round(y1))))
        bx2 = max(0, min(frame_w, int(round(x2))))
        by2 = max(0, min(frame_h, int(round(y2))))
        bw = bx2 - bx1
        bh = by2 - by1
        if bw <= 0 or bh <= 0 or min(bw, bh) < GEOM_MIN_BOX_DIM:
            return None, f"skipped:small({bw}x{bh})"
        full_gray = cv2.cvtColor(frame[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
        ch, cw = full_gray.shape[:2]
        # Downscale the wheel/body check for speed. A uniform scale keeps
        # every ratio the same. Window contours are cheap, so they run on
        # the full crop to keep detail at small box sizes.
        small = full_gray
        longest = max(cw, ch)
        if longest > GEOM_MAX_CROP_SIDE:
            factor = GEOM_MAX_CROP_SIDE / float(longest)
            small = cv2.resize(
                full_gray, (max(1, int(round(cw * factor))),
                            max(1, int(round(ch * factor)))),
                interpolation=cv2.INTER_AREA)
        sch, scw = small.shape[:2]
        min_dim = min(scw, sch)
        circles = _detect_wheel_circles_geo(small)
        wheel_count = len(circles)
        radius_ratio = _median_radius_ratio(circles, min_dim)
        window_count = _count_windows_grayscale(full_gray)
        overhang = (wheel_count == MOTOR_WHEEL_COUNT
                    and _motor_has_overhang(small, circles))
        if (wheel_count >= WHEEL_MIN_COUNT
                and radius_ratio > 0.0
                and radius_ratio < WHEEL_RATIO_SMALL
                and window_count >= WINDOW_COUNT_CAR):
            new_class = 'car'
        elif (wheel_count == MOTOR_WHEEL_COUNT
                and overhang
                and window_count == 0):
            new_class = 'Motor'
        else:
            new_class = None
        info = (f"crop={cw}x{ch} small={scw}x{sch} wheels={wheel_count} "
                f"r_ratio={radius_ratio:.3f} win={window_count} "
                f"overhang={overhang} -> {new_class or 'keep'}")
        return new_class, info
    except Exception as exc:
        return None, f"error:{exc}"


def _geometry_box_changed(old_box, new_box, ratio=0.15):
    """True when a box moved, resized, or lost overlap (IoU < 0.85)."""
    if not old_box or not new_box:
        return True
    try:
        ow = max(1.0, abs(float(old_box[2]) - float(old_box[0])))
        oh = max(1.0, abs(float(old_box[3]) - float(old_box[1])))
        nw = max(1.0, abs(float(new_box[2]) - float(new_box[0])))
        nh = max(1.0, abs(float(new_box[3]) - float(new_box[1])))
        side = max(ow, oh)
        if abs(nw - ow) > ratio * ow or abs(nh - oh) > ratio * oh:
            return True
        ocx = (float(old_box[0]) + float(old_box[2])) / 2.0
        ocy = (float(old_box[1]) + float(old_box[3])) / 2.0
        ncx = (float(new_box[0]) + float(new_box[2])) / 2.0
        ncy = (float(new_box[1]) + float(new_box[3])) / 2.0
        if math.hypot(ncx - ocx, ncy - ocy) > ratio * side:
            return True
        # A box that overlaps the old box less than IoU 0.8 also counts as
        # changed, so cached geometry is recomputed when the box shifts.
        iou, _ = _box_overlap(old_box, new_box)
        return iou < 0.85
    except (TypeError, ValueError, IndexError):
        return True


def _geometry_postclassify(vehicle, frame):
    """Geometry wrapper (never rejects boxes; geometry wins even at high conf).

    car: >=2 small wheels, radius_ratio < WHEEL_RATIO_SMALL, >=2 windows.
    Motor: ==2 wheels, overhang, and 0 window rectangles.
    Excavator and Motor keep their YOLO label.
    A confident YOLO label (conf >= GEOM_MAX_CONF) is never relabeled, so
    a clear 'car 0.76-0.89' stays 'car'.
    """
    if frame is None:
        return vehicle
    if str(vehicle.get("class_name") or "").lower() in ('excavator', 'motor'):
        return vehicle
    try:
        conf = float(vehicle.get("conf") or 0.0)
    except (TypeError, ValueError):
        conf = 0.0
    # Truck fallback: a wide, low-confidence "truck" is a car.
    # Real trucks (conf >= 0.90, or tall with aspect ratio < 1.2, like a
    # monster truck or orange truck) keep the "truck" label.
    if str(vehicle.get("class_name") or "").lower() == 'truck':
        try:
            tx1, ty1, tx2, ty2 = vehicle.get("box")
            tw = abs(float(tx2) - float(tx1))
            th = abs(float(ty2) - float(ty1))
        except (TypeError, ValueError):
            tw = th = 0.0
        if th > 0 and conf < 0.90 and 1.2 <= (tw / th) <= 2.1:
            updated = dict(vehicle)
            updated["class_name"] = 'car'
            if DEBUG:
                print(f"[GEOM] truck fallback relabel truck -> car "
                      f"conf={conf:.2f} aspect={tw / th:.2f} "
                      f"box={vehicle.get('box')}")
            return updated
    if not GEOM_ENABLED:
        return vehicle
    if conf >= GEOM_MAX_CONF:
        return vehicle
    new_class, _ = _classify_geometry(vehicle.get("box"), frame)
    if not new_class:
        return vehicle
    current = str(vehicle.get("class_name") or "")
    if current.lower() == new_class.lower():
        return vehicle
    updated = dict(vehicle)
    updated["class_name"] = new_class
    if DEBUG:
        print(f"[GEOM] pre-track relabel {current} -> {new_class} "
              f"conf={conf:.2f} box={vehicle.get('box')}")
    return updated


def _band_profile(crop_gray, axis):
    """Return the normalized body-pixel count along one axis of a crop."""
    h, w = crop_gray.shape[:2]
    if h < 4 or w < 4:
        return None
    border = np.concatenate([
        crop_gray[0, :].ravel(), crop_gray[-1, :].ravel(),
        crop_gray[:, 0].ravel(), crop_gray[:, -1].ravel(),
    ])
    bg = float(np.median(border))
    mask = (np.abs(crop_gray.astype(np.float32) - bg)
            > GEOM_BODY_DIFF_THRESHOLD).astype(np.float32)
    profile = mask.sum(axis=0 if axis == 'x' else 1)
    top = float(profile.max())
    if top <= 0:
        return None
    profile = profile / top
    kernel = np.ones(3, np.float32) / 3.0
    return np.convolve(profile, kernel, mode='same')


def _two_band_dip(profile):
    """Return (dip_index, dip_value) when a clear 2-band pattern exists.

    A clear pattern has two strong bands on both sides and a deep dip
    between them. Otherwise return None.
    """
    if profile is None:
        return None
    n = len(profile)
    if n < 6:
        return None
    margin = max(1, int(round(n * BAND_MIN_PART_RATIO)))
    best = None
    for index in range(margin, n - margin):
        left_peak = float(profile[:index].max())
        right_peak = float(profile[index + 1:].max())
        if left_peak < BAND_MIN_PEAK_RATIO or right_peak < BAND_MIN_PEAK_RATIO:
            continue
        dip = float(profile[index])
        if dip > BAND_MAX_DIP_RATIO * min(left_peak, right_peak):
            continue
        # The dip must be a local minimum, not a slope.
        if dip > float(profile[index - 1]) or dip > float(profile[index + 1]):
            continue
        if best is None or dip < best[1]:
            best = (index, dip)
    return best


def _three_band_dips(profile):
    """Return (dip_index_a, dip_index_b) when 3 clear bands exist.

    Three bands need two deep dips between three strong peaks. This finds
    stacked vehicles (for example a light top, a mid band and a dark
    bottom). Only the grayscale projection is used.
    """
    if profile is None:
        return None
    n = len(profile)
    margin = max(1, int(round(n * BAND_MIN_PART_RATIO)))
    if n < 3 * margin:
        return None
    best = None
    for first in range(margin, n - 2 * margin):
        dip_a = float(profile[first])
        if dip_a > float(profile[first - 1]) or dip_a > float(profile[first + 1]):
            continue
        for second in range(first + margin, n - margin):
            dip_b = float(profile[second])
            if dip_b > float(profile[second - 1]) or dip_b > float(profile[second + 1]):
                continue
            peaks = (float(profile[:first].max()),
                     float(profile[first + 1:second].max()),
                     float(profile[second + 1:].max()))
            if min(peaks) < BAND_MIN_PEAK_RATIO:
                continue
            if dip_a > BAND_MAX_DIP_RATIO * min(peaks[0], peaks[1]):
                continue
            if dip_b > BAND_MAX_DIP_RATIO * min(peaks[1], peaks[2]):
                continue
            score = dip_a + dip_b
            if best is None or score < best[0]:
                best = (score, first, second)
    if best is None:
        return None
    return best[1], best[2]


def _find_two_band_split(box, frame):
    """Return (axis, cut_ratios) when one box clearly holds 2 or 3 toys.

    Uses only the grayscale crop: body-pixel column and row projections.
    `cut_ratios` holds one cut (2 parts) or two cuts (3 parts). Returns
    None when no clear band pattern exists. No color is used.
    """
    if not BAND_SPLIT_ENABLED or frame is None or not box:
        return None
    try:
        x1, y1, x2, y2 = box
        frame_h, frame_w = frame.shape[:2]
        bx1 = max(0, min(frame_w, int(round(x1))))
        by1 = max(0, min(frame_h, int(round(y1))))
        bx2 = max(0, min(frame_w, int(round(x2))))
        by2 = max(0, min(frame_h, int(round(y2))))
        if bx2 - bx1 <= 0 or by2 - by1 <= 0:
            return None
        gray = cv2.cvtColor(frame[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
        ch, cw = gray.shape[:2]
        longest = max(cw, ch)
        if longest > BAND_MAX_CROP_SIDE:
            factor = BAND_MAX_CROP_SIDE / float(longest)
            gray = cv2.resize(
                gray, (max(1, int(round(cw * factor))),
                       max(1, int(round(ch * factor)))),
                interpolation=cv2.INTER_AREA)
        # The column (x) projection always runs. The row (y) projection
        # also runs for a tall box, or when the rows show stacked cars.
        tall = (by2 - by1) > BAND_ROW_MIN_ASPECT * (bx2 - bx1)
        candidates = []
        for axis in ('x', 'y'):
            profile = _band_profile(gray, axis)
            if profile is None:
                continue
            length = len(profile) - 1
            if length <= 0:
                continue
            triple = _three_band_dips(profile)
            if triple is not None:
                ratios = tuple(index / float(length) for index in triple)
                if DEBUG:
                    print(f"[SPLIT] 3 bands axis={axis} at={ratios}")
                return axis, ratios
            found = _two_band_dip(profile)
            if found is None:
                continue
            index, dip = found
            ratios = (index / float(length),)
            if axis == 'y' and not tall:
                # Stacked cars in a short box: rows must be clear bands,
                # so a weaker dip is not enough.
                if dip > STACK_DIP_RATIO * min(
                        float(profile[:index].max()),
                        float(profile[index + 1:].max())):
                    continue
            candidates.append((dip, axis, ratios))
        if not candidates:
            return None
        candidates.sort()
        _, axis, ratios = candidates[0]
        return axis, ratios
    except Exception:
        return None


def _split_two_band_boxes(vehicles, frame=None):
    """Split ONE merged box into exactly 2 boxes, only on a clear 2-band gap.

    A box is never split by aspect ratio alone. If no clear dip exists the
    box is kept as one vehicle, so one vehicle never makes 2+ boxes.
    """
    out = []
    group_id = 0
    for vehicle in vehicles or []:
        box = vehicle.get("box")
        cls = str(vehicle.get("class_name") or "").lower()
        if not box or cls == 'excavator':
            out.append(vehicle)
            continue
        x1, y1, x2, y2 = box
        bw = float(x2) - float(x1)
        bh = float(y2) - float(y1)
        if bw <= 0 or bh <= 0 or max(bw, bh) < BAND_MIN_LONG_SIDE:
            out.append(vehicle)
            continue
        try:
            parent_conf = float(vehicle.get("conf") or 0.0)
        except (TypeError, ValueError):
            parent_conf = 0.0
        # Never split a confident box: one confident box is one vehicle.
        if parent_conf >= BAND_MAX_PARENT_CONF:
            out.append(vehicle)
            continue
        # Split only a large box: much bigger than a typical car, a box
        # whose long side is far longer than its short side, or a tall box
        # (height > 1.2 x width) that may hold stacked cars. A clear band
        # gap is still required on every axis.
        large = (bw * bh > BAND_LARGE_AREA_FACTOR * BAND_TYPICAL_CAR_AREA
                 or max(bw, bh) >= BAND_MIN_ASPECT * min(bw, bh)
                 or bh > BAND_ROW_MIN_ASPECT * bw)
        if not large:
            out.append(vehicle)
            continue
        split = _find_two_band_split(box, frame)
        if split is None:
            out.append(vehicle)
            continue
        axis, ratios = split
        ratios = tuple(sorted(float(r) for r in ratios))[:BAND_MAX_PARTS - 1]
        if not ratios:
            out.append(vehicle)
            continue
        group_id += 1
        sub_conf = round(parent_conf * SPLIT_CONF_SCALE, 2)
        if axis == 'x':
            start, span, low, high = (float(x1), bw, float(y1), float(y2))
        else:
            start, span, low, high = (float(y1), bh, float(x1), float(x2))
        cuts = [start] + [start + span * ratio for ratio in ratios] + [start + span]
        boxes = []
        for left, right in zip(cuts[:-1], cuts[1:]):
            if right - left <= 0:
                continue
            if axis == 'x':
                boxes.append((left, low, right, high))
            else:
                boxes.append((low, left, high, right))
        if len(boxes) < 2:
            out.append(vehicle)
            continue
        if DEBUG:
            print(f"[SPLIT] {cls} {int(round(bw))}x{int(round(bh))} "
                  f"axis={axis} at={['%.2f' % r for r in ratios]} "
                  f"conf={parent_conf:.2f} -> {len(boxes)} boxes")
        for sub_box in boxes:
            sub = dict(vehicle)
            sub["box"] = sub_box
            sub["center"] = ((sub_box[0] + sub_box[2]) / 2.0,
                             (sub_box[1] + sub_box[3]) / 2.0)
            sub["conf"] = sub_conf
            sub["parent_conf"] = parent_conf
            sub["split_group"] = (id(vehicle), group_id)
            out.append(sub)
    return out


def _merge_split_back(vehicles):
    """Merge sibling sub-boxes of one split back into one box.

    Two sub-boxes from the same split_group that overlap at IoU >
    SPLIT_MERGE_IOU and whose centres are close on both axes are one
    vehicle. Parts stacked or side by side stay separate. The merged box
    takes the average coordinates and the parent confidence.
    """
    if not vehicles:
        return []
    singles = []
    groups = {}
    for vehicle in vehicles:
        group = vehicle.get("split_group")
        if group is None:
            singles.append(vehicle)
        else:
            groups.setdefault(group, []).append(vehicle)
    merged_out = []
    for group, items in groups.items():
        items = sorted(
            items, key=lambda v: float(v.get("conf") or 0.0), reverse=True)
        merged = []
        for vehicle in items:
            box = vehicle["box"]
            bw = max(1.0, float(box[2]) - float(box[0]))
            bh = max(1.0, float(box[3]) - float(box[1]))
            bx = (float(box[0]) + float(box[2])) / 2.0
            by = (float(box[1]) + float(box[3])) / 2.0
            done = False
            for i, other in enumerate(merged):
                obox = other["box"]
                obw = max(1.0, float(obox[2]) - float(obox[0]))
                obh = max(1.0, float(obox[3]) - float(obox[1]))
                ox = (float(obox[0]) + float(obox[2])) / 2.0
                oy = (float(obox[1]) + float(obox[3])) / 2.0
                iou, _ = _box_overlap(box, obox)
                dist = math.hypot(bx - ox, by - oy)
                # A split part sits beside or above its sibling. Never merge
                # parts whose centres are clearly apart on either axis.
                if (abs(by - oy) > STACK_CY_FACTOR * min(bh, obh)
                        or abs(bx - ox) > STACK_CY_FACTOR * min(bw, obw)):
                    continue
                if bw * bh <= obw * obh:
                    small_side = max(bw, bh)
                else:
                    small_side = max(obw, obh)
                if (iou > SPLIT_MERGE_IOU
                        or dist < DEDUP_CENTER * small_side):
                    new_box = (
                        (float(box[0]) + float(obox[0])) / 2.0,
                        (float(box[1]) + float(obox[1])) / 2.0,
                        (float(box[2]) + float(obox[2])) / 2.0,
                        (float(box[3]) + float(obox[3])) / 2.0,
                    )
                    merged_box = dict(other)
                    merged_box["box"] = new_box
                    merged_box["center"] = (
                        (new_box[0] + new_box[2]) / 2.0,
                        (new_box[1] + new_box[3]) / 2.0)
                    merged_box["conf"] = (
                        vehicle.get("parent_conf")
                        if vehicle.get("parent_conf") is not None
                        else other.get("parent_conf", other.get("conf")))
                    merged_box["split_group"] = None
                    merged[i] = merged_box
                    if DEBUG:
                        print(f"[SPLIT] merge back group={group} "
                              f"iou={iou:.2f} dist={dist:.0f} -> 1 box")
                    done = True
                    break
            if not done:
                merged.append(vehicle)
        merged_out.extend(merged)
    return singles + merged_out


def _is_false_positive_box(vehicle, frame_w, frame_h, frame=None):
    """Return True when a box must be dropped (flat Motor, oversized, wall).

    Geometry only; no color rules.
    - Motor: width/height > 2.2, or area > 15% of frame, or 0 wheels and
      width/height > 1.8 (flat slipper / wall corner).
    - Any class: area > 25% of frame.
    - Right-wall region: cx > 0.72 * width and cy < 0.45 * height and
      conf < 0.65.
    """
    if frame_w <= 0 or frame_h <= 0:
        return False
    try:
        x1, y1, x2, y2 = vehicle.get("box")
        bw = abs(float(x2) - float(x1))
        bh = abs(float(y2) - float(y1))
        conf = float(vehicle.get("conf") or 0.0)
    except (TypeError, ValueError):
        return False
    if bw <= 0 or bh <= 0:
        return False
    frame_area = float(frame_w) * float(frame_h)
    area_ratio = (bw * bh) / frame_area
    cx = (float(x1) + float(x2)) / 2.0
    cy = (float(y1) + float(y2)) / 2.0
    if area_ratio > 0.25:
        if DEBUG:
            print(f"[BOX] drop oversized {vehicle.get('class_name')} "
                  f"({conf:.2f}) area_ratio={area_ratio:.2f}")
        return True
    if (cx > float(frame_w) * 0.72 and cy < float(frame_h) * 0.45
            and conf < 0.65):
        if DEBUG:
            print(f"[BOX] drop right-wall {vehicle.get('class_name')} "
                  f"({conf:.2f}) cx={cx:.0f} cy={cy:.0f}")
        return True
    cls = str(vehicle.get("class_name") or "").lower()
    if cls == 'motor':
        aspect = bw / bh
        if aspect > 2.2:
            if DEBUG:
                print(f"[BOX] drop flat Motor ({conf:.2f}) aspect={aspect:.2f}")
            return True
        if area_ratio > 0.15:
            if DEBUG:
                print(f"[BOX] drop big Motor ({conf:.2f}) "
                      f"area_ratio={area_ratio:.2f}")
            return True
        if aspect > 1.8 and frame is not None:
            try:
                crop = frame[max(0, int(round(float(y1)))):max(0, int(round(float(y2)))),
                             max(0, int(round(float(x1)))):max(0, int(round(float(x2))))]
                gray = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                        if crop.size else None)
            except Exception:
                gray = None
            circles = _detect_wheel_circles_geo(gray) if gray is not None else []
            if len(circles) == 0:
                if DEBUG:
                    print(f"[BOX] drop wheel-less Motor ({conf:.2f}) "
                          f"aspect={aspect:.2f}")
                return True
    return False


def _filter_vehicles(vehicles, frame_w, frame_h, frame=None):
    """Drop tiny, low-confidence and false-positive detections."""
    kept = []
    for vehicle in vehicles:
        try:
            conf = float(vehicle.get("conf") or 0.0)
        except (TypeError, ValueError):
            continue
        if is_custom_yolo_model():
            raw_name = str(vehicle.get("class_name") or "")
            min_conf = CLASS_CONF.get(raw_name)
            if min_conf is None:
                lowered = raw_name.lower()
                min_conf = next(
                    (value for key, value in CLASS_CONF.items()
                     if key.lower() == lowered), CONF_FLOOR)
        else:
            min_conf = VEHICLE_CONF
        if conf < min_conf:
            continue
        x1, y1, x2, y2 = vehicle["box"]
        bw = max(0, int(x2) - int(x1))
        bh = max(0, int(y2) - int(y1))
        if bw <= 0 or bh <= 0:
            continue
        area = bw * bh
        if area < MIN_BOX_AREA:
            continue
        # Reject weak wall/road-edge false positives high in the frame.
        cx = (float(x1) + float(x2)) / 2.0
        cy = (float(y1) + float(y2)) / 2.0
        if cy < float(frame_h) * TOP_ZONE_RATIO and conf < TOP_ZONE_MIN_CONF:
            if DEBUG:
                print(f"[BOX] drop top-zone {vehicle.get('class_name')} "
                      f"({conf:.2f}) cy={cy:.0f} < {frame_h * TOP_ZONE_RATIO:.0f}")
            continue
        if _is_false_positive_box(vehicle, frame_w, frame_h, frame=frame):
            continue
        kept.append(vehicle)
    return kept


def _deduplicate_vehicles(vehicles):
    """Strong pre-count dedup: keep only unique objects.

    Boxes are sorted by confidence (highest first). A lower-confidence box
    is dropped when it duplicates a kept box:
    - same class: IoU > DEDUP_IOU_SAME, overlap/min-area > DEDUP_CONTAIN
      (smaller box > 40% inside bigger box), or center distance <
      DEDUP_CENTER * max side of the smaller box;
    - different class: overlap/min-area > DEDUP_IOU_CROSS.
    Close-vehicle guard: two confident same-class boxes that are far apart
    (center distance > CLOSE_GUARD_FACTOR * smaller max side) are never
    merged, so two real adjacent vehicles stay separate. Stacked guard:
    two confident boxes one above the other stay separate too.
    """
    ordered = sorted(
        vehicles or [],
        key=lambda v: float(v.get("conf") or 0.0), reverse=True)
    kept = []
    for vehicle in ordered:
        box = vehicle.get("box")
        if not box:
            continue
        cx = (float(box[0]) + float(box[2])) / 2.0
        cy = (float(box[1]) + float(box[3])) / 2.0
        bw = max(1.0, float(box[2]) - float(box[0]))
        bh = max(1.0, float(box[3]) - float(box[1]))
        cls = str(vehicle.get("class_name") or "").lower()
        try:
            conf = float(vehicle.get("conf") or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        duplicate = False
        for other in kept:
            other_box = other["box"]
            try:
                other_conf = float(other.get("conf") or 0.0)
            except (TypeError, ValueError):
                other_conf = 0.0
            iou, overlap = _box_overlap(box, other_box)
            if cls == str(other.get("class_name") or "").lower():
                ocx = (float(other_box[0]) + float(other_box[2])) / 2.0
                ocy = (float(other_box[1]) + float(other_box[3])) / 2.0
                obw = max(1.0, float(other_box[2]) - float(other_box[0]))
                obh = max(1.0, float(other_box[3]) - float(other_box[1]))
                dist = math.hypot(cx - ocx, cy - ocy)
                # Use the smaller box of the pair for the centre rule.
                if bw * bh <= obw * obh:
                    small_side = max(bw, bh)
                else:
                    small_side = max(obw, obh)
                # Sub-boxes from one split are not skipped. The same rule
                # as any same-class pair applies (IoU > 0.20 or close
                # centers -> one vehicle).
                # Close-vehicle guard: never merge two confident boxes that
                # are far apart. They are two real adjacent vehicles.
                if (dist > CLOSE_GUARD_FACTOR * small_side
                        and conf >= CLOSE_GUARD_MIN_CONF
                        and other_conf >= CLOSE_GUARD_MIN_CONF):
                    continue
                # Stacked guard: two confident boxes one above the other
                # are two vehicles, even when they touch.
                if _is_stacked_apart(box, other_box, conf, other_conf):
                    continue
                if (iou > DEDUP_IOU_SAME
                        or overlap > DEDUP_CONTAIN
                        or dist < DEDUP_CENTER * small_side):
                    if DEBUG:
                        print(f"[DEDUP] drop {cls} ({conf:.2f}) "
                              f"iou={iou:.2f} overlap={overlap:.2f} "
                              f"dist={dist:.0f} -> duplicate")
                    duplicate = True
                    break
            else:
                if overlap > DEDUP_IOU_CROSS:
                    if DEBUG:
                        print(f"[DEDUP] drop {cls} ({conf:.2f}) "
                              f"cross overlap={overlap:.2f}")
                    duplicate = True
                    break
        if not duplicate:
            kept.append(vehicle)
    return kept


def _detect_vehicles(model, frame):
    """Resize to 800 wide, apply CLAHE, run YOLO at imgsz=800, scale back.

    Pipeline: YOLO -> per-class filter -> same-class merge -> optional
    2-band rescue split -> dedup. Every step keeps one box per vehicle.
    """
    if frame is None or frame.size == 0 or model is None:
        return []
    frame_h, frame_w = frame.shape[:2]
    if frame_w <= 0 or frame_h <= 0:
        return []
    target_w = DETECT_RESIZE_WIDTH
    target_h = max(1, int(round(frame_h * (target_w / float(frame_w)))))
    if frame_w == target_w and frame_h == target_h:
        resized = frame
    else:
        interp = cv2.INTER_AREA if frame_w > target_w else cv2.INTER_LINEAR
        resized = cv2.resize(frame, (target_w, target_h), interpolation=interp)
    # CLAHE on the resized frame only: cheap and improves shadow contrast.
    enhanced = _apply_clahe(resized)
    # Map boxes from the resized image back to original display coordinates.
    scale_back = target_w / float(frame_w)

    found = _yolo_predict(
        model, enhanced, scale=scale_back, imgsz=INFER_IMGSZ)
    found = _filter_vehicles(found, frame_w, frame_h, frame=frame)
    found = _merge_vehicles(found)
    found = _split_two_band_boxes(found, frame=frame)
    found = _merge_split_back(found)
    found = _deduplicate_vehicles(found)
    if DEBUG:
        for vehicle in found:
            x1, y1, x2, y2 = vehicle["box"]
            print(f"[BOX] {vehicle.get('class_name')} "
                  f"({float(vehicle.get('conf') or 0.0):.2f}) "
                  f"[{int(round(x1))},{int(round(y1))},{int(round(x2))},{int(round(y2))}]")
        print(f"[BOX] count={len(found)}")
    return found


class _CountDebouncer:
    """Temporal smoothing over a rolling time window.

    Raw counts from the last `window_seconds` are kept. The target count
    is the highest raw count seen in that window. A new target is accepted
    only when recent frames support it at least twice, so one noisy zero
    frame or one false positive cannot flip the count. With the default
    0.4s window the count updates quickly.
    """

    def __init__(self, window_seconds=DEBOUNCE_SECONDS):
        self.window_seconds = max(0.1, float(window_seconds))
        self.recent_seconds = min(1.0, self.window_seconds)
        self.stable = 0
        self._samples = []

    def seed(self, count):
        self.stable = max(0, int(count or 0))
        self._samples = []

    def reset(self):
        self.seed(0)

    def update(self, raw_count, now=None):
        """Return (stable_count, changed)."""
        now = time.monotonic() if now is None else float(now)
        raw_count = max(0, int(raw_count or 0))
        cutoff = now - self.window_seconds
        self._samples.append((now, raw_count))
        self._samples = [(t, c) for (t, c) in self._samples if t >= cutoff]
        if not self._samples:
            return self.stable, False
        # Wait for most of the window before deciding.
        if (now - self._samples[0][0]) < (self.window_seconds * 0.8):
            return self.stable, False
        # Use the most common (mode) recent count instead of max(), so a
        # single noisy high sample cannot make the count flicker. A tie
        # keeps the current stable count.
        frequencies = {}
        for _, count in self._samples:
            frequencies[count] = frequencies.get(count, 0) + 1
        best = max(
            frequencies,
            key=lambda count: (frequencies[count],
                               1 if count == self.stable else 0,
                               count),
        )
        if best == self.stable:
            return self.stable, False
        # The new count must lead the stable count by at least 2 samples,
        # so a near-even oscillation (for example 8/9/8/9) holds still.
        stable_freq = frequencies.get(self.stable, 0)
        if frequencies[best] - stable_freq < 2:
            return self.stable, False
        recent_start = now - self.recent_seconds
        support = sum(
            1 for t, count in self._samples
            if t >= recent_start and count == best)
        # A drop may land on 1 recent sample so it shows up quickly. A rise
        # still needs 2 samples, so one noisy frame cannot add a vehicle.
        needed = 2 if best > self.stable else 1
        if support < needed:
            return self.stable, False
        self.stable = best
        return self.stable, True


class _TemporalConfirmer:
    """Require the same class in consecutive YOLO passes before counting."""

    def __init__(self, confirm_count=TEMPORAL_CONFIRM_COUNT,
                 miss_tolerance=TEMPORAL_MISS_TOLERANCE):
        self.confirm_count = max(1, int(confirm_count))
        self.miss_tolerance = max(0, int(miss_tolerance))
        self._pass = 0
        self._entries = []

    def clear(self):
        self._entries = []
        self._pass = 0

    def update(self, detections, now=None):
        """Return detections confirmed in consecutive passes."""
        now = time.monotonic() if now is None else float(now)
        self._pass += 1
        current_pass = self._pass
        used = set()
        new_entries = []
        confirmed = []
        for det in detections or []:
            box = det.get("box")
            if not box:
                continue
            class_name = str(det.get("class_name") or "").lower()
            center = det.get("center")
            if not center:
                center = ((box[0] + box[2]) / 2.0,
                          (box[1] + box[3]) / 2.0)
            best_idx = None
            best_score = None
            for idx, entry in enumerate(self._entries):
                if idx in used:
                    continue
                # Match a recent pass within the miss tolerance.
                passes_missed = current_pass - int(entry.get("last_pass", 0)) - 1
                if passes_missed > self.miss_tolerance:
                    continue
                if entry.get("class_name") != class_name:
                    continue
                iou, _ = _box_overlap(box, entry["box"])
                if iou < TEMPORAL_MATCH_IOU:
                    continue
                score = iou
                if best_score is None or score > best_score:
                    best_idx = idx
                    best_score = score
            if best_idx is not None:
                used.add(best_idx)
                count = int(self._entries[best_idx].get("count", 1)) + 1
            else:
                count = 1
            new_entries.append({
                "box": box,
                "center": center,
                "class_name": class_name,
                "count": count,
                "last_pass": current_pass,
                "last_seen": now,
                "missed": 0,
                "det": det,
            })
            if count >= self.confirm_count:
                confirmed.append(det)
        # Keep unseen entries for TEMPORAL_MISS_TOLERANCE missed passes.
        # A missed pass does not reset the count, so a confirmed box stays
        # confirmed until the tolerance runs out.
        for idx, entry in enumerate(self._entries):
            if idx in used:
                continue
            missed = int(entry.get("missed", 0)) + 1
            if missed <= self.miss_tolerance:
                kept = dict(entry)
                kept["missed"] = missed
                new_entries.append(kept)
                if int(kept.get("count", 1)) >= self.confirm_count:
                    confirmed.append(kept.get("det") or {
                        "box": kept["box"],
                        "center": kept.get("center"),
                        "class_name": kept.get("class_name"),
                        "conf": 0.0,
                        "source": "yolo",
                    })
        self._entries = new_entries
        return confirmed


class _VehicleTracker:
    """Track detected toys across frames with a short occlusion memory.

    Each track keeps a box, centre and last_seen time. A detection matches
    a track by IoU, box containment or centre distance. When a toy is
    briefly missed (covered by another toy or a weak YOLO frame), its
    track stays in the count for `grace_seconds`. Two overlapping toys
    keep two separate tracks.
    """

    def __init__(self, grace_seconds=TRACK_GRACE_SECONDS):
        self.grace_seconds = max(0.5, float(grace_seconds))
        self._tracks = []
        self._next_id = 1

    def clear(self):
        self._tracks = []

    def _match_score(self, det, track):
        # Different raw YOLO classes are separate objects and never share a track.
        det_cls = str(det.get("class_name") or "").lower()
        track_cls = str(track.get("yolo_class_name")
                        or track.get("class_name") or "").lower()
        if det_cls and track_cls and det_cls != track_cls:
            return None
        iou, _ = _box_overlap(det["box"], track["box"])
        dx = float(det["center"][0]) - float(track["center"][0])
        dy = float(det["center"][1]) - float(track["center"][1])
        dist = math.hypot(dx, dy)
        if iou <= TRACK_IOU and dist >= TRACK_CENTER_DIST:
            return None
        # Prefer IoU, then closer center, so one box matches one track.
        return iou - dist / 1000.0

    def _box_center(self, det):
        center = det.get("center")
        if center:
            return center
        x1, y1, x2, y2 = det["box"]
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def _apply_geometry(self, track, det, frame):
        """Cache and reuse geometry label tie-breaker per track ID."""
        yolo_class = (det.get("class_name")
                      or track.get("yolo_class_name")
                      or track.get("class_name")
                      or "vehicle")
        track["yolo_class_name"] = yolo_class
        try:
            conf = float(det.get("conf")
                         if det.get("conf") is not None
                         else (track.get("conf") or 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        # Excavator (tracks) and Motor keep their YOLO label.
        protected = str(yolo_class).lower() in ('excavator', 'motor')
        # A confident YOLO label is kept as-is. Geometry only refines weak
        # labels, so a checked 'car 0.76-0.89' never becomes 'truck'.
        confident = conf >= GEOM_MAX_CONF
        if not GEOM_ENABLED or protected or confident:
            track["class_name"] = yolo_class
            if DEBUG:
                reason = "disabled" if not GEOM_ENABLED else str(yolo_class).lower()
                if confident:
                    reason = f"confident({conf:.2f})"
                print(f"[GEOM] id={track['id']} yolo={yolo_class}({conf:.2f}) "
                      f"geom=skipped({reason}) final={track['class_name']}")
            return
        box = track.get("box")
        # Reuse the cached geometry result. A cached "no label" is retried
        # when the box changed enough, so a small/dark car can still be
        # relabeled later in its track.
        if track.get("geom_checked"):
            cached = track.get("geom_label")
            retry = (cached is None
                     and _geometry_box_changed(track.get("geom_box"), box))
            if not retry:
                track["class_name"] = cached if cached else yolo_class
                if DEBUG:
                    print(f"[GEOM] id={track['id']} yolo={yolo_class}({conf:.2f}) "
                          f"geom=cached({track.get('geom_info')}) final={track['class_name']}")
                return
            if DEBUG:
                print(f"[GEOM] id={track['id']} cached=None and box moved -> retry")
        if not box or frame is None:
            track["class_name"] = yolo_class
            return
        bw = float(box[2]) - float(box[0])
        bh = float(box[3]) - float(box[1])
        if min(bw, bh) < GEOM_MIN_BOX_DIM:
            track["class_name"] = yolo_class
            if DEBUG:
                print(f"[GEOM] id={track['id']} yolo={yolo_class}({conf:.2f}) "
                      f"geom=skipped(small:{int(round(bw))}x{int(round(bh))}) "
                      f"final={track['class_name']}")
            return
        geom_label, geom_info = _classify_geometry(box, frame)
        track["geom_checked"] = True
        track["geom_label"] = geom_label
        track["geom_box"] = tuple(float(x) for x in box)
        track["geom_info"] = geom_info
        track["class_name"] = geom_label if geom_label else yolo_class
        if DEBUG:
            print(f"[GEOM] id={track['id']} yolo={yolo_class}({conf:.2f}) "
                  f"geom={geom_info} final={track['class_name']}")

    def _new_track(self, det, now, frame=None):
        yolo_class = det.get("class_name") or "vehicle"
        track = {
            "id": self._next_id,
            "box": det["box"],
            "center": self._box_center(det),
            "conf": det.get("conf"),
            "class_name": yolo_class,
            "yolo_class_name": yolo_class,
            "source": det.get("source") or "yolo",
            "split_group": det.get("split_group"),
            "geom_checked": False,
            "geom_label": None,
            "geom_info": None,
            "last_seen": now,
            "retained": False,
        }
        self._next_id += 1
        self._apply_geometry(track, det, frame)
        return track

    def _update_track(self, track, det, now, frame=None):
        # Smooth box coordinates between detections with SMOOTH_ALPHA.
        if track.get("box"):
            track["box"] = _smooth_box(track["box"], det["box"])
        else:
            track["box"] = det["box"]
        sx1, sy1, sx2, sy2 = track["box"]
        track["center"] = ((sx1 + sx2) / 2.0, (sy1 + sy2) / 2.0)
        if det.get("conf") is not None:
            track["conf"] = det.get("conf")
        if det.get("source"):
            track["source"] = det.get("source")
        if det.get("split_group") is not None:
            track["split_group"] = det.get("split_group")
        self._apply_geometry(track, det, frame)
        track["last_seen"] = now
        track["retained"] = False

    def update(self, detections, now=None, frame=None):
        """Update tracks and return all active vehicles (incl. retained)."""
        now = time.monotonic() if now is None else float(now)
        self._tracks = [
            t for t in self._tracks
            if (now - t["last_seen"]) <= self.grace_seconds
        ]
        for track in self._tracks:
            track["retained"] = True
        detections = list(detections or [])
        pairs = []
        for di, det in enumerate(detections):
            if not det.get("center"):
                det = dict(det)
                det["center"] = self._box_center(det)
                detections[di] = det
            for ti, track in enumerate(self._tracks):
                score = self._match_score(det, track)
                if score is not None:
                    pairs.append((score, di, ti))
        pairs.sort(key=lambda item: item[0], reverse=True)
        used_det = set()
        used_track = set()
        for score, di, ti in pairs:
            if di in used_det or ti in used_track:
                continue
            used_det.add(di)
            used_track.add(ti)
            self._update_track(self._tracks[ti], detections[di], now, frame=frame)
        for di, det in enumerate(detections):
            if di in used_det:
                continue
            self._tracks.append(self._new_track(det, now, frame=frame))
        # Never keep two overlapping tracks for the same toy.
        unique_tracks = []
        for track in sorted(
                self._tracks,
                key=lambda t: float(t.get("conf") or 0.0), reverse=True):
            t_cls = str(track.get("yolo_class_name")
                        or track.get("class_name") or "").lower()
            dup = False
            for other in unique_tracks:
                other_cls = str(other.get("yolo_class_name")
                                or other.get("class_name") or "").lower()
                # Sub-boxes of one split use the same rules as any pair.
                if other_cls != t_cls:
                    continue
                iou, _ = _box_overlap(track["box"], other["box"])
                tcx, tcy = track["center"]
                ocx, ocy = other["center"]
                dist = math.hypot(float(tcx) - float(ocx),
                                  float(tcy) - float(ocy))
                # Close-vehicle guard: keep confident tracks that are far
                # apart, so adjacent real vehicles stay as two tracks.
                tb = track["box"]
                ob = other["box"]
                tside = max(abs(float(tb[2]) - float(tb[0])),
                            abs(float(tb[3]) - float(tb[1])))
                oside = max(abs(float(ob[2]) - float(ob[0])),
                            abs(float(ob[3]) - float(ob[1])))
                tconf = float(track.get("conf") or 0.0)
                oconf = float(other.get("conf") or 0.0)
                if (dist > CLOSE_GUARD_FACTOR * min(tside, oside)
                        and tconf >= CLOSE_GUARD_MIN_CONF
                        and oconf >= CLOSE_GUARD_MIN_CONF):
                    continue
                # Stacked guard: two confident tracks one above the other are
                # two vehicles, even when their boxes touch.
                if _is_stacked_apart(tb, ob, tconf, oconf):
                    continue
                if (iou > DEDUP_IOU_SAME
                        or dist < DEDUP_CENTER * min(tside, oside)):
                    dup = True
                    break
            if not dup:
                unique_tracks.append(track)
        self._tracks = unique_tracks
        return [
            {
                "id": t["id"],
                "box": t["box"],
                "center": t["center"],
                "conf": t["conf"],
                "class_name": t["class_name"],
                "source": t["source"],
                "split_group": t.get("split_group"),
                "retained": t["retained"],
            }
            for t in self._tracks
        ]


def _draw_frame(frame, vehicles, occupied=0, total=0, available=0):
    """Draw vehicle boxes and a capacity HUD. No grid.

    The first `total` fresh boxes (by confidence) are yellow. Fresh boxes
    beyond the capacity are red and marked (OVER). A retained (grace) box
    is drawn faded and marked (hold); it does not raise the count.
    """
    output = frame.copy()
    total = max(0, int(total or 0))
    occupied = max(0, int(occupied or 0))
    available = max(0, int(available or 0))
    # Fresh boxes come first so over-capacity red only marks fresh extras.
    ordered = sorted(
        vehicles,
        key=lambda v: (bool(v.get("retained")),
                       -float(v.get("conf") or 0.0)),
    )
    for index, vehicle in enumerate(ordered):
        try:
            x1, y1, x2, y2 = vehicle["box"]
            conf = float(vehicle.get("conf") or 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        is_over = index >= total
        # A retained track is kept in the count but faded on screen.
        retained = bool(vehicle.get("retained"))
        color = OVER_CAPACITY_BOX_COLOR if is_over else NORMAL_BOX_COLOR
        thickness = 2
        if retained:
            color = tuple(int(c * 0.55 + 60) for c in color)
            thickness = 1
        cv2.rectangle(output, (int(x1), int(y1)), (int(x2), int(y2)),
                      color, thickness)
        name = vehicle.get("class_name") or "vehicle"
        label = f"{name} {conf:.2f}"
        if is_over:
            label += " (OVER)"
        if retained:
            label += " (hold)"
        cv2.putText(output, label, (int(x1), max(15, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    banner = f"Occupied {occupied} / {total}   Available {available}"
    (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(output, (8, 8), (8 + tw + 14, 8 + th + 14), (0, 0, 0), -1)
    cv2.putText(output, banner, (15, 8 + th + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, NORMAL_BOX_COLOR, 2)
    if occupied > total:
        warning = "Over Capacity"
        (ww, wh), _ = cv2.getTextSize(
            warning, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        wy = 8 + th + 24
        cv2.rectangle(output, (8, wy), (8 + ww + 14, wy + wh + 14),
                      (0, 0, 0), -1)
        cv2.putText(output, warning, (15, wy + wh + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    OVER_CAPACITY_BOX_COLOR, 2)
    return output


def _placeholder_frame(message="Camera offline", sub_message=None):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    (tw, th), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    cv2.putText(frame, message, (max(10, (640 - tw) // 2), (480 + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 220, 220), 2)
    if sub_message:
        (sw, sh), _ = cv2.getTextSize(sub_message, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(frame, sub_message, (max(10, (640 - sw) // 2), (480 + th) // 2 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
    return frame


def _encode_jpeg(frame, quality=JPEG_QUALITY):
    ok, buffer = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        return None
    return buffer.tobytes()


def _mjpeg_response(generator):
    content_type = "multipart/x-mixed-replace; boundary=frame"
    response = StreamingHttpResponse(generator, content_type=content_type)
    response["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response["Pragma"] = "no-cache"
    return response


@login_required
def lot_camera(request, lot_id):
    """MJPEG live camera view for ONE parking lot (uses only that lot's camera)."""
    lot = visible_lots_for(request.user).filter(pk=lot_id).first()
    if lot is None:
        raise Http404("Parking lot not found")
    return _mjpeg_response(_frame_generator(lot_id=lot.pk))


@login_required
def camera_stream(request):
    """Legacy MJPEG URL. Uses the lot_id query parameter when given."""
    lot_id = request.GET.get('lot_id')
    if lot_id and lot_id.isdigit():
        return lot_camera(request, int(lot_id))
    lot = visible_lots_for(request.user).order_by('id').first()
    if lot is not None:
        return _mjpeg_response(_frame_generator(lot_id=lot.pk))
    return _mjpeg_response(_frame_generator(
        lot_id=None, source_override=_resolve_legacy_camera_source(),
    ))


def _stop_stream_manager(lot_id):
    """Stop and remove the stream manager for one lot (if it exists)."""
    with stream_managers_lock:
        manager = stream_managers.pop(lot_id, None)
    if manager is not None:
        manager.request_stop()
        manager.join(timeout=3.0)


def _get_stream_manager(lot_id, source, lot_name):
    """Return the shared stream manager for this lot, restarting it if needed.

    There is always at most ONE camera reader thread per lot_id. If the camera
    source changed, the old manager is stopped before the new one starts.
    """
    source = (source or '').strip()
    while True:
        old = None
        with stream_managers_lock:
            manager = stream_managers.get(lot_id)
            if manager is not None and (
                manager.source != source or not manager.is_alive()
            ):
                old = stream_managers.pop(lot_id, None)
            elif manager is not None:
                manager.add_client()
                return manager
        if old is not None:
            old.request_stop()
            old.join(timeout=3.0)
            continue
        with stream_managers_lock:
            manager = stream_managers.get(lot_id)
            if manager is not None:
                manager.add_client()
                return manager
            manager = _LotStreamManager(lot_id, source, lot_name)
            manager.add_client()
            stream_managers[lot_id] = manager
            manager.start()
            return manager


class _LotStreamManager:
    """Per-lot camera manager with two background threads.

    - Reader thread: opens the camera once and always keeps ONLY the latest
      raw frame in memory, so stale buffered frames never build up.
    - Detection thread: every ~0.4 seconds runs YOLO on the whole frame,
      debounces the vehicle count for ~2.5 seconds, saves the lot-level
      occupied_count, and caches the overlay data.

    The MJPEG stream view reads the cached frame and overlay data. It never
    opens a VideoCapture and never waits for YOLO.
    """

    def __init__(self, lot_id, source, lot_name):
        self.lot_id = lot_id
        self.source = (source or '').strip()
        self.lot_name = lot_name or "Parking Lot"
        self._lock = threading.Lock()
        self._clients = 0
        self._last_client_left = time.monotonic()
        self._stop_event = threading.Event()
        # Shared camera/frame state (protected by self._lock).
        self._latest_frame = None
        self._frame_seq = 0
        self._online = False
        self._low_light = False
        self._fps = 0.0
        # Shared detection state (protected by self._lock).
        self._vehicles = []
        self._det_seq = 0
        self._detected_count = 0
        self._occupied = 0
        self._total = TOTAL_SLOTS
        self._available = TOTAL_SLOTS
        self._over_capacity = False
        self._reader = threading.Thread(
            target=self._reader_loop, daemon=True, name=f"cam-reader-{lot_id}")
        self._detector = threading.Thread(
            target=self._detector_loop, daemon=True, name=f"cam-detect-{lot_id}")

    # ----- lifecycle -----------------------------------------------------
    def start(self):
        self._reader.start()
        self._detector.start()

    def request_stop(self):
        self._stop_event.set()

    def join(self, timeout=None):
        self._reader.join(timeout)
        self._detector.join(timeout)

    def is_alive(self):
        return self._reader.is_alive() or self._detector.is_alive()

    def add_client(self):
        with self._lock:
            self._clients += 1

    def remove_client(self):
        with self._lock:
            self._clients = max(0, self._clients - 1)
            self._last_client_left = time.monotonic()

    def _keep_running(self):
        if self._stop_event.is_set():
            return False
        with self._lock:
            if self._clients > 0:
                return True
            return (time.monotonic() - self._last_client_left) <= STREAM_IDLE_TIMEOUT

    def snapshot(self):
        """Copy the shared state needed by the MJPEG stream view."""
        with self._lock:
            return {
                "frame": self._latest_frame,
                "frame_seq": self._frame_seq,
                "det_seq": self._det_seq,
                "online": self._online,
                "low_light": self._low_light,
                "fps": self._fps,
                "vehicles": [v for v in self._vehicles
                             if not v.get("retained")],
                "detected_count": self._detected_count,
                "occupied": self._occupied,
                "total": self._total,
                "available": self._available,
                "over_capacity": self._over_capacity,
            }

    # ----- camera reader thread -----------------------------------------
    def _open_capture(self):
        """Open the lot camera once with a tiny buffer and 640x480 target."""
        src = self.source
        if not src:
            return None, False, None, None
        if os.path.isfile(src):
            image = cv2.imread(src)
            if image is not None:
                return None, True, image, None
            return None, False, None, "file could not be read"
        if src.isdigit():
            src = int(src)
        try:
            if isinstance(src, str) and src.lower().startswith('rtsp://'):
                # TCP avoids packet loss and extra delay on Wi-Fi.
                os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp'
                cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            else:
                cap = cv2.VideoCapture(src)
        except Exception as exc:
            return None, False, None, str(exc)
        if not cap.isOpened():
            try:
                cap.release()
            except Exception:
                pass
            return None, False, None, "stream did not open"
        # Keep only the newest frame and ask the phone for a small frame.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        return cap, False, None, None

    def _set_offline(self, cap=None):
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        with self._lock:
            self._latest_frame = None
            self._online = False
            self._fps = 0.0

    def _reader_loop(self):
        close_old_connections()
        cap = None
        is_image = False
        static_frame = None
        next_open_at = 0.0
        last_warn = 0.0
        fps_count = 0
        fps_started = time.monotonic()
        fps_value = 0.0
        try:
            while self._keep_running():
                frame = None
                if is_image and static_frame is not None:
                    frame = static_frame.copy()
                elif cap is not None:
                    ret, raw = cap.read()
                    if ret and raw is not None:
                        frame = raw
                    else:
                        self._set_offline(cap)
                        cap = None
                        next_open_at = time.monotonic() + CAMERA_RETRY_DELAY
                        print(f"WARNING: Lot '{self.lot_name}' camera disconnected from "
                              f"'{self.source}'. Retrying in {CAMERA_RETRY_DELAY:.0f}s...")

                if frame is None:
                    now = time.monotonic()
                    if (cap is None and not is_image and self.source
                            and now >= next_open_at):
                        cap, is_image, static_frame, error = self._open_capture()
                        if cap is None and not is_image:
                            next_open_at = time.monotonic() + CAMERA_RETRY_DELAY
                            if now - last_warn >= 10.0:
                                print(f"WARNING: Cannot open camera source "
                                      f"'{self.source}' for lot '{self.lot_name}' "
                                      f"({error}). Retrying every "
                                      f"{CAMERA_RETRY_DELAY:.0f}s. Check that IP Webcam "
                                      "is running and both devices use the same Wi-Fi.")
                                last_warn = now
                            with self._lock:
                                self._latest_frame = None
                                self._online = False
                                self._fps = 0.0
                        else:
                            next_open_at = 0.0
                            if cap is not None:
                                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    if frame is None:
                        time.sleep(0.1)
                        continue

                # "Low light" only for an extremely dark (near black) frame.
                low_light = float(frame.mean()) < LOW_LIGHT_THRESHOLD
                now = time.monotonic()
                fps_count += 1
                if now - fps_started >= 1.0:
                    fps_value = fps_count / (now - fps_started)
                    fps_count = 0
                    fps_started = now

                with self._lock:
                    # Always overwrite: only the latest frame is kept.
                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._online = True
                    self._low_light = low_light
                    self._fps = fps_value

                if is_image:
                    # A still test image does not need a tight loop.
                    time.sleep(0.05)
        except Exception as exc:
            print(f"WARNING: Camera reader for lot '{self.lot_name}' stopped: {exc}")
        finally:
            self._set_offline(cap)
            close_old_connections()

    # ----- detection thread ---------------------------------------------
    def _persist_occupancy(self, total, occupied_count, raw_count, confidence,
                           write_log=True):
        """Save the debounced lot-level count and add a change log."""
        total = max(0, int(total or 0))
        occupied_count = max(0, int(occupied_count or 0))
        available = max(0, total - occupied_count)
        raw_count = max(0, int(raw_count or 0))
        now = timezone.now()
        ParkingLot.objects.filter(pk=self.lot_id).update(
            occupied_count=occupied_count,
            last_detected_at=now,
        )
        if write_log:
            status = 'occupied' if occupied_count > 0 else 'vacant'
            rounded_conf = None
            if confidence is not None:
                try:
                    rounded_conf = round(float(confidence), 2)
                except (TypeError, ValueError):
                    rounded_conf = None
            LotOccupancyLog.objects.create(
                lot_id=self.lot_id,
                occupied_count=occupied_count,
                available_count=available,
                raw_count=raw_count,
                status=status,
                confidence=rounded_conf,
            )
        return occupied_count

    def _detector_loop(self):
        """Detect vehicles on the whole frame, debounce, and save lot counts."""
        close_old_connections()
        model = None
        model_tried = False
        lot = None
        lot_total = 0
        lot_total_key = None
        lot_occupied = 0
        debouncer = _CountDebouncer(DEBOUNCE_SECONDS)
        tracker = _VehicleTracker(TRACK_GRACE_SECONDS)
        confirmer = _TemporalConfirmer()
        detect_count = 0
        last_detect_seq = None
        try:
            while self._keep_running():
                started = time.monotonic()
                with self._lock:
                    frame = self._latest_frame
                    online = self._online
                    frame_seq = self._frame_seq

                # Reload lot config about every 2 seconds so edits show up.
                if detect_count == 0 or detect_count % 5 == 0:
                    close_old_connections()
                    fresh = ParkingLot.objects.filter(pk=self.lot_id).first()
                    if fresh is not None:
                        lot = fresh
                        new_total = _resolve_total_slots(lot)
                        if new_total != lot_total_key:
                            lot_total = new_total
                            lot_total_key = new_total
                            lot_occupied = max(
                                0, int(lot.occupied_count or 0))
                            debouncer.seed(lot_occupied)
                    else:
                        lot = None
                        lot_total = 0
                        lot_total_key = None
                        lot_occupied = 0
                        debouncer.reset()

                # Offline frame: clear the count now.
                if frame is None or not online:
                    debouncer.reset()
                    tracker.clear()
                    confirmer.clear()
                    if lot is not None and lot_occupied != 0:
                        try:
                            self._persist_occupancy(
                                lot_total, 0, 0, None, write_log=True)
                            lot_occupied = 0
                        except Exception as exc:
                            print(f"WARNING: Could not clear offline occupancy for "
                                  f"'{self.lot_name}': {exc}")
                    with self._lock:
                        self._vehicles = []
                        self._detected_count = 0
                        self._occupied = 0
                        self._total = lot_total
                        self._available = lot_total
                        self._over_capacity = False
                        self._det_seq += 1
                    detect_count += 1
                    time.sleep(0.1)
                    continue

                if lot is None:
                    tracker.clear()
                    confirmer.clear()
                    with self._lock:
                        self._vehicles = []
                        self._detected_count = 0
                        self._occupied = 0
                        self._total = 0
                        self._available = 0
                        self._det_seq += 1
                    detect_count += 1
                    time.sleep(0.5)
                    continue

                # Run YOLO only every YOLO_EVERY_N_FRAMES camera frames.
                if (YOLO_EVERY_N_FRAMES > 1 and last_detect_seq is not None
                        and (frame_seq - last_detect_seq) < YOLO_EVERY_N_FRAMES):
                    time.sleep(0.01)
                    continue
                last_detect_seq = frame_seq

                if not model_tried:
                    model = get_yolo_model()
                    model_tried = True

                # Work on a copy so the reader can replace the shared frame.
                work, brightness = _prepare_frame(frame.copy())

                # Extremely dark (near black) frame: do not mark anything occupied.
                if brightness < LOW_LIGHT_THRESHOLD:
                    debouncer.reset()
                    tracker.clear()
                    confirmer.clear()
                    if lot_occupied != 0:
                        try:
                            self._persist_occupancy(
                                lot_total, 0, 0, None, write_log=True)
                            lot_occupied = 0
                        except Exception as exc:
                            print(f"WARNING: Could not clear dark-frame occupancy for "
                                  f"'{self.lot_name}': {exc}")
                    with self._lock:
                        self._low_light = True
                        self._vehicles = []
                        self._detected_count = 0
                        self._occupied = 0
                        self._total = lot_total
                        self._available = lot_total
                        self._over_capacity = False
                        self._det_seq += 1
                    detect_count += 1
                    elapsed = time.monotonic() - started
                    time.sleep(max(0.0, DETECT_INTERVAL - elapsed))
                    continue

                frame_h, frame_w = work.shape[:2]
                # YOLO + geometry only. No color-based fallback objects.
                vehicles = _detect_vehicles(model, work)
                # Geometry relabel first: a truck on a car becomes a car even
                # at high YOLO confidence, before tracking and counting.
                # Then dedup again, so the relabel cannot leave two boxes.
                vehicles = [_geometry_postclassify(v, work) for v in vehicles]
                vehicles = [
                    v for v in vehicles
                    if not _is_false_positive_box(v, frame_w, frame_h, frame=work)
                ]
                vehicles = _deduplicate_vehicles(vehicles)

                # Confirm each class in 2 consecutive YOLO passes, then
                # smooth and track confirmed boxes across frames.
                now_mono = time.monotonic()
                vehicles = confirmer.update(vehicles, now=now_mono)
                vehicles = tracker.update(vehicles, now=now_mono, frame=work)
                # Count only fresh tracker boxes. A retained box is drawn
                # faded, but it does not raise Occupied.
                raw_count = sum(
                    1 for v in vehicles if not v.get("retained"))

                # Temporal smoothing of the count over SMOOTH_WINDOW_SECONDS.
                previous_count = lot_occupied
                stable_count, changed = debouncer.update(
                    raw_count, now=now_mono)
                # Occupied = full smoothed count (can exceed capacity).
                new_occupied = max(0, int(stable_count or 0))
                if changed and new_occupied != previous_count:
                    confidence = None
                    if vehicles:
                        confidence = round(
                            sum(float(v.get("conf") or 0.0) for v in vehicles)
                            / float(len(vehicles)), 2)
                    try:
                        lot_occupied = self._persist_occupancy(
                            lot_total, new_occupied, raw_count, confidence,
                            write_log=True,
                        )
                    except Exception as exc:
                        print(f"WARNING: Could not update lot occupancy for "
                              f"'{self.lot_name}': {exc}")
                elif detect_count % 10 == 0:
                    try:
                        ParkingLot.objects.filter(pk=self.lot_id).update(
                            last_detected_at=timezone.now())
                    except Exception:
                        pass

                occupied = max(0, int(lot_occupied or 0))
                available = max(0, lot_total - occupied)
                over_capacity = occupied > lot_total
                if DEBUG:
                    labels = [
                        f"{v.get('class_name')}({float(v.get('conf') or 0.0):.2f})"
                        for v in vehicles
                    ]
                    print(f"[DETECT] count={raw_count} occupied={occupied}/{lot_total} "
                          f"over={over_capacity} labels={labels}")
                with self._lock:
                    self._low_light = False
                    self._vehicles = vehicles
                    # Show the smoothed count so badge and capacity agree.
                    self._detected_count = stable_count
                    self._occupied = occupied
                    self._total = lot_total
                    self._available = available
                    self._over_capacity = over_capacity
                    self._det_seq += 1
                detect_count += 1
                elapsed = time.monotonic() - started
                time.sleep(max(0.0, DETECT_INTERVAL - elapsed))
        except Exception as exc:
            print(f"WARNING: Detection worker for lot '{self.lot_name}' stopped: {exc}")
        finally:
            close_old_connections()


def _frame_generator(lot_id=None, source_override=None):
    """MJPEG generator: reads shared frames and cached overlays only.

    This view never opens VideoCapture, so stream FPS does not depend on YOLO.
    """
    lot = ParkingLot.objects.filter(pk=lot_id).first() if lot_id is not None else None
    lot_name = lot.name if lot is not None else "Parking Lot"
    source = source_override if source_override is not None else _lot_camera_source(lot)
    if not source:
        print(f"WARNING: Lot '{lot_name}' (id={lot_id}) has no camera_source.")

    manager = _get_stream_manager(lot_id, source, lot_name)
    offline_jpg = _encode_jpeg(_placeholder_frame(
        "Camera Offline" if source else "No camera configured",
        f"Lot: {lot_name}" + (f" | {source}" if source else ""),
    ))
    dark_jpg = _encode_jpeg(_placeholder_frame(
        "Camera dark / blocked", "Check lens or lighting",
    ))
    last_key = None
    last_jpg = None
    try:
        while True:
            cycle_start = time.monotonic()
            snap = manager.snapshot()
            frame = snap["frame"]

            if frame is None or not snap["online"]:
                if offline_jpg:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                           + offline_jpg + b"\r\n")
                last_key = None
                time.sleep(STREAM_FPS_DELAY)
                continue

            if snap.get("low_light"):
                if dark_jpg:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                           + dark_jpg + b"\r\n")
                last_key = None
                time.sleep(STREAM_FPS_DELAY)
                continue

            key = (snap["frame_seq"], snap["det_seq"])
            if key != last_key or last_jpg is None:
                # Raw natural frame; mild brightening only if truly dark.
                display, _ = _prepare_frame(frame.copy())
                display = _draw_frame(
                    display, snap.get("vehicles", []),
                    snap.get("occupied", 0), snap.get("total", 0),
                    snap.get("available", 0))
                last_jpg = _encode_jpeg(display)
                last_key = key

            if last_jpg:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                       + last_jpg + b"\r\n")
            elapsed = time.monotonic() - cycle_start
            sleep_for = STREAM_FPS_DELAY - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)
    except GeneratorExit:
        pass
    finally:
        manager.remove_client()


def _lot_summary(lot):
    total = _resolve_total_slots(lot)
    occupied = max(0, int(lot.occupied_count or 0))
    return {
        "id": lot.pk,
        "name": lot.name,
        "location": lot.location,
        "camera_source": lot.camera_source,
        "total_spaces": total,
        "occupied_count": occupied,
        "available_count": max(0, total - occupied),
    }


@login_required
def dashboard(request, lot_id=None):
    """HTML Dashboard: lot selector, live camera, capacity summary, history."""
    all_lots = list(visible_lots_for(request.user).order_by('name'))

    selected_id = lot_id
    if selected_id is None:
        query_lot = request.GET.get('lot')
        if query_lot and query_lot.isdigit():
            selected_id = int(query_lot)
    selected_lot = None
    if selected_id is not None:
        selected_lot = next((l for l in all_lots if l.pk == selected_id), None)
        if selected_lot is None:
            raise Http404("Parking lot not found")
    elif all_lots:
        selected_lot = all_lots[0]

    # Lot selector cards with lot-level capacity counts.
    lot_cards = []
    for lot in all_lots:
        total = _resolve_total_slots(lot)
        occupied = max(0, int(lot.occupied_count or 0))
        available = max(0, total - occupied)
        lot_cards.append({
            "id": lot.pk,
            "name": lot.name,
            "location": lot.location,
            "camera_source": lot.camera_source,
            "total": total,
            "available": available,
            "occupied": occupied,
            "over_capacity": occupied > total,
            "selected": bool(selected_lot and selected_lot.pk == lot.pk),
        })

    capacity = None
    capacity_pills = []
    if selected_lot is not None:
        capacity = _capacity_layout(selected_lot)
        capacity_pills = [
            {"number": number, "occupied": number <= capacity["occupied"]}
            for number in range(1, capacity["total"] + 1)
        ]

    history = _lot_history(selected_lot, limit=50) if selected_lot is not None else []

    totals = {
        "total": sum(card["total"] for card in lot_cards),
        "available": sum(card["available"] for card in lot_cards),
        "occupied": sum(card["occupied"] for card in lot_cards),
    }
    camera_count = sum(1 for card in lot_cards if (card.get("camera_source") or '').strip())

    profile = get_user_profile(request.user)
    is_admin = is_system_admin(request.user)
    if request.user.is_superuser:
        role_label = 'ADMIN'
    else:
        role_label = profile.role_label if profile else 'STAFF'
    context = {
        "lot_cards": lot_cards,
        "selected_lot": selected_lot,
        "capacity": capacity,
        "capacity_pills": capacity_pills,
        "history": history,
        "totals": totals,
        "camera_count": camera_count,
        "is_system_admin": is_admin,
        "is_guard": is_guard(request.user),
        "role_label": role_label,
        "admin_url": reverse('admin:index') if is_admin else None,
        "active_nav": 'dashboard',
    }
    return render(request, "parking/dashboard.html", context)


def _parse_report_date(value):
    """Parse a YYYY-MM-DD filter value. Return None when invalid."""
    if not value:
        return None
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


REPORT_PER_PAGE_CHOICES = (10, 20, 25, 50)
SPACE_PER_PAGE_CHOICES = (10, 20, 25, 50)
DEFAULT_REPORT_PER_PAGE = 20
DEFAULT_SPACE_PER_PAGE = 20


def _report_int_param(request, name, default, choices):
    """Read an integer GET parameter, falling back to a safe default."""
    raw = (request.GET.get(name) or '').strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = default
    if choices and value not in choices:
        value = default
    return value


def _report_pagination(request, page_param, per_page_param, default_per_page,
                       per_page_choices, total):
    """Build pagination metadata for one report table."""
    per_page = _report_int_param(
        request, per_page_param, default_per_page, per_page_choices)
    total_pages = max(1, math.ceil(total / float(per_page))) if total else 1
    try:
        page = int((request.GET.get(page_param) or '1').strip())
    except (TypeError, ValueError):
        page = 1
    page = max(1, min(page, total_pages))
    start = (page - 1) * per_page
    end = min(start + per_page, total)
    return {
        'page': page,
        'per_page': per_page,
        'per_page_choices': per_page_choices,
        'total': total,
        'total_pages': total_pages,
        'start_index': start + 1 if total else 0,
        'end_index': end,
        'has_prev': page > 1,
        'has_next': page < total_pages,
        'prev_page': page - 1 if page > 1 else 1,
        'next_page': page + 1 if page < total_pages else total_pages,
        'start': start,
        'end': end,
    }


def _report_data(request, paginate=True):
    """Collect summary report data for the lots this user can see."""
    lots = list(visible_lots_for(request.user).order_by('name'))

    lot_filter = request.GET.get('lot') or ''
    selected_lot = None
    if lot_filter.isdigit():
        selected_lot = next((l for l in lots if l.pk == int(lot_filter)), None)
    if selected_lot is not None:
        report_lots = [selected_lot]
    else:
        report_lots = lots
    report_lot_ids = [lot.pk for lot in report_lots]

    date_from_raw = (request.GET.get('date_from') or '').strip()
    date_to_raw = (request.GET.get('date_to') or '').strip()
    date_from = _parse_report_date(date_from_raw)
    date_to = _parse_report_date(date_to_raw)

    # Lot-level logs (capacity-based monitoring).
    logs_qs = LotOccupancyLog.objects.filter(lot_id__in=report_lot_ids)
    if date_from is not None:
        logs_qs = logs_qs.filter(detected_at__date__gte=date_from)
    if date_to is not None:
        logs_qs = logs_qs.filter(detected_at__date__lte=date_to)

    log_count = logs_qs.count()
    occupied_events = logs_qs.filter(status='occupied').count()
    vacant_events = logs_qs.filter(status='vacant').count()

    # Per-lot summary from total_spaces and occupied_count.
    lot_rows = []
    totals = {
        'total': 0, 'occupied': 0, 'vacant': 0, 'percent': 0,
        'changes': 0, 'occupied_events': 0, 'vacant_events': 0,
    }
    for lot in report_lots:
        total = max(0, int(lot.total_spaces or 0))
        occupied = min(max(0, int(lot.occupied_count or 0)), total)
        vacant = max(0, total - occupied)
        lot_logs = logs_qs.filter(lot_id=lot.pk)
        lot_changes = lot_logs.count()
        lot_occ_events = lot_logs.filter(status='occupied').count()
        lot_vac_events = lot_logs.filter(status='vacant').count()
        percent = round((occupied / float(total)) * 100.0) if total else 0
        lot_rows.append({
            'id': lot.pk,
            'name': lot.name,
            'location': lot.location,
            'total': total,
            'occupied': occupied,
            'vacant': vacant,
            'percent': percent,
            'changes': lot_changes,
            'occupied_events': lot_occ_events,
            'vacant_events': lot_vac_events,
        })
        totals['total'] += total
        totals['occupied'] += occupied
        totals['vacant'] += vacant
        totals['changes'] += lot_changes
        totals['occupied_events'] += lot_occ_events
        totals['vacant_events'] += lot_vac_events
    totals['percent'] = (
        round((totals['occupied'] / float(totals['total'])) * 100.0)
        if totals['total'] else 0
    )

    # Capacity detail rows: one row per lot, from lot-level counts only.
    all_capacity_rows = []
    for row in lot_rows:
        lot = next((l for l in report_lots if l.pk == row['id']), None)
        all_capacity_rows.append({
            'lot_name': row['name'],
            'location': row['location'],
            'total': row['total'],
            'occupied': row['occupied'],
            'vacant': row['vacant'],
            'percent': row['percent'],
            'updated_at': lot.last_detected_at if lot else None,
            'changes': row['changes'],
        })

    space_pagination = _report_pagination(
        request, 'space_page', 'space_per_page', DEFAULT_SPACE_PER_PAGE,
        SPACE_PER_PAGE_CHOICES, len(all_capacity_rows))
    if paginate:
        capacity_rows = all_capacity_rows[
            space_pagination['start']:space_pagination['end']]
    else:
        capacity_rows = all_capacity_rows

    # Recent lot occupancy change rows (newest first).
    history_pagination = _report_pagination(
        request, 'page', 'per_page', DEFAULT_REPORT_PER_PAGE,
        REPORT_PER_PAGE_CHOICES, log_count)
    history_qs = logs_qs.select_related('lot').order_by('-detected_at')
    if paginate:
        logs = history_qs[
            history_pagination['start']:history_pagination['end']]
    else:
        logs = history_qs
    history = []
    for log in logs:
        lot = log.lot
        total = max(0, int(lot.total_spaces or 0)) if lot else 0
        history.append({
            'lot_name': lot.name if lot else '-',
            'slot_label': f"Occupied {log.occupied_count} / {total}",
            'occupied_count': log.occupied_count,
            'available_count': log.available_count,
            'status': log.status,
            'confidence_pct': _confidence_pct(log.confidence),
            'detected_at': log.detected_at,
            'detected_at_iso': log.detected_at.isoformat() if log.detected_at else '',
        })

    generated_at = timezone.localtime() if timezone.is_aware(timezone.now()) else timezone.now()
    return {
        'lots': lots,
        'selected_lot': selected_lot,
        'lot_filter': lot_filter,
        'report_lot_ids': [l.pk for l in report_lots],
        'date_from': date_from_raw,
        'date_to': date_to_raw,
        'date_from_value': date_from,
        'date_to_value': date_to,
        'totals': totals,
        'lot_rows': lot_rows,
        'capacity_rows': capacity_rows,
        'capacity_rows_total': len(all_capacity_rows),
        'space_pagination': space_pagination,
        'history': history,
        'history_total': log_count,
        'history_pagination': history_pagination,
        'log_count': log_count,
        'occupied_events': occupied_events,
        'vacant_events': vacant_events,
        'generated_at': generated_at,
    }


@login_required
def reports(request):
    """Summary report page with optional lot and date filters."""
    data = _report_data(request)
    profile = get_user_profile(request.user)
    is_admin = is_system_admin(request.user)
    if request.user.is_superuser:
        role_label = 'ADMIN'
    else:
        role_label = profile.role_label if profile else 'STAFF'
    # Query-string helper that keeps the current filters and pagination state.
    base_params = {
        'lot': request.GET.get('lot') or '',
        'date_from': data['date_from'],
        'date_to': data['date_to'],
        'space_per_page': str(data['space_pagination']['per_page']),
        'per_page': str(data['history_pagination']['per_page']),
    }
    if data['space_pagination']['page'] > 1:
        base_params['space_page'] = str(data['space_pagination']['page'])
    if data['history_pagination']['page'] > 1:
        base_params['page'] = str(data['history_pagination']['page'])

    def make_query(overrides=None, drop=()):
        merged = dict(base_params)
        if overrides:
            merged.update(overrides)
        items = [
            (key, value) for key, value in merged.items()
            if value not in ('', None) and key not in drop
        ]
        return urlencode(items)

    # Quick lot tabs for Capacity Details and the whole report.
    tab_links = [{
        'name': 'All Lots',
        'lot_id': '',
        'active': data['selected_lot'] is None,
        'query': make_query({'lot': '', 'space_page': '1'}),
    }]
    for lot in data['lots']:
        tab_links.append({
            'name': lot.name,
            'lot_id': str(lot.pk),
            'active': (
                data['selected_lot'] is not None
                and data['selected_lot'].pk == lot.pk),
            'query': make_query({'lot': str(lot.pk), 'space_page': '1'}),
        })

    space_pg = data['space_pagination']
    space_pg['prev_query'] = make_query(
        {'space_page': str(space_pg['prev_page'])})
    space_pg['next_query'] = make_query(
        {'space_page': str(space_pg['next_page'])})
    hist_pg = data['history_pagination']
    hist_pg['prev_query'] = make_query({'page': str(hist_pg['prev_page'])})
    hist_pg['next_query'] = make_query({'page': str(hist_pg['next_page'])})

    context = dict(data)
    context.update({
        'is_system_admin': is_admin,
        'is_guard': is_guard(request.user),
        'role_label': role_label,
        'active_nav': 'reports',
        'tab_links': tab_links,
        'export_query': make_query(drop=('page', 'space_page', 'per_page', 'space_per_page')),
    })
    return render(request, 'parking/reports.html', context)


@login_required
def report_export_csv(request):
    """Download the filtered summary report as a CSV file (all rows)."""
    data = _report_data(request, paginate=False)
    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = 'attachment; filename="parking_summary_report.csv"'
    writer = csv.writer(response)
    writer.writerow(['Parking Summary Report'])
    writer.writerow(['Generated at', data['generated_at'].strftime('%Y-%m-%d %H:%M:%S')])
    writer.writerow([
        'Lot filter',
        data['selected_lot'].name if data['selected_lot'] else 'All visible lots',
    ])
    writer.writerow(['Date from', data['date_from'] or 'All'])
    writer.writerow(['Date to', data['date_to'] or 'All'])
    writer.writerow([])
    writer.writerow([
        'Total Slots', 'Occupied', 'Vacant', 'Occupancy %',
        'Changes', 'Occupied Events', 'Vacant Events',
    ])
    t = data['totals']
    writer.writerow([
        t['total'], t['occupied'], t['vacant'], t['percent'],
        t['changes'], t['occupied_events'], t['vacant_events'],
    ])
    writer.writerow([])
    writer.writerow([
        'Lot', 'Location', 'Total', 'Occupied', 'Vacant',
        'Occupancy %', 'Changes', 'Occupied Events', 'Vacant Events',
    ])
    for row in data['lot_rows']:
        writer.writerow([
            row['name'], row['location'], row['total'], row['occupied'],
            row['vacant'], row['percent'], row['changes'],
            row['occupied_events'], row['vacant_events'],
        ])
    writer.writerow([])
    writer.writerow([
        'Lot', 'Location', 'Total', 'Occupied', 'Vacant',
        'Occupancy %', 'Last Update (UTC)', 'Changes in Period',
    ])
    for row in data['capacity_rows']:
        writer.writerow([
            row['lot_name'], row['location'], row['total'], row['occupied'],
            row['vacant'], row['percent'],
            row['updated_at'].strftime('%Y-%m-%d %H:%M:%S') if row['updated_at'] else '',
            row['changes'],
        ])
    writer.writerow([])
    writer.writerow([f"Recent Changes ({data['history_total']} total)"])
    writer.writerow(['Lot', 'Occupied', 'Available', 'Status', 'Confidence %', 'Time (UTC)'])
    for log in data['history']:
        writer.writerow([
            log['lot_name'], log['occupied_count'], log['available_count'],
            log['status'],
            log['confidence_pct'] if log['confidence_pct'] is not None else '',
            log['detected_at'].strftime('%Y-%m-%d %H:%M:%S') if log['detected_at'] else '',
        ])
    return response


class CustomLoginForm(AuthenticationForm):
    """Login form for custom Admin / Staff accounts only."""

    def confirm_login_allowed(self, user):
        super().confirm_login_allowed(user)
        if user.is_superuser:
            raise ValidationError(
                'Superuser accounts must sign in at /admin/login/.',
                code='superuser_custom_login',
            )


class RoleLoginView(LoginView):
    """Login page. Admins go to Manage Lots, Staff go to the dashboard."""

    template_name = 'registration/login.html'
    authentication_form = CustomLoginForm
    redirect_authenticated_user = True

    def get_success_url(self):
        if 'next' in self.request.POST or 'next' in self.request.GET:
            return super().get_success_url()
        if is_system_admin(self.request.user):
            return reverse('manage_lots')
        return reverse('dashboard')


def login_view(request):
    return RoleLoginView.as_view()(request)


def logout_view(request):
    return LogoutView.as_view(next_page='login')(request)


# ---------------------------------------------------------------------------
# Custom Admin management pages (/manage/...)
# ---------------------------------------------------------------------------
@admin_or_redirect
def manage_lots(request):
    lots = ParkingLot.objects.order_by('name')
    lot_rows = []
    for lot in lots:
        total = int(lot.total_spaces or 0)
        occupied = min(max(0, int(lot.occupied_count or 0)), total)
        lot_rows.append({
            'lot': lot,
            'total_spaces': total,
            'occupied': occupied,
            'available': max(0, total - occupied),
        })
    return render(request, 'parking/manage_lots.html', {
        'lot_rows': lot_rows,
        'role_label': 'ADMIN',
        'is_system_admin': True,
    })


@admin_or_redirect
def lot_create(request):
    form = ParkingLotForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        lot = form.save()
        messages.success(request, f"Parking lot '{lot.name}' was created.")
        return redirect('manage_lots')
    return render(request, 'parking/lot_form.html', {
        'form': form, 'title': 'Add Parking Lot', 'is_edit': False,
        'role_label': 'ADMIN', 'is_system_admin': True,
    })


@admin_or_redirect
def lot_edit(request, lot_id):
    lot = get_object_or_404(ParkingLot, pk=lot_id)
    form = ParkingLotForm(request.POST or None, instance=lot)
    if request.method == 'POST' and form.is_valid():
        lot = form.save()
        # Restart the camera manager so a new camera_source takes effect.
        _stop_stream_manager(lot.pk)
        messages.success(request, f"Parking lot '{lot.name}' was updated.")
        return redirect('manage_lots')
    return render(request, 'parking/lot_form.html', {
        'form': form, 'title': f"Edit Parking Lot: {lot.name}", 'is_edit': True,
        'object': lot, 'role_label': 'ADMIN', 'is_system_admin': True,
    })


@admin_or_redirect
def lot_delete(request, lot_id):
    lot = get_object_or_404(ParkingLot, pk=lot_id)
    if request.method == 'POST':
        name = lot.name
        lot_pk = lot.pk
        lot.delete()
        _stop_stream_manager(lot_pk)
        messages.success(request, f"Parking lot '{name}' was deleted.")
        return redirect('manage_lots')
    return render(request, 'parking/confirm_delete.html', {
        'title': f"Delete Parking Lot: {lot.name}",
        'object': lot,
        'message': f"Delete parking lot '{lot.name}'? Its occupancy history will also be deleted.",
        'cancel_url': 'manage_lots',
        'role_label': 'ADMIN', 'is_system_admin': True,
    })


@admin_or_redirect
def manage_users(request):
    # Django superusers belong to /admin/ only. Never list them here.
    accounts = (
        User.objects.filter(is_superuser=False)
        .select_related('profile')
        .order_by('username')
    )
    rows = []
    for account in accounts:
        profile = getattr(account, 'profile', None)
        rows.append({
            'account': account,
            'profile': profile,
            'role': profile.role if profile else UserProfile.ROLE_STAFF,
            'is_admin_role': bool(
                profile and profile.role == UserProfile.ROLE_ADMIN
            ),
            'lots': list(profile.assigned_lots.all()) if profile else [],
        })
    return render(request, 'parking/manage_users.html', {
        'user_rows': rows,
        'role_label': 'ADMIN', 'is_system_admin': True,
    })


@admin_or_redirect
def user_create(request):
    form = UserForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        user = form.save()
        # Custom accounts are never Django superusers or Django staff.
        user.is_superuser = False
        user.is_staff = False
        if user.pk:
            User.objects.filter(pk=user.pk).update(is_superuser=False, is_staff=False)
        messages.success(request, f"User '{user.username}' was created.")
        return redirect('manage_users')
    return render(request, 'parking/user_form.html', {
        'form': form, 'title': 'Add User Account', 'is_edit': False,
        'role_label': 'ADMIN', 'is_system_admin': True,
    })


@admin_or_redirect
def user_edit(request, user_id):
    account = get_object_or_404(User.objects.select_related('profile'), pk=user_id)
    if account.is_superuser:
        messages.error(request, 'Django superusers are managed in /admin/ only.')
        return redirect('manage_users')
    is_self = account.pk == request.user.pk
    form = UserForm(request.POST or None, instance=account)
    if request.method == 'POST' and form.is_valid():
        new_role = form.cleaned_data.get('role')
        new_active = form.cleaned_data.get('is_active')
        if is_self and (not new_active or new_role != UserProfile.ROLE_ADMIN):
            messages.error(request, 'You cannot deactivate or demote your own admin account.')
        else:
            user = form.save()
            # Custom accounts are never Django superusers or Django staff.
            User.objects.filter(pk=user.pk).update(is_superuser=False, is_staff=False)
            messages.success(request, f"User '{account.username}' was updated.")
            return redirect('manage_users')
    return render(request, 'parking/user_form.html', {
        'form': form, 'title': f"Edit User Account: {account.username}", 'is_edit': True,
        'object': account, 'is_self': is_self,
        'role_label': 'ADMIN', 'is_system_admin': True,
    })


@admin_or_redirect
@require_POST
def user_deactivate(request, user_id):
    account = get_object_or_404(User, pk=user_id)
    if account.is_superuser:
        messages.error(request, 'You cannot deactivate a Django superuser here.')
        return redirect('manage_users')
    if account.pk == request.user.pk:
        messages.error(request, 'You cannot deactivate your own account.')
        return redirect('manage_users')
    account.is_active = not account.is_active
    account.save(update_fields=['is_active'])
    state = 'active' if account.is_active else 'deactivated'
    messages.success(request, f"User '{account.username}' is now {state}.")
    return redirect('manage_users')


@admin_or_redirect
def user_delete(request, user_id):
    account = get_object_or_404(User, pk=user_id)
    if account.is_superuser:
        messages.error(request, 'You cannot delete a Django superuser here.')
        return redirect('manage_users')
    if account.pk == request.user.pk:
        messages.error(request, 'You cannot delete your own account.')
        return redirect('manage_users')
    if request.method == 'POST':
        username = account.username
        account.delete()
        messages.success(request, f"User '{username}' was deleted.")
        return redirect('manage_users')
    return render(request, 'parking/confirm_delete.html', {
        'title': f"Delete User: {account.username}",
        'object': account,
        'message': f"Delete user account '{account.username}'? This cannot be undone.",
        'cancel_url': 'manage_users',
        'role_label': 'ADMIN', 'is_system_admin': True,
    })
