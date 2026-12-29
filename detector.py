"""
Automatic parking slot detection from yellow painted lines (or auto grid fallback),
vehicle occupancy detection with custom YOLOv8 best.pt, and sync to Django database.

Usage examples:
    python detector.py --image test_lot.jpg --export-json detected_slots.json
    python detector.py --stream http://192.168.100.184:8080/video
    python detector.py --stream http://192.168.100.184:8080/video --no-window
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import cv2

from parking.slot_grid import build_grid_slots

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SHOW_WINDOW = True
DEFAULT_IMAGE = "test_lot.jpg"
DEFAULT_STREAM = "http://192.168.100.184:8080/video"
DEFAULT_LOT_NAME = "Main Lot"
MAX_SLOTS_PER_ROW = 10

# Custom toy vehicle classes from Roboflow / best.pt:
# 0 = Excavator, 1 = Motor, 2 = truck
VEHICLE_CLASSES = [0, 1, 2]
VEHICLE_CONF = 0.70          # lowered so far motorcycle is detected
VEHICLE_IOU = 0.30           # lowered so excavator arm+body merges into 1 box
YOLO_EVERY_N_FRAMES = 2
REDETECT_EVERY_N_FRAMES = 300

# Ignore detections whose center falls in this right-side wall region
# (temporary fix until v2 model is trained with empty-wall photos)
IGNORE_RIGHT_WALL_RATIO = 0.78   # ignore if box center x > 78% of frame width

# Model path
MODEL_PATH = "best.pt"

# Yellow paint HSV range (OpenCV uses H: 0-179)
YELLOW_LOWER = np.array([15, 70, 70], dtype=np.uint8)
YELLOW_UPPER = np.array([40, 255, 255], dtype=np.uint8)

PREVIEW_PATH = "preview.jpg"


# ---------------------------------------------------------------------------
# Django helpers
# ---------------------------------------------------------------------------
def setup_django():
    from django.apps import apps
    if not apps.ready:
        os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
        import django
        django.setup()


def row_letter(row_number):
    letters = ""
    n = max(1, int(row_number or 1))
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


# ---------------------------------------------------------------------------
# Yellow line detection
# ---------------------------------------------------------------------------
def build_yellow_mask(frame):
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    return mask


def find_row_bands(mask):
    height, width = mask.shape[:2]
    row_counts = np.count_nonzero(mask, axis=1)
    active_threshold = max(3, int(width * 0.01))
    active = row_counts >= active_threshold

    bands = []
    start = None
    for y in range(height):
        if active[y] and start is None:
            start = y
        elif not active[y] and start is not None:
            bands.append([start, y])
            start = None
    if start is not None:
        bands.append([start, height])

    merge_gap = max(4, int(height * 0.02))
    merged = []
    for band in bands:
        if merged and band[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = band[1]
        else:
            merged.append(band)

    min_height = max(10, int(height * 0.05))
    merged = [b for b in merged if (b[1] - b[0]) >= min_height]
    return [(int(b[0]), int(b[1])) for b in merged]


def find_dividers_in_band(mask, band_top, band_bottom):
    band = mask[band_top:band_bottom, :]
    band_h = band_bottom - band_top
    width = mask.shape[1]

    segments = cv2.HoughLinesP(
        band,
        rho=1,
        theta=np.pi / 180,
        threshold=max(30, int(band_h * 0.30)),
        minLineLength=max(20, int(band_h * 0.30)),
        maxLineGap=max(10, int(band_h * 0.15)),
    )
    if segments is None:
        return []

    vertical = []
    for seg in segments.reshape(-1, 4):
        x1, y1, x2, y2 = map(float, seg)
        dx = x2 - x1
        dy = y2 - y1
        if abs(dy) < 0.20 * band_h:
            continue
        if abs(dx) > abs(dy) * 1.0:
            continue
        if abs(dy) < 1e-6:
            continue
        mean_x = (x1 + x2) / 2.0
        vertical.append({'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                         'mean_x': mean_x, 'length': float(np.hypot(dx, dy))})

    if not vertical:
        return []

    vertical.sort(key=lambda item: item['mean_x'])
    tolerance = max(10.0, width * 0.02)
    groups = []
    for seg in vertical:
        if groups and abs(seg['mean_x'] - groups[-1]['mean_x']) < tolerance:
            groups[-1]['segments'].append(seg)
        else:
            groups.append({'mean_x': seg['mean_x'], 'segments': [seg]})

    lines = []
    for group in groups:
        pts = []
        total_length = 0.0
        for seg in group['segments']:
            pts.append([seg['x1'], seg['y1']])
            pts.append([seg['x2'], seg['y2']])
            total_length += seg['length']
        if len(pts) < 2 or total_length < 0.30 * band_h:
            continue
        pts_np = np.array(pts, dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts_np, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        if abs(vy) < 1e-3:
            continue
        x_top = float(x0 + vx * (0 - y0) / vy)
        x_bottom = float(x0 + vx * (band_h - y0) / vy)
        if not (-0.1 * width <= x_top <= 1.1 * width):
            continue
        if not (-0.1 * width <= x_bottom <= 1.1 * width):
            continue
        lines.append({
            'x_top': x_top,
            'x_bottom': x_bottom,
            'mean_x': (x_top + x_bottom) / 2.0,
            'area': total_length,
        })

    if not lines:
        return []

    lines.sort(key=lambda item: item['mean_x'])
    unique = []
    for line in lines:
        if unique and abs(line['mean_x'] - unique[-1]['mean_x']) < tolerance:
            if line['area'] > unique[-1]['area']:
                unique[-1] = line
        else:
            unique.append(line)

    max_dividers = MAX_SLOTS_PER_ROW + 1
    if len(unique) > max_dividers:
        strongest = sorted(unique, key=lambda item: item['area'], reverse=True)[:max_dividers]
        unique = sorted(strongest, key=lambda item: item['mean_x'])

    return unique


def build_slots_from_band(band_top, band_bottom, dividers, row_number, width):
    slots = []
    column = 0
    for left, right in zip(dividers, dividers[1:]):
        if column >= MAX_SLOTS_PER_ROW:
            break

        top_width = right['x_top'] - left['x_top']
        bottom_width = right['x_bottom'] - left['x_bottom']
        if top_width <= 1 or bottom_width <= 1:
            continue
        if max(top_width, bottom_width) < width * 0.01:
            continue

        polygon = [
            [left['x_top'], float(band_top)],
            [right['x_top'], float(band_top)],
            [right['x_bottom'], float(band_bottom)],
            [left['x_bottom'], float(band_bottom)],
        ]
        contour = np.array(polygon, dtype=np.float32)
        if abs(cv2.contourArea(contour)) < 50:
            continue

        column += 1
        label = f"{row_letter(row_number)}{column}"
        slots.append({
            'row_number': row_number,
            'column_index': column,
            'slot_label': label,
            'space_name': f"Slot {label}",
            'polygon': [[int(round(x)), int(round(y))] for x, y in polygon],
        })
    return slots


def detect_slots(frame):
    if frame is None or frame.size == 0:
        raise ValueError("Empty frame: cannot detect parking lines.")

    width = frame.shape[1]
    mask = build_yellow_mask(frame)
    if cv2.countNonZero(mask) == 0:
        raise ValueError(
            "No yellow pixels found. Check lighting, camera angle, or tune "
            "YELLOW_LOWER / YELLOW_UPPER in detector.py."
        )

    bands = find_row_bands(mask)
    if not bands:
        raise ValueError("No parking rows found from the yellow mask.")

    slots = []
    row_number = 0
    for band_top, band_bottom in bands:
        dividers = find_dividers_in_band(mask, band_top, band_bottom)
        if len(dividers) < 2:
            print(f"WARNING: Row band y={band_top}-{band_bottom}: "
                  f"found {len(dividers)} divider line(s), need at least 2. Skipping.")
            continue
        row_number += 1
        row_slots = build_slots_from_band(band_top, band_bottom, dividers, row_number, width)
        if not row_slots:
            print(f"WARNING: Row band y={band_top}-{band_bottom}: no valid slots built.")
            row_number -= 1
            continue
        print(f"Row {row_letter(row_number)}: {len(row_slots)} slot(s) from {len(dividers)} dividers.")
        slots.extend(row_slots)

    if not slots:
        raise ValueError(
            "Yellow lines found, but no parking slots could be built. "
            "Need at least 2 tall yellow divider lines per row."
        )
    return slots


def build_default_toy_grid(frame, rows=1, cols=3):
    height, width = frame.shape[:2]
    margin_x = int(width * 0.12)
    top_y = int(height * 0.30)
    bottom_y = int(height * 0.72)
    usable_w = width - 2 * margin_x
    slot_w = usable_w / cols

    slots = []
    row_number = 1
    for c in range(cols):
        x1 = int(margin_x + c * slot_w)
        x2 = int(margin_x + (c + 1) * slot_w)
        polygon = [
            [x1, top_y],
            [x2, top_y],
            [x2, bottom_y],
            [x1, bottom_y],
        ]
        column = c + 1
        label = f"{row_letter(row_number)}{column}"
        slots.append({
            'row_number': row_number,
            'column_index': column,
            'slot_label': label,
            'space_name': f"Slot {label}",
            'polygon': polygon,
        })
    return slots


# ---------------------------------------------------------------------------
# Vehicle detection
# ---------------------------------------------------------------------------
def load_model():
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is not installed. Run: pip install ultralytics"
        ) from exc
    try:
        return YOLO(MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(f"Could not load YOLO model ({MODEL_PATH}): {exc}") from exc


def detect_vehicles(model, frame, conf=VEHICLE_CONF, iou=VEHICLE_IOU):
    """Run YOLO and return detected toy vehicles as dicts.

    Uses a lower IoU so overlapping part boxes (excavator arm + body)
    merge into one box, and filters out boxes near the right wooden wall.
    """
    results = model(frame, conf=0.50, iou=0.50, classes=[0,1,2], verbose=False)[0]
    frame_w = frame.shape[1]
    wall_limit_x = frame_w * IGNORE_RIGHT_WALL_RATIO

    vehicles = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        score = float(box.conf[0])
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        # Ignore false positive on the right wooden wall/post
        if cx > wall_limit_x:
            continue

        lower_y = y2 - 0.15 * (y2 - y1)
        vehicles.append({
            'box': (x1, y1, x2, y2),
            'conf': score,
            'points': [(cx, cy), (cx, lower_y)],
            'class_name': model.names[int(box.cls[0])],
        })
    return vehicles


def slot_occupancy(polygon, vehicles):
    contour = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
    occupied = False
    best_conf = None
    for vehicle in vehicles:
        inside = False
        for point in vehicle['points']:
            if cv2.pointPolygonTest(contour, point, False) >= 0:
                inside = True
                break
        if inside:
            occupied = True
            if best_conf is None or vehicle['conf'] > best_conf:
                best_conf = vehicle['conf']
    return occupied, best_conf


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def draw_overlay(frame, slot_results, vehicles=None):
    output = frame.copy()

    for vehicle in vehicles or []:
        x1, y1, x2, y2 = vehicle['box']
        cv2.rectangle(output, (x1, y1), (x2, y2), (255, 200, 0), 2)
        cls_name = vehicle.get('class_name', 'Vehicle')
        cv2.putText(output, f"{cls_name} {vehicle['conf']:.2f}", (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2)

    for index, item in enumerate(slot_results, start=1):
        polygon = np.array(item['polygon'], dtype=np.int32).reshape((-1, 1, 2))
        occupied = item['status'] == 'occupied'
        color = (0, 0, 255) if occupied else (0, 255, 0)
        cv2.polylines(output, [polygon], isClosed=True, color=color, thickness=2)
        top_x = int(min(p[0] for p in item['polygon']))
        top_y = int(min(p[1] for p in item['polygon']))
        cv2.putText(output, f"#{index}", (top_x + 6, top_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(output, item['slot_label'], (top_x + 6, top_y + 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return output


# ---------------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------------
def export_slots_json(slots, path="detected_slots.json"):
    data = []
    for slot in slots:
        data.append({
            'row_number': slot['row_number'],
            'column_index': slot['column_index'],
            'slot_label': slot['slot_label'],
            'space_name': slot['space_name'],
            'roi_coords': slot['polygon'],
        })
    try:
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(data, handle, indent=2)
    except OSError as exc:
        raise RuntimeError(f"Cannot write JSON file '{path}': {exc}") from exc
    print(f"Exported {len(data)} slot(s) to {path}")
    return path


# ---------------------------------------------------------------------------
# Database sync
# ---------------------------------------------------------------------------
def resolve_lot(lot_ref=None):
    setup_django()
    from parking.models import ParkingLot

    if lot_ref is None or lot_ref == '':
        lot = ParkingLot.objects.order_by('id').first()
        if lot is None:
            lot = ParkingLot.objects.create(name=DEFAULT_LOT_NAME)
            print(f"Created ParkingLot '{lot.name}' (id={lot.pk}).")
            return lot, True
        return lot, False

    text = str(lot_ref).strip()
    if text.isdigit():
        lot = ParkingLot.objects.filter(pk=int(text)).first()
        if lot is not None:
            return lot, False
    lot = ParkingLot.objects.filter(name=text).first()
    if lot is not None:
        return lot, False
    lot = ParkingLot.objects.create(name=text)
    print(f"Created ParkingLot '{lot.name}' (id={lot.pk}).")
    return lot, True


def sync_slots_to_db(slots, lot_name=DEFAULT_LOT_NAME, camera_source="",
                     statuses=None, confidences=None, lot=None):
    setup_django()
    from parking.models import ParkingLot, ParkingSpace, CurrentStatus

    created = False
    if lot is None:
        lot, created = resolve_lot(lot_name)
    lot_name = lot.name
    if camera_source and lot.camera_source != camera_source:
        lot.camera_source = camera_source
        lot.save(update_fields=['camera_source'])
    if created:
        print(f"Created ParkingLot '{lot_name}' (id={lot.pk}).")

    existing = {(s.row_number, s.column_index): s
                for s in ParkingSpace.objects.filter(lot=lot)}

    max_id = ParkingSpace.objects.order_by('-space_id').values_list('space_id', flat=True).first() or 0
    next_id = max_id + 1

    results = []
    used_ids = set()
    for index, slot in enumerate(slots):
        key = (slot['row_number'], slot['column_index'])
        space = existing.get(key)
        roi_text = json.dumps(slot['polygon'])
        if space is None:
            space = ParkingSpace(
                space_id=next_id,
                lot=lot,
                space_name=slot['space_name'],
                slot_label=slot['slot_label'],
                row_number=slot['row_number'],
                column_index=slot['column_index'],
                roi_coords=roi_text,
                is_active=True,
            )
            next_id += 1
            print(f"Created space #{space.space_id} ({slot['slot_label']}).")
        else:
            space.space_name = slot['space_name']
            space.slot_label = slot['slot_label']
            space.roi_coords = roi_text
            space.is_active = True
        space.save()
        used_ids.add(space.space_id)

        status = statuses[index] if statuses else None
        confidence = confidences[index] if confidences else None
        changed = False
        if status is not None:
            current = CurrentStatus.objects.filter(space=space).first()
            if current is None or current.status != status:
                changed = space.update_status(status, confidence=confidence)
        results.append({
            'space': space,
            'status': status or (CurrentStatus.objects.filter(space=space)
                                 .values_list('status', flat=True).first() or 'vacant'),
            'changed': changed,
        })

    stale = ParkingSpace.objects.filter(lot=lot, is_active=True).exclude(space_id__in=used_ids)
    stale_count = stale.update(is_active=False)
    if stale_count:
        print(f"Deactivated {stale_count} old space(s) in '{lot_name}'.")

    return results


def load_slots_from_db(lot_name=DEFAULT_LOT_NAME, lot=None):
    setup_django()
    from parking.models import ParkingSpace

    if lot is None:
        lot, _ = resolve_lot(lot_name)
    slots = []
    for space in ParkingSpace.objects.filter(lot=lot, is_active=True):
        try:
            polygon = space.get_roi()
        except (ValueError, TypeError):
            continue
        if not polygon or len(polygon) < 3:
            continue
        slots.append({
            'space_id': space.space_id,
            'row_number': space.row_number or 1,
            'column_index': space.column_index or 1,
            'slot_label': space.slot_label or space.space_name,
            'space_name': space.space_name,
            'polygon': polygon,
        })
    return slots


def load_spaces_from_db(lot_name=DEFAULT_LOT_NAME, lot=None):
    setup_django()
    from parking.models import ParkingSpace

    if lot is None:
        lot, _ = resolve_lot(lot_name)
    return list(
        ParkingSpace.objects.filter(lot=lot, is_active=True)
        .order_by('row_number', 'column_index', 'space_id')
    )


def grid_slots_from_spaces(spaces, width, height):
    slots = []
    for item in build_grid_slots(spaces, width, height):
        space = item['space']
        slots.append({
            'space_id': space.space_id,
            'row_number': item['row_number'],
            'column_index': item['column_index'],
            'slot_label': item['label'],
            'space_name': space.space_name,
            'polygon': item['polygon'],
        })
    return slots


# ---------------------------------------------------------------------------
# Source handling and main loop
# ---------------------------------------------------------------------------
def open_source(source):
    if isinstance(source, str) and os.path.isfile(source):
        frame = cv2.imread(source)
        if frame is None:
            raise RuntimeError(f"Cannot read image file '{source}'.")
        return None, frame, True

    if isinstance(source, str) and source.isdigit():
        source = int(source)

    try:
        cap = cv2.VideoCapture(source)
    except Exception as exc:
        raise RuntimeError(f"Cannot open source '{source}': {exc}") from exc

    if not cap.isOpened():
        cap.release()
        hint = ""
        if isinstance(source, str) and source.startswith("http"):
            hint = (
                "\nCheck that IP Webcam is running on the phone and the URL is correct:\n"
                f"  {DEFAULT_STREAM}\n"
                "Also make sure the phone is on the same Wi-Fi network."
            )
        else:
            hint = f"\nCheck the camera device or file path: {source}"
        raise RuntimeError(f"Cannot open video source '{source}'.{hint}")

    # Keep only the newest frame so the stream does not lag behind.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap, None, False


def process_frame(frame, model, slots, slot_db_refs=None):
    vehicles = detect_vehicles(model, frame) if model is not None else []

    slots_with_status = []
    statuses = []
    confidences = []
    for slot in slots:
        occupied, conf = slot_occupancy(slot['polygon'], vehicles)
        status = 'occupied' if occupied else 'vacant'
        statuses.append(status)
        confidences.append(conf)
        slots_with_status.append({**slot, 'status': status})

    if slot_db_refs is not None and model is not None:
        for item, status, conf in zip(slots_with_status, statuses, confidences):
            space = item.get('space')
            if space is None:
                continue
            from parking.models import CurrentStatus
            current = CurrentStatus.objects.filter(space=space).first()
            if current is None or current.status != status:
                changed = space.update_status(status, confidence=conf)
                if changed:
                    print(f"[{slot_label(item)}] Status -> {status} (conf={conf})")
                item['status'] = status
            else:
                item['status'] = status

    return slots_with_status, vehicles


def slot_label(slot):
    return slot.get('slot_label', f"Slot {slot.get('row_number')}-{slot.get('column_index')}")


def attach_spaces(slots, results):
    for slot, result in zip(slots, results):
        slot['space'] = result['space']
    return slots


def main(argv=None):
    parser = argparse.ArgumentParser(description="Yellow parking line slot detection and occupancy monitor.")
    parser.add_argument('--image', nargs='?', const=DEFAULT_IMAGE, default=None)
    parser.add_argument('--stream', nargs='?', const=DEFAULT_STREAM, default=None)
    parser.add_argument('--source', default=None)
    parser.add_argument('--lot', default=None)
    parser.add_argument('--export-json', nargs='?', const='detected_slots.json', default=None)
    parser.add_argument('--no-window', action='store_true')
    parser.add_argument('--no-vehicles', action='store_true')
    parser.add_argument('--no-db', action='store_true')
    parser.add_argument('--conf', type=float, default=VEHICLE_CONF)
    parser.add_argument('--iou', type=float, default=VEHICLE_IOU)
    args = parser.parse_args(argv)

    show_window = SHOW_WINDOW and not args.no_window

    try:
        lot, lot_created = resolve_lot(args.lot)
        print(f"Using ParkingLot '{lot.name}' (id={lot.pk}).")
    except Exception as exc:
        print(f"WARNING: Could not resolve ParkingLot '{args.lot}': {exc}", file=sys.stderr)
        lot = None

    source = args.source
    if source is None:
        if args.stream is not None:
            source = args.stream
        elif args.image is not None:
            source = args.image
        elif lot is not None and (lot.camera_source or '').strip():
            source = lot.camera_source.strip()
        elif os.path.isfile(DEFAULT_IMAGE):
            source = DEFAULT_IMAGE
        else:
            print(
                f"ERROR: Lot '{lot.name if lot else args.lot}' has no camera_source. "
                "Set it in Django Admin, or pass --source/--stream/--image.",
                file=sys.stderr,
            )
            return 1

    camera_source = source if isinstance(source, str) and not os.path.isfile(source) else ""
    if not camera_source:
        camera_source = (lot.camera_source if lot and lot.camera_source else "") or DEFAULT_STREAM

    try:
        cap, static_frame, is_image = open_source(source)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    model = None
    if not args.no_vehicles:
        try:
            model = load_model()
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            if cap is not None:
                cap.release()
            return 1

    if is_image:
        first_frame = static_frame
    else:
        ret, first_frame = cap.read()
        if not ret or first_frame is None:
            print(f"ERROR: Stream opened but no frame was received from '{source}'.", file=sys.stderr)
            cap.release()
            return 1

    brightness = float(first_frame.mean())
    if brightness < 20:
        print(
            f"WARNING: The frame is very dark (average brightness {brightness:.1f}/255). "
            "Check that the camera lens is not covered and the area has enough light.",
            file=sys.stderr,
        )

    try:
        slots = detect_slots(first_frame)
        print(f"Detected {len(slots)} slot(s) from yellow lines.")
    except ValueError as exc:
        print(f"WARNING: {exc}")
        try:
            cv2.imwrite("debug_frame.jpg", first_frame)
            print("Saved the captured frame to debug_frame.jpg for inspection.")
        except cv2.error:
            pass
        slots = []
        if not args.no_db and lot is not None:
            spaces = load_spaces_from_db(lot=lot)
            if spaces:
                height, width = first_frame.shape[:2]
                slots = grid_slots_from_spaces(spaces, width, height)
                print(f"Using {len(slots)} existing slot(s) from database for lot "
                      f"'{lot.name}' (row/column grid).")
            else:
                slots = load_slots_from_db(lot=lot)
                if slots:
                    print(f"Using {len(slots)} existing slot(s) from database for lot '{lot.name}'.")
        if not slots:
            print("No DB slots found — generating default 1x3 toy grid fallback.")
            slots = build_default_toy_grid(first_frame, rows=1, cols=3)

    slots = slots[:MAX_SLOTS_PER_ROW * 4]

    if args.export_json:
        try:
            export_slots_json(slots, args.export_json)
        except RuntimeError as exc:
            print(f"WARNING: {exc}")

    if not args.no_db and lot is not None:
        try:
            results = sync_slots_to_db(
                slots, lot_name=lot.name, camera_source=camera_source, lot=lot,
            )
            attach_spaces(slots, results)
        except Exception as exc:
            print(f"WARNING: Database sync failed: {exc}")
            lot = None

    frame_count = 0
    last_vehicles = []
    last_results = None
    try:
        while True:
            if is_image:
                frame = first_frame
                frame_count = 1
            else:
                ret, frame = cap.read()
                if not ret or frame is None:
                    print("Stream disconnected.")
                    return 1
                frame_count += 1

            slot_refs = None if (args.no_db or lot is None) else slots
            if model is not None and (frame_count % YOLO_EVERY_N_FRAMES == 1):
                last_results, last_vehicles = process_frame(
                    frame, model, slots, slot_db_refs=slot_refs,
                )
            elif last_results is None:
                last_results = [{**slot, 'status': 'vacant'} for slot in slots]
                if model is not None and not args.no_db:
                    for item in last_results:
                        space = item.get('space')
                        if space is not None:
                            from parking.models import CurrentStatus
                            current = CurrentStatus.objects.filter(space=space).first()
                            if current is None or current.status != 'vacant':
                                space.update_status('vacant')

            display = draw_overlay(frame, last_results or [], last_vehicles)

            if show_window:
                try:
                    cv2.imshow("Parking Detection", display)
                except cv2.error as exc:
                    print(f"WARNING: Cannot open preview window ({exc}). "
                          "Use --no-window on headless systems.")
                    show_window = False
                    continue
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
            else:
                cv2.imwrite(PREVIEW_PATH, display)

            if is_image:
                occupied = sum(1 for item in last_results if item['status'] == 'occupied')
                print(f"Slots: {len(last_results)}, occupied: {occupied}, vacant: {len(last_results) - occupied}")
                print(f"Preview saved to {PREVIEW_PATH}")
                if not show_window:
                    break
            else:
                time.sleep(0.01)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as exc:
        print(f"ERROR while processing: {exc}", file=sys.stderr)
        return 1
    finally:
        if cap is not None:
            cap.release()
        if show_window:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())