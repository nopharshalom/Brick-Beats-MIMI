"""Draw a synthetic, perspective-distorted photo of the plate (markers + bricks) for testing the
plate reader and --dry-run without the robot or real bricks.

    python tools/make_test_plate.py "E1 D1 C2 C1 D1 E1 F1 G4 R4 / G1 E1 C2 R4 A2 B2 C5 R3 / G4" test_plate.jpg --baton orange

Rows (staffs 1-3) are separated by '/', each in the wizard note format across its 16 beats (R = rest).
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mimi import config as C  # noqa: E402
from mimi.music import parse_wizard_notes  # noqa: E402
from mimi.plate_reader import DEFAULT_COLORS, note_cell_px, stud_to_px  # noqa: E402


SIDE_SPILL_STUDS = 2.6  # how far a brick's side reaches past its cell in the flattened robot view (~3 measured)


def hsv_to_bgr(hsv):
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0])


def render(rows_text, baton=None):
    side = (C.PLATE_STUDS + 2 * C.CANVAS_MARGIN_STUDS) * C.PX_PER_STUD
    img = np.full((side, side, 3), 200, np.uint8)  # table
    p = C.PX_PER_STUD
    x0, y0 = (int(v) for v in stud_to_px(0, 0))
    cv2.rectangle(img, (x0, y0), (x0 + C.PLATE_STUDS * p, y0 + C.PLATE_STUDS * p), (245, 245, 245), -1)
    for i in range(C.PLATE_STUDS):  # studs
        for j in range(C.PLATE_STUDS):
            cv2.circle(img, (x0 + i * p + p // 2, y0 + j * p + p // 2), p // 3, (232, 232, 232), 1)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, C.ARUCO_DICT))
    for marker_id, (mx, my) in C.MARKER_CENTERS_STUDS.items():
        size = int(3.5 * p)
        marker = cv2.cvtColor(cv2.aruco.generateImageMarker(dictionary, marker_id, size), cv2.COLOR_GRAY2BGR)
        cx, cy = (int(v) for v in stud_to_px(mx, my))
        img[cy - size // 2 - 8:cy + size - size // 2 + 8, cx - size // 2 - 8:cx + size - size // 2 + 8] = 255
        img[cy - size // 2:cy - size // 2 + size, cx - size // 2:cx - size // 2 + size] = marker
    for staff, text in enumerate(rows_text.split("/")):
        notes = parse_wizard_notes(text.strip(), staff)
        if notes is None:
            raise SystemExit(f"Row {staff + 1} does not parse or runs past 16 beats: {text.strip()!r}")
        for n in notes:
            h, s, v = DEFAULT_COLORS[C.LANE_COLORS[n.lane]]
            if C.LANE_COLORS[n.lane] == "black":
                v = 14  # as the robot camera sees a black brick (measured 11), well below BLACK_MAX_VALUE
            color, side_color = hsv_to_bgr((h, s, v)), hsv_to_bgr((h, s, int(v * 0.8)))
            bx, by = note_cell_px(n.start, n.lane)
            # the brick's side, as MIMI's camera sees it from the top edge: smeared ~3 studs past its cell
            spill = int(SIDE_SPILL_STUDS * p) * (1 if C.CAMERA_SIDE == "top" else -1)
            cell_h = C.STUDS_PER_LANE * p
            y_side = (by + cell_h, by + cell_h + spill) if spill > 0 else (by + spill, by)
            cv2.rectangle(img, (bx + 1, min(y_side)), (bx + n.beats * p - 2, max(y_side)), side_color, -1)
            cv2.rectangle(img, (bx + 1, by + 1), (bx + n.beats * p - 2, by + cell_h), color, -1)  # top face meets the side
    if baton:
        x, y, w, h = C.PLAY_SLOT_STUDS
        bx, by = (int(v) for v in stud_to_px(x, y))
        cv2.rectangle(img, (bx, by), (bx + int(w * p), by + int(h * p)), hsv_to_bgr(DEFAULT_COLORS[baton]), -1)
    # seen from MIMI's side: upside down and in perspective
    img = cv2.rotate(img, cv2.ROTATE_180)
    src = np.float32([[0, 0], [side, 0], [side, side], [0, side]])
    w, h = 1280, 960
    dst = np.float32([[300, 120], [w - 300, 120], [w - 60, h - 40], [60, h - 40]])
    out = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(180, 180, 180))
    return cv2.GaussianBlur(out, (3, 3), 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("notes")
    parser.add_argument("out")
    parser.add_argument("--baton", nargs="?", const="orange", choices=list(DEFAULT_COLORS),
                        help="put a brick of this color (default orange) in the PLAY slot")
    args = parser.parse_args()
    cv2.imwrite(args.out, render(args.notes, args.baton))
    print("saved", args.out)


if __name__ == "__main__":
    main()
