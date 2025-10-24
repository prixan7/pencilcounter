"""
pencil_count.py
Shape-aware pencil detector for desk photos.

How it works (summary):
- load image and resize
- grayscale -> bilateral filter -> adaptive threshold (keeps pencil edges)
- morphological closing with a long horizontal kernel to connect pencil bodies
- remove tiny noise blobs
- find contours, compute minAreaRect, convex hull, solidity, extent, aspect ratio
- apply heuristic filters for pencil-like shapes and draw rotated boxes + center line
- tunable parameters at the top
"""

import cv2
import numpy as np
import imutils
import os
from datetime import datetime

# ---------------------------
# CONFIG (tweak these)
# ---------------------------
IMAGE_PATH = "sample/pencils.jpg"    # path to test image
RESIZE_WIDTH = 1000                  # resize width for consistent processing
MIN_CONTOUR_AREA = 1500              # ignore tiny blobs (increase for noisy images)
MIN_ASPECT_RATIO = 3.0               # pencil long/short ratio (lower -> more permissive)
MAX_ASPECT_RATIO = 30.0              # very large values to ignore absurd shapes
MIN_SOLIDITY = 0.30                  # contour_area / hull_area (0..1) - pencils usually fairly solid
MIN_EXTENT = 0.2                     # contour_area / bounding_box_area (helps ignore very hollow shapes)
SAVE_OUTPUT = True                   # save output image to output/ folder
OUTPUT_DIR = "output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------
# UTILITIES
# ---------------------------
def debug_show(win, img, wait=1):
    """Show debug window (non-blocking)."""
    cv2.imshow(win, img)
    cv2.waitKey(wait)

def timestamp_str():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------------------------
# LOAD + PREPROCESS
# ---------------------------
img = cv2.imread(IMAGE_PATH)
if img is None:
    print(f"ERROR: Could not load image at '{IMAGE_PATH}'. Check path.")
    raise SystemExit(1)

# keep copy of original (for drawing)
orig = img.copy()

# resize for consistent behavior
h0, w0 = img.shape[:2]
scale = RESIZE_WIDTH / float(w0)
img = cv2.resize(img, (RESIZE_WIDTH, int(h0 * scale)))
proc = img.copy()

# convert and denoise while preserving edges
gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
# bilateral preserves edges; reduce noise
gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

# adaptive threshold (handles uneven lighting)
th = cv2.adaptiveThreshold(gray, 255,
                           cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                           cv2.THRESH_BINARY_INV, blockSize=21, C=9)

# morphological closing with a long horizontal kernel to bridge long pencil bodies
# kernel width should be larger than pencil thickness but shorter than pencil length
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

# remove small connected components (area opening)
cnts_all, _ = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
mask = np.zeros_like(closed)
for c in cnts_all:
    if cv2.contourArea(c) >= 300:   # keep small threshold to remove specks
        cv2.drawContours(mask, [c], -1, 255, -1)
closed_clean = cv2.bitwise_and(closed, mask)

# optional smoothing for nicer contours
closed_clean = cv2.medianBlur(closed_clean, 5)

# ---------------------------
# FIND CONTOURS
# ---------------------------
contours, _ = cv2.findContours(closed_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

results = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < MIN_CONTOUR_AREA:
        continue

    # convex hull and solidity
    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull) if cv2.contourArea(hull) > 0 else 1.0
    solidity = float(area) / hull_area

    # oriented bounding box
    rect = cv2.minAreaRect(cnt)   # ((cx,cy), (w,h), angle)
    (cx, cy), (w, h), angle = rect
    if w <= 0 or h <= 0:
        continue

    long_side = max(w, h)
    short_side = min(w, h)
    aspect = long_side / float(short_side)

    # bounding box area and extent
    bbox_area = w * h if (w*h) > 0 else 1.0
    extent = float(area) / bbox_area

    # Heuristic filters: pencil-like = long/skinny + reasonably solid + some extent
    if (MIN_ASPECT_RATIO <= aspect <= MAX_ASPECT_RATIO) and (solidity >= MIN_SOLIDITY) and (extent >= MIN_EXTENT):
        results.append({
            "contour": cnt,
            "rect": rect,
            "area": area,
            "aspect": aspect,
            "solidity": solidity,
            "extent": extent
        })

# ---------------------------
# DRAW / OUTPUT
# ---------------------------
out = proc.copy()
results_sorted = sorted(results, key=lambda r: r["area"], reverse=True)

for i, r in enumerate(results_sorted, start=1):
    rect = r["rect"]
    box = cv2.boxPoints(rect)
    box = box.astype(int)               # safe conversion (no np.int0)
    cv2.drawContours(out, [box], 0, (0, 255, 0), 2)

    # center line along long axis
    (cx, cy), (w, h), angle = rect
    cx, cy = int(cx), int(cy)
    long_side = max(w, h)
    # angle from OpenCV: if width < height angle += 90 for long-side orientation
    theta = np.deg2rad(angle if w >= h else (angle + 90))
    dx = int((long_side / 2.0) * np.cos(theta))
    dy = int((long_side / 2.0) * np.sin(theta))
    p1 = (int(cx - dx), int(cy - dy))
    p2 = (int(cx + dx), int(cy + dy))
    cv2.line(out, p1, p2, (255, 0, 0), 2)

    # label with index and properties
    label = f"P{i}: A={r['aspect']:.1f} S={r['solidity']:.2f}"
    cv2.putText(out, label, (int(cx) - 80, int(cy) - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

# overlay total count and timestamp
total = len(results_sorted)
cv2.putText(out, f"Detected pencils: {total}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
cv2.putText(out, f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1, cv2.LINE_AA)

# show windows
cv2.imshow("original", orig)
cv2.imshow("preprocessed (binary)", closed_clean)
cv2.imshow("detection", out)
print("Detected pencils:", total)

# save output image if requested
if SAVE_OUTPUT:
    out_name = os.path.join(OUTPUT_DIR, f"pencils_detected_{timestamp_str()}.jpg")
    cv2.imwrite(out_name, out)
    print("Saved result to:", out_name)

cv2.waitKey(0)
cv2.destroyAllWindows()
