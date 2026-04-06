from pathlib import Path
import time

import cv2
from ultralytics import YOLO

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

# ============================================================
# CAU HINH
# ============================================================
MODEL_PATH = Path(r"E:\Computer_Vision\MASK\models\best_mask.pt")

CAMERA_INDEX = 0
CONF_THRESHOLD = 0.50
IMGSZ = 640
WINDOW_NAME = "Face Mask Detection"

SAVE_OUTPUT = True
OUTPUT_PATH = Path(r"E:\Computer_Vision\MASK\mask_output.mp4")

VIOLATION_FRAMES_THRESHOLD = 3
FLIP_FRAME = True

VIOLATION_CLASSES = {
    "without_mask",
    "no_mask",
    "mask_weared_incorrect",
    "mask_worn_incorrectly",
    "incorrect_mask",
}
INCORRECT_CLASSES = {
    "mask_weared_incorrect",
    "mask_worn_incorrectly",
    "incorrect_mask",
}

# Beep warning
ENABLE_BEEP = True
BEEP_FREQ = 1200
BEEP_DURATION = 250
BEEP_COOLDOWN = 1.5

COLOR_WITH_MASK = (255, 255, 0)
COLOR_WITHOUT_MASK = (255, 255, 255)
COLOR_INCORRECT = (255, 0, 0)
COLOR_WARNING = (0, 0, 255)
COLOR_TEXT = (0, 255, 255)
COLOR_INFO = (255, 255, 0)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Khong tim thay model: {MODEL_PATH}")

try:
    import torch
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
except Exception:
    DEVICE = "cpu"

print("======================================")
print("MODEL:", MODEL_PATH)
print("DEVICE:", DEVICE)
print("CONF_THRESHOLD:", CONF_THRESHOLD)
print("IMGSZ:", IMGSZ)
print("SAVE_OUTPUT:", SAVE_OUTPUT)
print("ENABLE_BEEP:", ENABLE_BEEP)
print("HAS_WINSOUND:", HAS_WINSOUND)
print("======================================")

model = YOLO(str(MODEL_PATH))
print("Da load model thanh cong.")
print("Class names:", model.names)

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise RuntimeError(f"Khong mo duoc camera index = {CAMERA_INDEX}")

frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
cam_fps = cap.get(cv2.CAP_PROP_FPS)
cam_fps = int(cam_fps) if cam_fps and cam_fps > 0 else 20

print(f"Camera: {frame_w}x{frame_h} @ {cam_fps}fps")
print("Bam 'f' de lat trai-phai, 'q' de thoat.")

video_writer = None
if SAVE_OUTPUT:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    video_writer = cv2.VideoWriter(
        str(OUTPUT_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        cam_fps,
        (frame_w, frame_h)
    )
    print("Dang luu video output tai:", OUTPUT_PATH)

def get_box_color(label_name: str):
    label_norm = normalize_label(label_name)
    if label_norm == "with_mask":
        return COLOR_WITH_MASK
    if label_norm in {"without_mask", "no_mask"}:
        return COLOR_WITHOUT_MASK
    if label_norm in INCORRECT_CLASSES:
        return COLOR_INCORRECT
    return (0, 255, 0)

def normalize_label(label_name: str) -> str:
    return str(label_name).strip().lower().replace(" ", "_")

def play_alert_sound():
    if not HAS_WINSOUND:
        return

    # Beep co the khong phat tren mot so laptop, fallback sang am thanh he thong.
    try:
        winsound.PlaySound("SystemExclamation", winsound.SND_ALIAS | winsound.SND_ASYNC)
    except Exception:
        try:
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        except Exception:
            try:
                winsound.Beep(BEEP_FREQ, BEEP_DURATION)
            except Exception:
                pass

def draw_label_box(frame, x1, y1, x2, y2, text, color):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    y_text = max(y1 - 10, 20)

    cv2.rectangle(
        frame,
        (x1, y_text - th - 8),
        (x1 + tw + 8, y_text),
        color,
        -1
    )
    cv2.putText(
        frame,
        text,
        (x1 + 4, y_text - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2,
    )

prev_time = time.time()
violation_streak = 0
last_beep_time = 0.0

while True:
    success, frame = cap.read()
    if not success:
        print("Khong doc duoc frame tu camera.")
        break

    if FLIP_FRAME:
        frame = cv2.flip(frame, 1)

    results = model.predict(
        source=frame,
        conf=CONF_THRESHOLD,
        imgsz=IMGSZ,
        device=DEVICE,
        verbose=False
    )

    result = results[0]

    count_with_mask = 0
    count_without_mask = 0
    count_incorrect = 0

    has_violation_this_frame = False
    output_frame = frame.copy()

    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes

        for box in boxes:
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label_name = model.names.get(cls_id, str(cls_id))
            label_norm = normalize_label(label_name)

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if label_norm == "with_mask":
                count_with_mask += 1
            elif label_norm in VIOLATION_CLASSES:
                if label_norm in INCORRECT_CLASSES:
                    count_incorrect += 1
                else:
                    count_without_mask += 1
                has_violation_this_frame = True

            color = get_box_color(label_name)
            text = f"{label_name} {conf:.2f}"
            draw_label_box(output_frame, x1, y1, x2, y2, text, color)

    violations = count_without_mask + count_incorrect

    if has_violation_this_frame:
        violation_streak += 1
    else:
        violation_streak = 0

    show_warning = violation_streak >= VIOLATION_FRAMES_THRESHOLD

    if show_warning and ENABLE_BEEP:
        now = time.time()
        if now - last_beep_time >= BEEP_COOLDOWN:
            play_alert_sound()
            last_beep_time = now

    current_time = time.time()
    fps = 1.0 / max(current_time - prev_time, 1e-6)
    prev_time = current_time

    cv2.putText(output_frame, f"Conf >= {CONF_THRESHOLD}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLOR_TEXT, 2)
    cv2.putText(output_frame, f"Flip: {'ON' if FLIP_FRAME else 'OFF'} (f)", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLOR_INFO, 2)
    cv2.putText(output_frame, f"FPS: {fps:.1f}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.putText(output_frame, f"With mask: {count_with_mask}", (20, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_WITH_MASK, 2)
    cv2.putText(output_frame, f"Without mask: {count_without_mask}", (20, 205),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_WITHOUT_MASK, 2)
    cv2.putText(output_frame, f"Incorrect: {count_incorrect}", (20, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_INCORRECT, 2)
    cv2.putText(output_frame, f"Violations: {violations}", (20, 275),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                COLOR_WARNING if violations > 0 else (0, 255, 0), 2)

    if show_warning:
        warning_text = "MASK VIOLATION"
        (tw, th), _ = cv2.getTextSize(warning_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
        x = max((output_frame.shape[1] - tw) // 2, 10)
        y = 50

        cv2.rectangle(output_frame, (x - 10, y - th - 10), (x + tw + 10, y + 10), (0, 0, 0), -1)
        cv2.putText(output_frame, warning_text, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, COLOR_WARNING, 3)

    cv2.imshow(WINDOW_NAME, output_frame)

    if video_writer is not None:
        video_writer.write(output_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        print("Da dung boi nguoi dung.")
        break
    elif key == ord("f"):
        FLIP_FRAME = not FLIP_FRAME
        print(f"Flip = {'ON' if FLIP_FRAME else 'OFF'}")

cap.release()
if video_writer is not None:
    video_writer.release()
cv2.destroyAllWindows()

print("Da dong camera.")
if SAVE_OUTPUT:
    print("Video output da luu tai:", OUTPUT_PATH)
