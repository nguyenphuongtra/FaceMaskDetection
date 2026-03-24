import os, sys, argparse, time
import cv2
import numpy as np
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Path setup
sys.path.insert(0, str(Path(__file__).parent.parent))


# ─────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────
FACE_CONFIDENCE = 0.5   # Ngưỡng tin cậy face detection
MASK_THRESHOLD  = 0.5   # Ngưỡng phân loại mask

# Màu bounding box
COLOR_MASK   = (0, 200, 0)    # Xanh lá  → Có khẩu trang
COLOR_NOMASK = (0, 0, 220)    # Đỏ       → Không có khẩu trang
COLOR_LABEL  = (255, 255, 255) # Trắng   → Text

# Đường dẫn face detector (OpenCV DNN)
FACE_PROTO = "src/face_detector/deploy.prototxt"
FACE_MODEL = "src/face_detector/res10_300x300_ssd_iter_140000.caffemodel"


# ─────────────────────────────────────────────
#  Load models
# ─────────────────────────────────────────────
def load_face_detector():
    """Load OpenCV DNN face detector."""
    if not (os.path.exists(FACE_PROTO) and os.path.exists(FACE_MODEL)):
        print("[WARN] Không tìm thấy face detector, dùng Haar Cascade thay thế.")
        return None, True   # fallback=True
    net = cv2.dnn.readNet(FACE_MODEL, FACE_PROTO)
    return net, False


def load_mask_model(model_path: str):
    """Load trained mask classification model."""
    print(f"[INFO] Loading model: {model_path}")
    model = load_model(model_path)
    # Xác định input size từ model
    input_shape = model.input_shape[1:3]  # (H, W)
    print(f"  Input shape: {input_shape}")
    return model, input_shape


# ─────────────────────────────────────────────
#  Face detection (DNN hoặc Haar Cascade)
# ─────────────────────────────────────────────
def detect_faces_dnn(frame, net, conf_threshold=FACE_CONFIDENCE):
    """Phát hiện khuôn mặt bằng OpenCV DNN SSD."""
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                  (104, 177, 123))
    net.setInput(blob)
    detections = net.forward()

    faces, locs = [], []
    for i in range(detections.shape[2]):
        conf = detections[0, 0, i, 2]
        if conf < conf_threshold:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype("int")
        # Clamp to frame
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w-1, x2), min(h-1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        faces.append(frame[y1:y2, x1:x2])
        locs.append((x1, y1, x2, y2))

    return faces, locs


def detect_faces_haar(frame):
    """Fallback: Haar Cascade face detection."""
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dets  = face_cascade.detectMultiScale(gray, scaleFactor=1.1,
                                           minNeighbors=5, minSize=(60, 60))
    faces, locs = [], []
    for (x, y, w_f, h_f) in dets:
        x2, y2 = x + w_f, y + h_f
        faces.append(frame[y:y2, x:x2])
        locs.append((x, y, x2, y2))
    return faces, locs


# ─────────────────────────────────────────────
#  Mask classification
# ─────────────────────────────────────────────
def classify_faces(faces, locs, mask_model, input_size):
    """
    Phân loại Mask / No Mask cho từng khuôn mặt đã cắt.

    Returns:
        results: list of dict {loc, label, confidence, color}
    """
    results = []
    if len(faces) == 0:
        return results

    # Tiền xử lý batch
    batch = []
    for face in faces:
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face_res = cv2.resize(face_rgb, input_size)
        face_arr = img_to_array(face_res) / 255.0
        batch.append(face_arr)

    batch = np.array(batch, dtype="float32")
    preds = mask_model.predict(batch, verbose=0).flatten()

    for loc, pred in zip(locs, preds):
        # pred gần 1.0 → Mask, gần 0.0 → No Mask
        has_mask = pred >= MASK_THRESHOLD
        label  = "Mask" if has_mask else "No Mask"
        conf   = pred if has_mask else (1 - pred)
        color  = COLOR_MASK if has_mask else COLOR_NOMASK
        results.append({
            "loc": loc,
            "label": label,
            "confidence": float(conf),
            "color": color
        })

    return results


# ─────────────────────────────────────────────
#  Vẽ kết quả lên frame
# ─────────────────────────────────────────────
def draw_results(frame, results, fps=None):
    """Vẽ bounding box + label lên frame."""
    for r in results:
        x1, y1, x2, y2 = r["loc"]
        color = r["color"]
        label = r["label"]
        conf  = r["confidence"]

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background
        text    = f"{label}: {conf*100:.1f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y_text  = max(y1 - 5, th + 5)
        cv2.rectangle(frame, (x1, y_text - th - 6), (x1 + tw + 4, y_text + 2),
                      color, -1)
        cv2.putText(frame, text, (x1 + 2, y_text - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_LABEL, 2)

    # FPS counter
    if fps:
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # Tổng kết
    mask_count   = sum(1 for r in results if r["label"] == "Mask")
    nomask_count = len(results) - mask_count
    summary = f"Mask: {mask_count}  |  No Mask: {nomask_count}"
    cv2.putText(frame, summary, (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    return frame


# ─────────────────────────────────────────────
#  Process single image
# ─────────────────────────────────────────────
def process_image(img_path: str, mask_model, input_size,
                  face_net, use_haar: bool, save_path=None):
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"[ERROR] Không đọc được ảnh: {img_path}")
        return

    if use_haar:
        faces, locs = detect_faces_haar(frame)
    else:
        faces, locs = detect_faces_dnn(frame, face_net)

    results = classify_faces(faces, locs, mask_model, input_size)
    frame   = draw_results(frame, results)

    print(f"[INFO] Phát hiện {len(results)} khuôn mặt trong ảnh")
    for r in results:
        print(f"  → {r['label']} ({r['confidence']*100:.1f}%) tại {r['loc']}")

    if save_path:
        cv2.imwrite(save_path, frame)
        print(f"[Saved] {save_path}")
    else:
        cv2.imshow("Face Mask Detection", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ─────────────────────────────────────────────
#  Process video / webcam
# ─────────────────────────────────────────────
def process_video(source, mask_model, input_size,
                  face_net, use_haar: bool, save_path=None):
    """
    source: 0 = webcam, hoặc đường dẫn video file
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Không mở được nguồn: {source}")
        return

    # Video writer
    writer = None
    if save_path:
        fps_out = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_path, fourcc, fps_out, (w, h))

    print("[INFO] Bắt đầu detection. Nhấn 'q' để thoát.")
    fps_avg, frame_times = 0, []

    while True:
        t_start = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        if use_haar:
            faces, locs = detect_faces_haar(frame)
        else:
            faces, locs = detect_faces_dnn(frame, face_net)

        results = classify_faces(faces, locs, mask_model, input_size)
        frame   = draw_results(frame, results, fps=fps_avg)

        if writer:
            writer.write(frame)
        else:
            cv2.imshow("Face Mask Detection - nhấn Q để thoát", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        # Tính FPS
        t_end = time.time()
        frame_times.append(t_end - t_start)
        if len(frame_times) > 30:
            frame_times.pop(0)
        fps_avg = 1.0 / (sum(frame_times) / len(frame_times))

    cap.release()
    if writer:
        writer.release()
        print(f"[Saved] {save_path}")
    cv2.destroyAllWindows()
    print(f"[INFO] Xong. FPS trung bình: {fps_avg:.1f}")


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Face Mask Detection - Real-time Inference")
    parser.add_argument("--source", required=True,
                        help="webcam | <video.mp4> | <image.jpg>")
    parser.add_argument("--model",  required=True,
                        help="Đường dẫn tới .h5 model")
    parser.add_argument("--save",   default=None,
                        help="Lưu output video/ảnh ra file")
    args = parser.parse_args()

    # Load models
    face_net, use_haar = load_face_detector()
    mask_model, input_size = load_mask_model(args.model)

    # Phân loại nguồn input
    source = args.source.strip().lower()

    if source == "webcam":
        process_video(0, mask_model, input_size,
                      face_net, use_haar, save_path=args.save)

    elif source.endswith((".jpg", ".jpeg", ".png", ".bmp")):
        process_image(args.source, mask_model, input_size,
                      face_net, use_haar, save_path=args.save)

    elif source.endswith((".mp4", ".avi", ".mov", ".mkv")):
        process_video(args.source, mask_model, input_size,
                      face_net, use_haar, save_path=args.save)

    else:
        print("[ERROR] Không nhận dạng được nguồn input.")
        print("  Hỗ trợ: webcam | file.jpg | file.mp4")


if __name__ == "__main__":
    main()
