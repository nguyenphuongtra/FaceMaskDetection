import os, sys, io, base64, json, warnings
import numpy as np
import cv2
from pathlib import Path
from flask import Flask, render_template, request, jsonify

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

sys.path.insert(0, str(Path(__file__).parent))

# ─────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB

#  Global model cache

_model        = None
_input_size   = (224, 224)
_model_name   = "Chưa load"
_face_net     = None
_use_haar     = True
MASK_THRESHOLD = 0.5


#  Load models
def load_models():
    global _model, _input_size, _model_name, _face_net, _use_haar

    # ── Face detector (OpenCV DNN) ──────────────────────────────
    proto_path = "src/face_detector/deploy.prototxt"
    model_path = "src/face_detector/res10_300x300_ssd_iter_140000.caffemodel"
    if os.path.exists(proto_path) and os.path.exists(model_path):
        _face_net = cv2.dnn.readNet(model_path, proto_path)
        _use_haar = False
        print("[INFO] Face detector : OpenCV DNN SSD ✅")
    else:
        _use_haar = True
        print("[INFO] Face detector : Haar Cascade (fallback)")

    # ── Mask model – chỉ dùng .keras ────────────────────────────
    candidates = [
        ("models/mobilenetv2_final.keras", "MobileNetV2"),
        ("models/mn2_best.keras",          "MobileNetV2 (best)"),
        ("models/custom_cnn_final.keras",  "Custom CNN"),
        ("models/cnn_best.keras",          "Custom CNN (best)"),
    ]

    for path, name in candidates:
        if os.path.exists(path):
            try:
                print(f"[INFO] Đang load model : {path}")
                _model      = load_model(path)
                _input_size = tuple(_model.input_shape[1:3])
                _model_name = name
                print(f"[INFO] Model loaded   : {name} | Input: {_input_size} ")

                # Warm-up để tránh lag lần predict đầu tiên
                dummy = np.zeros((1, *_input_size, 3), dtype="float32")
                _model.predict(dummy, verbose=0)
                print("[INFO] Model warm-up  : Done ")
                return
            except Exception as e:
                print(f"[WARN] Không load được {path}: {e}")
                continue

    print("[WARN]  Chưa tìm thấy model nào!")
    print("       Hãy chạy train.ipynb trước rồi mới chạy app.py")


#  Predict trên 1 frame BGR

def predict_frame(frame_bgr):
    if _model is None:
        return frame_bgr, []

    h, w = frame_bgr.shape[:2]

    # ── Detect khuôn mặt
    if _use_haar:
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        dets = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        locs = [(x, y, x+wf, y+hf)
                for (x, y, wf, hf) in dets] if len(dets) else []
    else:
        blob = cv2.dnn.blobFromImage(
            frame_bgr, 1.0, (300, 300), (104, 177, 123))
        _face_net.setInput(blob)
        dets = _face_net.forward()
        locs = []
        for i in range(dets.shape[2]):
            conf = dets[0, 0, i, 2]
            if conf < 0.5:
                continue
            box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            if x2 > x1 and y2 > y1:
                locs.append((x1, y1, x2, y2))

    if not locs:
        return frame_bgr, []

    # ── Phân loại Mask / No Mask 
    batch = []
    for (x1, y1, x2, y2) in locs:
        face = frame_bgr[y1:y2, x1:x2]
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, _input_size)
        face = img_to_array(face) / 255.0
        batch.append(face)

    batch = np.array(batch, dtype="float32")
    preds = _model.predict(batch, verbose=0).flatten()

    results = []
    for (x1, y1, x2, y2), pred in zip(locs, preds):
        has_mask = pred >= MASK_THRESHOLD
        label    = "Mask" if has_mask else "No Mask"
        conf     = float(pred if has_mask else 1 - pred)
        color    = (0, 200, 0) if has_mask else (0, 0, 220)   # BGR

        # Bounding box
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)

        # Label background + text
        text = f"{label}: {conf * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        y_bg = max(y1 - 5, th + 8)
        cv2.rectangle(frame_bgr,
                      (x1, y_bg - th - 6), (x1 + tw + 4, y_bg + 2),
                      color, -1)
        cv2.putText(frame_bgr, text, (x1 + 2, y_bg - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # Icon
        icon = "😷" if has_mask else "🚫"
        results.append({
            "label":      label,
            "icon":       icon,
            "confidence": round(conf * 100, 1),
            "bbox":       [int(x1), int(y1), int(x2), int(y2)],
        })

    return frame_bgr, results


def frame_to_base64(frame_bgr):
    _, buffer = cv2.imencode(
        ".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buffer).decode("utf-8")


# 
#  Routes
@app.route("/")
def index():
    return render_template("index.html", model_name=_model_name)


@app.route("/api/status")
def status():
    # Kiểm tra Metal GPU
    gpus = tf.config.list_physical_devices("GPU")
    return jsonify({
        "model_loaded":  _model is not None,
        "model_name":    _model_name,
        "input_size":    list(_input_size),
        "face_detector": "OpenCV DNN" if not _use_haar else "Haar Cascade",
        "device":        f"Apple Metal GPU ({len(gpus)})" if gpus else "CPU",
        "tf_version":    tf.__version__,
    })


@app.route("/api/predict/image", methods=["POST"])
def predict_image():
    """Upload ảnh → annotate → trả về kết quả."""
    if "file" not in request.files:
        return jsonify({"error": "Không tìm thấy file"}), 400
    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Tên file trống"}), 400

    try:
        img_bytes = file.read()
        nparr     = np.frombuffer(img_bytes, np.uint8)
        frame     = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Không đọc được ảnh. Hãy thử file khác."}), 400

        # Resize nếu ảnh quá lớn
        max_dim = 800
        h, w = frame.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

        annotated, results = predict_frame(frame)
        img_b64 = frame_to_base64(annotated)

        return jsonify({
            "success":     True,
            "image":       img_b64,
            "results":     results,
            "total_faces": len(results),
            "mask_count":   sum(1 for r in results if r["label"] == "Mask"),
            "nomask_count": sum(1 for r in results if r["label"] == "No Mask"),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict/webcam", methods=["POST"])
def predict_webcam():
    """Nhận frame base64 từ webcam browser → annotate → trả về."""
    try:
        data    = request.get_json()
        img_b64 = data["image"].split(",")[-1]
        img_arr = np.frombuffer(base64.b64decode(img_b64), np.uint8)
        frame   = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Không decode được frame"}), 400

        annotated, results = predict_frame(frame)
        out_b64 = frame_to_base64(annotated)

        return jsonify({
            "image":        out_b64,
            "results":      results,
            "mask_count":   sum(1 for r in results if r["label"] == "Mask"),
            "nomask_count": sum(1 for r in results if r["label"] == "No Mask"),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("=" * 55)
    print("Face Mask Detection - Web App")
    print("Truy cập: http://localhost:8080")
    print("=" * 55)

    load_models()

    print("\n[INFO] Server đang khởi động...")
    app.run(host="0.0.0.0", port=8080, debug=False, threaded=True)