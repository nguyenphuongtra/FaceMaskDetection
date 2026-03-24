"""
=============================================================
  Face Mask Detection - Setup Script
  Tải face detector (OpenCV DNN) + kiểm tra môi trường
  Cách dùng: python setup.py
=============================================================
"""

import os, sys, urllib.request, urllib.error
from pathlib import Path

# ─────────────────────────────────────────────
#  URLs tải face detector (OpenCV DNN SSD)
# ─────────────────────────────────────────────
FACE_DET_DIR = "src/face_detector"
FILES = {
    "deploy.prototxt": (
        "https://raw.githubusercontent.com/opencv/opencv/master/"
        "samples/dnn/face_detector/deploy.prototxt"
    ),
    "res10_300x300_ssd_iter_140000.caffemodel": (
        "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/"
        "res10_300x300_ssd_iter_140000.caffemodel"
    ),
}

def download_file(url: str, dest: str):
    """Tải file với progress bar đơn giản."""
    print(f"  Đang tải: {os.path.basename(dest)}")
    try:
        def progress(count, block_size, total_size):
            if total_size > 0:
                pct = min(int(count * block_size * 100 / total_size), 100)
                bar = "#" * (pct // 5)
                sys.stdout.write(f"\r    [{bar:<20}] {pct}%")
                sys.stdout.flush()
        urllib.request.urlretrieve(url, dest, reporthook=progress)
        print()
        return True
    except urllib.error.URLError as e:
        print(f"\n  [WARN] Không tải được: {e.reason}")
        return False


def setup_face_detector():
    """Tải face detector weights."""
    os.makedirs(FACE_DET_DIR, exist_ok=True)
    ok_count = 0
    for filename, url in FILES.items():
        dest = os.path.join(FACE_DET_DIR, filename)
        if os.path.exists(dest):
            print(f"  [✓] Đã có: {filename}")
            ok_count += 1
            continue
        if download_file(url, dest):
            ok_count += 1
    return ok_count == len(FILES)


def check_environment():
    """Kiểm tra các thư viện cần thiết."""
    print("\n[2] Kiểm tra môi trường...")
    libs = {
        "tensorflow": "tensorflow",
        "cv2":        "opencv-python",
        "numpy":      "numpy",
        "flask":      "Flask",
        "sklearn":    "scikit-learn",
        "PIL":        "Pillow",
        "matplotlib": "matplotlib",
        "seaborn":    "seaborn",
    }
    all_ok = True
    for lib, pkg in libs.items():
        try:
            __import__(lib)
            print(f"  [✓] {pkg}")
        except ImportError:
            print(f"  [✗] {pkg} – chạy: pip install {pkg}")
            all_ok = False
    return all_ok


def create_directory_structure():
    """Tạo cấu trúc thư mục."""
    print("\n[3] Tạo cấu trúc thư mục...")
    dirs = [
        "dataset/with_mask",
        "dataset/without_mask",
        "models",
        "results",
        "src/face_detector",
        "static/css",
        "static/js",
        "templates",
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    print("  [✓] Cấu trúc thư mục đã sẵn sàng")


def print_next_steps():
    print("\n" + "="*55)
    print("  HƯỚNG DẪN TIẾP THEO")
    print("="*55)
    print("""
📦 BƯỚC 1 - Tải dataset từ Kaggle:
  Dataset khuyên dùng:
  → Face Mask Detection Dataset (Prajna Bhandary):
    https://www.kaggle.com/datasets/andrewmvd/face-mask-detection
  → Face Mask ~12K images:
    https://www.kaggle.com/datasets/ashishjangra27/face-mask-12k-images-dataset

  Sau khi tải, copy ảnh vào:
    dataset/with_mask/      ← ảnh đeo khẩu trang
    dataset/without_mask/   ← ảnh không đeo

🧠 BƯỚC 2 - Huấn luyện model:
  # Train CNN cơ bản
  python src/train.py --model cnn --epochs 30

  # Train MobileNetV2
  python src/train.py --model mnet --epochs 20

  # So sánh cả hai
  python src/train.py --model both --epochs 20

  # Test nhanh với dummy data (không cần dataset)
  python src/train.py --model cnn --dummy --epochs 3

🎯 BƯỚC 3 - Chạy detection:
  # Webcam real-time
  python src/detect.py --source webcam --model models/mobilenetv2_final.h5

  # Ảnh tĩnh
  python src/detect.py --source photo.jpg --model models/mobilenetv2_final.h5

🌐 BƯỚC 4 – Web app:
  python app.py
  # Truy cập: http://localhost:5000
""")


if __name__ == "__main__":
    print("="*55)
    print("  Face Mask Detection – Setup")
    print("="*55)

    print("\n[1] Tải face detector...")
    det_ok = setup_face_detector()
    if not det_ok:
        print("  [!] Sẽ dùng Haar Cascade thay thế (kém chính xác hơn)")

    env_ok = check_environment()
    create_directory_structure()
    print_next_steps()

    if env_ok:
        print("✅ Setup hoàn tất! Sẵn sàng để huấn luyện.")
    else:
        print("⚠️  Cài đặt thiếu thư viện: pip install -r requirements.txt")
