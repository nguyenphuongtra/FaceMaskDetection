import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import (ImageDataGenerator,
                                                   img_to_array, load_img)

# ─────────────────────────────────────────────
#  Cấu hình
# ─────────────────────────────────────────────

# Tên thư mục con (hỗ trợ nhiều biến thể tên)
MASK_FOLDER_NAMES    = ["WithMask",    "with_mask",    "Mask",    "mask"]
NOMASK_FOLDER_NAMES  = ["WithoutMask", "without_mask", "NoMask",  "no_mask"]

IMG_SIZE_CNN = (128, 128)   # CustomCNN
IMG_SIZE_MN2 = (224, 224)   # MobileNetV2


# ─────────────────────────────────────────────
#  Helper: tìm thư mục mask/nomask trong 1 split
# ─────────────────────────────────────────────
def _find_category_folder(split_dir: Path, candidates: list):
    """Tìm thư mục con đầu tiên khớp với danh sách tên."""
    for name in candidates:
        p = split_dir / name
        if p.exists():
            return p
    return None


def _load_from_folder(folder: Path, label: int, img_size, verbose=True):
    """Đọc tất cả ảnh trong folder, trả về list (array, label)."""
    files = (list(folder.glob("*.jpg"))  +
             list(folder.glob("*.jpeg")) +
             list(folder.glob("*.png")))
    data, labels = [], []
    for f in files:
        try:
            img = load_img(str(f), target_size=img_size)
            img = img_to_array(img) / 255.0
            data.append(img)
            labels.append(label)
        except Exception as e:
            if verbose:
                print(f"  [SKIP] {f.name}: {e}")
    return data, labels


# ─────────────────────────────────────────────
#  1A. Load dataset – Cấu trúc Kaggle
#      (Train / Validation / Test đã chia sẵn)
# ─────────────────────────────────────────────
def load_kaggle_dataset(root_dir: str, img_size=(128, 128), verbose=True):
    """
    Đọc dataset theo cấu trúc Kaggle:
      root_dir/
        Train/WithMask/ & Train/WithoutMask/
        Validation/WithMask/ & Validation/WithoutMask/
        Test/WithMask/ & Test/WithoutMask/

    Args:
        root_dir : đường dẫn tới thư mục gốc chứa Train/Val/Test
        img_size : (H, W) resize ảnh
        verbose  : in thông tin

    Returns:
        X_train, X_val, X_test  : np.array float32 [0,1]
        y_train, y_val, y_test  : np.array int {0=NoMask, 1=Mask}
    """
    root = Path(root_dir)

    # Tìm các thư mục split (linh hoạt tên hoa thường)
    split_map = {}
    for split_name in ["Train", "train", "Validation", "validation",
                        "Valid", "valid", "Test", "test"]:
        p = root / split_name
        if p.exists():
            key = split_name.lower().replace("validation", "val").replace("valid", "val")
            split_map[key] = p

    if verbose:
        print(f"[INFO] Tìm thấy các split: {list(split_map.keys())}")
        print(f"[INFO] Thư mục gốc: {root}")

    result = {}
    for split_key, split_path in split_map.items():
        mask_dir   = _find_category_folder(split_path, MASK_FOLDER_NAMES)
        nomask_dir = _find_category_folder(split_path, NOMASK_FOLDER_NAMES)

        if mask_dir is None or nomask_dir is None:
            print(f"  [WARN] Không tìm thấy WithMask/WithoutMask trong: {split_path}")
            continue

        X_data, y_data = [], []

        mask_X, mask_y     = _load_from_folder(mask_dir,   1, img_size, verbose)
        nomask_X, nomask_y = _load_from_folder(nomask_dir, 0, img_size, verbose)

        X_data = mask_X + nomask_X
        y_data = mask_y + nomask_y

        if verbose:
            print(f"  [{split_key.upper():12s}] "
                  f"WithMask: {len(mask_X):4d} | "
                  f"WithoutMask: {len(nomask_X):4d} | "
                  f"Tổng: {len(X_data)}")

        result[split_key] = (
            np.array(X_data, dtype="float32"),
            np.array(y_data, dtype="int32")
        )

    # Lấy ra các split
    X_train, y_train = result.get("train", (np.array([]), np.array([])))
    X_val,   y_val   = result.get("val",   (np.array([]), np.array([])))
    X_test,  y_test  = result.get("test",  (np.array([]), np.array([])))

    if verbose:
        total = len(X_train) + len(X_val) + len(X_test)
        print(f"\n  Tổng cộng: {total} ảnh")
        print(f"     Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────
#  1B. Load dataset – Cấu trúc đơn (cũ)
# ─────────────────────────────────────────────
def load_dataset(data_dir: str, img_size=(128, 128), verbose=True):
    """
    Đọc ảnh từ cấu trúc thư mục đơn:
        data_dir/with_mask/    ← label=1
        data_dir/without_mask/ ← label=0
    Tự động split train/val/test.
    """
    root = Path(data_dir)
    mask_dir   = _find_category_folder(root, MASK_FOLDER_NAMES)
    nomask_dir = _find_category_folder(root, NOMASK_FOLDER_NAMES)

    if mask_dir is None or nomask_dir is None:
        raise ValueError(
            f"Không tìm thấy thư mục WithMask/WithoutMask trong: {data_dir}\n"
            "Hãy dùng load_kaggle_dataset() nếu dataset có cấu trúc Train/Val/Test."
        )

    mask_X, mask_y     = _load_from_folder(mask_dir,   1, img_size, verbose)
    nomask_X, nomask_y = _load_from_folder(nomask_dir, 0, img_size, verbose)

    X = np.array(mask_X + nomask_X, dtype="float32")
    y = np.array(mask_y + nomask_y, dtype="int32")

    if verbose:
        print(f"  Tổng: {len(X)} | Mask: {y.sum()} | No Mask: {(y==0).sum()}")

    return X, y, ["WithMask", "WithoutMask"]


# ─────────────────────────────────────────────
#  2. Split (dùng khi dataset chưa chia sẵn)
# ─────────────────────────────────────────────
def split_data(X, y, test_size=0.15, val_size=0.15, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_ratio, stratify=y_train,
        random_state=random_state
    )
    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────
#  3. Data Augmentation Generators
# ─────────────────────────────────────────────
def get_data_generators(X_train, y_train, X_val, y_val, batch_size=32):
    """Augmentation cho train, chỉ normalize cho val."""
    train_aug = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest"
    )
    val_aug = ImageDataGenerator()

    train_gen = train_aug.flow(X_train, y_train, batch_size=batch_size, shuffle=True)
    val_gen   = val_aug.flow(X_val,   y_val,   batch_size=batch_size, shuffle=False)
    return train_gen, val_gen


# ─────────────────────────────────────────────
#  4. Tạo dataset mẫu để test pipeline
# ─────────────────────────────────────────────
def create_dummy_dataset(data_dir: str, n_samples=50, img_size=(128, 128)):
    """Tạo ảnh noise giả - chỉ dùng khi test pipeline không có data thực."""
    print("[INFO] Tạo dataset mẫu để test pipeline...")
    root = Path(data_dir)
    for split in ["Train", "Validation", "Test"]:
        for cat, folder in [("Mask", "WithMask"), ("No Mask", "WithoutMask")]:
            path = root / split / folder
            path.mkdir(parents=True, exist_ok=True)
            n = n_samples if split == "Train" else n_samples // 4
            for i in range(n):
                img = np.random.randint(0, 255, (*img_size, 3), dtype=np.uint8)
                cv2.imwrite(str(path / f"sample_{i:04d}.jpg"), img)
    print(f"   Tạo xong tại: {data_dir}")


# ─────────────────────────────────────────────
#  5. Visualize mẫu dữ liệu
# ─────────────────────────────────────────────
def visualize_samples(X, y, n=8, save_path=None):
    """Hiển thị n ảnh ngẫu nhiên từ dataset."""
    n = min(n, len(X))
    fig, axes = plt.subplots(2, n // 2, figsize=(16, 6))
    fig.suptitle("Mẫu dữ liệu - Face Mask Detection", fontsize=14, fontweight="bold")

    indices = np.random.choice(len(X), n, replace=False)
    for ax, idx in zip(axes.flat, indices):
        ax.imshow(X[idx])
        label = " WithMask" if y[idx] == 1 else "❌ WithoutMask"
        color = "green" if y[idx] == 1 else "red"
        ax.set_title(label, color=color, fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Đã lưu: {save_path}")
    plt.show()
