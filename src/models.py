
import tensorflow as tf
from tensorflow.keras import layers, models, applications, regularizers
from tensorflow.keras.optimizers import Adam


# ─────────────────────────────────────────────
#  1. CUSTOM CNN  (3-4 Conv layers)
# ─────────────────────────────────────────────
def build_custom_cnn(input_shape=(128, 128, 3), num_classes=2):
    """
    Kiến trúc CNN cơ bản với 4 khối Convolution.
    Mỗi khối: Conv2D → BatchNorm → ReLU → MaxPooling → Dropout

    Args:
        input_shape: kích thước ảnh đầu vào (H, W, C)
        num_classes: số lớp phân loại (2: Mask / No Mask)

    Returns:
        model: keras.Model
    """
    model = models.Sequential(name="CustomCNN")

    # ── Khối 1: 32 filters ──────────────────
    model.add(layers.Conv2D(32, (3, 3), padding="same",
                            input_shape=input_shape,
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # ── Khối 2: 64 filters ──────────────────
    model.add(layers.Conv2D(64, (3, 3), padding="same",
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # ── Khối 3: 128 filters ─────────────────
    model.add(layers.Conv2D(128, (3, 3), padding="same",
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # ── Khối 4: 256 filters ─────────────────
    model.add(layers.Conv2D(256, (3, 3), padding="same",
                            kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # ── Fully Connected ──────────────────────
    model.add(layers.Flatten())
    model.add(layers.Dense(512, activation="relu",
                           kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.5))

    # ── Output Layer ────────────────────────
    if num_classes == 2:
        model.add(layers.Dense(1, activation="sigmoid"))
    else:
        model.add(layers.Dense(num_classes, activation="softmax"))

    return model


# ─────────────────────────────────────────────
#  2. MOBILENETV2  (Transfer Learning)
# ─────────────────────────────────────────────
def build_mobilenetv2(input_shape=(224, 224, 3), num_classes=2,
                      fine_tune_at=100):
    """
    Transfer Learning với MobileNetV2 pretrained trên ImageNet.
    Freeze base layers → Train head → Fine-tune từ lớp fine_tune_at

    Args:
        input_shape: (224, 224, 3) được khuyến nghị cho MobileNetV2
        num_classes: số lớp phân loại
        fine_tune_at: unfreeze từ lớp thứ N trở đi khi fine-tune

    Returns:
        model: keras.Model
        base_model: để dễ dàng fine-tune sau
    """
    # Load pretrained MobileNetV2 (không bao gồm top FC layers)
    base_model = applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False  # Freeze toàn bộ ban đầu

    # Xây dựng head classifier
    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)

    if num_classes == 2:
        outputs = layers.Dense(1, activation="sigmoid")(x)
    else:
        outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="MobileNetV2_FaceMask")
    return model, base_model


def unfreeze_mobilenet(base_model, fine_tune_at=100):
    """Unfreeze một phần base model để fine-tune."""
    base_model.trainable = True
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    print(f"[Fine-tune] Unfreeze từ lớp {fine_tune_at}/{len(base_model.layers)}")
    return base_model


# ─────────────────────────────────────────────
#  3. Compile helper
# ─────────────────────────────────────────────
def compile_model(model, learning_rate=1e-3, binary=True):
    """Compile model với loss phù hợp."""
    loss = "binary_crossentropy" if binary else "categorical_crossentropy"
    metrics = ["accuracy",
               tf.keras.metrics.Precision(name="precision"),
               tf.keras.metrics.Recall(name="recall")]
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=metrics
    )
    return model
