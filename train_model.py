import os
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATASET_DIR   = "dataset"
TRAIN_DIR     = os.path.join(DATASET_DIR, "train")
VAL_DIR       = os.path.join(DATASET_DIR, "val")
MODEL_SAVE    = os.path.join("model", "currency_model.h5")

IMG_SIZE      = (224, 224)
BATCH_SIZE    = 16          # smaller batch = more stable with small dataset
PHASE1_EPOCHS = 30
PHASE2_EPOCHS = 30
CLASSES       = ["10", "20", "50", "100", "200", "500", "2000"]
NUM_CLASSES   = len(CLASSES)

# ─────────────────────────────────────────────
# DATA AUGMENTATION — Stronger for small dataset
# ─────────────────────────────────────────────
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.25,
    horizontal_flip=True,
    brightness_range=[0.6, 1.4],
    channel_shift_range=30,
    fill_mode="nearest"
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=CLASSES,
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=CLASSES,
    shuffle=False
)

print(f"\n✅ Classes found     : {train_generator.class_indices}")
print(f"✅ Training samples  : {train_generator.samples}")
print(f"✅ Validation samples: {val_generator.samples}\n")

# ─────────────────────────────────────────────
# BUILD MODEL
# ─────────────────────────────────────────────
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)
base_model.trainable = False  # freeze all in phase 1

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
x = Dense(128, activation="relu")(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
output = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

# ─────────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────────
os.makedirs("model", exist_ok=True)

def get_callbacks():
    return [
        ModelCheckpoint(
            MODEL_SAVE,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=4,
            min_lr=1e-7,
            verbose=1
        )
    ]

# ─────────────────────────────────────────────
# PHASE 1 — Train top layers only (base frozen)
# ─────────────────────────────────────────────
print("\n🚀 Phase 1: Training top layers (base frozen)...\n")

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history1 = model.fit(
    train_generator,
    epochs=PHASE1_EPOCHS,
    validation_data=val_generator,
    callbacks=get_callbacks()
)

# ─────────────────────────────────────────────
# PHASE 2 — Fine-tune ONLY last 10 layers
#            with a very small learning rate
# ─────────────────────────────────────────────
print("\n🔧 Phase 2: Fine-tuning last 10 layers only...\n")

base_model.trainable = True
for layer in base_model.layers[:-10]:   # freeze all except last 10
    layer.trainable = False

# ⚠️ KEY FIX: very small LR to avoid destroying learned weights
model.compile(
    optimizer=Adam(learning_rate=1e-5),  # 100x smaller than phase 1
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_generator,
    epochs=PHASE2_EPOCHS,
    validation_data=val_generator,
    callbacks=get_callbacks()
)

# ─────────────────────────────────────────────
# PLOT RESULTS
# ─────────────────────────────────────────────
def plot_history(h1, h2):
    acc      = h1.history["accuracy"]     + h2.history["accuracy"]
    val_acc  = h1.history["val_accuracy"] + h2.history["val_accuracy"]
    loss     = h1.history["loss"]         + h2.history["loss"]
    val_loss = h1.history["val_loss"]     + h2.history["val_loss"]
    epochs   = range(1, len(acc) + 1)
    p1_end   = len(h1.history["accuracy"])

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc,     label="Train Accuracy")
    plt.plot(epochs, val_acc, label="Val Accuracy")
    plt.axvline(x=p1_end, color="gray", linestyle="--", label="Phase 2 start")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss,     label="Train Loss")
    plt.plot(epochs, val_loss, label="Val Loss")
    plt.axvline(x=p1_end, color="gray", linestyle="--", label="Phase 2 start")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("model/training_plot.png")
    print("\n📊 Training plot saved → model/training_plot.png")
    plt.show()

plot_history(history1, history2)

# ─────────────────────────────────────────────
# FINAL EVALUATION
# ─────────────────────────────────────────────
loss, accuracy = model.evaluate(val_generator)
print(f"\n✅ Final Validation Accuracy : {accuracy * 100:.2f}%")
print(f"✅ Final Validation Loss     : {loss:.4f}")
print(f"✅ Best model saved to       : {MODEL_SAVE}")
