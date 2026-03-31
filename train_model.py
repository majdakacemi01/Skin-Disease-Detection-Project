import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


data_dir = "/content/drive/MyDrive/skin_data/"
IMG_SIZE = 224
BATCH_SIZE = 16
NUM_CLASSES = 7

#
class_names = sorted(os.listdir(data_dir))
class_to_idx = {name: i for i, name in enumerate(class_names)}

filepaths = []
labels = []

for class_name in class_names:
    class_path = os.path.join(data_dir, class_name)
    for img in os.listdir(class_path):
        filepaths.append(os.path.join(class_path, img))
        labels.append(class_to_idx[class_name])

filepaths = np.array(filepaths)
labels = np.array(labels)

print("Classes:", class_to_idx)


# Split train / validation

from sklearn.model_selection import train_test_split

train_files, val_files, train_labels, val_labels = train_test_split(
    filepaths, labels, test_size=0.2, stratify=labels, random_state=42
)


#  BALANCE TRAIN DATA (KEY STEP)

class_counts = np.bincount(train_labels)
max_count = np.max(class_counts)

balanced_files = []
balanced_labels = []

for i in range(NUM_CLASSES):
    class_idx = np.where(train_labels == i)[0]
    class_files = train_files[class_idx]

    if len(class_files) < max_count:
        extra = np.random.choice(class_files, max_count - len(class_files))
        class_files = np.concatenate([class_files, extra])

    balanced_files.extend(class_files)
    balanced_labels.extend([i] * len(class_files))

balanced_files = np.array(balanced_files)
balanced_labels = np.array(balanced_labels)

# Shuffle
indices = np.arange(len(balanced_files))
np.random.shuffle(indices)

balanced_files = balanced_files[indices]
balanced_labels = balanced_labels[indices]

print("Balanced dataset size:", len(balanced_files))


# Image processing function

from tensorflow.keras.applications.efficientnet import preprocess_input

def parse_image(filename, label):
    image = tf.io.read_file(filename)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [224, 224])

    image = tf.cast(image, tf.float32)
    image = preprocess_input(image)

    # Augmentation
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.1)
    image = tf.image.random_contrast(image, 0.9, 1.1)

    return image, tf.one_hot(label, 7)


# Create datasets

train_dataset = tf.data.Dataset.from_tensor_slices((balanced_files, balanced_labels))
train_dataset = train_dataset.map(parse_image, num_parallel_calls=tf.data.AUTOTUNE)
train_dataset = train_dataset.shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_dataset = tf.data.Dataset.from_tensor_slices((val_files, val_labels))
val_dataset = val_dataset.map(parse_image, num_parallel_calls=tf.data.AUTOTUNE)
val_dataset = val_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# Build model

base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze all layers
for layer in base_model.layers:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


# Callbacks

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-6
)


# Phase 1: Train top layers

history1 = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=20,
    callbacks=[early_stop, reduce_lr]
)


# Phase 2: Fine-tuning

for layer in base_model.layers[-30:]:
    layer.trainable = True

model.compile(
    optimizer=Adam(1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=20,
    callbacks=[early_stop, reduce_lr]
)


# Sanity check predictions

for images, labels in val_dataset.take(1):
    preds = model.predict(images)
    print("Predicted:", np.argmax(preds, axis=1)[:10])
    print("True:", np.argmax(labels.numpy(), axis=1)[:10])