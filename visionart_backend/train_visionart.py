import json
import os
import pickle
import numpy as np
from PIL import Image, ImageFilter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATASET_DIR = r"D:\dataset_small"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DATA_DIR = os.path.join(BASE_DIR, "models_data")
os.makedirs(MODELS_DATA_DIR, exist_ok=True)

MODEL_OUT = os.path.join(MODELS_DATA_DIR, "visionart_model.pkl")
CLASS_NAMES_OUT = os.path.join(MODELS_DATA_DIR, "class_names.json")


def extract_art_features(pil_img, img_size=(160, 160)):
  img = pil_img.convert("RGB").resize(img_size)
  arr = np.asarray(img, dtype=np.float32) / 255.0

  # 1. RGB Color Histograms (16 bins x 3 channels = 48 features)
  rgb_hist = []
  for ch in range(3):
    h, _ = np.histogram(arr[:, :, ch], bins=16, range=(0.0, 1.0))
    rgb_hist.append(h.astype(np.float32) / (h.sum() or 1.0))
  rgb_vec = np.concatenate(rgb_hist)

  # 2. HSV Color Histograms (16 bins x 3 channels = 48 features)
  hsv_arr = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
  hsv_hist = []
  for ch in range(3):
    h, _ = np.histogram(hsv_arr[:, :, ch], bins=16, range=(0.0, 1.0))
    hsv_hist.append(h.astype(np.float32) / (h.sum() or 1.0))
  hsv_vec = np.concatenate(hsv_hist)

  # 3. Global Color & Tonal Statistics (9 features)
  stats_vec = np.array(
      [
          np.mean(arr[:, :, 0]),
          np.mean(arr[:, :, 1]),
          np.mean(arr[:, :, 2]),
          np.std(arr[:, :, 0]),
          np.std(arr[:, :, 1]),
          np.std(arr[:, :, 2]),
          np.mean(hsv_arr[:, :, 1]),
          np.std(hsv_arr[:, :, 1]),
          np.mean(hsv_arr[:, :, 2]),
      ],
      dtype=np.float32,
  )

  # 4. Brushstroke & Edge Density Map (6x6 grid = 36 features)
  edges = img.convert("L").filter(ImageFilter.FIND_EDGES).resize((6, 6))
  edge_vec = np.asarray(edges, dtype=np.float32).flatten() / 255.0

  # 5. Spatial Composition (3x3 RGB means = 27 features)
  small_grid = np.asarray(img.resize((3, 3)), dtype=np.float32).flatten() / 255.0

  return np.concatenate([rgb_vec, hsv_vec, stats_vec, edge_vec, small_grid])


def load_dataset(dataset_dir):
  X, y, class_names = [], [], []
  valid_exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

  folders = sorted([
      d
      for d in os.listdir(dataset_dir)
      if os.path.isdir(os.path.join(dataset_dir, d))
  ])
  if not folders:
    raise ValueError(f"Koi style folder nahi mila: {dataset_dir}")

  for idx, folder in enumerate(folders):
    class_names.append(folder)
    folder_path = os.path.join(dataset_dir, folder)
    files = [
        f for f in os.listdir(folder_path) if f.lower().endswith(valid_exts)
    ]
    print(f"Loading '{folder}': {len(files)} images...")

    for fname in files:
      fpath = os.path.join(folder_path, fname)
      try:
        with Image.open(fpath) as img:
          feat = extract_art_features(img)
          X.append(feat)
          y.append(idx)
      except Exception:
        continue

  return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), class_names


if __name__ == "__main__":
  print("=== VisionArt Custom Model Training Start ===")
  X, y, class_names = load_dataset(DATASET_DIR)
  print(f"\nTotal Images Loaded: {len(X)} | Classes: {class_names}")

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=y
  )

  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X_train)
  X_test_scaled = scaler.transform(X_test)

  clf = RandomForestClassifier(
      n_estimators=300, max_depth=25, random_state=42, n_jobs=-1
  )
  clf.fit(X_train_scaled, y_train)

  y_pred = clf.predict(X_test_scaled)
  acc = accuracy_score(y_test, y_pred)
  print(f"\nValidation Accuracy: {acc * 100:.2f}%\n")
  print(classification_report(y_test, y_pred, target_names=class_names))

  # Save trained artifact
  artifact = {
      "mode": "trained_rf_classifier",
      "classifier": clf,
      "scaler": scaler,
      "class_names": class_names,
      "accuracy": round(float(acc), 4),
      "img_size": (160, 160),
  }
  with open(MODEL_OUT, "wb") as f:
    pickle.dump(artifact, f)

  with open(CLASS_NAMES_OUT, "w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=2)

  print(f"Model saved successfully to: {MODEL_OUT}")