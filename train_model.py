import os
import pickle
import numpy as np
from PIL import Image, ImageFilter

DATASET_DIR = r"D:\Dataset"
SAVE_DIR = "models_data"
MODEL_PATH = os.path.join(SAVE_DIR, "visionart_model.pkl")
IMG_SIZE = (128, 128)

os.makedirs(SAVE_DIR, exist_ok=True)


def extract_features(pil_img):
  img = pil_img.convert("RGB").resize(IMG_SIZE)
  arr = np.asarray(img, dtype=np.float32) / 255.0

  # 1. RGB color histogram (8 bins per channel = 24 values)
  hist_feats = []
  for ch in range(3):
    h, _ = np.histogram(arr[:, :, ch], bins=8, range=(0.0, 1.0))
    h = h.astype(np.float32) / (h.sum() or 1.0)
    hist_feats.append(h)
  hist_vec = np.concatenate(hist_feats)

  # 2. Global brightness, contrast, and channel means
  hsv_arr = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
  stats_vec = np.array(
      [
          np.mean(arr[:, :, 0]),
          np.mean(arr[:, :, 1]),
          np.mean(arr[:, :, 2]),
          np.std(arr),
          np.mean(hsv_arr[:, :, 1]),
          np.mean(hsv_arr[:, :, 2]),
      ],
      dtype=np.float32,
  )

  # 3. Edge / brush-detail map (8x8 grid = 64 values)
  edges = img.convert("L").filter(ImageFilter.FIND_EDGES).resize((8, 8))
  edge_vec = (np.asarray(edges, dtype=np.float32).flatten() / 255.0) * 0.5

  feat = np.concatenate([hist_vec, stats_vec, edge_vec])
  norm = np.linalg.norm(feat) or 1.0
  return feat / norm


class_prototypes = {}
class_counts = {}

print("Features nikaal kar model train ho raha hai, thora intezar karein...")

for folder_name in sorted(os.listdir(DATASET_DIR)):
  folder_path = os.path.join(DATASET_DIR, folder_name)
  if not os.path.isdir(folder_path):
    continue

  total_vec = None
  count = 0

  for file_name in os.listdir(folder_path):
    if file_name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
      img_path = os.path.join(folder_path, file_name)
      try:
        img = Image.open(img_path)
        vec = extract_features(img)
        if total_vec is None:
          total_vec = np.zeros_like(vec, dtype=np.float32)
        total_vec += vec
        count += 1
      except Exception:
        pass

  if count > 0:
    proto = total_vec / count
    proto = proto / (np.linalg.norm(proto) or 1.0)
    class_prototypes[folder_name] = proto
    class_counts[folder_name] = count
    print(f"Style '{folder_name}': {count} tasveerein process huin.")

with open(MODEL_PATH, "wb") as f:
  pickle.dump(
      {
          "mode": "feature_cosine",
          "prototypes": class_prototypes,
          "counts": class_counts,
          "img_size": IMG_SIZE,
      },
      f,
  )

print(f"Mubarak ho! Naya model save ho gaya: {MODEL_PATH}")