from io import BytesIO
import json
import os
import pickle
import time

from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
import numpy as np
from PIL import Image, ImageFilter, ImageStat

IMG_SIZE = (160, 160)

DEFAULT_CLASSES = [
    "Abstract_Expressionism",
    "Baroque",
    "cubism",
    "impressionism",
    "pop_art",
    "realism",
]

STYLE_DESCRIPTIONS = {
    "Abstract_Expressionism": (
        "Characterized by spontaneous, gestural brushwork, emotional intensity, "
        "and non-representational forms emphasizing color fields and dynamic movement."
    ),
    "Baroque": (
        "Known for dramatic chiaroscuro lighting, rich deep tones, dynamic "
        "composition, and heightened emotional realism."
    ),
    "cubism": (
        "Breaks subjects into geometric planes and fragmented perspectives, "
        "showing multiple viewpoints simultaneously with structured edges."
    ),
    "impressionism": (
        "Captures fleeting light and atmosphere using visible, loose brushstrokes, "
        "vibrant unblended colors, and soft tonal transitions."
    ),
    "pop_art": (
        "Features bold flat color blocks, sharp graphic contours, high saturation, "
        "and visual motifs inspired by commercial and popular culture."
    ),
    "realism": (
        "Focuses on accurate, unembellished representation of everyday subjects "
        "with natural lighting, balanced proportions, and fine tonal detail."
    ),
}


def _clamp_pct(value):
  try:
    num = float(value)
  except (TypeError, ValueError):
    return 0.0
  if 100.0 < num <= 10000.0:
    num = num / 100.0
  return round(max(0.0, min(100.0, num)), 2)


def _aesthetic_label(score):
  if score >= 8.0:
    return "Harmonious"
  if score >= 6.5:
    return "Balanced"
  if score >= 5.0:
    return "Moderate"
  return "Experimental"


def _cors_json_response(payload, status=200):
  resp = JsonResponse(payload, status=status)
  resp["Access-Control-Allow-Origin"] = "*"
  resp["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
  resp["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
  return resp


def _cors_preflight_response():
  resp = HttpResponse(status=204)
  resp["Access-Control-Allow-Origin"] = "*"
  resp["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
  resp["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
  return resp


def _candidate_model_dirs():
  current_dir = os.path.dirname(os.path.abspath(__file__))
  backend_root = os.path.dirname(current_dir)
  project_root = os.path.dirname(backend_root)
  return [
      os.path.join(project_root, "models_data"),
      os.path.join(backend_root, "models_data"),
      os.path.join(current_dir, "models_data"),
  ]


def _load_model_and_classes():
  model_data = None
  class_names = list(DEFAULT_CLASSES)

  for folder in _candidate_model_dirs():
    classes_path = os.path.join(folder, "class_names.json")
    if os.path.exists(classes_path):
      try:
        with open(classes_path, "r", encoding="utf-8") as f:
          loaded_classes = json.load(f)
          if isinstance(loaded_classes, list) and loaded_classes:
            class_names = [str(c) for c in loaded_classes]
      except Exception:
        pass

    model_path = os.path.join(folder, "visionart_model.pkl")
    if os.path.exists(model_path):
      try:
        with open(model_path, "rb") as f:
          model_data = pickle.load(f)
        if isinstance(model_data, dict) and model_data.get("class_names"):
          class_names = [str(c) for c in model_data["class_names"]]
        break
      except Exception:
        model_data = None

  return model_data, class_names


def extract_art_features(pil_img, img_size=IMG_SIZE):
  img = pil_img.convert("RGB").resize(img_size)
  arr = np.asarray(img, dtype=np.float32) / 255.0

  rgb_hist = []
  for ch in range(3):
    h, _ = np.histogram(arr[:, :, ch], bins=16, range=(0.0, 1.0))
    rgb_hist.append(h.astype(np.float32) / (h.sum() or 1.0))
  rgb_vec = np.concatenate(rgb_hist)

  hsv_arr = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
  hsv_hist = []
  for ch in range(3):
    h, _ = np.histogram(hsv_arr[:, :, ch], bins=16, range=(0.0, 1.0))
    hsv_hist.append(h.astype(np.float32) / (h.sum() or 1.0))
  hsv_vec = np.concatenate(hsv_hist)

  gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
  gx = np.abs(np.diff(gray, axis=1))
  gy = np.abs(np.diff(gray, axis=0))
  gray_pil = img.convert("L").filter(ImageFilter.FIND_EDGES)
  lap = np.asarray(gray_pil, dtype=np.float32) / 255.0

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
          np.std(hsv_arr[:, :, 2]),
          float(np.mean(gx)),
          float(np.mean(gy)),
          float(np.std(lap)),
      ],
      dtype=np.float32,
  )

  edge_vec = (
      np.asarray(gray_pil.resize((8, 8)), dtype=np.float32).flatten() / 255.0
  )
  grid_4x4 = np.asarray(img.resize((4, 4)), dtype=np.float32).flatten() / 255.0
  sat_grid = (
      np.asarray(img.convert("HSV").resize((4, 4)), dtype=np.float32)[:, :, 1]
      / 255.0
  ).flatten()

  return np.concatenate(
      [rgb_vec, hsv_vec, stats_vec, edge_vec, grid_4x4, sat_grid]
  )


def _rgb_to_hex(rgb):
  r, g, b = [max(0, min(255, int(round(v)))) for v in rgb]
  return f"#{r:02X}{g:02X}{b:02X}"


def extract_dominant_colors(pil_img, num_colors=5):
  small = pil_img.convert("RGB").resize((120, 120))
  quantized = small.quantize(colors=num_colors, method=Image.Quantize.MEDIANCUT)
  palette = quantized.getpalette() or []
  counts = quantized.getcolors(maxcolors=120 * 120) or []
  total = sum(c for c, _ in counts) or 1

  colors = []
  for count, idx in sorted(counts, key=lambda x: x[0], reverse=True)[
      :num_colors
  ]:
    base = idx * 3
    rgb = palette[base : base + 3]
    if len(rgb) == 3:
      pct = _clamp_pct((count / total) * 100.0)
      colors.append({
          "hex": _rgb_to_hex(rgb),
          "rgb": [int(rgb[0]), int(rgb[1]), int(rgb[2])],
          "percentage": pct,
      })
  return colors


def classify_color_harmony(colors):
  if not colors:
    return "Balanced Palette"
  hues = []
  for c in colors:
    r, g, b = [v / 255.0 for v in c["rgb"]]
    mx, mn = max(r, g, b), min(r, g, b)
    df = mx - mn
    if df < 0.08:
      continue
    if mx == r:
      h = (60 * ((g - b) / df) + 360) % 360
    elif mx == g:
      h = (60 * ((b - r) / df) + 120) % 360
    else:
      h = (60 * ((r - g) / df) + 240) % 360
    hues.append(h)

  if len(hues) < 2:
    return "Monochromatic / Neutral"
  spread = max(hues) - min(hues)
  if spread <= 55:
    return "Analogous Harmony"
  if 145 <= spread <= 215:
    return "Complementary Contrast"
  return "Triadic / Polychromatic"


def compute_aesthetic_score(pil_img):
  rgb = pil_img.convert("RGB").resize((200, 200))
  hsv = rgb.convert("HSV")
  stat_rgb = ImageStat.Stat(rgb)
  stat_hsv = ImageStat.Stat(hsv)

  brightness = stat_hsv.mean[2] / 255.0
  saturation = stat_hsv.mean[1] / 255.0
  contrast = sum(stat_rgb.stddev) / (3.0 * 128.0)

  edges = (
      np.asarray(
          rgb.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32
      )
      / 255.0
  )
  edge_balance = max(0.2, min(1.0, 1.0 - abs(float(np.mean(edges)) - 0.18) * 2.5))
  brightness_score = max(0.25, min(1.0, 1.0 - abs(brightness - 0.52) * 1.4))
  saturation_score = max(0.3, min(1.0, 1.0 - abs(saturation - 0.45) * 1.1))
  contrast_score = max(0.3, min(1.0, contrast * 1.35))

  raw_score = (
      0.30 * contrast_score
      + 0.25 * edge_balance
      + 0.25 * brightness_score
      + 0.20 * saturation_score
  ) * 10.0

  score_10 = round(max(1.0, min(10.0, raw_score)), 2)
  return {
      "aesthetic_score": score_10,
      "score_out_of_10": score_10,
      "metrics": {
          "brightness": round(brightness * 100.0, 1),
          "saturation": round(saturation * 100.0, 1),
          "contrast": round(min(100.0, contrast * 100.0), 1),
      },
  }


def generate_ai_critique(style, confidence, aesthetic_score, harmony, metrics):
  b = metrics["brightness"]
  s = metrics["saturation"]
  c = metrics["contrast"]

  tone_note = (
      "strong visual contrast and well-defined structural edges"
      if c >= 45
      else "soft tonal transitions and subtle surface contrast"
  )
  color_note = (
      "vibrant chromatic saturation"
      if s >= 45
      else "restrained, muted pigment balance"
  )
  light_note = (
      "balanced mid-tone illumination"
      if 35 <= b <= 72
      else ("high-key luminance" if b > 72 else "dramatic low-key lighting")
  )
  return (
      f"This artwork aligns closely with {style} ({confidence:.1f}% model confidence), "
      f"exhibiting {tone_note} alongside {color_note}. "
      f"The composition follows a {harmony.lower()} scheme with {light_note}, "
      f"earning an overall aesthetic rating of {aesthetic_score}/10."
  )


def _legacy_heuristic_style(pil_img, class_names, aesthetic_metrics):
  sat = aesthetic_metrics["saturation"]
  contrast = aesthetic_metrics["contrast"]
  brightness = aesthetic_metrics["brightness"]

  raw_weights = {
      "pop_art": 0.45 if (sat >= 55 and contrast >= 42) else 0.12,
      "Baroque": 0.45 if (brightness <= 42 and contrast >= 38) else 0.14,
      "impressionism": 0.42 if (35 <= sat <= 68 and 25 <= contrast <= 55) else 0.16,
      "cubism": 0.36 if contrast >= 45 else 0.15,
      "realism": 0.38 if (25 <= sat <= 55 and 35 <= brightness <= 72) else 0.16,
      "Abstract_Expressionism": 0.34 if sat >= 40 else 0.15,
  }
  classes = class_names or DEFAULT_CLASSES
  vals = np.array([raw_weights.get(c, 0.15) for c in classes], dtype=np.float32)
  probs = vals / (np.sum(vals) or 1.0)
  best_idx = int(np.argmax(probs))
  scores = {str(classes[i]): _clamp_pct(probs[i] * 100.0) for i in range(len(classes))}
  return {
      "predicted_style": str(classes[best_idx]),
      "confidence": _clamp_pct(probs[best_idx] * 100.0),
      "scores": scores,
      "model_mode": "legacy_heuristic_fallback",
      "validation_accuracy": None,
  }


def predict_style(pil_img, model_data, class_names, aesthetic_metrics):
  if isinstance(model_data, dict):
    mode = model_data.get("mode")

    if mode == "trained_rf_classifier" and model_data.get("classifier") is not None:
      clf = model_data["classifier"]
      scaler = model_data.get("scaler")
      classes = model_data.get("class_names") or class_names
      img_size = tuple(model_data.get("img_size") or IMG_SIZE)

      feat = extract_art_features(pil_img, img_size=img_size).reshape(1, -1)
      if scaler is not None:
        feat = scaler.transform(feat)

      if hasattr(clf, "predict_proba"):
        probs = np.asarray(clf.predict_proba(feat)[0], dtype=np.float32)
        if np.max(probs) > 1.0:
          probs = probs / (np.sum(probs) or 1.0)
      else:
        pred_idx = int(clf.predict(feat)[0])
        probs = np.zeros(len(classes), dtype=np.float32)
        probs[pred_idx] = 1.0

      best_idx = int(np.argmax(probs))
      conf_pct = _clamp_pct(float(probs[best_idx]) * 100.0)
      scores = {
          str(classes[i]): _clamp_pct(float(probs[i]) * 100.0)
          for i in range(min(len(classes), len(probs)))
      }
      val_acc = model_data.get("accuracy")
      return {
          "predicted_style": str(classes[best_idx]),
          "confidence": conf_pct,
          "scores": scores,
          "model_mode": mode,
          "validation_accuracy": _clamp_pct(float(val_acc) * 100.0) if val_acc is not None else None,
      }

    prototypes = model_data.get("prototypes")
    if isinstance(prototypes, dict) and prototypes:
      img_size = tuple(model_data.get("img_size") or IMG_SIZE)
      feat = extract_art_features(pil_img, img_size=img_size)
      feat_unit = feat / (np.linalg.norm(feat) or 1.0)

      raw_sims = {}
      for style_name, proto in prototypes.items():
        p_arr = np.asarray(proto, dtype=np.float32)
        if p_arr.shape == feat.shape:
          raw_sims[str(style_name)] = float(
              np.dot(feat_unit, p_arr / (np.linalg.norm(p_arr) or 1.0))
          )

      if raw_sims:
        vals = np.array(list(raw_sims.values()), dtype=np.float32)
        exp_vals = np.exp((vals - np.max(vals)) * 12.0)
        probs = exp_vals / (np.sum(exp_vals) or 1.0)
        keys = list(raw_sims.keys())
        best_idx = int(np.argmax(probs))
        return {
            "predicted_style": keys[best_idx],
            "confidence": _clamp_pct(float(probs[best_idx]) * 100.0),
            "scores": {
                keys[i]: _clamp_pct(float(probs[i]) * 100.0)
                for i in range(len(keys))
            },
            "model_mode": mode or "prototype_similarity",
            "validation_accuracy": None,
        }

  return _legacy_heuristic_style(pil_img, class_names, aesthetic_metrics)


@csrf_exempt
def health_check(request):
  if request.method == "OPTIONS":
    return _cors_preflight_response()
  model_data, class_names = _load_model_and_classes()
  return _cors_json_response({
      "status": "ok",
      "online": True,
      "model_loaded": model_data is not None,
      "model_mode": model_data.get("mode") if isinstance(model_data, dict) else "legacy_heuristic_fallback",
      "classes": class_names,
  })


@csrf_exempt
def analyze_artwork(request):
  start_time = time.perf_counter()
  if request.method == "OPTIONS":
    return _cors_preflight_response()
  if request.method != "POST":
    return _cors_json_response(
        {"error": "Only POST requests are allowed."}, status=405
    )

  uploaded_file = (
      request.FILES.get("image")
      or request.FILES.get("file")
      or request.FILES.get("artwork")
  )
  if not uploaded_file:
    return _cors_json_response(
        {"error": "No image file provided. Send file under key 'image'."},
        status=400,
    )

  try:
    pil_img = Image.open(BytesIO(uploaded_file.read())).convert("RGB")
  except Exception as exc:
    return _cors_json_response(
        {"error": f"Invalid image file: {exc}"}, status=400
    )

  model_data, class_names = _load_model_and_classes()
  palette = extract_dominant_colors(pil_img, num_colors=5)
  harmony = classify_color_harmony(palette)
  aesthetic = compute_aesthetic_score(pil_img)
  style_result = predict_style(pil_img, model_data, class_names, aesthetic["metrics"])

  pred_style = style_result["predicted_style"]
  conf = _clamp_pct(style_result["confidence"])
  desc = STYLE_DESCRIPTIONS.get(
      pred_style,
      f"Distinctive visual composition and brushwork associated with {pred_style}.",
  )
  critique = generate_ai_critique(
      pred_style, conf, aesthetic["aesthetic_score"], harmony, aesthetic["metrics"]
  )
  label = _aesthetic_label(aesthetic["aesthetic_score"])
  elapsed = round(time.perf_counter() - start_time, 2)

  return _cors_json_response({
      "is_painting": True,
      "style": pred_style,
      "predicted_style": pred_style,
      "confidence": conf,
      "style_confidence": conf,
      "confidence_score": conf,
      "style_description": desc,
      "description": desc,
      "scores": style_result["scores"],
      "style_probabilities": style_result["scores"],
      "all_predictions": [
          {"style": k, "confidence": v}
          for k, v in sorted(
              style_result["scores"].items(), key=lambda x: x[1], reverse=True
          )
      ],
      "model_mode": style_result["model_mode"],
      "validation_accuracy": style_result["validation_accuracy"],
      "dominant_colors": palette,
      "color_palette": palette,
      "color_harmony": harmony,
      "color_mood": harmony,
      "aesthetic_score": aesthetic["aesthetic_score"],
      "aesthetic_label": label,
      "aesthetic_breakdown": aesthetic["metrics"],
      "feedback_text": critique,
      "ai_critique": critique,
      "critique": critique,
      "feedback": critique,
      "aesthetic_feedback": critique,
      "processing_time": elapsed,
  })