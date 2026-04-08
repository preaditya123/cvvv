"""
data_utils.py — Dataset loading for Sci-ImageMiner competition.
Key improvements:
- Summarization text leads the prompt (often explicitly names chart type)
- get_class_weights() for WeightedRandomSampler to fix class imbalance
- normalize_prediction uses summarization keyword boost as fallback
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

import config


# ─────────────────────────────────────────────────────────────────────────────
# Image path resolution + bbox crop
# ─────────────────────────────────────────────────────────────────────────────

def _sample_id_to_image_path(sample_id: str, split: str) -> Optional[Path]:
    parts    = Path(sample_id).parts
    fig_stem = parts[-1]
    dir_rel  = Path(*parts[:-1])
    img_dir  = Path(config.DATASET_ROOT) / split / dir_rel / "images"
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        p = img_dir / f"{fig_stem}{ext}"
        if p.exists():
            return p
    return None


def _crop_subfigure(img: Image.Image, bbox: Dict) -> Image.Image:
    x, y, w, h = bbox["x"], bbox["y"], bbox["width"], bbox["height"]
    x1 = max(0, x);           y1 = max(0, y)
    x2 = min(img.width, x+w); y2 = min(img.height, y+h)
    if x2 <= x1 or y2 <= y1:
        return img
    return img.crop((x1, y1, x2, y2))


# ─────────────────────────────────────────────────────────────────────────────
# Annotation loading
# ─────────────────────────────────────────────────────────────────────────────

def load_annotations(split: str) -> List[Dict]:
    split_dir  = Path(config.DATASET_ROOT) / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    json_files = sorted(split_dir.rglob("images/*.json"))
    json_files = [p for p in json_files
                  if "vscode" not in str(p).lower()
                  and p.name.lower() != "settings.json"]

    print(f"[data] Found {len(json_files)} figure JSONs in '{split}' split.")
    annotations, errors = [], 0
    for jf in json_files:
        try:
            with open(jf, encoding="utf-8") as f:
                data = json.load(f)
            sid = data.get("sample_id", "")
            if not sid:
                continue
            annotations.append({
                "sample_id":      sid,
                "classification": data.get("classification", {}),
                "bbox":           data.get("bbox", {}),
                "summarization":  data.get("summarization", {}),
            })
        except Exception as e:
            errors += 1
    if errors:
        print(f"  [warn] {errors} JSONs failed to parse.")
    print(f"[data] Loaded {len(annotations)} annotations from '{split}'.")
    return annotations


# ─────────────────────────────────────────────────────────────────────────────
# Class name utilities
# ─────────────────────────────────────────────────────────────────────────────

def collect_class_names(annotations: List[Dict]) -> List[str]:
    classes = set()
    for ann in annotations:
        for cls in ann.get("classification", {}).values():
            if cls and isinstance(cls, str):
                normalised = " ".join(cls.strip().lower().split())
                classes.add(normalised)
    return sorted(classes)


def save_class_names(class_names: List[str], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"[data] Saved {len(class_names)} class names → {path}")


def load_class_names(path: str) -> List[str]:
    with open(path) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch Dataset
# ─────────────────────────────────────────────────────────────────────────────

class SciImageMinerDataset(Dataset):
    def __init__(self, split: str, class_names: List[str],
                 annotations: Optional[List[Dict]] = None):
        self.split       = split
        self.class_names = class_names
        self.samples: List[Dict] = []

        anns = annotations if annotations is not None else load_annotations(split)
        missing = 0
        for ann in tqdm(anns, desc=f"  Building {split} dataset"):
            sid            = ann["sample_id"]
            classification = ann.get("classification", {})
            bboxes         = ann.get("bbox", {})
            summarization  = ann.get("summarization", {})

            img_path = _sample_id_to_image_path(sid, split)
            if img_path is None:
                missing += 1
                continue

            if classification:
                for label, target_cls in classification.items():
                    if not target_cls:
                        continue   # skip empty-value labels (test set)
                    self.samples.append({
                        "sample_id":    sid,
                        "label":        label,
                        "img_path":     str(img_path),
                        "bbox":         bboxes.get(label),
                        "summarization": (summarization.get(label) or ""),
                        "target_class": " ".join(target_cls.strip().lower().split()),
                    })
            else:
                labels = list(bboxes.keys()) if bboxes else ["whole"]
                for label in labels:
                    self.samples.append({
                        "sample_id":    sid,
                        "label":        label,
                        "img_path":     str(img_path),
                        "bbox":         bboxes.get(label),
                        "summarization": (summarization.get(label) or ""),
                        "target_class": "",
                    })

        print(f"[dataset] {split}: {len(self.samples)} samples "
              f"| {missing} figures skipped (image not found)")

    def get_class_weights(self) -> List[float]:
        """Per-sample weights for WeightedRandomSampler (inverse class frequency)."""
        from collections import Counter
        counts = Counter(s["target_class"] for s in self.samples if s["target_class"])
        total  = sum(counts.values())
        n_cls  = len(counts)
        weights = []
        for s in self.samples:
            cls = s["target_class"]
            w   = total / (n_cls * counts[cls]) if cls and counts[cls] > 0 else 1.0
            weights.append(w)
        return weights

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        s = self.samples[idx]
        try:
            img = Image.open(s["img_path"]).convert("RGB")
            if s["bbox"] is not None:
                img = _crop_subfigure(img, s["bbox"])
        except Exception as e:
            print(f"[warn] {s['img_path']}: {e}")
            img = Image.new("RGB", (224, 224), (255, 255, 255))
        return {
            "sample_id":    s["sample_id"],
            "label":        s["label"],
            "image":        img,
            "summarization": s["summarization"],
            "target_class": s["target_class"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Prompt building — summarization leads the prompt
# ─────────────────────────────────────────────────────────────────────────────

def build_prompt(label: str, summarization: str, class_names: List[str]) -> str:
    class_list = "\n".join(f"- {c}" for c in class_names)
    summ_str   = summarization.strip()[:800] if summarization.strip() \
                 else "No description available."
    return config.CLASSIFY_PROMPT_TEMPLATE.format(
        label=label,
        summarization=summ_str,
        class_list=class_list,
    )


def build_messages(image: Image.Image, label: str, summarization: str,
                   class_names: List[str]) -> List[Dict]:
    return [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text",  "text": build_prompt(label, summarization, class_names)},
        ],
    }]


# ─────────────────────────────────────────────────────────────────────────────
# Prediction normalisation + summarization keyword boost
# ─────────────────────────────────────────────────────────────────────────────

def normalize_prediction(raw: str, class_names: List[str],
                         summarization: str = "") -> str:
    cleaned = raw.strip().lstrip("- ").strip().lower()

    # 1. Exact match
    for c in class_names:
        if c.lower() == cleaned:
            return c
    # 2. Class name contained in output
    for c in class_names:
        if c.lower() in cleaned:
            return c
    # 3. Output contained in class name
    for c in class_names:
        if len(cleaned) > 4 and cleaned in c.lower():
            return c

    # 4. Summarization keyword fallback — scan description for class keywords
    if config.USE_SUMMARIZATION_BOOST and summarization:
        summ_lower = summarization.lower()
        best_cls, best_score = None, 0
        for c in class_names:
            words = [w for w in c.split() if len(w) > 3]
            score = sum(1 for w in words if w in summ_lower)
            if score > best_score:
                best_score, best_cls = score, c
        if best_cls and best_score >= 1:
            return best_cls

    print(f"[warn] normalize_prediction: '{raw}' unmatched → keeping as-is")
    return cleaned