"""
predict.py — Inference + submission generation for Sci-ImageMiner.

Usage:
    python predict.py                          # test  → submissions/submission.zip ✅
    python predict.py --split dev              # dev accuracy only, does NOT overwrite zip
    python predict.py --checkpoint ./output/qwen2vl_lora/best
"""

import argparse
import json
import os
import zipfile
from collections import defaultdict
from typing import Dict, List

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import PeftModel

import config
from data_utils import (
    _crop_subfigure,
    _sample_id_to_image_path,
    build_messages,
    load_annotations,
    load_class_names,
    normalize_prediction,
)


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_model(checkpoint_dir: str):
    print(f"[predict] Loading: {checkpoint_dir}")
    attn_impl = "flash_attention_2" if config.USE_FLASH_ATTN else "eager"
    base = Qwen2VLForConditionalGeneration.from_pretrained(
        config.MODEL_NAME, torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl, device_map="cuda",
    )
    model = PeftModel.from_pretrained(base, checkpoint_dir)
    model = model.merge_and_unload()
    model.eval()
    processor = AutoProcessor.from_pretrained(
        checkpoint_dir, min_pixels=config.MIN_PIXELS, max_pixels=config.MAX_PIXELS)
    print("[predict] Model loaded and LoRA merged.")
    return model, processor


# ─────────────────────────────────────────────────────────────────────────────
# Batched inference
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_batch(model, processor, images, labels, summs, class_names) -> List[str]:
    texts = []
    for img, lbl, summ in zip(images, labels, summs):
        msgs = build_messages(img, lbl, summ, class_names)
        texts.append(processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True))

    inputs = processor(
        text=texts, images=images,
        return_tensors="pt", padding=True,
        truncation=True, max_length=config.MAX_SEQ_LEN,
    ).to("cuda")

    with torch.autocast("cuda", dtype=torch.bfloat16):
        generated = model.generate(
            **inputs,
            max_new_tokens=config.MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[1]
    raw_preds  = processor.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)
    # Pass summarization to normalize_prediction for keyword boost
    return [normalize_prediction(p, class_names, summ)
            for p, summ in zip(raw_preds, summs)]


# ─────────────────────────────────────────────────────────────────────────────
# Inference loop
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(model, processor, split: str, class_names: List[str]) -> List[Dict]:
    anns    = load_annotations(split)
    results: Dict[str, Dict[str, str]] = defaultdict(dict)

    tasks = []
    for ann in anns:
        sid            = ann["sample_id"]
        bboxes         = ann.get("bbox", {})
        summarization  = ann.get("summarization", {})
        classification = ann.get("classification", {})
        img_path       = _sample_id_to_image_path(sid, split)
        if img_path is None:
            print(f"[warn] Image not found: {sid}")
            continue

        labels = list(classification.keys()) if classification \
                 else (list(bboxes.keys()) if bboxes else ["whole"])

        for label in labels:
            tasks.append({
                "sample_id": sid,
                "label":     label,
                "img_path":  str(img_path),
                "bbox":      bboxes.get(label),
                "summ":      (summarization.get(label) or ""),
            })

    print(f"[predict] {len(tasks)} sub-figure tasks in '{split}' split.")
    bs = config.INFERENCE_BATCH_SIZE

    for i in tqdm(range(0, len(tasks), bs), desc=f"[predict/{split}]"):
        batch  = tasks[i:i+bs]
        images, labels, summs, sids = [], [], [], []
        for t in batch:
            try:
                img = Image.open(t["img_path"]).convert("RGB")
                if t["bbox"] is not None:
                    img = _crop_subfigure(img, t["bbox"])
            except Exception as e:
                img = Image.new("RGB", (224, 224), (255, 255, 255))
            images.append(img); labels.append(t["label"])
            summs.append(t["summ"]); sids.append(t["sample_id"])

        preds = predict_batch(model, processor, images, labels, summs, class_names)
        for sid, lbl, pred in zip(sids, labels, preds):
            results[sid][lbl] = pred

    submission, seen = [], set()
    for ann in anns:
        sid = ann["sample_id"]
        if sid not in seen:
            seen.add(sid)
            submission.append({"sample_id": sid, "classification": results.get(sid, {})})
    return submission


# ─────────────────────────────────────────────────────────────────────────────
# Save test submission (ONLY for test split)
# ─────────────────────────────────────────────────────────────────────────────

def save_submission(predictions: List[Dict]):
    os.makedirs(config.SUBMISSION_DIR, exist_ok=True)
    json_path = os.path.join(config.SUBMISSION_DIR, "prediction_data.json")
    zip_path  = os.path.join(config.SUBMISSION_DIR, "submission.zip")
    with open(json_path, "w") as f:
        json.dump(predictions, f, indent=2)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(json_path, arcname="prediction_data.json")
    print(f"[predict] {len(predictions)} predictions → {zip_path}")
    print("✅ Upload  submissions/submission.zip  to CodaBench!")


# ─────────────────────────────────────────────────────────────────────────────
# Dev evaluation — NEVER writes submission.zip
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_on_dev(model, processor, class_names: List[str]):
    print("\n[eval] Dev evaluation (submission.zip will NOT be touched)…")
    predictions = run_inference(model, processor, config.DEV_SPLIT, class_names)

    anns   = load_annotations(config.DEV_SPLIT)
    gt_map = {a["sample_id"]: a.get("classification", {}) for a in anns}
    correct, total, examples = 0, 0, []

    for pred in predictions:
        sid      = pred["sample_id"]
        pred_cls = pred["classification"]
        gt_cls   = gt_map.get(sid, {})
        for lbl, pred_val in pred_cls.items():
            gt_val = (gt_cls.get(lbl) or "").strip().lower()
            if gt_val:
                total += 1
                if pred_val.lower() == gt_val:
                    correct += 1
                elif len(examples) < 8:
                    examples.append((sid, lbl, pred_val, gt_val))

    acc = correct / total if total > 0 else 0.0
    print(f"\n[eval] Dev accuracy: {correct}/{total} = {acc:.4f} ({acc*100:.2f}%)")
    if examples:
        print("[eval] Sample errors:")
        for sid, lbl, p, g in examples:
            print(f"  [{lbl}] predicted='{p}'  gt='{g}'")

    os.makedirs(config.SUBMISSION_DIR, exist_ok=True)
    with open(os.path.join(config.SUBMISSION_DIR, "dev_predictions.json"), "w") as f:
        json.dump(predictions, f, indent=2)
    print("[eval] Saved to submissions/dev_predictions.json  (submission.zip unchanged)")
    return acc


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.path.join(config.OUTPUT_DIR, "best"))
    parser.add_argument("--split", default=config.TEST_SPLIT,
                        choices=[config.TEST_SPLIT, config.DEV_SPLIT])
    args = parser.parse_args()

    class_names = load_class_names(os.path.join(config.OUTPUT_DIR, "class_names.json"))
    print(f"[predict] {len(class_names)} classes loaded.")
    model, processor = load_model(args.checkpoint)

    if args.split == config.TEST_SPLIT:
        predictions = run_inference(model, processor, config.TEST_SPLIT, class_names)
        save_submission(predictions)
    else:
        evaluate_on_dev(model, processor, class_names)


if __name__ == "__main__":
    main()