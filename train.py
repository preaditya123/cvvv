"""
train.py — Fine-tune Qwen2-VL-7B with LoRA for Sci-ImageMiner.

Key improvements over v1:
  1. WeightedRandomSampler  → fixes class imbalance (molecular structure: 388 vs area chart: 1)
  2. Label smoothing 0.1    → stops model from over-committing to majority classes
  3. Fixed evaluation       → greedy decode against GT class name (was broken in v1)
  4. 15 epochs              → 3x the training of v1 within 2.5h budget
  5. Higher LoRA rank 128   → more capacity for 36-class classification
  6. Summarization-first prompt → model sees "The line chart shows..." before classifying
"""

import json
import os
import random
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, TaskType, get_peft_model

import config
from data_utils import (
    SciImageMinerDataset,
    build_messages,
    collect_class_names,
    load_annotations,
    normalize_prediction,
    save_class_names,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────
# Collator — builds input_ids + labels (prompt masked with -100)
# ─────────────────────────────────────────────────────────────────────────────

class ClassificationCollator:
    def __init__(self, processor, class_names: List[str], max_seq_len: int):
        self.processor   = processor
        self.class_names = class_names
        self.max_seq_len = max_seq_len

    def __call__(self, batch: List[Dict]) -> Dict:
        all_texts_full   = []   # prompt + answer (for training)
        all_texts_prompt = []   # prompt only (to find split point)
        all_images       = []

        for s in batch:
            image   = s["image"]
            label   = s["label"]
            summ    = s["summarization"]
            target  = s["target_class"]

            msgs_full = build_messages(image, label, summ, self.class_names)
            msgs_full.append({
                "role": "assistant",
                "content": [{"type": "text", "text": target}]
            })

            msgs_prompt = build_messages(image, label, summ, self.class_names)

            text_full   = self.processor.apply_chat_template(
                msgs_full,   tokenize=False, add_generation_prompt=False)
            text_prompt = self.processor.apply_chat_template(
                msgs_prompt, tokenize=False, add_generation_prompt=True)

            all_texts_full.append(text_full)
            all_texts_prompt.append(text_prompt)
            all_images.append([image])

        # Tokenize full conversations
        inputs = self.processor(
            text=all_texts_full,
            images=[im for sublist in all_images for im in sublist],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
        )

        # Tokenize prompt-only to find answer start position
        prompt_inputs = self.processor(
            text=all_texts_prompt,
            images=[im for sublist in all_images for im in sublist],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
        )

        # Build labels: -100 everywhere except answer tokens
        labels = inputs["input_ids"].clone()
        for i in range(len(batch)):
            prompt_len = int(prompt_inputs["attention_mask"][i].sum().item())
            labels[i, :prompt_len] = -100

        # Mask padding
        labels[inputs["attention_mask"] == 0] = -100

        return {
            "input_ids":      inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "pixel_values":   inputs.get("pixel_values"),
            "image_grid_thw": inputs.get("image_grid_thw"),
            "mm_token_type_ids": inputs.get("mm_token_type_ids"),
            "labels":         labels,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Model setup
# ─────────────────────────────────────────────────────────────────────────────

def load_base_model_and_processor():
    print(f"[train] Loading base model: {config.MODEL_NAME}")
    attn_impl = "flash_attention_2" if config.USE_FLASH_ATTN else "eager"
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        config.MODEL_NAME,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map="cuda",
    )
    processor = AutoProcessor.from_pretrained(
        config.MODEL_NAME,
        min_pixels=config.MIN_PIXELS,
        max_pixels=config.MAX_PIXELS,
    )
    print(f"[train] Loaded. Params: {sum(p.numel() for p in model.parameters())/1e9:.2f}B")
    return model, processor


def apply_lora(model):
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.LORA_RANK,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        bias="none",
        inference_mode=False,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Label-smoothed cross-entropy loss
# ─────────────────────────────────────────────────────────────────────────────

def label_smoothed_loss(logits: torch.Tensor, labels: torch.Tensor,
                        smoothing: float = 0.1) -> torch.Tensor:
    """
    Apply label smoothing to cross-entropy loss.
    Moves (smoothing) probability mass uniformly to all classes.
    """
    vocab_size  = logits.size(-1)
    # Shift: logits predict the NEXT token
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    # Flatten
    flat_logits = shift_logits.view(-1, vocab_size)
    flat_labels = shift_labels.view(-1)

    # Standard CE loss (ignores -100)
    ce_loss = F.cross_entropy(flat_logits, flat_labels,
                              ignore_index=-100, reduction="mean")

    if smoothing == 0.0:
        return ce_loss

    # Smooth loss: uniform over all vocab tokens
    mask = flat_labels != -100
    if mask.sum() == 0:
        return ce_loss

    log_probs   = F.log_softmax(flat_logits[mask], dim=-1)
    smooth_loss = -log_probs.mean()   # uniform distribution

    return (1 - smoothing) * ce_loss + smoothing * smooth_loss


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train():
    set_seed(config.SEED)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # ── 1. Data ────────────────────────────────────────────────────────────────
    train_anns  = load_annotations(config.TRAIN_SPLIT)
    dev_anns    = load_annotations(config.DEV_SPLIT)
    class_names = collect_class_names(train_anns)
    if not class_names:
        raise RuntimeError("No class names found. Check DATASET_ROOT.")
    print(f"[train] {len(class_names)} classes: {class_names}")
    save_class_names(class_names, os.path.join(config.OUTPUT_DIR, "class_names.json"))

    train_ds = SciImageMinerDataset(config.TRAIN_SPLIT, class_names, train_anns)
    dev_ds   = SciImageMinerDataset(config.DEV_SPLIT,   class_names, dev_anns)

    # ── 2. Weighted sampler to fix class imbalance ─────────────────────────────
    if config.USE_WEIGHTED_SAMPLING:
        weights  = train_ds.get_class_weights()
        sampler  = WeightedRandomSampler(weights, num_samples=len(weights),
                                         replacement=True)
        shuffle  = False
        print("[train] Using WeightedRandomSampler to balance class distribution.")
    else:
        sampler  = None
        shuffle  = True

    # ── 3. Model ────────────────────────────────────────────────────────────────
    model, processor = load_base_model_and_processor()
    model = apply_lora(model)
    model.train()

    collator = ClassificationCollator(processor, class_names, config.MAX_SEQ_LEN)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.PER_DEVICE_TRAIN_BATCH,
        sampler=sampler,
        shuffle=shuffle,
        num_workers=config.DATALOADER_WORKERS,
        collate_fn=collator,
        pin_memory=True,
        drop_last=True,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=config.INFERENCE_BATCH_SIZE,
        shuffle=False,
        num_workers=config.DATALOADER_WORKERS,
        collate_fn=collator,
        pin_memory=True,
    )

    # ── 4. Optimiser + scheduler ───────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    total_steps  = (len(train_loader) // config.GRADIENT_ACCUMULATION) * config.NUM_TRAIN_EPOCHS
    warmup_steps = int(total_steps * config.WARMUP_RATIO)
    scheduler    = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    print(f"[train] Steps: {total_steps} | Warmup: {warmup_steps} | Epochs: {config.NUM_TRAIN_EPOCHS}")

    # ── 5. Training loop ───────────────────────────────────────────────────────
    global_step  = 0
    best_dev_acc = 0.0
    start_time   = time.time()

    for epoch in range(config.NUM_TRAIN_EPOCHS):
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.NUM_TRAIN_EPOCHS}")
        for step, batch in enumerate(pbar):
            input_ids      = batch["input_ids"].cuda()
            attention_mask = batch["attention_mask"].cuda()
            labels         = batch["labels"].cuda()
            pixel_values   = batch["pixel_values"].cuda() if batch["pixel_values"] is not None else None
            image_grid_thw = batch["image_grid_thw"].cuda() if batch["image_grid_thw"] is not None else None
            mm_token_type_ids = batch["mm_token_type_ids"].cuda() if batch["mm_token_type_ids"] is not None else None

            kwargs = dict(input_ids=input_ids, attention_mask=attention_mask)
            if pixel_values   is not None: kwargs["pixel_values"]   = pixel_values
            if image_grid_thw is not None: kwargs["image_grid_thw"] = image_grid_thw
            if mm_token_type_ids is not None: kwargs["mm_token_type_ids"] = mm_token_type_ids

            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(**kwargs)
                loss = label_smoothed_loss(
                    outputs.logits, labels, smoothing=config.LABEL_SMOOTHING
                ) / config.GRADIENT_ACCUMULATION

            loss.backward()
            epoch_loss += loss.item() * config.GRADIENT_ACCUMULATION

            if (step + 1) % config.GRADIENT_ACCUMULATION == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % config.LOGGING_STEPS == 0:
                    elapsed = (time.time() - start_time) / 60
                    pbar.set_postfix(
                        loss=f"{epoch_loss/(step+1):.4f}",
                        lr=f"{scheduler.get_last_lr()[0]:.2e}",
                        mins=f"{elapsed:.1f}",
                    )

                if global_step % config.SAVE_STEPS == 0:
                    ckpt = os.path.join(config.OUTPUT_DIR, f"step_{global_step}")
                    model.save_pretrained(ckpt)
                    processor.save_pretrained(ckpt)
                    print(f"\n[train] Checkpoint → {ckpt}")

                if global_step % config.EVAL_STEPS == 0:
                    acc = evaluate(model, processor, dev_ds, class_names)
                    print(f"\n[eval] step {global_step} | dev acc: {acc:.4f}")
                    model.train()
                    if acc > best_dev_acc:
                        best_dev_acc = acc
                        model.save_pretrained(os.path.join(config.OUTPUT_DIR, "best"))
                        processor.save_pretrained(os.path.join(config.OUTPUT_DIR, "best"))
                        print(f"[eval] ★ New best ({acc:.4f})")

        # End-of-epoch eval
        acc = evaluate(model, processor, dev_ds, class_names)
        elapsed = (time.time() - start_time) / 60
        print(f"\n[epoch {epoch+1}] dev acc: {acc:.4f} | best: {best_dev_acc:.4f} | {elapsed:.1f} min elapsed")
        model.train()
        if acc > best_dev_acc:
            best_dev_acc = acc
            model.save_pretrained(os.path.join(config.OUTPUT_DIR, "best"))
            processor.save_pretrained(os.path.join(config.OUTPUT_DIR, "best"))
            print(f"[epoch {epoch+1}] ★ New best saved")

    total_mins = (time.time() - start_time) / 60
    print(f"\n[train] Done. {total_mins:.1f} min | Best dev acc: {best_dev_acc:.4f}")

    model.save_pretrained(os.path.join(config.OUTPUT_DIR, "final"))
    processor.save_pretrained(os.path.join(config.OUTPUT_DIR, "final"))


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation — greedy decode, compare to GT class name
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, processor, dev_ds: SciImageMinerDataset,
             class_names: List[str]) -> float:
    """Greedy-decode on dev set, return top-1 accuracy."""
    model.eval()
    correct, total = 0, 0
    bs = config.INFERENCE_BATCH_SIZE

    all_samples = dev_ds.samples
    for i in tqdm(range(0, len(all_samples), bs), desc="[eval]", leave=False):
        batch_s = all_samples[i:i+bs]
        images, labels, summs, gts = [], [], [], []

        for s in batch_s:
            try:
                img = Image.open(s["img_path"]).convert("RGB")
                from data_utils import _crop_subfigure
                if s["bbox"] is not None:
                    img = _crop_subfigure(img, s["bbox"])
            except Exception:
                img = Image.new("RGB", (224, 224), (255, 255, 255))
            images.append(img)
            labels.append(s["label"])
            summs.append(s["summarization"])
            gts.append(s["target_class"])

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
        raw_preds  = processor.batch_decode(
            generated[:, prompt_len:], skip_special_tokens=True)

        for raw, summ, gt in zip(raw_preds, summs, gts):
            if not gt:
                continue
            pred = normalize_prediction(raw, class_names, summ)
            if pred.lower() == gt.lower():
                correct += 1
            total += 1

    return correct / total if total > 0 else 0.0


if __name__ == "__main__":
    train()