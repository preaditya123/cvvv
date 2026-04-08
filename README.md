# Sci-ImageMiner — Qwen2-VL-7B LoRA Fine-tuning

Complete pipeline to fine-tune a Vision Language Model for the Sci-ImageMiner
multi-class figure classification competition (47 ALD/ALE figure classes).

---

## Files

| File | Purpose |
|------|---------|
| `config.py` | All hyperparameters & paths — **edit this first** |
| `data_utils.py` | Dataset loading, image resolution, prompt building |
| `train.py` | LoRA fine-tuning loop with evaluation |
| `predict.py` | Inference + submission JSON/ZIP generation |
| `explore.py` | Sanity-check your dataset before training |
| `run.sh` | One-click end-to-end pipeline |

---

## Quick Start

### 1. Edit `config.py`
```python
DATASET_ROOT = "/path/to/your/dataset"   # ← change this
```

### 2. Run everything
```bash
bash run.sh
```

### OR step by step:
```bash
pip install -r requirements.txt
python explore.py        # verify dataset looks correct
python train.py          # fine-tune (~3-4h on H100)
python predict.py        # generate submissions/submission.zip
```

---

## Model & Strategy

- **Model**: `Qwen/Qwen2-VL-7B-Instruct` — state-of-the-art VLM for scientific images
- **Method**: LoRA fine-tuning (rank=64, α=128) on all attention + FFN layers
- **Prompt**: Shows image + caption + full list of 47 classes → model outputs class name
- **Loss**: Cross-entropy only on the predicted class name tokens (prompt masked with -100)
- **Hardware**: H100 80GB, BF16, flash-attn2

## Expected Performance

| Training time | Expected dev accuracy |
|---------------|-----------------------|
| 1 epoch       | ~60-70%               |
| 2 epochs      | ~70-80%               |
| 3 epochs      | ~75-85%               |

---

## Time Budget (H100, ~4.5h)

| Phase | Estimated time |
|-------|---------------|
| Model download + setup | 10-15 min |
| 3 epochs training | 3.0-3.5 h |
| Inference on test set | 20-30 min |
| Buffer | ~30 min |

Total: ~4.5 h ✓

---

## Submission Format

The final `submissions/submission.zip` contains `prediction_data.json`:
```json
[
  {
    "sample_id": "atomic-layer-etching/experimental-usecase/16/fig_2",
    "classification": {
      "a": "multiple line chart",
      "b": "spectra chart"
    }
  },
  ...
]
```

Upload `submissions/submission.zip` to CodaBench.

---

## Troubleshooting

**`No class names found`** → Check annotation format with `python explore.py`.
The code tries common filenames (`annotations.json`, `metadata.json`, etc.).
If yours has a different name, add it to `ANNOTATION_FILENAMES` in `config.py`.

**`No images for sample_id`** → The `resolve_image_paths()` function in
`data_utils.py` tries to find `fig_2.png`, `fig_2a.png`, `fig_2b.png`, etc.
If your naming differs, update `resolve_image_paths()`.

**OOM** → Reduce `PER_DEVICE_TRAIN_BATCH` to 1 and increase
`GRADIENT_ACCUMULATION` to 16 in `config.py`.

**flash-attn fails** → Set `USE_FLASH_ATTN = False` in `config.py`.
