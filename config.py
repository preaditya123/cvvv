"""
config.py — Optimised hyperparameters for Sci-ImageMiner (~2.5h H100 budget).
"""

# ─── Paths ────────────────────────────────────────────────────────────────────
DATASET_ROOT   = "./dataset"
TRAIN_SPLIT    = "train"
DEV_SPLIT      = "dev"
TEST_SPLIT     = "test"
OUTPUT_DIR     = "./output/qwen2vl_lora"
SUBMISSION_DIR = "./submissions"

# ─── Model ────────────────────────────────────────────────────────────────────
MODEL_NAME     = "Qwen/Qwen2-VL-7B-Instruct"
USE_FLASH_ATTN = True

# Higher pixel budget → better for small cropped sub-figures
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1280 * 28 * 28   # ~1M pixels

# ─── LoRA ─────────────────────────────────────────────────────────────────────
LORA_RANK       = 128          # ↑ from 64 — more capacity
LORA_ALPHA      = 256          # keep alpha = 2×rank
LORA_DROPOUT    = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# ─── Training ─────────────────────────────────────────────────────────────────
NUM_TRAIN_EPOCHS       = 15    # ↑ from 3 — 3 epochs took 18 min, budget is 2.5h
PER_DEVICE_TRAIN_BATCH = 2
GRADIENT_ACCUMULATION  = 8     # effective batch = 16
LEARNING_RATE          = 1e-4  # slightly lower for more stable long training
LR_SCHEDULER           = "cosine"
WARMUP_RATIO           = 0.03  # shorter warmup — already tuned from first run
MAX_SEQ_LEN            = 1536
WEIGHT_DECAY           = 0.01
MAX_GRAD_NORM          = 1.0
BF16                   = True
SAVE_STEPS             = 500
EVAL_STEPS             = 500   # less frequent eval — focus on training speed
LOGGING_STEPS          = 20
DATALOADER_WORKERS     = 4
SEED                   = 42

# ─── Class imbalance ─────────────────────────────────────────────────────────
USE_WEIGHTED_SAMPLING  = True  # WeightedRandomSampler to balance classes
LABEL_SMOOTHING        = 0.1   # prevent overconfidence on majority classes

# ─── Inference ────────────────────────────────────────────────────────────────
INFERENCE_BATCH_SIZE   = 4
MAX_NEW_TOKENS         = 64    # class names are short
# Use summarization keyword boost at inference to fix remaining errors
USE_SUMMARIZATION_BOOST = True

# ─── Prompts ──────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are an expert in scientific figure analysis for Atomic Layer "
    "Deposition (ALD) and Atomic Layer Etching (ALE) research papers. "
    "Classify scientific figures precisely."
)

# Summarization leads the prompt — it often explicitly names the chart type.
# {summarization} → rich description (up to 800 chars)
# {label}         → sub-figure label
# {class_list}    → valid class names
CLASSIFY_PROMPT_TEMPLATE = """\
A scientific figure (sub-figure: {label}) from an ALD/ALE research paper.

Figure description: {summarization}

Based on the figure and its description, choose EXACTLY ONE class from the list below.
Respond with ONLY the class name, nothing else.

Valid classes:
{class_list}"""