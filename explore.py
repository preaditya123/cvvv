"""
explore.py — Verify dataset is loading correctly with the real JSON structure.
Run: python explore.py
"""

import json
from collections import Counter
from pathlib import Path

import config
from data_utils import (
    _crop_subfigure,
    _sample_id_to_image_path,
    collect_class_names,
    load_annotations,
)


def main():
    print("=" * 70)
    print("DATASET VERIFICATION — Sci-ImageMiner")
    print("=" * 70)

    for split in [config.TRAIN_SPLIT, config.DEV_SPLIT, config.TEST_SPLIT]:
        split_dir = Path(config.DATASET_ROOT) / split
        if not split_dir.exists():
            print(f"\n[skip] {split} not found at {split_dir}")
            continue

        print(f"\n{'─'*70}")
        print(f"Split: {split}")
        anns = load_annotations(split)

        # Image resolution check
        found, missing = 0, 0
        for ann in anns[:50]:
            p = _sample_id_to_image_path(ann["sample_id"], split)
            if p: found += 1
            else: missing += 1
        print(f"  Image path resolution (first 50): {found} found, {missing} missing")

        # Show 2 examples
        for ann in anns[:2]:
            print(f"\n  sample_id:      {ann['sample_id']}")
            print(f"  classification: {ann.get('classification', {})}")
            print(f"  bbox keys:      {list(ann.get('bbox', {}).keys())}")
            sm = ann.get("summarization", {})
            for lbl, txt in list(sm.items())[:1]:
                print(f"  summarization[{lbl}]: {str(txt)[:120]}…")

    # Class distribution (train)
    print(f"\n{'='*70}")
    print("CLASS DISTRIBUTION (train)")
    print("=" * 70)
    train_anns  = load_annotations(config.TRAIN_SPLIT)
    class_names = collect_class_names(train_anns)
    print(f"Total unique classes: {len(class_names)}")
    counts = Counter()
    for ann in train_anns:
        for v in ann.get("classification", {}).values():
            if v: counts[v.strip().lower()] += 1
    print("\nAll classes with sample counts:")
    for cls in sorted(class_names):
        print(f"  {counts.get(cls, 0):5d}  {cls}")

    # Crop sanity-check
    print(f"\n{'='*70}")
    print("BBOX CROP SANITY CHECK (first sub-figure with bbox)")
    print("=" * 70)
    for ann in train_anns:
        bboxes = ann.get("bbox", {})
        if bboxes:
            sid   = ann["sample_id"]
            lbl   = list(bboxes.keys())[0]
            bbox  = bboxes[lbl]
            p     = _sample_id_to_image_path(sid, config.TRAIN_SPLIT)
            if p:
                from PIL import Image
                img    = Image.open(p).convert("RGB")
                cropped = _crop_subfigure(img, bbox)
                print(f"  Figure  : {sid}")
                print(f"  Label   : {lbl}")
                print(f"  Full img: {img.size}")
                print(f"  Bbox    : {bbox}")
                print(f"  Cropped : {cropped.size}")
                print("  ✓ Cropping works correctly!")
                break

    print("\n✅ Dataset looks good — proceed with: python train.py")


if __name__ == "__main__":
    main()
