"""
diagnose.py — Run this to reveal exactly what files are in your dataset.
Paste the output here so we can fix the annotation loader.
"""

import os
from pathlib import Path

DATASET_ROOT = "./dataset"

def show_tree(path, max_depth=5, max_files_per_dir=10, _depth=0):
    p = Path(path)
    if not p.exists():
        print(f"NOT FOUND: {path}")
        return
    indent = "  " * _depth
    items = sorted(p.iterdir())
    files   = [i for i in items if i.is_file()]
    subdirs = [i for i in items if i.is_dir()]
    for f in files[:max_files_per_dir]:
        size = f.stat().st_size
        print(f"{indent}  📄 {f.name}  ({size} bytes)")
    if len(files) > max_files_per_dir:
        print(f"{indent}  ... (+{len(files)-max_files_per_dir} more files)")
    for d in subdirs[:5]:
        print(f"{indent}  📁 {d.name}/")
        if _depth < max_depth:
            show_tree(d, max_depth, max_files_per_dir, _depth+1)
    if len(subdirs) > 5:
        print(f"{indent}  ... (+{len(subdirs)-5} more dirs)")

print("=" * 70)
print("FULL DATASET STRUCTURE (first paper in each usecase)")
print("=" * 70)

for split in ["train", "dev", "test"]:
    split_dir = Path(DATASET_ROOT) / split
    if not split_dir.exists():
        continue
    print(f"\n📂 {split}/")
    for domain_dir in sorted(split_dir.iterdir()):
        if not domain_dir.is_dir(): continue
        print(f"  📂 {domain_dir.name}/")
        for usecase_dir in sorted(domain_dir.iterdir()):
            if not usecase_dir.is_dir(): continue
            print(f"    📂 {usecase_dir.name}/")
            # Show first 2 paper folders in detail
            paper_dirs = sorted([d for d in usecase_dir.iterdir() if d.is_dir()])[:2]
            for paper_dir in paper_dirs:
                print(f"      📂 {paper_dir.name}/")
                show_tree(paper_dir, max_depth=3, max_files_per_dir=15, _depth=4)
            break  # only first usecase per domain for brevity
        break  # only first domain per split for brevity

print("\n" + "=" * 70)
print("ALL NON-IMAGE FILES in train split:")
print("=" * 70)
train_dir = Path(DATASET_ROOT) / "train"
all_files = list(train_dir.rglob("*"))
non_img = [f for f in all_files if f.is_file() and
           f.suffix.lower() not in {".png",".jpg",".jpeg",".tif",".tiff",".bmp"}]
for f in sorted(non_img)[:50]:
    rel = f.relative_to(train_dir)
    size = f.stat().st_size
    print(f"  {rel}  ({size} bytes)")
if len(non_img) > 50:
    print(f"  ... (+{len(non_img)-50} more)")

if not non_img:
    print("  (none found — dataset has images only, no annotation files)")
