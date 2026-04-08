"""
peek_json.py — Shows the content of a few figure JSON files so we know the format.
Run: python peek_json.py
"""
import json
from pathlib import Path

DATASET_ROOT = "./dataset"

def peek(split="train", max_files=4):
    root = Path(DATASET_ROOT) / split
    jsons = [p for p in root.rglob("*.json")
             if p.name != "settings.json" and p.parent.name == "images"]
    print(f"Found {len(jsons)} figure JSON files in {split}\n")
    for p in sorted(jsons)[:max_files]:
        print(f"{'='*60}")
        print(f"FILE: {p.relative_to(root)}")
        with open(p) as f:
            data = json.load(f)
        print(json.dumps(data, indent=2)[:2000])  # first 2000 chars
        print()

peek("train")
