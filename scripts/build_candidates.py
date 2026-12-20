"""Build a candidate-pairs CSV for VLM-assisted curation."""
import csv
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REF_ROOT = REPO_ROOT / "data" / "stressdoor" / "references"
SCENE_ROOT = REPO_ROOT / "data" / "stressdoor" / "scenes"
OUT_CSV = REPO_ROOT / "data" / "stressdoor" / "candidates" / "candidates.csv"

random.seed(42)
N_CANDIDATES = 350

# Collect references (one per object subfolder is plenty)
refs = []
for obj_dir in sorted(REF_ROOT.iterdir()):
    if obj_dir.is_dir():
        photos = sorted(obj_dir.glob("*.jpg"))
        for p in photos[:3]:  # use at most 3 photos per object
            refs.append(p)

# Collect scenes
scenes = sorted(SCENE_ROOT.glob("*.jpg"))

print(f"Available: {len(refs)} references, {len(scenes)} scenes")

# Sample N pairs uniformly at random
pairs = []
for _ in range(N_CANDIDATES):
    ref = random.choice(refs)
    scene = random.choice(scenes)
    pairs.append((str(ref.relative_to(REPO_ROOT)),
                  str(scene.relative_to(REPO_ROOT))))

# Write CSV
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
with OUT_CSV.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["reference_path", "scene_path"])
    writer.writerows(pairs)

print(f"Wrote {len(pairs)} candidate pairs to {OUT_CSV}")
