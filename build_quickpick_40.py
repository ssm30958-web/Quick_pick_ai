import os
import shutil
from pathlib import Path

import yaml

# Source and destination datasets (relative to this script for portability)
DATASET_ROOT = Path(__file__).resolve().parent / "data" / "quickpick_dataset"
SRC_ROOT = DATASET_ROOT / "quickpick_57_final"
DST_ROOT = DATASET_ROOT / "quickpick_40_final"

# The 17 classes to REMOVE
REMOVE_NAMES = [
    "Lettuce", "Avocado", "Broccoli", "Arum_Lobe", "Chives_Onion", 
    "Snake_Gourd", "Elephant_Foot_Yam", "Jicama", "Kohlrabi", "Lime", 
    "Malabar_Spinach_Seed", "Pointed_Gourd", "Radish_Leaves", 
    "Red_Amaranth", "Shaluk", "Smooth_Luffa", "Spiny_Gourd"
]

ALL_NAMES = [
    "Apple", "Banana", "Beetroot", "Bitter_Gourd", "Bottle_Gourd",
    "Cabbage", "Capsicum", "Carrot", "Cauliflower", "Cherry",
    "Chilli", "Coconut", "Cucumber", "EggPlant", "Ginger",
    "Grape", "Kiwi", "Maize", "Melon", "Okra",
    "Onion", "Orange", "Peach", "Pear", "Peas",
    "Pineapple", "Potato", "Radish", "Strawberry", "Tomato",
    "Watermelon", "Papaya", "Avocado", "Lemon", "Broccoli",
    "Spinach", "Lettuce", "Garlic", "Beans", "Pumpkin",
    "Sweet_Potato", "Snake_Gourd", "Arum_Lobe", "Ash_Gourd", "Chives_Onion",
    "Coriander", "Elephant_Foot_Yam", "Jicama", "Kohlrabi", "Lime",
    "Malabar_Spinach_Seed", "Pointed_Gourd", "Radish_Leaves", "Red_Amaranth", "Shaluk",
    "Smooth_Luffa", "Spiny_Gourd",
]

# Create mapping dictionary
old_to_new = {}
new_names = []
for i, name in enumerate(ALL_NAMES):
    if name not in REMOVE_NAMES:
        old_to_new[i] = len(new_names)
        new_names.append(name)


def main():
    required_dirs = [
        os.path.join(SRC_ROOT, folder, split)
        for split in ("train", "val")
        for folder in ("images", "labels")
    ]
    missing_dirs = [path for path in required_dirs if not os.path.isdir(path)]
    if missing_dirs:
        raise FileNotFoundError("Required source dataset directories are missing: " + ", ".join(missing_dirs))

    for split in ("train", "val"):
        label_dir = os.path.join(SRC_ROOT, "labels", split)
        if not any(name.lower().endswith(".txt") for name in os.listdir(label_dir)):
            raise FileNotFoundError(f"No label files found for required {split} split: {label_dir}")

    print(f"Keeping {len(new_names)} classes. Removing {len(REMOVE_NAMES)} classes.")

    if os.path.exists(DST_ROOT): shutil.rmtree(DST_ROOT)
    os.makedirs(DST_ROOT, exist_ok=True)

    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(DST_ROOT, "images", split), exist_ok=True)
        os.makedirs(os.path.join(DST_ROOT, "labels", split), exist_ok=True)
        
        src_lbl_dir = os.path.join(SRC_ROOT, "labels", split)
        src_img_dir = os.path.join(SRC_ROOT, "images", split)
        
        if not os.path.isdir(src_lbl_dir): 
            print(f"WARNING: Could not find {src_lbl_dir}. You must extract your 57-class dataset first!")
            continue
        
        for lbl_file in os.listdir(src_lbl_dir):
            if not lbl_file.endswith(".txt"): continue
            
            lbl_path = os.path.join(src_lbl_dir, lbl_file)
            stem = os.path.splitext(lbl_file)[0]
            
            lines_to_keep = []
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts: continue
                    cid = int(parts[0])
                    if cid in old_to_new:
                        lines_to_keep.append(f"{old_to_new[cid]} " + " ".join(parts[1:]))
                        
            if lines_to_keep:
                img_path = None
                for ext in [".jpg", ".jpeg", ".png", ".JPG", ".PNG"]:
                    test_path = os.path.join(src_img_dir, stem + ext)
                    if os.path.exists(test_path): img_path = test_path; break
                    
                if img_path:
                    shutil.copy2(img_path, os.path.join(DST_ROOT, "images", split, os.path.basename(img_path)))
                    with open(os.path.join(DST_ROOT, "labels", split, lbl_file), "w") as f:
                        f.write("\n".join(lines_to_keep) + "\n")

    yaml_data = {
        "path": str(DST_ROOT).replace("\\", "/"),
        "train": "images/train", "val": "images/val", "test": "images/test",
        "nc": len(new_names), "names": {i: name for i, name in enumerate(new_names)}
    }
    with open(os.path.join(DST_ROOT, "data.yaml"), "w") as f:
        yaml.dump(yaml_data, f, sort_keys=False)

    print("40-Class Dataset Build Complete.")


if __name__ == "__main__":
    main()
