"""
rebuild_quickpick_57_final.py
----------------------------─
Merges vegnet_yolo + lvis_missing_yolo into quickpick_57_final
by remapping VegNet's native class IDs (1-64) to the 57-class scheme (0-56).

VegNet native ID -> 57-class ID mapping derived from:
  - vegnet_yolo label filenames (vegnet_NN_ClassName)
  - matched against the 57 ALL_NAMES list used in build_quickpick_40.py
"""

import os
import shutil
from pathlib import Path

import yaml

# --─ PATHS --------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "data" / "quickpick_dataset"
VEGNET_ROOT = DATASET_ROOT / "vegnet_yolo"
LVIS_ROOT   = DATASET_ROOT / "lvis_missing_yolo"
DST_ROOT    = DATASET_ROOT / "quickpick_57_final"

# --─ 57-CLASS MASTER LIST (0-indexed, matches best.pt) ------------------------
ALL_NAMES = [
    "Apple", "Banana", "Beetroot", "Bitter_Gourd", "Bottle_Gourd",   # 0-4
    "Cabbage", "Capsicum", "Carrot", "Cauliflower", "Cherry",         # 5-9
    "Chilli", "Coconut", "Cucumber", "EggPlant", "Ginger",            # 10-14
    "Grape", "Kiwi", "Maize", "Melon", "Okra",                        # 15-19
    "Onion", "Orange", "Peach", "Pear", "Peas",                       # 20-24
    "Pineapple", "Potato", "Radish", "Strawberry", "Tomato",          # 25-29
    "Watermelon", "Papaya", "Avocado", "Lemon", "Broccoli",           # 30-34
    "Spinach", "Lettuce", "Garlic", "Beans", "Pumpkin",               # 35-39
    "Sweet_Potato", "Snake_Gourd", "Arum_Lobe", "Ash_Gourd",          # 40-43
    "Chives_Onion", "Coriander", "Elephant_Foot_Yam", "Jicama",       # 44-47
    "Kohlrabi", "Lime", "Malabar_Spinach_Seed", "Pointed_Gourd",      # 48-51
    "Radish_Leaves", "Red_Amaranth", "Shaluk", "Smooth_Luffa",        # 52-55
    "Spiny_Gourd",                                                     # 56
]
name_to_id = {name: i for i, name in enumerate(ALL_NAMES)}

# --─ VEGNET NATIVE ID -> 57-CLASS ID MAP --------------------------------------
# Derived from vegnet_NN_ClassName filenames in vegnet_yolo/labels/train
# VegNet native IDs that appear in the label files: 1-64
VEGNET_REMAP = {
    1:  name_to_id["Banana"],           # vegnet_01_Plantain -> Banana
    2:  name_to_id["Beetroot"],         # vegnet_02
    3:  name_to_id["Bitter_Gourd"],     # vegnet_03_Bitter_Melon
    4:  name_to_id["Bottle_Gourd"],     # vegnet_04
    5:  name_to_id["Cabbage"],          # vegnet_05
    6:  name_to_id["Capsicum"],         # vegnet_06
    7:  name_to_id["Carrot"],           # vegnet_07
    8:  name_to_id["Cauliflower"],      # vegnet_08
    10: name_to_id["Chilli"],           # vegnet_10
    12: name_to_id["Cucumber"],         # vegnet_12
    13: name_to_id["EggPlant"],         # vegnet_13
    14: name_to_id["Ginger"],           # vegnet_14
    21: name_to_id["Okra"],             # vegnet_21
    22: name_to_id["Onion"],            # vegnet_22
    29: name_to_id["Potato"],           # vegnet_29
    30: name_to_id["Radish"],           # vegnet_30
    32: name_to_id["Tomato"],           # vegnet_32
    36: name_to_id["Papaya"],           # vegnet_36_Green_Papaya
    40: name_to_id["Broccoli"],         # vegnet_40
    41: name_to_id["Spinach"],          # vegnet_41_Green_Spinach
    43: name_to_id["Garlic"],           # vegnet_43
    44: name_to_id["Beans"],            # vegnet_44_Bean / Yardlong_Bean
    45: name_to_id["Pumpkin"],          # vegnet_45
    48: name_to_id["Snake_Gourd"],      # vegnet_48
    50: name_to_id["Arum_Lobe"],        # vegnet_50
    51: name_to_id["Ash_Gourd"],        # vegnet_51
    52: name_to_id["Chives_Onion"],     # vegnet_52
    53: name_to_id["Coriander"],        # vegnet_53
    54: name_to_id["Elephant_Foot_Yam"],# vegnet_54
    55: name_to_id["Jicama"],           # vegnet_55
    56: name_to_id["Kohlrabi"],         # vegnet_56
    57: name_to_id["Lime"],             # vegnet_57
    58: name_to_id["Malabar_Spinach_Seed"], # vegnet_58
    59: name_to_id["Pointed_Gourd"],    # vegnet_59
    60: name_to_id["Radish_Leaves"],    # vegnet_60
    61: name_to_id["Red_Amaranth"],     # vegnet_61
    62: name_to_id["Shaluk"],           # vegnet_62
    63: name_to_id["Smooth_Luffa"],     # vegnet_63
    64: name_to_id["Spiny_Gourd"],      # vegnet_64
}

# --─ LVIS ID -> 57-CLASS ID MAP ------------------------------------------------
# LVIS ships 65 classes in a different order than the 57-class master list.
# Map by class name so labels from both sources share one label space.
LVIS_YAML = LVIS_ROOT / "data.yaml"
if not LVIS_YAML.is_file():
    raise FileNotFoundError(f"LVIS dataset config not found: {LVIS_YAML}")

with open(LVIS_YAML, "r", encoding="utf-8") as _f:
    _lvis_config = yaml.safe_load(_f) or {}

LVIS_REMAP = {}
for _lvis_id, _lvis_name in (_lvis_config.get("names") or {}).items():
    _target_id = name_to_id.get(str(_lvis_name).strip())
    if _target_id is not None:
        LVIS_REMAP[int(_lvis_id)] = _target_id

SPLITS = ["train", "val", "test"]

# --─ HELPERS ------------------------------------------------------------------
def remap_and_copy(src_lbl_dir, src_img_dir, dst_lbl_dir, dst_img_dir,
                   remap=None, label=""):
    """Copy images+labels from src->dst, optionally remapping class IDs."""
    if not os.path.isdir(src_lbl_dir):
        print(f"  [SKIP] {label}: label dir not found: {src_lbl_dir}")
        return 0, 0
    copied = skipped = 0
    for lbl_file in os.listdir(src_lbl_dir):
        if not lbl_file.endswith(".txt"):
            continue
        stem = os.path.splitext(lbl_file)[0]
        lbl_path = os.path.join(src_lbl_dir, lbl_file)

        # Remap labels
        lines_out = []
        with open(lbl_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                cid = int(parts[0])
                if remap is not None:
                    if cid not in remap:
                        continue          # skip unknown IDs
                    new_cid = remap[cid]
                else:
                    new_cid = cid         # LVIS already in 0-56 space
                lines_out.append(f"{new_cid} " + " ".join(parts[1:]))

        if not lines_out:
            skipped += 1
            continue

        # Find matching image
        img_path = None
        for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
            p = os.path.join(src_img_dir, stem + ext)
            if os.path.exists(p):
                img_path = p
                break
        if img_path is None:
            skipped += 1
            continue

        # Write label
        with open(os.path.join(dst_lbl_dir, lbl_file), "w") as f:
            f.write("\n".join(lines_out) + "\n")
        # Copy image
        shutil.copy2(img_path, os.path.join(dst_img_dir, os.path.basename(img_path)))
        copied += 1

    return copied, skipped


# --─ MAIN --------------------------------------------------------------------─
if __name__ == "__main__":
    print("\nRebuilding quickpick_57_final from vegnet_yolo + lvis_missing_yolo...")

    for split in ("train", "val"):
        source_label_dirs = [
            os.path.join(source_root, "labels", split)
            for source_root in (VEGNET_ROOT, LVIS_ROOT)
        ]
        if not any(
            os.path.isdir(label_dir)
            and any(name.lower().endswith(".txt") for name in os.listdir(label_dir))
            for label_dir in source_label_dirs
        ):
            raise FileNotFoundError(
                f"No source labels found for required {split} split: "
                + ", ".join(source_label_dirs)
            )

    # Clean slate
    if os.path.exists(DST_ROOT):
        shutil.rmtree(DST_ROOT)

    total_copied = total_skipped = 0

    for split in SPLITS:
        dst_img = os.path.join(DST_ROOT, "images", split)
        dst_lbl = os.path.join(DST_ROOT, "labels", split)
        os.makedirs(dst_img, exist_ok=True)
        os.makedirs(dst_lbl, exist_ok=True)

        print(f"\n-- {split} --")

        # 1. VegNet (needs remapping)
        c, s = remap_and_copy(
            src_lbl_dir=os.path.join(VEGNET_ROOT, "labels", split),
            src_img_dir=os.path.join(VEGNET_ROOT, "images", split),
            dst_lbl_dir=dst_lbl,
            dst_img_dir=dst_img,
            remap=VEGNET_REMAP,
            label=f"vegnet/{split}",
        )
        print(f"  vegnet_yolo   -> copied: {c:4d}  skipped: {s}")
        total_copied += c; total_skipped += s

        # 2. LVIS (65-class space -> 57-class space by class name)
        c, s = remap_and_copy(
            src_lbl_dir=os.path.join(LVIS_ROOT, "labels", split),
            src_img_dir=os.path.join(LVIS_ROOT, "images", split),
            dst_lbl_dir=dst_lbl,
            dst_img_dir=dst_img,
            remap=LVIS_REMAP,
            label=f"lvis/{split}",
        )
        print(f"  lvis_missing  -> copied: {c:4d}  skipped: {s}")
        total_copied += c; total_skipped += s

    # Write data.yaml
    import yaml
    yaml_data = {
        "path": str(DST_ROOT).replace("\\", "/"),
        "train": "images/train",
        "val":   "images/val",
        "test":  "images/test",
        "nc":    57,
        "names": {i: name for i, name in enumerate(ALL_NAMES)},
    }
    with open(os.path.join(DST_ROOT, "data.yaml"), "w") as f:
        yaml.dump(yaml_data, f, sort_keys=False)

    print(f"\nquickpick_57_final built!")
    print(f"   Total copied : {total_copied}")
    print(f"   Total skipped: {total_skipped}")
    print(f"   data.yaml written to: {DST_ROOT}")
