# =============================================================
#  download_dataset.py
#  Downloads 1000 images from Lyft/Udacity CARLA (Kaggle)
#  Run : python download_dataset.py
#  Output : carla_data/ folder  ->  zip it  ->  upload to Colab
# =============================================================

import os
import random
import shutil
import zipfile
import subprocess
from glob import glob

DATASET  = "kumaresanmanickavelu/lyft-udacity-challenge"
OUT_DIR  = "./carla_data"
ZIP_PATH = "./lyft-udacity-challenge.zip"
N_IMAGES = 1000
SEED     = 42
random.seed(SEED)


# ── STEP 1: Verify kaggle.json ────────────────────────────────
def setup_kaggle():
    print("="*50)
    print("  BEV Dataset Downloader")
    print("="*50)

    kaggle_file = os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json")
    if not os.path.exists(kaggle_file):
        path = input("  Enter full path to your kaggle.json: ").strip().strip('"')
        os.makedirs(os.path.dirname(kaggle_file), exist_ok=True)
        shutil.copy(path, kaggle_file)
        os.chmod(kaggle_file, 0o600)
    print("  kaggle.json found")


# ── STEP 2: Download full zip ─────────────────────────────────
def download_zip():
    if os.path.exists(ZIP_PATH):
        size = os.path.getsize(ZIP_PATH) / (1024**3)
        print(f"\n  ZIP already exists ({size:.1f} GB). Skipping download.")
        return

    print("\n  Downloading full dataset zip from Kaggle...")
    print("  File size: ~5 GB  |  We extract only 1000 images from it")
    print()

    result = subprocess.run([
        "kaggle", "datasets", "download",
        "-d", DATASET,
        "-p", "."
    ])

    if result.returncode != 0:
        raise RuntimeError("Download failed. Re-create your Kaggle API token and try again.")

    print("  Download complete!")


# ── STEP 3: Extract only 1000 pairs directly from zip ────────
def extract_1000():
    os.makedirs(os.path.join(OUT_DIR, "CameraRGB"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "CameraSeg"), exist_ok=True)

    rgb_out = os.path.join(OUT_DIR, "CameraRGB")
    seg_out = os.path.join(OUT_DIR, "CameraSeg")

    # Skip if already done
    existing = glob(f"{rgb_out}/*.png")
    if len(existing) >= N_IMAGES:
        print(f"\n  Already extracted {len(existing)} images. Skipping.")
        return

    print(f"\n  Scanning zip contents...")
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        all_names = z.namelist()
        rgb_names = sorted([n for n in all_names
                            if "CameraRGB" in n and n.endswith(".png")])
        seg_names = sorted([n for n in all_names
                            if "CameraSeg" in n and n.endswith(".png")])

        print(f"  Found in ZIP — RGB: {len(rgb_names)}  Seg: {len(seg_names)}")

        n    = min(N_IMAGES, len(rgb_names))
        keep = sorted(random.sample(range(len(rgb_names)), n))

        print(f"  Extracting {n} pairs (skipping the rest to save time)...")
        for count, i in enumerate(keep):
            # RGB
            with open(os.path.join(rgb_out, f"{count:04d}.png"), "wb") as f:
                f.write(z.read(rgb_names[i]))
            # Seg
            with open(os.path.join(seg_out, f"{count:04d}.png"), "wb") as f:
                f.write(z.read(seg_names[i]))

            if (count + 1) % 100 == 0:
                print(f"    {count+1}/{n} extracted")

    print("  Extraction complete!")


# ── STEP 4: Summary ───────────────────────────────────────────
def summary():
    rgb = glob(f"{OUT_DIR}/CameraRGB/*.png")
    seg = glob(f"{OUT_DIR}/CameraSeg/*.png")
    mb  = sum(os.path.getsize(f) for f in rgb + seg) / (1024*1024)

    print("\n" + "="*50)
    print("  Done!")
    print("="*50)
    print(f"  RGB images : {len(rgb)}")
    print(f"  Seg images : {len(seg)}")
    print(f"  Location   : {OUT_DIR}/")
    print(f"  Size       : {mb:.1f} MB")
    print()
    print("  Next steps:")
    print("    1. Zip carla_data/ folder  ->  carla_data.zip")
    print("    2. Upload carla_data.zip to Google Colab")
    print("    3. Open train.ipynb and run all cells")
    print("="*50)


# ── MAIN ──────────────────────────────────────────────────────
if __name__ == "__main__":
    setup_kaggle()
    download_zip()
    extract_1000()
    summary()