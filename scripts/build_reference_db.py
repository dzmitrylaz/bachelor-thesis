import os
import json
import glob
import cv2
import numpy as np

IMAGE_DIR = "../data/references/test/images"
DESCRIPTOR_DIR = "../data/references/test/descriptors"
OUTPUT_DB = "../data/references/test/reference_db.json"

MAX_FEATURES = 2000

def ensure_dirs():
    os.makedirs(DESCRIPTOR_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUTPUT_DB), exist_ok=True)

def main():
    ensure_dirs()

    image_paths = sorted(
        glob.glob(os.path.join(IMAGE_DIR, "*.jpg")) +
        glob.glob(os.path.join(IMAGE_DIR, "*.jpeg")) +
        glob.glob(os.path.join(IMAGE_DIR, "*.png"))
    )

    if not image_paths:
        raise FileNotFoundError(f"No images found in {IMAGE_DIR}")

    orb = cv2.ORB_create(nfeatures=MAX_FEATURES)

    references = []

    for image_path in image_paths:
        filename = os.path.basename(image_path)
        ref_id = os.path.splitext(filename)[0]

        image = cv2.imread(image_path)
        if image is None:
            print(f"Skipping unreadable image: {filename}")
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape

        keypoints, descriptors = orb.detectAndCompute(gray, None)

        if descriptors is None or len(keypoints) < 20:
            print(f"[WARN] Too few features in {filename}, skipping")
            continue

        keypoints_array = np.array(
            [[kp.pt[0], kp.pt[1], kp.size, kp.angle, kp.response, kp.octave, kp.class_id]
             for kp in keypoints],
            dtype=np.float32
        )

        descriptor_filename = f"{ref_id}.npz"
        descriptor_path = os.path.join(DESCRIPTOR_DIR, descriptor_filename)

        np.savez(
            descriptor_path,
            keypoints=keypoints_array,
            descriptors=descriptors
        )

        references.append({
            "id": ref_id,
            "image": filename,
            "descriptor_file": descriptor_filename,
            "width": width,
            "height": height,
            "num_keypoints": len(keypoints)
        })

        print(f"[OK] {filename}: {len(keypoints)} keypoints")

    db = {"references": references}

    with open(OUTPUT_DB, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)

    print(f"\nSaved database to {OUTPUT_DB}")
    print(f"Total references: {len(references)}")

if __name__ == "__main__":
    main()