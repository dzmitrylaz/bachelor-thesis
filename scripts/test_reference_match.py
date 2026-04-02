import os
import json
import cv2
import numpy as np

REFERENCE_DB = "../data/references/test/reference_db.json"
IMAGE_DIR = "../data/references/test/images"
DESCRIPTOR_DIR = "../data/references/test/descriptors"

TEST_IMAGE = "../data/references/test/query.jpg"  # replace with your test frame

MAX_FEATURES = 2000
GOOD_MATCH_DISTANCE = 50

def load_db():
    with open(REFERENCE_DB, "r", encoding="utf-8") as f:
        return json.load(f)["references"]

def main():
    references = load_db()

    query_img = cv2.imread(TEST_IMAGE)
    if query_img is None:
        raise FileNotFoundError(f"Could not load test image: {TEST_IMAGE}")

    query_gray = cv2.cvtColor(query_img, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=MAX_FEATURES)
    q_kp, q_desc = orb.detectAndCompute(query_gray, None)

    if q_desc is None or len(q_kp) < 20:
        raise RuntimeError("Too few features in query image")

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    results = []

    for ref in references:
        descriptor_path = os.path.join(DESCRIPTOR_DIR, ref["descriptor_file"])
        data = np.load(descriptor_path)
        ref_desc = data["descriptors"]

        matches = bf.match(q_desc, ref_desc)
        matches = sorted(matches, key=lambda m: m.distance)

        good_matches = [m for m in matches if m.distance < GOOD_MATCH_DISTANCE]

        score = len(good_matches)

        results.append({
            "id": ref["id"],
            "image": ref["image"],
            "score": score,
            "total_matches": len(matches)
        })

    results.sort(key=lambda x: x["score"], reverse=True)

    print("Top matches:")
    for r in results[:5]:
        print(f'{r["image"]}: score={r["score"]}, total_matches={r["total_matches"]}')

    best = results[0]
    print("\nBest match:")
    print(best)

if __name__ == "__main__":
    main()