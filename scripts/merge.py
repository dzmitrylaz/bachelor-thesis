import json
import csv
import math

REFERENCE_DB = "../data/references/test/reference_db.json"
POSE_CSV = "../data/references/test/reference_poses.csv"

def yaw_pitch_to_direction(yaw_deg, pitch_deg):
    yaw = math.radians(float(yaw_deg))
    pitch = math.radians(float(pitch_deg))

    dx = math.cos(pitch) * math.cos(yaw)
    dy = math.cos(pitch) * math.sin(yaw)
    dz = math.sin(pitch)

    return [dx, dy, dz]

def load_csv():
    pose_map = {}
    with open(POSE_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yaw_deg = float(row["yaw_deg"])
            pitch_deg = float(row["pitch_deg"])

            pose_map[row["id"]] = {
                "position": [float(row["x"]), float(row["y"]), float(row["z"])],
                "yaw_deg": yaw_deg,
                "pitch_deg": pitch_deg,
                "direction": yaw_pitch_to_direction(yaw_deg, pitch_deg),
                "zone": row.get("zone", ""),
                "notes": row.get("notes", "")
            }
    return pose_map

def main():
    with open(REFERENCE_DB, "r", encoding="utf-8") as f:
        db = json.load(f)

    pose_map = load_csv()

    updated = 0
    for ref in db["references"]:
        ref_id = ref["id"]
        if ref_id in pose_map:
            ref.update(pose_map[ref_id])
            updated += 1

    with open(REFERENCE_DB, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)

    print(f"Updated {updated} references in {REFERENCE_DB}")

if __name__ == "__main__":
    main()