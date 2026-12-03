import json
import re

from visual_genome import ANNOTATIONS_DIR


def load_annotations(image_id):
    annotation_path = ANNOTATIONS_DIR / f"{image_id}.json"

    with open(annotation_path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_candidates(annotations, target):
    candidates = []

    for obj in annotations["objects"]:
        if target.lower() in [name.lower() for name in obj["names"]]:
            candidates.append(obj)

    return candidates


def calculate_iou(box1, box2):
    x1 = max(box1["x"], box2["x"])
    y1 = max(box1["y"], box2["y"])

    x2 = min(
        box1["x"] + box1["w"],
        box2["x"] + box2["w"]
    )

    y2 = min(
        box1["y"] + box1["h"],
        box2["y"] + box2["h"]
    )

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = box1["w"] * box1["h"]
    area2 = box2["w"] * box2["h"]

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def get_candidate_regions(candidate, annotations, threshold=0.5):
    matched_regions = []

    for region in annotations["regions"]:
        region_box = {
            "x": region["x"],
            "y": region["y"],
            "w": region["width"],
            "h": region["height"]
        }

        iou = calculate_iou(candidate, region_box)

        if iou >= threshold:
            matched_regions.append({
                "phrase": region["phrase"],
                "region_id": region["region_id"],
                "iou": round(iou, 4)
            })

    return sorted(
        matched_regions,
        key=lambda region: region["iou"],
        reverse=True
    )


def extract_visual_evidence(candidate, annotations):
    regions = get_candidate_regions(candidate, annotations)

    descriptions = " ".join(
        region["phrase"].lower() for region in regions
    )

    descriptions = descriptions.replace("grey", "gray")

    colors = [
        "red", "blue", "green", "yellow",
        "black", "white", "gray", "brown",
        "orange", "pink", "purple"
    ]

    detected_colors = [
        color for color in colors
        if re.search(rf"\b{color}\b", descriptions)
    ]

    image_width = annotations["metadata"]["width"]
    center_x = candidate["x"] + candidate["w"] / 2

    return {
        "object_id": candidate["object_id"],
        "label": candidate["names"][0],
        "colors": detected_colors,
        "position": "left" if center_x < image_width / 2 else "right"
    }


if __name__ == "__main__":
    annotations = load_annotations(1)
    candidates = get_candidates(annotations, "man")

    for candidate in candidates:
        evidence = extract_visual_evidence(candidate, annotations)
        print(json.dumps(evidence, indent=4))