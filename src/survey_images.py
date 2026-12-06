"""
Survey Visual Genome images to find good evaluation candidates.

For each image ID: prepares the image and annotations if needed, then
lists every object label that appears more than once, along with the
visual evidence (colors, position) the agent would extract for each
instance. Images with repeated labels and distinguishing attributes are
the ones where the inference approaches can actually disagree.

Usage (from src/):
    python survey_images.py 3 4 5 6 7 8 9 10 11 12
"""

import sys
from collections import Counter

from visual_genome import ANNOTATIONS_DIR, prepare_image
from grounding import (
    load_annotations,
    get_candidates,
    extract_visual_evidence
)


def ensure_prepared(image_id):
    if (ANNOTATIONS_DIR / f"{image_id}.json").exists():
        return True

    try:
        prepare_image(image_id)
    except Exception as error:
        print(f"Image {image_id}: could not prepare ({error})")
        return False

    return (ANNOTATIONS_DIR / f"{image_id}.json").exists()


def survey(image_id):
    annotations = load_annotations(image_id)

    label_counts = Counter(
        obj["names"][0].lower()
        for obj in annotations["objects"]
    )

    repeated = {
        label: count
        for label, count in label_counts.items()
        if count >= 2
    }

    print(f"\n===== Image {image_id} =====")
    print(
        f"Objects: {len(annotations['objects'])}   "
        f"Regions: {len(annotations['regions'])}   "
        f"Repeated labels: {len(repeated)}"
    )

    for label, count in sorted(
        repeated.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"\n  {label} (x{count})")

        for candidate in get_candidates(annotations, label):
            evidence = extract_visual_evidence(candidate, annotations)
            colors = ", ".join(evidence["colors"]) or "-"

            print(
                f"    {evidence['object_id']:>9}  "
                f"{evidence['position']:<6} colors: {colors}"
            )


if __name__ == "__main__":
    image_ids = [int(arg) for arg in sys.argv[1:]] or list(range(3, 13))

    for image_id in image_ids:
        if ensure_prepared(image_id):
            survey(image_id)
            