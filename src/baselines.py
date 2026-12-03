import json

from grounding import (
    load_annotations,
    get_candidates,
    extract_visual_evidence
)

from linguistic import extract_linguistic_evidence
from inference import resolve_visual_evidence


def rule_based_inference(image_id, instruction):
    annotations = load_annotations(image_id)

    object_labels = sorted({
        name.lower()
        for obj in annotations["objects"]
        for name in obj["names"]
    })

    linguistic = extract_linguistic_evidence(
        instruction,
        object_labels
    )

    action = linguistic["action_cue"]
    target_label = linguistic["target_label"]

    if target_label is None:
        return {
            "inferred_action": action,
            "inferred_target": None
        }

    candidates = get_candidates(
        annotations,
        target_label
    )

    if not candidates:
        return {
            "inferred_action": action,
            "inferred_target": None
        }

    visual = [
        extract_visual_evidence(candidate, annotations)
        for candidate in candidates
    ]

    target = resolve_visual_evidence(linguistic, visual)

    if target in ["ambiguous", "unknown"]:
        target = None

    return {
        "inferred_action": action,
        "inferred_target": target
    }


if __name__ == "__main__":
    result = rule_based_inference(
        image_id=1,
        instruction="Remove the man wearing red"
    )

    print(json.dumps(result, indent=4))