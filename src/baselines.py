import json

from grounding import (
    load_annotations,
    get_candidates,
    extract_visual_evidence
)

from linguistic import extract_linguistic_evidence
from inference import resolve_visual_evidence
from bayesian_network import IMPLICIT_ACTION_WEIGHTS


# Same synonym normalization that infer_edit applies
ACTION_SYNONYMS = {
    "delete": "remove",
    "erase": "remove"
}


def get_object_labels(annotations):
    return sorted({
        name.lower()
        for obj in annotations["objects"]
        for name in obj["names"]
    })


# ---------------------------------------------------------------------------
# Basic baseline (unchanged): explicit keywords only
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Enhanced deterministic baseline: same evidence as the Bayesian agent,
# decided with fixed rules instead of probabilistic inference
# ---------------------------------------------------------------------------

def resolve_action(linguistic):
    """
    Returns (action, ranked_suggestions).

    - Explicit cues take precedence and are synonym-normalized.
    - Implicit cues map to their highest-weighted action from the same
      IMPLICIT_ACTION_WEIGHTS table the Bayesian network uses.
    - The action is ambiguous only when the top weights are exactly tied.
    - With no recognized cue, the action is unresolved.
    """
    explicit = linguistic["action_cue"]

    if explicit:
        return ACTION_SYNONYMS.get(explicit, explicit), []

    implicit = linguistic["implicit_cue"]

    if implicit is None:
        return None, []

    weights = IMPLICIT_ACTION_WEIGHTS[implicit]

    # Stable sort keeps the table's order among equal weights
    ranked = sorted(
        weights.items(),
        key=lambda item: item[1],
        reverse=True
    )

    top_weight = ranked[0][1]
    tied = [action for action, weight in ranked if weight == top_weight]

    if len(tied) > 1:
        return None, [action for action, _ in ranked]

    return tied[0], []


def resolve_target(linguistic, visual):
    """
    Returns (object_id, reason).

    Each candidate scores one point per supplied color or position cue
    it satisfies. The unique highest-scoring candidate is selected if it
    satisfies at least one cue. reason is None when resolved, otherwise
    "ambiguous" (tied candidates) or "no_match" (no cue satisfied).
    With no visual cues, a single candidate is selected directly.
    """
    color = linguistic["color_cue"]
    position = linguistic["position_cue"]

    if not color and not position:
        if len(visual) == 1:
            return visual[0]["object_id"], None

        return None, "ambiguous"

    scores = {}

    for candidate in visual:
        score = 0

        if color and color in candidate["colors"]:
            score += 1

        if position and position == candidate["position"]:
            score += 1

        scores[candidate["object_id"]] = score

    best_score = max(scores.values())

    if best_score == 0:
        return None, "no_match"

    best = [oid for oid, score in scores.items() if score == best_score]

    if len(best) > 1:
        return None, "ambiguous"

    return best[0], None


def build_clarification(action, suggestions, linguistic,
                        target, target_label):
    action_unresolved = action is None
    target_unresolved = target is None

    if action_unresolved and target_unresolved:
        return "Which editing action and target did you intend?"

    if target_unresolved:
        return (
            f"Could you clarify which {target_label} "
            "you want to edit?"
        )

    if action_unresolved:
        if len(suggestions) >= 3:
            return (
                f"Would you like to {suggestions[0]}, "
                f"{suggestions[1]}, or {suggestions[2]} "
                f"the {target_label}?"
            )

        if len(suggestions) == 2:
            return (
                f"Would you like to {suggestions[0]} or "
                f"{suggestions[1]} the {target_label}?"
            )

        return "Could you clarify the intended editing action?"

    return None


def enhanced_rule_based_inference(image_id, instruction):
    annotations = load_annotations(image_id)

    linguistic = extract_linguistic_evidence(
        instruction,
        get_object_labels(annotations)
    )

    action, suggestions = resolve_action(linguistic)
    target_label = linguistic["target_label"]

    visual = []
    target = None
    target_reason = "no_label"

    if target_label is not None:
        candidates = get_candidates(annotations, target_label)

        if candidates:
            visual = [
                extract_visual_evidence(candidate, annotations)
                for candidate in candidates
            ]

            target, target_reason = resolve_target(
                linguistic,
                visual
            )
        else:
            target_reason = "no_candidates"

    if target_label is None:
        clarification = (
            "Which object in the image would you like to edit?"
        )
    else:
        clarification = build_clarification(
            action,
            suggestions,
            linguistic,
            target,
            target_label
        )

    return {
        "instruction": instruction,
        "linguistic_evidence": linguistic,
        "visual_evidence": visual,
        "action_suggestions": suggestions,
        "target_resolution": target_reason,
        "inferred_action": action,
        "inferred_target": target,
        "status": (
            "ready" if clarification is None
            else "clarification_required"
        ),
        "clarification": clarification
    }


if __name__ == "__main__":
    for instruction in [
        "Remove the man wearing red",
        "Make the clock stand out",
        "Get rid of the man wearing red on the right"
    ]:
        result = enhanced_rule_based_inference(
            image_id=1,
            instruction=instruction
        )

        print(json.dumps(result, indent=4))