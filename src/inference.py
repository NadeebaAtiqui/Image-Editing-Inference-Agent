import json
import math

from bayesian_network import build_network

from variable_elimination import (
    variable_elimination,
    map_inference
)


# Target value meaning "no candidate fits". Used as the placeholder when
# no candidate object exists, and as the null target when the user's
# description may fit none of the candidates.
NO_TARGET = "none"


# Retained for the rule-based baseline
def resolve_visual_evidence(linguistic, candidates):
    color = linguistic["color_cue"]
    position = linguistic["position_cue"]

    if not color and not position:
        if len(candidates) == 1:
            return candidates[0]["object_id"]

        return "ambiguous"

    scores = {}

    for candidate in candidates:
        score = 0

        if color and color in candidate["colors"]:
            score += 1

        if position and position == candidate["position"]:
            score += 1

        scores[candidate["object_id"]] = score

    highest_score = max(scores.values())

    if highest_score == 0:
        return "unknown"

    best_candidates = [
        object_id
        for object_id, score in scores.items()
        if score == highest_score
    ]

    if len(best_candidates) == 1:
        return best_candidates[0]

    return "ambiguous"


def build_candidate_evidence(linguistic, visual):
    color = linguistic["color_cue"]
    position = linguistic["position_cue"]

    candidate_evidence = {}

    for candidate in visual:
        candidate_evidence[candidate["object_id"]] = {
            "color_match": (
                color in candidate["colors"]
                if color else None
            ),
            "spatial_match": (
                position == candidate["position"]
                if position else None
            )
        }

    return candidate_evidence


def marginal_distribution(posterior, variable):
    index = posterior.variables.index(variable)
    distribution = {}

    for assignment, probability in posterior.table.items():
        value = assignment[index]

        distribution[value] = (
            distribution.get(value, 0.0) + probability
        )

    return distribution


def is_ambiguous(distribution, margin=0.1):
    probabilities = sorted(
        distribution.values(),
        reverse=True
    )

    if len(probabilities) < 2:
        return False

    difference = probabilities[0] - probabilities[1]

    return difference < margin or math.isclose(
        difference, margin, abs_tol=1e-9
    )


def select_linguistic_cue(linguistic):
    # Explicit cues take precedence; synonyms are normalized
    action_cue = linguistic["action_cue"]
    implicit_cue = linguistic["implicit_cue"]

    if action_cue in ["delete", "erase"]:
        action_cue = "remove"

    return action_cue or implicit_cue or "unknown"


def infer_without_target(instruction, linguistic):
    """
    Handles instructions whose target object is missing from the image
    or was not recognized. The action is still inferred, using a network
    with a single placeholder target and no visual evidence, so the
    action posterior is the same as it would be for any uninformative
    target. The agent then asks which object the user meant.
    """
    linguistic_cue = select_linguistic_cue(linguistic)

    network = build_network([NO_TARGET])

    evidence = {"L": linguistic_cue}

    posterior = variable_elimination(
        network,
        query_variables=["A"],
        evidence=evidence
    )

    action_posterior = marginal_distribution(posterior, "A")

    action_ambiguous = (
        linguistic_cue == "unknown"
        or is_ambiguous(action_posterior)
    )

    best_action = max(
        action_posterior,
        key=action_posterior.get
    )

    target_label = linguistic["target_label"]

    if target_label is None:
        clarification = (
            "Which object in the image would you like to edit?"
        )
    else:
        clarification = (
            f"I couldn't find a {target_label} in the image. "
            "Which object would you like to edit?"
        )

    return {
        "instruction": instruction,
        "linguistic_evidence": linguistic,
        "visual_evidence": [],
        "candidate_evidence": {},
        "observed_evidence": evidence,

        "action_posterior": {
            key: round(value, 6)
            for key, value in action_posterior.items()
        },

        "target_posterior": {},

        "inferred_action": (
            None if action_ambiguous else best_action
        ),

        "inferred_target": None,

        # No action-target assignment exists without a target
        "posterior_probability": None,

        "status": "clarification_required",
        "clarification": clarification
    }


def infer_edit(image_id, instruction):
    """Visual Genome entry point, used by evaluation."""
    from providers import VisualGenomeProvider

    return infer_with_provider(
        VisualGenomeProvider(image_id),
        instruction
    )


def infer_edit_image(image_path, instruction, detector=None):
    """Entry point for any image file."""
    from providers import ImageProvider

    return infer_with_provider(
        ImageProvider(image_path, detector=detector),
        instruction
    )


def infer_with_provider(provider, instruction):
    linguistic = provider.extract_linguistic(instruction)

    target_label = linguistic["target_label"]

    visual = (
        provider.get_visual_candidates(target_label)
        if target_label is not None else []
    )

    if not visual:
        return infer_without_target(instruction, linguistic)

    candidate_evidence = build_candidate_evidence(
        linguistic,
        visual
    )

    candidate_ids = [
        candidate["object_id"]
        for candidate in visual
    ]

    # Include a null target whenever a visual cue is observed, so the
    # posterior itself can express "this description fits none of the
    # candidates" instead of relying on a hard conflict rule.
    has_visual_cue = bool(
        linguistic["color_cue"] or linguistic["position_cue"]
    )

    network = build_network(
        candidate_ids,
        candidate_evidence,
        null_target=NO_TARGET if has_visual_cue else None
    )

    linguistic_cue = select_linguistic_cue(linguistic)

    evidence = {
        "L": linguistic_cue
    }

    if linguistic["color_cue"]:
        evidence["C"] = "match"

    if linguistic["position_cue"]:
        evidence["S"] = "match"

    posterior = variable_elimination(
        network,
        query_variables=["A", "T"],
        evidence=evidence
    )

    result = map_inference(posterior)

    action_posterior = marginal_distribution(
        posterior, "A"
    )

    target_posterior = marginal_distribution(
        posterior, "T"
    )

    # Detect action and target ambiguity
    action_ambiguous = (
        linguistic_cue == "unknown"
        or is_ambiguous(action_posterior)
    )

    best_target = max(target_posterior, key=target_posterior.get)

    # The null target winning means no candidate fits the description
    no_fitting_target = best_target == NO_TARGET

    target_ambiguous = (
        is_ambiguous(target_posterior) or no_fitting_target
    )

    clarification_required = (
        action_ambiguous or target_ambiguous
    )

    clarification = None

    if action_ambiguous and target_ambiguous:
        clarification = (
            "Which editing action and target did you intend?"
        )

    elif no_fitting_target:
        clarification = (
            f"I couldn't find a {target_label} matching that "
            "description. Which one did you mean?"
        )

    elif target_ambiguous:
        clarification = (
            f"Could you clarify which {target_label} "
            "you want to edit?"
        )

    elif action_ambiguous:
        # Suggest the three most probable actions
        ranked_actions = sorted(
            action_posterior.items(),
            key=lambda item: item[1],
            reverse=True
        )

        if linguistic_cue == "unknown":
            clarification = (
                "Could you clarify the intended editing action?"
            )
        else:
            suggestions = [
                action for action, probability
                in ranked_actions[:3]
            ]

            clarification = (
                f"Would you like to {suggestions[0]}, "
                f"{suggestions[1]}, or {suggestions[2]} "
                f"the {target_label}?"
            )

    return {
        "instruction": instruction,
        "linguistic_evidence": linguistic,
        "visual_evidence": visual,
        "candidate_evidence": candidate_evidence,
        "observed_evidence": evidence,

        "action_posterior": {
            key: round(value, 6)
            for key, value in action_posterior.items()
        },

        "target_posterior": {
            key: round(value, 6)
            for key, value in target_posterior.items()
        },

        "inferred_action": (
            None if action_ambiguous
            else result["assignment"]["A"]
        ),

        "inferred_target": (
            None if target_ambiguous
            else best_target
        ),

        "target_box": (
            None if target_ambiguous
            else next(
                candidate.get("box") for candidate in visual
                if candidate["object_id"] == best_target
            )
        ),

        "posterior_probability": round(
            result["probability"], 6
        ),

        "status": (
            "clarification_required"
            if clarification_required
            else "ready"
        ),

        "clarification": clarification
    }


if __name__ == "__main__":
    result = infer_edit(
        image_id=1,
        instruction="Get rid of the man wearing red"
    )

    print(json.dumps(result, indent=4))