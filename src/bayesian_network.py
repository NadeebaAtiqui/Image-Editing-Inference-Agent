from itertools import product


IMPLICIT_ACTION_WEIGHTS = {
    "stand out": {
        "brighten": 5,
        "sharpen": 5,
        "recolor": 3
    },
    "less distracting": {
        "blur": 5,
        "darken": 4,
        "remove": 2
    },
    "more visible": {
        "brighten": 6,
        "sharpen": 4
    },
    "softer": {"blur": 10},
    "get rid of": {"remove": 10},
    "bigger": {"resize": 10},
    "smaller": {"resize": 10},
    "more vibrant": {"recolor": 10},
    "lighter": {"brighten": 10},
    "darker": {"darken": 10}
}


# Likelihood that an observed visual cue would "match" if the user's
# description fits none of the candidates (the null target). It sits
# between a contradicted cue (0.1) and a matching cue (0.9), so that:
#   - a candidate that contradicts every observed cue loses to the null
#     target, and the agent asks instead of acting;
#   - a candidate supported by at least one cue still beats the null
#     target when two cues are observed and one is contradicted
#     (0.9 x 0.1 = 0.09 > 0.2 x 0.2 = 0.04).
# This is a heuristic, not a learned value.
NULL_CUE_LIKELIHOOD = 0.2


class BayesianNetwork:
    def __init__(self):
        self.variables = {}
        self.parents = {}
        self.cpts = {}

    def add_variable(self, name, domain, parents=None):
        self.variables[name] = domain
        self.parents[name] = parents if parents else []

    def add_cpt(self, variable, cpt):
        self.cpts[variable] = cpt


def build_network(candidate_ids, candidate_evidence=None,
                  null_target=None):
    """
    candidate_ids: object IDs of the candidate targets.
    candidate_evidence: per-candidate color/spatial match flags.
    null_target: optional extra target value meaning "the description
        fits none of the candidates". Its visual likelihoods are
        NULL_CUE_LIKELIHOOD for every cue.
    """
    if not candidate_ids:
        raise ValueError("At least one candidate is required.")

    candidate_evidence = candidate_evidence or {}

    if null_target is not None:
        candidate_ids = list(candidate_ids) + [null_target]

    network = BayesianNetwork()

    actions = [
        "remove", "brighten", "darken", "recolor",
        "blur", "sharpen", "resize", "move", "crop"
    ]

    goals = ["remove", "enhance", "modify"]

    goal_actions = {
        "remove": ["remove"],
        "enhance": ["brighten", "darken", "sharpen"],
        "modify": ["recolor", "blur", "resize", "move", "crop"]
    }

    linguistic_cues = (
        actions
        + list(IMPLICIT_ACTION_WEIGHTS)
        + ["unknown"]
    )

    network.add_variable("L", linguistic_cues)
    network.add_variable("G", goals, parents=["L"])
    network.add_variable("A", actions, parents=["G", "L"])
    network.add_variable("T", candidate_ids, parents=["G"])
    network.add_variable("C", ["match", "no_match"], parents=["T"])
    network.add_variable("S", ["match", "no_match"], parents=["T"])

    # Linguistic cue prior
    network.add_cpt("L", {
        (l,): 1 / len(linguistic_cues)
        for l in linguistic_cues
    })

    # Editing goal CPT
    goal_cpt = {}

    for l in linguistic_cues:
        weights = {}

        for g in goals:
            if l == "unknown":
                weights[g] = 1.0

            elif l in IMPLICIT_ACTION_WEIGHTS:
                implicit_weights = IMPLICIT_ACTION_WEIGHTS[l]

                weights[g] = 1.0 + sum(
                    implicit_weights.get(a, 0)
                    for a in goal_actions[g]
                )

            elif l in goal_actions[g]:
                weights[g] = 8.0

            else:
                weights[g] = 1.0

        total = sum(weights.values())

        for g in goals:
            goal_cpt[(g, l)] = weights[g] / total

    network.add_cpt("G", goal_cpt)

    # Editing action CPT
    action_cpt = {}

    for g in goals:
        for l in linguistic_cues:
            weights = {}

            for a in actions:
                weight = 1.0

                if l != "unknown":
                    if a in goal_actions[g]:
                        weight *= 4.0

                    if a == l:
                        weight *= 8.0

                    if l in IMPLICIT_ACTION_WEIGHTS:
                        weight *= IMPLICIT_ACTION_WEIGHTS[l].get(
                            a, 1.0
                        )

                weights[a] = weight

            total = sum(weights.values())

            for a in actions:
                action_cpt[(a, g, l)] = weights[a] / total

    network.add_cpt("A", action_cpt)

    # Uniform candidate target prior
    target_cpt = {}

    for g in goals:
        for t in candidate_ids:
            target_cpt[(t, g)] = 1 / len(candidate_ids)

    network.add_cpt("T", target_cpt)

    # Candidate-level visual likelihoods
    color_cpt = {}
    spatial_cpt = {}

    for t in candidate_ids:
        if null_target is not None and t == null_target:
            color_cpt[("match", t)] = NULL_CUE_LIKELIHOOD
            color_cpt[("no_match", t)] = 1 - NULL_CUE_LIKELIHOOD
            spatial_cpt[("match", t)] = NULL_CUE_LIKELIHOOD
            spatial_cpt[("no_match", t)] = 1 - NULL_CUE_LIKELIHOOD
            continue

        evidence = candidate_evidence.get(t, {})

        color_match = evidence.get("color_match")
        spatial_match = evidence.get("spatial_match")

        color_probability = (
            0.9 if color_match is True
            else 0.1 if color_match is False
            else 0.5
        )

        spatial_probability = (
            0.9 if spatial_match is True
            else 0.1 if spatial_match is False
            else 0.5
        )

        color_cpt[("match", t)] = color_probability
        color_cpt[("no_match", t)] = 1 - color_probability

        spatial_cpt[("match", t)] = spatial_probability
        spatial_cpt[("no_match", t)] = 1 - spatial_probability

    network.add_cpt("C", color_cpt)
    network.add_cpt("S", spatial_cpt)

    return network


def validate_cpts(network):
    for variable, domain in network.variables.items():
        parents = network.parents[variable]

        parent_domains = [
            network.variables[parent]
            for parent in parents
        ]

        cpt = network.cpts[variable]

        for assignment in product(*parent_domains):
            probabilities = [
                cpt[(value,) + assignment]
                for value in domain
            ]

            if not all(0 <= p <= 1 for p in probabilities):
                raise ValueError(
                    f"Invalid probability in CPT for {variable}"
                )

            if abs(sum(probabilities) - 1.0) > 1e-9:
                raise ValueError(
                    f"CPT for {variable} is not normalized"
                )

        print(f"CPT for {variable}: VALID")

    return True


if __name__ == "__main__":
    candidate_evidence = {
        3798576: {
            "color_match": False,
            "spatial_match": None
        },
        3798577: {
            "color_match": True,
            "spatial_match": None
        }
    }

    network = build_network(
        [3798576, 3798577],
        candidate_evidence
    )

    validate_cpts(network)