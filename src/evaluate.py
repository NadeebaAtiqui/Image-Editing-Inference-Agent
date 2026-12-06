import time

from inference import infer_edit
from baselines import (
    rule_based_inference,
    enhanced_rule_based_inference
)


TEST_CASES = [
    # Explicit instructions
    {
        "category": "explicit",
        "image_id": 1,
        "instruction": "Remove the man wearing red",
        "expected_action": "remove",
        "expected_target": 3798577
    },
    {
        "category": "explicit",
        "image_id": 1,
        "instruction": "Blur the man on the right",
        "expected_action": "blur",
        "expected_target": 3798576
    },
    {
        "category": "explicit",
        "image_id": 1,
        "instruction": "Brighten the man on the left",
        "expected_action": "brighten",
        "expected_target": 3798577
    },
    {
        "category": "explicit",
        "image_id": 1,
        "instruction": "Darken the man wearing brown",
        "expected_action": "darken",
        "expected_target": 3798576
    },
    {
        "category": "explicit",
        "image_id": 1,
        "instruction": "Sharpen the clock",
        "expected_action": "sharpen",
        "expected_target": 1058498
    },

    # Combined visual evidence
    {
        "category": "combined",
        "image_id": 1,
        "instruction": "Remove the man wearing red on the left",
        "expected_action": "remove",
        "expected_target": 3798577
    },
    {
        "category": "combined",
        "image_id": 1,
        "instruction": "Blur the man wearing brown on the right",
        "expected_action": "blur",
        "expected_target": 3798576
    },

    # Implicit instructions
    {
        "category": "implicit",
        "image_id": 1,
        "instruction": "Get rid of the man wearing red",
        "expected_action": "remove",
        "expected_target": 3798577
    },
    {
        "category": "implicit",
        "image_id": 1,
        "instruction": "Make the clock bigger",
        "expected_action": "resize",
        "expected_target": 1058498
    },
    {
        "category": "implicit",
        "image_id": 1,
        "instruction": "Make the clock darker",
        "expected_action": "darken",
        "expected_target": 1058498
    },

    # Ambiguous instructions
    {
        "category": "ambiguous",
        "image_id": 1,
        "instruction": "Remove the man",
        "expected_action": "remove",
        "expected_target": None
    },
    {
        "category": "ambiguous",
        "image_id": 1,
        "instruction": "Remove the man wearing gray",
        "expected_action": "remove",
        "expected_target": None
    },
    {
        "category": "ambiguous",
        "image_id": 1,
        "instruction": "Make the clock stand out",
        "expected_action": None,
        "expected_target": 1058498
    },

    # Conflicting or unmatched evidence
    {
        "category": "conflicting",
        "image_id": 1,
        "instruction": "Remove the man wearing red on the right",
        "expected_action": "remove",
        "expected_target": None
    },
    {
        "category": "conflicting",
        "image_id": 1,
        "instruction": "Remove the man wearing purple",
        "expected_action": "remove",
        "expected_target": None
    }
]


# Held-out evaluation cases. Expected answers are based on what the
# images actually show (checked visually), not on the annotations, so
# annotation noise can cause genuine failures. Nothing is tuned on
# these cases.
HELDOUT_TEST_CASES = [
    # Image 7: three books. 1060407 is a white notebook on the left
    # (annotated "red" because of a red pen lying on it), 1060434 is
    # an open book right of center with no color annotation, and
    # 5172 is a purple book on the right.
    {
        "category": "explicit",
        "image_id": 7,
        "instruction": "Remove the purple book",
        "expected_action": "remove",
        "expected_target": 5172
    },
    {
        "category": "explicit",
        "image_id": 7,
        "instruction": "Remove the book on the left",
        "expected_action": "remove",
        "expected_target": 1060407
    },
    {
        "category": "combined",
        "image_id": 7,
        "instruction": "Blur the purple book on the right",
        "expected_action": "blur",
        "expected_target": 5172
    },
    {
        "category": "implicit",
        "image_id": 7,
        "instruction": "Get rid of the purple book",
        "expected_action": "remove",
        "expected_target": 5172
    },
    {
        "category": "ambiguous",
        "image_id": 7,
        "instruction": "Remove the book",
        "expected_action": "remove",
        "expected_target": None
    },
    {
        "category": "ambiguous",
        "image_id": 7,
        "instruction": "Remove the book on the right",
        "expected_action": "remove",
        "expected_target": None
    },
    {
        "category": "ambiguous",
        "image_id": 7,
        "instruction": "Make the purple book stand out",
        "expected_action": None,
        "expected_target": 5172
    },
    {
        # Judgment call: "less distracting" plausibly means blur,
        # darken, or remove, so clarification is the expected behavior.
        "category": "ambiguous",
        "image_id": 7,
        "instruction": "Make the book on the left less distracting",
        "expected_action": None,
        "expected_target": 1060407
    },
    {
        "category": "conflicting",
        "image_id": 7,
        "instruction": "Remove the purple book on the left",
        "expected_action": "remove",
        "expected_target": None
    },
    {
        # The notebook is visibly white, but its only color evidence
        # is "red" from an overlapping region phrase.
        "category": "annotation_noise",
        "image_id": 7,
        "instruction": "Remove the white book on the left",
        "expected_action": "remove",
        "expected_target": 1060407
    },

    # Image 12: two computer keyboards. 1024187 is black on the left,
    # 1024220 is white on the right.
    {
        "category": "explicit",
        "image_id": 12,
        "instruction": "Remove the white computer keyboard",
        "expected_action": "remove",
        "expected_target": 1024220
    },
    {
        "category": "explicit",
        "image_id": 12,
        "instruction": "Delete the computer keyboard on the right",
        "expected_action": "remove",
        "expected_target": 1024220
    },
    {
        "category": "combined",
        "image_id": 12,
        "instruction": "Brighten the black computer keyboard on the left",
        "expected_action": "brighten",
        "expected_target": 1024187
    },
    {
        "category": "implicit",
        "image_id": 12,
        "instruction": "Make the white computer keyboard smaller",
        "expected_action": "resize",
        "expected_target": 1024220
    },
    {
        "category": "ambiguous",
        "image_id": 12,
        "instruction": "Remove the computer keyboard",
        "expected_action": "remove",
        "expected_target": None
    },
    {
        "category": "conflicting",
        "image_id": 12,
        "instruction": "Remove the black computer keyboard on the right",
        "expected_action": "remove",
        "expected_target": None
    },
    {
        # Natural phrasing: "keyboard" rather than the annotation
        # label "computer keyboard".
        "category": "vocabulary",
        "image_id": 12,
        "instruction": "Darken the keyboard on the left",
        "expected_action": "darken",
        "expected_target": 1024187
    }
]


def evaluate(test_cases, inference_function, model_name):
    action_correct = 0
    target_correct = 0
    joint_correct = 0
    clarification_correct = 0
    total_time = 0

    category_results = {}

    print(f"\n========== {model_name} ==========")

    for case in test_cases:
        start = time.perf_counter()

        result = inference_function(
            case["image_id"],
            case["instruction"]
        )

        elapsed = time.perf_counter() - start
        total_time += elapsed

        predicted_action = result["inferred_action"]
        predicted_target = result["inferred_target"]

        action_match = (
            predicted_action == case["expected_action"]
        )

        target_match = (
            predicted_target == case["expected_target"]
        )

        joint_match = action_match and target_match

        expected_clarification = (
            case["expected_action"] is None
            or case["expected_target"] is None
        )

        predicted_clarification = (
            predicted_action is None
            or predicted_target is None
        )

        clarification_match = (
            expected_clarification == predicted_clarification
        )

        action_correct += int(action_match)
        target_correct += int(target_match)
        joint_correct += int(joint_match)
        clarification_correct += int(clarification_match)

        category = case["category"]

        if category not in category_results:
            category_results[category] = {
                "correct": 0,
                "total": 0
            }

        category_results[category]["total"] += 1
        category_results[category]["correct"] += int(
            joint_match
        )

        print(f"\nCategory: {category}")
        print(f"Instruction: {case['instruction']}")
        print(f"Predicted action: {predicted_action}")
        print(f"Predicted target: {predicted_target}")

        if "posterior_probability" in result:
            print(
                f"Posterior: "
                f"{result['posterior_probability']}"
            )

        if result.get("clarification"):
            print(
                f"Clarification: "
                f"{result['clarification']}"
            )

        print(f"Inference time: {elapsed * 1000:.2f} ms")
        print(f"Result: {'PASS' if joint_match else 'FAIL'}")

    total = len(test_cases)

    return {
        "action_accuracy": action_correct / total,
        "target_accuracy": target_correct / total,
        "joint_accuracy": joint_correct / total,
        "clarification_accuracy": clarification_correct / total,
        "average_time_ms": total_time / total * 1000,
        "category_results": category_results
    }


MODELS = [
    ("Bayesian", infer_edit),
    ("Rule-Based", rule_based_inference),
    ("Enhanced Rules", enhanced_rule_based_inference)
]


def compare_models(test_cases, models=MODELS):
    results = {
        name: evaluate(test_cases, function, name)
        for name, function in models
    }

    names = [name for name, _ in models]
    width = 28 + 16 * len(names)

    print("\n========== Model Comparison ==========")
    print(f"Total test cases: {len(test_cases)}\n")

    print(f"{'Metric':<28}"
          + "".join(f"{name:>16}" for name in names))
    print("-" * width)

    metrics = {
        "action_accuracy": "Action accuracy",
        "target_accuracy": "Target accuracy",
        "joint_accuracy": "Joint accuracy",
        "clarification_accuracy": "Clarification accuracy"
    }

    for key, label in metrics.items():
        print(f"{label:<28}"
              + "".join(f"{results[n][key]:>16.2%}" for n in names))

    print(f"{'Average time (ms)':<28}"
          + "".join(
              f"{results[n]['average_time_ms']:>16.2f}" for n in names
          ))

    print("\n========== Accuracy by Category ==========")

    print(f"{'Category':<28}"
          + "".join(f"{name:>16}" for name in names))
    print("-" * width)

    first = results[names[0]]["category_results"]

    for category in first:
        row = ""

        for n in names:
            c = results[n]["category_results"][category]
            row += f"{c['correct'] / c['total']:>16.2%}"

        print(f"{category:<28}" + row)

    return results


TEST_SETS = {
    "dev": TEST_CASES,
    "heldout": HELDOUT_TEST_CASES
}


if __name__ == "__main__":
    import sys

    # Usage: python evaluate.py [dev|heldout]   (default: dev)
    set_name = sys.argv[1] if len(sys.argv) > 1 else "dev"

    if set_name not in TEST_SETS:
        raise SystemExit(
            f"Unknown test set '{set_name}'. "
            f"Choose from: {', '.join(TEST_SETS)}"
        )

    print(f"Evaluating test set: {set_name}")
    compare_models(TEST_SETS[set_name])