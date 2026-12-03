import time

from inference import infer_edit
from baselines import rule_based_inference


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


def compare_models(test_cases):
    bayesian = evaluate(
        test_cases,
        infer_edit,
        "Bayesian Inference"
    )

    baseline = evaluate(
        test_cases,
        rule_based_inference,
        "Rule-Based Baseline"
    )

    print("\n========== Model Comparison ==========")
    print(f"Total test cases: {len(test_cases)}\n")

    print(
        f"{'Metric':<28}"
        f"{'Bayesian':>15}"
        f"{'Rule-Based':>15}"
    )

    print("-" * 58)

    metrics = {
        "action_accuracy": "Action accuracy",
        "target_accuracy": "Target accuracy",
        "joint_accuracy": "Joint accuracy",
        "clarification_accuracy": "Clarification accuracy"
    }

    for key, label in metrics.items():
        print(
            f"{label:<28}"
            f"{bayesian[key]:>15.2%}"
            f"{baseline[key]:>15.2%}"
        )

    print(
        f"{'Average time (ms)':<28}"
        f"{bayesian['average_time_ms']:>15.2f}"
        f"{baseline['average_time_ms']:>15.2f}"
    )

    print("\n========== Accuracy by Category ==========")

    print(
        f"{'Category':<28}"
        f"{'Bayesian':>15}"
        f"{'Rule-Based':>15}"
    )

    print("-" * 58)

    for category in bayesian["category_results"]:
        b = bayesian["category_results"][category]
        r = baseline["category_results"][category]

        b_accuracy = b["correct"] / b["total"]
        r_accuracy = r["correct"] / r["total"]

        print(
            f"{category:<28}"
            f"{b_accuracy:>15.2%}"
            f"{r_accuracy:>15.2%}"
        )


if __name__ == "__main__":
    compare_models(TEST_CASES)