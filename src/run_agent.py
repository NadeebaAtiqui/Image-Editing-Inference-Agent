"""
Run the editing agent on any image.

Usage (from src/):
    python run_agent.py path\\to\\photo.jpg "remove the man in red on the left"
    python run_agent.py path\\to\\photo.jpg "make the dog stand out" --show
    python run_agent.py path\\to\\photo.jpg "blur the car" --json

--show      draws the candidate boxes and the selected target's mask
--json      prints the full inference result as JSON
--no-masks  skips SAM segmentation (faster; no mask file)

The edit command is saved to outputs/<image>_command.json, and the
target's mask to outputs/<image>_target<N>_mask.png.
"""

import argparse
import json
import time

from inference import infer_with_provider
from providers import ImageProvider
from edit_command import build_edit_command


def summarize(result):
    linguistic = result["linguistic_evidence"]

    print(f"\nInstruction: {result['instruction']}")
    print(
        f"Parsed: target={linguistic['target_label']!r} "
        f"action={linguistic['action_cue']!r} "
        f"implicit={linguistic['implicit_cue']!r} "
        f"color={linguistic['color_cue']!r} "
        f"position={linguistic['position_cue']!r}"
    )

    print(f"\nCandidates found: {len(result['visual_evidence'])}")

    for candidate in result["visual_evidence"]:
        probability = result["target_posterior"].get(
            candidate["object_id"], 0.0
        )

        print(
            f"  #{candidate['object_id']}  "
            f"detector={candidate.get('score', '-')}  "
            f"position={candidate['position']:<6}  "
            f"colors={', '.join(candidate['colors']) or '-'}  "
            f"P(target)={probability:.2f}"
        )

    if "none" in result["target_posterior"]:
        print(
            f"  none of these  "
            f"P(target)={result['target_posterior']['none']:.2f}"
        )

    print(f"\nStatus: {result['status']}")
    print(f"Action: {result['inferred_action']}")
    print(f"Target: {result['inferred_target']}")

    if result.get("target_box"):
        print(f"Target box: {result['target_box']}")

    if result["clarification"]:
        print(f"Clarification: {result['clarification']}")


def print_command(command):
    print("\n----- Edit command -----")
    print(f"Status: {command['status']}")

    if command["clarification"]:
        print(f"Question: {command['clarification']}")

    print(f"Action: {command['action']}")

    if command["target"]:
        target = command["target"]
        print(
            f"Target: {target['label']} #{target['object_id']}  "
            f"box={target['box']}"
        )
        print(f"Mask: {target['mask_path'] or '-'}")

    print(f"Parameters: {json.dumps(command['parameters'])}")

    if command.get("command_path"):
        print(f"Saved: {command['command_path']}")


def show(image_path, result, mask=None):
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from PIL import Image

    image = Image.open(image_path)
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image)

    if mask is not None:
        overlay = np.zeros((*mask.shape, 4))
        overlay[mask] = (0.0, 1.0, 0.0, 0.4)
        ax.imshow(overlay)

    for candidate in result["visual_evidence"]:
        x0, y0, x1, y1 = candidate["box"]
        selected = candidate["object_id"] == result["inferred_target"]
        color = "lime" if selected else "red"

        ax.add_patch(patches.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            linewidth=3 if selected else 1.5,
            edgecolor=color,
            facecolor="none"
        ))

        probability = result["target_posterior"].get(
            candidate["object_id"], 0.0
        )

        ax.text(
            x0, y0,
            f"#{candidate['object_id']} {probability:.2f}",
            color="black",
            fontsize=9,
            bbox=dict(facecolor=color, alpha=0.8)
        )

    ax.set_title(
        f"{result['instruction']}  ->  {result['status']}"
    )
    ax.axis("off")
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Infer an image edit from a natural-language "
                    "instruction."
    )
    parser.add_argument("image", help="path to the image file")
    parser.add_argument("instruction", help="editing instruction")
    parser.add_argument("--show", action="store_true",
                        help="display candidate boxes")
    parser.add_argument("--json", action="store_true",
                        help="print the full result as JSON")
    parser.add_argument("--no-masks", action="store_true",
                        help="skip SAM segmentation")
    args = parser.parse_args()

    start = time.perf_counter()

    provider = ImageProvider(args.image, use_masks=not args.no_masks)
    result = infer_with_provider(provider, args.instruction)
    command = build_edit_command(result, provider)

    elapsed = time.perf_counter() - start

    if args.json:
        print(json.dumps(result, indent=4, default=str))
    else:
        summarize(result)

    print_command(command)
    print(f"\nTime: {elapsed:.1f} s")

    if args.show:
        show(
            args.image,
            result,
            provider.masks.get(result["inferred_target"])
        )


if __name__ == "__main__":
    main()