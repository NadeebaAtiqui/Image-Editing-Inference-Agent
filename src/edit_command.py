"""
Structured edit commands.

Turns an inference result into a self-contained JSON command that an
executor (the Photoshop UXP plugin, later) can carry out without
re-running any inference:

{
    "schema_version": "1.0",
    "status": "ready" | "clarification_required",
    "clarification": null | "question for the user",
    "instruction": "...",
    "image": {"path": ..., "width": ..., "height": ...},
    "action": "remove" | "brighten" | ... | null,
    "target": {
        "label": "man", "object_id": 1,
        "box": {"x": ..., "y": ..., "width": ..., "height": ...},
        "mask_path": "...png" | null, "mask_score": 0.97,
        "detector_score": 0.83
    } | null,
    "parameters": {...},          # action-specific, see build_parameters
    "confidence": {"action": 0.75, "target": 0.75}
}

Parameter values are defaults scaled by intensity words ("slightly",
"a lot") or read from the instruction ("50% bigger"). They are
heuristic starting points, not calibrated values.
"""

import json
import re
from pathlib import Path


SCHEMA_VERSION = "1.0"

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

COLOR_HEX = {
    "red": "#D32F2F", "orange": "#F57C00", "yellow": "#FBC02D",
    "green": "#388E3C", "blue": "#1976D2", "purple": "#7B1FA2",
    "pink": "#E91E63", "brown": "#6D4C41", "black": "#212121",
    "white": "#FAFAFA", "gray": "#9E9E9E"
}

STRONG_WORDS = [
    "a lot", "much", "very", "significantly", "really", "way",
    "drastically", "heavily", "strongly", "dramatically"
]

WEAK_WORDS = [
    "slightly", "a bit", "a little", "a touch", "subtly",
    "somewhat", "a tad"
]


def intensity(text):
    """1.0 by default, 2.0 for strong wording, 0.5 for weak wording."""
    if any(re.search(rf"\b{re.escape(w)}\b", text) for w in WEAK_WORDS):
        return 0.5

    if any(re.search(rf"\b{re.escape(w)}\b", text) for w in STRONG_WORDS):
        return 2.0

    return 1.0


def resize_scale(text):
    """Scale factor for resize, or None if the direction is unknown."""
    if re.search(r"\b(double|twice)\b", text):
        return 2.0
    if re.search(r"\btriple\b", text):
        return 3.0
    if re.search(r"\bhalf\b", text):
        return 0.5

    bigger = re.search(r"\b(bigger|larger|enlarge|grow|increase)\b", text)
    smaller = re.search(r"\b(smaller|shrink|reduce|decrease)\b", text)

    percent = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    amount = float(percent.group(1)) / 100 if percent else None

    if bigger:
        return round(1 + (amount if amount else 0.25 * intensity(text)), 3)

    if smaller:
        if amount is not None:
            return round(max(0.05, 1 - amount), 3)
        return round(1 / (1 + 0.25 * intensity(text)), 3)

    return None


def box_dict(box):
    x0, y0, x1, y1 = box
    return {
        "x": int(round(x0)), "y": int(round(y0)),
        "width": int(round(x1 - x0)), "height": int(round(y1 - y0))
    }


def expanded_box(box, fraction, width, height):
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * fraction, (y1 - y0) * fraction

    return (
        max(0, x0 - dx), max(0, y0 - dy),
        min(width, x1 + dx), min(height, y1 + dy)
    )


def build_parameters(action, linguistic, text, target_box, image_size):
    """
    Returns (parameters, missing) where missing names a required
    parameter that the instruction did not supply.
    """
    width, height = image_size
    factor = intensity(text)

    if action == "remove":
        return {"method": "content_aware_fill", "expand_px": 6}, None

    if action in ("brighten", "darken"):
        sign = 1 if action == "brighten" else -1
        return {
            "brightness": sign * min(150, round(30 * factor))
        }, None

    if action == "blur":
        return {
            "type": "gaussian",
            "radius_px": round(6 * factor, 1)
        }, None

    if action == "sharpen":
        return {
            "type": "unsharp_mask",
            "amount_percent": min(500, round(80 * factor)),
            "radius_px": 1.0,
            "threshold": 0
        }, None

    if action == "recolor":
        color = linguistic.get("new_color")

        if color is None:
            return {"color": None}, "color"

        return {"color": color, "hex": COLOR_HEX[color]}, None

    if action == "resize":
        scale = resize_scale(text)

        if scale is None:
            return {"scale": None}, "scale"

        return {"scale": scale, "anchor": "center"}, None

    if action == "move":
        direction = linguistic.get("destination")

        if direction is None:
            return {"direction": None}, "direction"

        return {
            "direction": direction,
            "distance_px": round(0.1 * width * factor)
        }, None

    if action == "crop":
        return {
            "box": box_dict(expanded_box(target_box, 0.1, width, height))
        }, None

    return {}, None


MISSING_QUESTIONS = {
    "color": "What color would you like the {label} to be?",
    "scale": "Should I make the {label} bigger or smaller?",
    "direction": "Which direction should I move the {label}?"
}


def build_edit_command(result, provider, save_files=True,
                       output_dir=OUTPUT_DIR):
    """
    result: output of inference.infer_with_provider
    provider: the ImageProvider used (for image size and masks)
    save_files: write the mask PNG and the command JSON to output_dir
    """
    linguistic = result["linguistic_evidence"]
    text = linguistic["instruction"].lower()
    image = provider.image
    label = linguistic["target_label"] or "object"

    action = result["inferred_action"]
    target_id = result["inferred_target"]
    status = result["status"]
    clarification = result["clarification"]

    target = None
    parameters = {}

    if target_id is not None:
        candidate = next(
            c for c in result["visual_evidence"]
            if c["object_id"] == target_id
        )

        target = {
            "label": label,
            "object_id": target_id,
            "box": box_dict(candidate["box"]),
            "mask_path": None,
            "mask_score": candidate.get("mask_score"),
            "detector_score": candidate.get("score")
        }

        mask = getattr(provider, "masks", {}).get(target_id)

        if mask is not None and save_files:
            from segmentation import save_mask

            output_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(provider.image_path).stem
            mask_path = output_dir / f"{stem}_target{target_id}_mask.png"
            save_mask(mask, mask_path)
            target["mask_path"] = str(mask_path)

    if action is not None and target is not None:
        parameters, missing = build_parameters(
            action, linguistic, text,
            candidate["box"], (image.width, image.height)
        )

        if missing and status == "ready":
            status = "clarification_required"
            clarification = MISSING_QUESTIONS[missing].format(label=label)

    command = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "clarification": clarification,
        "instruction": linguistic["instruction"],
        "image": {
            "path": str(Path(provider.image_path).resolve()),
            "width": image.width,
            "height": image.height
        },
        "action": action,
        "target": target,
        "parameters": parameters,
        "confidence": {
            "action": (
                result["action_posterior"].get(action) if action else None
            ),
            "target": (
                result["target_posterior"].get(target_id)
                if target_id is not None else None
            )
        }
    }

    if save_files:
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(provider.image_path).stem
        command_path = output_dir / f"{stem}_command.json"

        with open(command_path, "w", encoding="utf-8") as file:
            json.dump(command, file, indent=4)

        command["command_path"] = str(command_path)

    return command