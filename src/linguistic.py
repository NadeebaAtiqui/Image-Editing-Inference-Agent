import json
import re


ACTION_CUES = [
    "remove", "delete", "erase", "brighten", "darken",
    "recolor", "blur", "sharpen", "resize", "move", "crop"
]

IMPLICIT_CUES = [
    "stand out",
    "less distracting",
    "more visible",
    "softer",
    "get rid of",
    "bigger",
    "smaller",
    "more vibrant",
    "lighter",
    "darker"
]

COLOR_CUES = [
    "red", "blue", "green", "yellow", "black",
    "white", "gray", "brown", "orange", "pink",
    "purple"
]

POSITION_CUES = ["left", "right", "center"]


def find_cue(text, vocabulary):
    for word in vocabulary:
        if re.search(rf"\b{re.escape(word)}\b", text):
            return word

    return None


def extract_linguistic_evidence(instruction, object_labels):
    text = instruction.lower().replace("grey", "gray")

    return {
        "instruction": instruction,
        "action_cue": find_cue(text, ACTION_CUES),
        "implicit_cue": find_cue(text, IMPLICIT_CUES),
        "target_label": find_cue(text, object_labels),
        "color_cue": find_cue(text, COLOR_CUES),
        "position_cue": find_cue(text, POSITION_CUES)
    }


if __name__ == "__main__":
    instruction = "Make the clock stand out"

    object_labels = [
        "man", "clock", "shirt", "building"
    ]

    evidence = extract_linguistic_evidence(
        instruction,
        object_labels
    )

    print(json.dumps(evidence, indent=4))