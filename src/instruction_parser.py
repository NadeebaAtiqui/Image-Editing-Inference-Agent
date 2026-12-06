"""
Open-vocabulary instruction parsing for arbitrary images.

Produces the same linguistic evidence dictionary as
linguistic.extract_linguistic_evidence, but the target label is taken
from the instruction's grammar (via spaCy) instead of being matched
against a fixed list of annotated labels. Any noun can be a target.

Action, implicit, color and position cues still use the vocabularies
defined in linguistic.py, so the Bayesian network sees the same cue
values as before.
"""

import re

from linguistic import (
    ACTION_CUES,
    IMPLICIT_CUES,
    COLOR_CUES,
    find_cue
)


# Position words. "middle" is normalized to "center".
POSITION_WORDS = {
    "left": "left",
    "right": "right",
    "center": "center",
    "centre": "center",
    "middle": "center"
}

# Nouns that describe a location or the image itself, never a target
NON_TARGET_NOUNS = {
    "left", "right", "center", "centre", "middle", "side",
    "corner", "top", "bottom", "background", "foreground",
    "image", "photo", "picture", "frame", "one", "thing", "bit"
}

# Words inside implicit cues that spaCy may tag as nouns
IMPLICIT_WORDS = {
    word for cue in IMPLICIT_CUES for word in cue.split()
}

_nlp = None


def get_nlp():
    global _nlp

    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm")

    return _nlp


def _is_candidate_noun(token):
    return (
        token.pos_ in ("NOUN", "PROPN")
        and token.lemma_.lower() not in NON_TARGET_NOUNS
        and token.text.lower() not in COLOR_CUES
        and token.text.lower() not in ACTION_CUES
        and token.text.lower() not in IMPLICIT_WORDS
    )


def _noun_with_compounds(token):
    # Keep compound modifiers: "computer keyboard", "coffee mug"
    parts = [
        child.text.lower()
        for child in token.lefts
        if child.dep_ == "compound" and _is_candidate_noun(child)
    ]

    return " ".join(parts + [token.lemma_.lower()])


def extract_target_label(text):
    """
    Returns the target object phrase, or None.

    Preference order:
    1. The direct object of the main verb ("remove the man ...")
    2. The first candidate noun in the sentence
    """
    doc = get_nlp()(text)

    for token in doc:
        if token.dep_ in ("dobj", "obj", "nsubj", "nsubjpass") \
                and _is_candidate_noun(token):
            return _noun_with_compounds(token)

    for token in doc:
        if _is_candidate_noun(token):
            return _noun_with_compounds(token)

    return None


def find_position(text):
    for word, position in POSITION_WORDS.items():
        if re.search(rf"\b{word}\b", text):
            return position

    return None


def parse_instruction(instruction):
    text = instruction.lower().replace("grey", "gray")

    return {
        "instruction": instruction,
        "action_cue": find_cue(text, ACTION_CUES),
        "implicit_cue": find_cue(text, IMPLICIT_CUES),
        "target_label": extract_target_label(text),
        "color_cue": find_cue(text, COLOR_CUES),
        "position_cue": find_position(text)
    }


if __name__ == "__main__":
    import json

    for instruction in [
        "Remove the man wearing red on the left",
        "Make the clock stand out",
        "Darken the keyboard on the left",
        "Get rid of the dog in the middle",
        "Blur the white computer keyboard",
        "Make the coffee mug bigger"
    ]:
        print(json.dumps(parse_instruction(instruction)))