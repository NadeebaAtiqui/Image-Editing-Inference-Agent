"""
Evidence providers.

The inference engine needs two things for an instruction:
  1. linguistic evidence (action cue, target label, color, position)
  2. visual evidence for every candidate object matching the target

A provider supplies both. The Bayesian reasoning in inference.py is the
same regardless of where the evidence comes from.

- VisualGenomeProvider: annotations from the Visual Genome dataset.
  Used for development and evaluation.
- ImageProvider: any image file. Objects come from Grounding DINO,
  colors from pixels, the target label from the instruction's grammar.
"""

from PIL import Image

from grounding import (
    load_annotations,
    get_candidates,
    extract_visual_evidence
)
from linguistic import extract_linguistic_evidence


class EvidenceProvider:
    def extract_linguistic(self, instruction):
        raise NotImplementedError

    def get_visual_candidates(self, target_label):
        """
        Returns a list of dicts, one per candidate:
            object_id, label, colors, position, box (x0, y0, x1, y1)
        and optionally score and color_shares.
        """
        raise NotImplementedError


class VisualGenomeProvider(EvidenceProvider):
    def __init__(self, image_id):
        self.image_id = image_id
        self.annotations = load_annotations(image_id)

    def extract_linguistic(self, instruction):
        object_labels = sorted({
            name.lower()
            for obj in self.annotations["objects"]
            for name in obj["names"]
        })

        return extract_linguistic_evidence(instruction, object_labels)

    def get_visual_candidates(self, target_label):
        visual = []

        for candidate in get_candidates(self.annotations, target_label):
            evidence = extract_visual_evidence(
                candidate, self.annotations
            )

            evidence["box"] = (
                candidate["x"], candidate["y"],
                candidate["x"] + candidate["w"],
                candidate["y"] + candidate["h"]
            )

            visual.append(evidence)

        return visual


# An object counts as "center" when its center is within this fraction
# of the image width from the midpoint (i.e., the middle 20%).
CENTER_BAND = 0.1


def horizontal_position(box, image_width):
    center_x = (box[0] + box[2]) / 2
    offset = center_x / image_width - 0.5

    if abs(offset) <= CENTER_BAND:
        return "center"

    return "left" if offset < 0 else "right"


class ImageProvider(EvidenceProvider):
    def __init__(self, image_path, detector=None):
        self.image_path = str(image_path)
        self.image = Image.open(self.image_path).convert("RGB")

        if detector is None:
            from detection import GroundingDinoDetector
            detector = GroundingDinoDetector()

        self.detector = detector

    def extract_linguistic(self, instruction):
        from instruction_parser import parse_instruction
        return parse_instruction(instruction)

    def get_visual_candidates(self, target_label):
        from color_analysis import color_shares, dominant_colors

        visual = []

        detections = self.detector.detect(self.image, target_label)

        for index, detection in enumerate(detections):
            shares = color_shares(self.image, detection["box"])

            visual.append({
                "object_id": index,
                "label": target_label,
                "colors": dominant_colors(shares),
                "color_shares": shares,
                "position": horizontal_position(
                    detection["box"], self.image.width
                ),
                "box": detection["box"],
                "score": detection["score"]
            })

        return visual