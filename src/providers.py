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

import time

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


# For a single candidate, it counts as "center" when its center is
# within this fraction of the image width from the midpoint.
CENTER_BAND = 0.1


def horizontal_position(box, image_width):
    """Position of one object relative to the image frame."""
    center_x = (box[0] + box[2]) / 2
    offset = center_x / image_width - 0.5

    if abs(offset) <= CENTER_BAND:
        return "center"

    return "left" if offset < 0 else "right"


def relative_positions(boxes, image_width):
    """
    Positions relative to the other candidates, the way people use
    "left" and "right": "the man on the right" means the right-hand one
    of the men, wherever they stand in the frame.

    Candidates are ranked by horizontal center. With rank r out of n,
    r / (n - 1) <= 1/3 is "left", >= 2/3 is "right", otherwise "center".
      2 candidates: left, right
      3 candidates: left, center, right
      6 candidates: left, left, center, center, right, right
    A single candidate falls back to its position in the frame.
    """
    if len(boxes) == 1:
        return [horizontal_position(boxes[0], image_width)]

    centers = [(box[0] + box[2]) / 2 for box in boxes]
    order = sorted(range(len(boxes)), key=lambda i: centers[i])

    positions = [None] * len(boxes)
    last = len(boxes) - 1

    for rank, index in enumerate(order):
        fraction = rank / last

        if fraction <= 1 / 3:
            positions[index] = "left"
        elif fraction >= 2 / 3:
            positions[index] = "right"
        else:
            positions[index] = "center"

    return positions


class ImageProvider(EvidenceProvider):
    """
    detector: object with detect(image, label); defaults to Grounding DINO.
    segmenter: object with segment(image, boxes); defaults to SAM.
        Pass use_masks=False to skip segmentation (faster, box-based
        colors, no mask in the edit command).
    """

    def __init__(self, image_path, detector=None, segmenter=None,
                 use_masks=True):
        self.image_path = str(image_path)
        self.image = Image.open(self.image_path).convert("RGB")

        if detector is None:
            from detection import GroundingDinoDetector
            detector = GroundingDinoDetector()

        if segmenter is None and use_masks:
            from segmentation import SamSegmenter
            segmenter = SamSegmenter()

        self.detector = detector
        self.segmenter = segmenter if use_masks else None

        # Masks are kept here rather than in the evidence dictionaries,
        # so results stay small and printable. Keyed by object_id.
        self.masks = {}

        # Seconds spent in each stage of the latest request
        self.timings = {}

    def extract_linguistic(self, instruction):
        from instruction_parser import parse_instruction

        start = time.perf_counter()
        linguistic = parse_instruction(instruction)
        self.timings["parse"] = round(time.perf_counter() - start, 3)

        return linguistic

    def get_visual_candidates(self, target_label):
        from color_analysis import color_shares, dominant_colors

        visual = []

        start = time.perf_counter()
        detections = self.detector.detect(self.image, target_label)
        self.timings["detection"] = round(time.perf_counter() - start, 3)

        positions = relative_positions(
            [detection["box"] for detection in detections],
            self.image.width
        )

        start = time.perf_counter()

        segments = (
            self.segmenter.segment(
                self.image,
                [detection["box"] for detection in detections]
            )
            if self.segmenter is not None and detections else
            [(None, None)] * len(detections)
        )

        self.timings["segmentation"] = round(time.perf_counter() - start, 3)
        start = time.perf_counter()

        self.masks = {}

        for index, detection in enumerate(detections):
            mask, mask_score = segments[index]

            if mask is not None:
                self.masks[index] = mask

            shares = color_shares(self.image, detection["box"], mask)

            visual.append({
                "object_id": index,
                "label": target_label,
                "colors": dominant_colors(shares),
                "color_shares": shares,
                "position": positions[index],
                "frame_position": horizontal_position(
                    detection["box"], self.image.width
                ),
                "box": detection["box"],
                "score": detection["score"],
                "mask_score": mask_score
            })

        self.timings["colors"] = round(time.perf_counter() - start, 3)

        return visual