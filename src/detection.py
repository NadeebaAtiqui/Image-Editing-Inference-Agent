"""
Open-vocabulary object detection with Grounding DINO.

Given an image and a target phrase ("man", "computer keyboard"),
returns candidate bounding boxes with confidence scores. The model is
downloaded from Hugging Face on first use (~700 MB) and cached.
Runs on CPU; a GPU is used automatically if available.
"""

from grounding import calculate_iou


MODEL_ID = "IDEA-Research/grounding-dino-tiny"

# Detection thresholds (heuristics; Grounding DINO's usual defaults)
BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25

# Boxes overlapping more than this are treated as duplicates
DUPLICATE_IOU = 0.8


class GroundingDinoDetector:
    def __init__(self, model_id=MODEL_ID):
        self.model_id = model_id
        self._processor = None
        self._model = None
        self._device = None

    def _load(self):
        if self._model is not None:
            return

        import torch
        from transformers import (
            AutoProcessor,
            AutoModelForZeroShotObjectDetection
        )

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = (
            AutoModelForZeroShotObjectDetection
            .from_pretrained(self.model_id)
            .to(self._device)
            .eval()
        )

    def detect(self, image, label,
               box_threshold=BOX_THRESHOLD,
               text_threshold=TEXT_THRESHOLD):
        """
        image: PIL.Image
        label: target phrase, e.g. "man"
        Returns a list of {"box": (x0, y0, x1, y1), "score": float},
        highest score first, with duplicate boxes removed.
        """
        import torch

        self._load()

        # Grounding DINO expects lowercase phrases ending with a period
        prompt = f"{label.lower().strip()}."

        inputs = self._processor(
            images=image.convert("RGB"),
            text=prompt,
            return_tensors="pt"
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs)

        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(image.height, image.width)]
        )[0]

        detections = [
            {
                "box": tuple(round(float(v), 1) for v in box.tolist()),
                "score": round(float(score), 4)
            }
            for box, score in zip(results["boxes"], results["scores"])
        ]

        detections.sort(key=lambda d: d["score"], reverse=True)

        return remove_duplicates(detections)


def to_xywh(box):
    x0, y0, x1, y1 = box
    return {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}


def remove_duplicates(detections, iou_threshold=DUPLICATE_IOU):
    """Keeps the highest-scoring box among heavily overlapping ones."""
    kept = []

    for detection in detections:
        if all(
            calculate_iou(to_xywh(detection["box"]), to_xywh(k["box"]))
            <= iou_threshold
            for k in kept
        ):
            kept.append(detection)

    return kept