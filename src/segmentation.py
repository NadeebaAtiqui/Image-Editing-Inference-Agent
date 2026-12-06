"""
Object masks with SAM (Segment Anything).

Turns each detected bounding box into a pixel-accurate mask of the
object. The masks are used for two things:
  - color evidence measured on the object itself, without background
  - the edit command, so Photoshop can select exactly that object

All boxes in an image are segmented in one model pass. The model is
downloaded from Hugging Face on first use (~375 MB) and cached.
"""

import numpy as np


MODEL_ID = "facebook/sam-vit-base"


class SamSegmenter:
    def __init__(self, model_id=MODEL_ID):
        self.model_id = model_id
        self._processor = None
        self._model = None
        self._device = None

    def _load(self):
        if self._model is not None:
            return

        import torch
        from transformers import SamModel, SamProcessor

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = SamProcessor.from_pretrained(self.model_id)
        self._model = (
            SamModel.from_pretrained(self.model_id)
            .to(self._device)
            .eval()
        )

    def segment(self, image, boxes):
        """
        image: PIL.Image
        boxes: list of (x0, y0, x1, y1)
        Returns a list of (mask, score) in the same order as boxes, where
        mask is a boolean numpy array of shape (height, width) and score
        is SAM's predicted mask quality (IoU estimate, 0-1).
        """
        if not boxes:
            return []

        import torch

        self._load()

        inputs = self._processor(
            images=image.convert("RGB"),
            input_boxes=[[list(box) for box in boxes]],
            return_tensors="pt"
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs, multimask_output=False)

        masks = self._processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu()
        )[0]

        # masks: (num_boxes, 1, H, W); iou_scores: (1, num_boxes, 1)
        scores = outputs.iou_scores.cpu()[0, :, 0]

        return [
            (masks[i, 0].numpy().astype(bool), round(float(scores[i]), 4))
            for i in range(len(boxes))
        ]


def save_mask(mask, path):
    """Saves a mask as a black-and-white PNG (white = object)."""
    from PIL import Image

    Image.fromarray(
        (np.asarray(mask, dtype=np.uint8) * 255)
    ).save(path)

    return path