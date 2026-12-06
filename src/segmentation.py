"""
Object masks with SAM (Segment Anything).

Turns each detected bounding box into a pixel-accurate mask of the
object. The masks are used for two things:
  - color evidence measured on the object itself, without background
  - the edit command, so Photoshop can select exactly that object

All boxes in an image are segmented in one model pass. The default
model is SlimSAM, a compressed SAM that is several times faster on CPU
with similar mask quality; the original SAM is available as
FULL_MODEL_ID. Models are downloaded from Hugging Face on first use.

SAM's expensive step (encoding the image) is cached per image, so
follow-up instructions on the same image only run the fast mask
decoder.
"""

import numpy as np


MODEL_ID = "nielsr/slimsam-50-uniform"
FULL_MODEL_ID = "facebook/sam-vit-base"

# Number of image encodings kept in memory
CACHE_SIZE = 4


class SamSegmenter:
    def __init__(self, model_id=MODEL_ID):
        self.model_id = model_id
        self._processor = None
        self._model = None
        self._device = None
        self._cache = {}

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
        from detection import image_key

        self._load()

        inputs = self._processor(
            images=image.convert("RGB"),
            input_boxes=[[list(box) for box in boxes]],
            return_tensors="pt"
        ).to(self._device)

        key = image_key(image)
        pixel_values = inputs.pop("pixel_values")

        with torch.no_grad():
            if key not in self._cache:
                if len(self._cache) >= CACHE_SIZE:
                    self._cache.pop(next(iter(self._cache)))

                self._cache[key] = self._model.get_image_embeddings(
                    pixel_values
                )

            outputs = self._model(
                image_embeddings=self._cache[key],
                input_boxes=inputs["input_boxes"],
                multimask_output=False
            )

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