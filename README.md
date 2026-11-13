
# Image-Editing-Inference-Agent

## Multimodal Inference Agent for Natural-Language Image Editing

A multimodal inference agent that interprets ambiguous natural-language image-editing requests by identifying the intended editing action and corresponding visual target within an image.

The agent combines vision-language understanding with probabilistic reasoning to translate user instructions into executable image-editing commands. LLaVA processes images and natural-language requests to extract linguistic cues, visual attributes, object references, and spatial relationships. A Bayesian network models conditional dependencies between these features, editing actions, and candidate visual targets, while a custom variable elimination algorithm computes the most probable action–target combination.

Visual Genome provides annotated images, object labels, attributes, spatial relationships, and bounding boxes for developing and testing the inference pipeline. During runtime, LLaVA analyzes user-provided photographs without requiring pre-existing annotations, while a visual grounding component identifies the precise regions associated with candidate targets. The inferred editing action and localized target are passed to Adobe Photoshop through UXP for execution.

## Tech Stack

- **Python:** Primary programming language for developing the agent's inference pipeline, implementing probabilistic algorithms, processing image annotations, and integrating system components.

- **Bayesian Networks:** Model conditional dependencies between editing actions, visual targets, linguistic cues, and visual attributes to support joint action–target inference.

- **Variable Elimination:** Custom implementation of exact probabilistic inference using factor multiplication, marginalization, evidence conditioning, and normalization to compute posterior probabilities over action–target combinations.

- **Visual Genome:** Annotated image dataset used for development and testing, providing ground-truth object labels, attributes, spatial relationships, and bounding boxes to validate visual grounding and inference accuracy.

- **LLaVA:** Pretrained vision-language model that processes images and natural-language editing requests to extract linguistic cues, identify relevant objects, interpret visual attributes, and understand spatial relationships.

- **Visual Grounding:** Identifies and localizes candidate editing targets using bounding boxes or segmentation masks, mapping visual references to precise image regions.

- **Adobe Photoshop UXP:** Plugin framework that integrates the inference agent with Photoshop, translating predicted editing actions and localized visual targets into executable image-editing operations.


## Dataset Setup

This project uses the [Visual Genome dataset](https://homes.cs.washington.edu/~ranjay/visualgenome/api.html) for image annotations and inference testing. Dataset files are not included in this repository.

1. Download the images and corresponding annotations from [Visual Genome]([https://visualgenome.org/api/v0](https://homes.cs.washington.edu/~ranjay/visualgenome/api.html)).
2. Create the following directories:

   ```
   data/visual_genome/images/
   data/visual_genome/annotations/
   ```

3. Place the downloaded images and annotations in their respective directories.

Add the following to `.gitignore` to keep dataset files local:

```gitignore
data/visual_genome/images/
data/visual_genome/annotations/
```

