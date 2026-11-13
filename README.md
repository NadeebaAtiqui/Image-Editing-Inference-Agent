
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

This project uses the [Visual Genome dataset](https://visualgenome.org/) for image annotations and inference testing. Dataset files are not included in this repository.

1. Download `image_data.json.zip` and `objects.json.zip` from Visual Genome.
2. Extract both files into `data/visual_genome/`.
3. Install the required dependency:

   ```bash
   pip install requests
   ```

4. Run the dataset loader:

   ```bash
   python src/visual_genome.py
   ```

The script retrieves a selected image using its dataset URL and saves its object annotations locally.

### Local Dataset Structure

```text
data/visual_genome/
├── image_data.json
├── objects.json
├── images/
└── annotations/
```

Dataset files are excluded from Git version control.
