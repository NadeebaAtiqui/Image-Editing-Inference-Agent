# Image-Editing-Inference-Agent
## Multimodal inference agent for natural-language image editing

A multimodal inference system designed to interpret ambiguous natural-language image-editing requests by predicting both the intended editing action and corresponding visual target.

This project investigates joint action–target inference using a Bayesian network to model probabilistic dependencies between linguistic cues, visual information, editing actions, and candidate targets within an image.

## Tech Stack

- Python: Primary programming language for developing the inference pipeline, implementing probabilistic algorithms, processing datasets, and evaluating model performance.

- Bayesian Networks: Model conditional dependencies between editing actions, visual targets, linguistic cues, and visual attributes to support joint probabilistic inference.

- Variable Elimination: Custom implementation of exact inference using factor multiplication, marginalization, evidence conditioning, and normalization to compute posterior probabilities over action–target combinations.

- Visual Genome: Provides object annotations, attributes, relationships, and bounding boxes for visual grounding, supplemented with labeled explicit and implicit image-editing instructions.

- Hugging Face: Provides pretrained language models for extracting linguistic cues and contextual information from natural-language editing requests.

- LLaVA: Vision-language model for interpreting image content, identifying relevant visual attributes, and extracting contextual evidence about candidate editing targets.

- Adobe Photoshop UXP: Plugin framework for integrating the inference system with Photoshop and translating predicted editing actions and visual targets into executable image-editing operations.
