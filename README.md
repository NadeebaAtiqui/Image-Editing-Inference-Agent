# Image Editing Inference Agent

A multimodal agent that turns natural-language image editing requests, such as *"remove the man in red on the left"*, into concrete edits in Adobe Photoshop.

The agent finds the objects the instruction refers to, reasons about which edit and which object were meant using a Bayesian network, and asks a clarifying question instead of guessing when the instruction is ambiguous. A Photoshop UXP plugin then applies the edit non-destructively.

Developed for the Foundations of Artificial Intelligence graduate course at Northeastern University.

## How it works

```
Instruction ──► spaCy parser ──► action cue, target noun, color, position
                                            │
Image ──► Grounding DINO ──► candidate boxes │
              │                              ▼
              └──► SAM masks ──► pixel colors, relative positions
                                            │
                                            ▼
                         Bayesian network + Variable Elimination + MAP
                                            │
                     ┌──────────────────────┴──────────────────────┐
                     ▼                                             ▼
          clarification question                       structured edit command
        ("Which man did you mean?")            (action, mask, box, parameters)
                                                                   │
                                                                   ▼
                                                Photoshop UXP plugin applies it
```

1. **Linguistic evidence.** spaCy extracts the target object from the instruction's grammar, so any noun works ("keyboard", "coffee mug"). Action words ("remove", "blur"), implicit intentions ("make it stand out", "get rid of"), colors and positions are matched against fixed vocabularies. Recolor and move instructions separate the identifying cue from the requested change ("recolor the car **blue**", "move the cup **to the right**").
2. **Visual evidence.** Grounding DINO detects every instance of the target object. SAM (SlimSAM by default) outlines each one. Colors are measured from each object's own pixels, and left/center/right is judged relative to the other candidates.
3. **Probabilistic inference.** A Bayesian network over the linguistic cue, a latent editing goal, the action, the target, and color and spatial evidence is solved with a from-scratch Variable Elimination implementation. MAP inference selects the action and target. A "none of these" target lets the posterior express that no candidate fits the description.
4. **Decision.** If the action or target is too close to call, if no candidate fits, or if a required parameter is missing (for example the color for a recolor), the agent asks a question instead of acting.
5. **Edit command.** The result becomes a JSON command with the action, the target's box and mask, parameters (strength, scale, color, direction) and confidence values.
6. **Execution.** The Photoshop plugin turns the mask into a selection and applies the edit on new layers. Each edit is a single history step.

## What is implemented

| Component | Status |
|---|---|
| Bayesian network, Variable Elimination, MAP inference (`bayesian_network.py`, `variable_elimination.py`) | Implemented from scratch |
| Ambiguity and conflict detection, clarification questions (`inference.py`) | Implemented |
| Open-vocabulary instruction parsing (`instruction_parser.py`) | Implemented (spaCy) |
| Object detection for any image (`detection.py`) | Implemented (Grounding DINO tiny) |
| Object masks (`segmentation.py`) | Implemented (SlimSAM, or SAM with `--full-sam`) |
| Pixel-based color evidence (`color_analysis.py`) | Implemented |
| Structured edit commands with parameters (`edit_command.py`) | Implemented |
| Local agent server (`server.py`) | Implemented |
| Photoshop UXP plugin (`photoshop_plugin/`) | Implemented; remove verified end to end |
| Visual Genome evaluation with three approaches (`evaluate.py`, `baselines.py`) | Implemented |
| LLaVA evidence extraction | Not used: replaced by spaCy, Grounding DINO and pixel colors to run on a CPU-only laptop |
| Learned or calibrated CPT parameters | Not implemented; parameters are hand-set heuristics |

## Setup

Requires Python 3.11, Windows PowerShell, and for the plugin, Photoshop 2023 (v24.2) or newer.

```powershell
git clone https://github.com/NadeebaAtiqui/Image-Editing-Inference-Agent.git
cd Image-Editing-Inference-Agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The first run of the agent downloads the models from Hugging Face (about 700 MB for Grounding DINO plus SlimSAM) and caches them in your user folder, not in the project.

### Visual Genome data (evaluation only)

The evaluation uses Visual Genome annotations. Download `image_data.json` (v1.2), `objects.json` (v1.4) and `region_descriptions.json` (v1.2) from the [Visual Genome site](https://homes.cs.washington.edu/~ranjay/visualgenome/api.html) into `data/visual_genome/`, then prepare individual images:

```powershell
cd src
python -c "from visual_genome import prepare_image; prepare_image(1)"
python survey_images.py 3 4 5 6 7 8 9 10 11 12
```

The dataset, downloaded images and annotations are excluded from git.

## Usage

All commands run from `src/` with the virtual environment active.

### Command line, any image

```powershell
python run_agent.py "C:\path\to\photo.jpg" "remove the man in red on the left" --show
```

This prints the parsed instruction, each candidate's detector score, position, colors and probability, and the decision. The edit command is saved to `outputs/<image>_command.json` and the target's mask to `outputs/<image>_target<N>_mask.png`. `--show` draws the candidates and the selected mask, `--json` prints the full result, and `--no-masks` skips segmentation.

### Agent server

```powershell
python server.py
```

The server loads the models once and listens on `http://127.0.0.1:8765` (this computer only). Options: `--full-sam` for the original SAM, `--detect-size 800` for full-resolution detection, `--no-warmup` to load models on the first request.

| Endpoint | Purpose |
|---|---|
| `GET /health` | `{"status": "ok", "models_loaded": true}` |
| `POST /infer` | Body `{"image_path", "instruction", "use_masks", "include_mask_data"}`; returns the edit command, with `timing_s` and a per-stage `timing_breakdown` |

### Photoshop plugin

1. In Photoshop, open **Edit → Preferences → Plugins** (Ctrl+K), enable **Developer Mode**, and restart Photoshop.
2. Start the server: `python server.py`.
3. In the **UXP Developer Tool**, click **Add Plugin**, choose `photoshop_plugin/manifest.json`, then **⋯ → Load**.
4. Open a saved JPG, PNG, TIFF, BMP or WebP image in Photoshop. The **Edit Agent** panel should show "Server: ready".
5. Type an instruction and press **Run**. If the agent asks a question, type the answer and press **Run** again; the answer is added to the original instruction.

| Action | How the plugin applies it |
|---|---|
| remove | Content-aware fill on a stamped or duplicated copy of the image |
| brighten / darken | Brightness/Contrast adjustment layer masked to the object |
| blur / sharpen | Gaussian Blur or Unsharp Mask on a copy, inside the mask |
| recolor | Solid color layer in Color blend mode, masked to the object |
| move / resize | Object copied to its own layer and transformed; the gap is content-aware filled |
| crop | Crops the document to the object plus a 10% margin |

### Evaluation

```powershell
python evaluate.py          # development set: 15 cases, image 1
python evaluate.py heldout  # held-out set: 17 cases, images 7 and 12
```

## Results

Three approaches receive the same evidence: the Bayesian agent, a keyword baseline (explicit action words only), and an enhanced deterministic baseline (same cues and action weights as the network, decided by fixed rules).

**Development set** (15 hand-written cases on Visual Genome image 1; parameters were chosen on these):

| | Bayesian | Keyword baseline | Enhanced baseline |
|---|---:|---:|---:|
| Joint action–target accuracy | 100% | 80% | 100% |

**Held-out set** (17 cases on images 7 and 12; expected answers from the actual pictures, checked visually; results before the "none of these" target was added):

| | Bayesian | Keyword baseline | Enhanced baseline |
|---|---:|---:|---:|
| Joint action–target accuracy | 88.2% (15/17) | 76.5% (13/17) | 82.4% (14/17) |

What these results do and do not show:

- **The keyword baseline's gap comes from implicit instructions** ("get rid of", "make it bigger"), which it does not understand.
- **The Bayesian agent and the enhanced baseline differ on one held-out case**, "make the book on the left less distracting", where the expected answer (ask for clarification) is a judgment call. With binary color and position evidence, the network's target decisions are equivalent to counting matching attributes.
- **A deterministic conflict rule was overriding the posterior.** On "remove the white book on the left" (a white notebook annotated "red" because of a pen lying on it), the posterior favored the correct book (about 0.82) but a hard "every cue must match" rule rejected it. That rule was replaced by the "none of these" target. Because this change was made after seeing the held-out set, those 17 cases are now development data, and a fresh held-out set is needed for an unbiased comparison.
- **All test cases were written by the developer, and the sets are small.** The results are not a benchmark and say nothing about calibration.

## Performance

On a CPU-only laptop, the first request on a new image takes about 20–25 s (Grounding DINO and SlimSAM). Repeat requests on the same image, such as answers to clarification questions, take under 1 s, because detections and image encodings are cached. A GPU is used automatically if available.

## Known limitations

- The Bayesian network's conditional probabilities are hand-set heuristics, not learned; posteriors are not calibrated confidence.
- The editing goal does not create a real dependency between action and target, because the target prior is uniform.
- Detection can miss partly hidden or unusual objects; the threshold falls back from 0.35 to 0.25 and 0.18 when nothing is found. `python detection.py <image> <phrase>` shows what the detector sees.
- Colors are measured over the whole mask, so skin and shoes count toward a person's colors; light skin tends to read as brown.
- Only horizontal positions (left, center, right) are understood; relations between objects ("the cup next to the laptop") are not.
- Edits to the whole image ("sharpen the photo") are not supported.
- The plugin reads the image from disk, so the document must be saved in a supported format with no unsaved changes.
- Parameter values (brightness +30, blur radius 6 px, 25% resize) are starting points, scaled by words like "slightly" and "a lot".
- The plugin's manifest allows all network domains, because Photoshop rejected address-specific entries for the local server.

## Project structure

```
Image-Editing-Inference-Agent/
├── data/visual_genome/      # dataset (not in git)
├── outputs/                 # generated masks and commands (not in git)
├── photoshop_plugin/
│   ├── manifest.json
│   ├── index.html
│   └── main.js
├── src/
│   ├── bayesian_network.py      # network structure and CPTs, null target
│   ├── variable_elimination.py  # factors, Variable Elimination, MAP
│   ├── inference.py             # decision logic and clarification
│   ├── providers.py             # evidence from Visual Genome or any image
│   ├── instruction_parser.py    # spaCy instruction parsing
│   ├── detection.py             # Grounding DINO
│   ├── segmentation.py          # SAM / SlimSAM
│   ├── color_analysis.py        # pixel color evidence
│   ├── edit_command.py          # structured edit commands
│   ├── run_agent.py             # command-line tool
│   ├── server.py                # local server for the plugin
│   ├── linguistic.py            # cue vocabularies (Visual Genome parser)
│   ├── grounding.py             # Visual Genome candidates and evidence
│   ├── visual_genome.py         # dataset access
│   ├── visualize.py             # draw annotated objects
│   ├── survey_images.py         # find useful evaluation images
│   ├── baselines.py             # keyword and enhanced baselines
│   └── evaluate.py              # development and held-out evaluation
├── requirements.txt
└── README.md
```