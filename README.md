# SAM Annotation Tool (SAMAT)

SAMAT is a PyQt5 GUI labelling tool for segmentation masks. Label masks are built from [SAM3](https://huggingface.co/facebook/sam3) prompts (run through Hugging Face `transformers`, fully offline) instead of being painted by hand. Overlaps between classes are resolved manually, and a cleanup review runs before each label is saved.

**Note:** this is version 2, a work in progress. Auto label of all classes, conflict resolution and the completion flow work. The edit-mode prompting tools (points, box, text, exemplar) and undo/redo come next (see [Future Ideas](#future-ideas)).

## Showcase

An example image right after **Auto label** (1.6 s on a GPU). Hatched areas are claimed by more than one class and wait for you to choose.
![showcase](assets/showcase.png)

## Features

- **Auto label**: one click fills every class from its built-in text prompts.
- **Conflicts**: pixels claimed by two or more classes are hatched; you choose which class keeps each area.
- **Edit mode** per class: other labels are dimmed; a label you cannot finish can be flagged **incomplete**.
- **Cleanup review** at Mark complete: small specks and holes are suggested for removal or filling, and you accept or reject each one before the label is saved.
- **No drawing tools and no settings**: Manual annotations are inconsistent, masks come only from the model; your work is saved automatically.
- Runs offline on a GPU (6 GB VRAM or more) or on the CPU (slower).

## Workflow

- Organize your data following [this](#dataset-folder-structure) structure.
- Start SAMAT with `python -m src [dataset_folder]` from the repository root, see [Development](#development) and choose the dataset folder; the last folder is remembered.
- The model loads in the background (status bar: `SAM3 on GPU (...)` or `SAM3 on CPU`). The first image that is not complete opens in **overview** mode.
- Press **Auto label**: every class is filled automatically.
- Areas claimed by more than one class are hatched. Right-click one and choose the class that keeps it. **Mark complete** stays disabled while conflicts are left ("N conflicts left").
- Click a class in the list, press its number key or double-click a labelled area to enter **edit** mode for that class: the other labels are dimmed and **Mark incomplete** flags a label that could not be finished. Esc goes back.
- **Mark complete** opens the cleanup review: small specks (removed, or given to the surrounding class) and small holes (filled) are outlined (green = add, red = remove). Right-click an outline to accept or reject it, press `N` to jump to the next one, or use "Accept all remaining" / "Reject all remaining". "Save labels" writes `labels/<image>.png` once nothing is pending.
- Go to the next image with **Next** (or back with **Previous**). Work is saved on image switch, on close and with Ctrl+S. Editing a completed image sets it back to "In progress"; complete it again to rewrite its label.
- **TIP** - Label consistently: a class that is visible must be labelled in every image where it appears, otherwise a model trained on the labels learns that it is absent. Flag a label you cannot finish with **Mark incomplete** rather than leaving it partial.

## Dataset folder structure

Your input data **MUST** follow this structure:
```
── my_dataset
   └── images (input)
       ├── 000001.{jpg/jpeg/png}
       ├── 000002.{jpg/jpeg/png}
       └── ...
```

Your output structure may look like this:
```
── my_dataset
   ├── images (input)
   ├── labels (output) - written at Mark complete
   |   ├── 000001.png
   |   ├── 000002.png
   |   └── ...
   ├── classes.json - copy of assets/configs/classes.json
   ├── metadata.json - per-image status, incomplete labels and prompt history
   └── .samat (working state)
       ├── 000001.npz
       └── ...
```

- `images` contains the images to label (`.jpg`, `.jpeg`, `.png`, any letter case). EXIF rotation is applied, so labels match the image as it is displayed.
- `labels` contains one indexed PNG (PIL mode "P") per completed image, the same size as the image: 0 = background/unlabelled, 1..N = class id, 255 = ignored region (for example a timestamp band at the bottom of the image). The palette holds the class colours, so the PNGs show in colour in any image viewer.
- `metadata.json` records, per image: status (`in_progress`/`complete`), labels marked incomplete, and the ordered list of operations (Auto label, conflict resolutions, cleanup decisions). It is written atomically.
- `.samat` holds the per-class masks of images in progress (overlaps included). Delete it when the dataset is finished.

**Class Labels**: the classes and their colours are built into the app and are the same for every dataset. They are listed in the side panel with their number keys (`1`-`9`, `0` for class 10).

## Shortcuts

|                Shortcut               | Description                                          |
| :------------------------------------:| ---------------------------------------------------- |
|          Right Mouse Button           | Overview: choose the class of a hatched conflict area. Review: accept/reject a suggestion |
|  Middle drag (or right drag > 5 px)   | Pan                                                  |
|              Mouse Wheel              | Zoom in/out at the cursor                            |
|       Double click (overview)         | Edit the class under the cursor                      |
|            `1`-`9`, `0`               | Edit class 1-9, 10                                   |
|                 `Esc`                 | Back to overview                                     |
|                `Space`                | Fit the image to the window                          |
|                  `N`                  | Review: zoom to the next pending suggestion          |
|               `Ctrl+S`                | Save the working state                               |

## Development

### Prerequisites: Environment setup and SAM Model

- `Python 3.12`
- `PyTorch` 2.14.1 and `torchvision` 0.29.1 (CUDA build for GPU machines; the same build also runs on the CPU)
- `transformers` 5.24.0 (pinned: the SAM3 API is still changing) and others as mentioned in `requirements.txt`
- The SAM3 weights: the fp32 `facebook/sam3` Hugging Face folder (about 3.4 GB) in `assets/sam3`. The model is gated: accept the SAM License on Hugging Face, then download it once (file list below). The app itself never needs a network connection or an HF account.

A GPU with at least 6 GB of VRAM is used when available (measured peak about 2.7 GB); otherwise, or after a CUDA out-of-memory error, the app runs on the CPU (slower: Auto label takes about 10 s per image after encoding). Set `SAMAT_DEVICE=cpu` to force the CPU.

Example setup (assuming Miniconda/Anaconda installed):

```bash
git clone https://github.com/ayrus144/sam_annotator.git
cd sam_annotator

conda create -n samat python=3.12
conda activate samat

## Install from the PyTorch index for CUDA support (here CUDA 12.6)
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
## Environment setup with requirements.txt 
## (requirements-dev.txt adds pytest, ruff, jupyter)
pip install -r requirements.txt

## SAM3 weights into assets/sam3
hf auth login
hf download facebook/sam3 config.json model.safetensors processor_config.json \
  tokenizer.json tokenizer_config.json special_tokens_map.json vocab.json merges.txt LICENSE\
  --local-dir assets/sam3

## Checks
pip install -r requirements-dev.txt
ruff check src tests && ruff format --check src tests && pytest -q
```

### Configuration: `classes.json` and `annotator.json`

Both files live in `assets/configs/`, are bundled into the built app (one configuration per build) and are not shown in the GUI.

`classes.json` defines the classes, the same for every dataset (a copy is written into each dataset folder; the file is never modified). Example:

```json
{
    "classes": [
        { "id": 1, "name": "road", "color": "#7A7A7A" },
        { "id": 2, "name": "car", "color": "#C0C0C0" }
    ]
}
```

where:

- `id` field is the value written to the label PNG: unique, from 1 to 247. Classes 1-9 are selected with keys `1`-`9` and class 10 with `0`.
- `name` field is shown in the GUI and used in `annotator.json` and `metadata.json`.
- `color` field specifies the hexadecimal-color this class would be displayed in GUI and in the PNG palette.

`annotator.json` holds the SAM3 settings:

```json
{"model": {"dir": "assets/sam3", "min_vram_gb": 6},
 "ignore": {"bottom_strip_px": 135},
 "defaults": {"det_threshold": 0.4, "mask_threshold": 0.5},
 "cleanup": {"min_area": 200, "fill_holes_below": 200},
 "classes": {"road": {"prompts": ["road", "path"]},
             "car": {"prompts": ["car"], "det_threshold": 0.3}}}
```

- `model`: weights folder (relative to the repository root, or to the exe folder in the built app) and the VRAM below which the CPU is used. When the folder is missing or incomplete, the app asks for it at start (the dialog opens at `dir`) and remembers the choice.
- `ignore.bottom_strip_px`: height of a bottom band that is never labelled (255 in the PNG). It becomes a list of ignore rules in the next phase.
- `defaults`: detection score and mask probability thresholds for all classes.
- `cleanup`: specks smaller than `min_area` px and enclosed holes smaller than `fill_holes_below` px become cleanup suggestions.
- `classes`: per class (by name), the text prompts whose detections are united by Auto label, with optional `det_threshold`/`mask_threshold` overrides. A class left out gets its name as the prompt (underscores become spaces). Tune prompts with `scripts/sam3_prompt_tuning.ipynb`.

### Building the app (PyInstaller)

`samat.spec` builds a stand-alone app folder (onedir) on Windows or Linux; PyInstaller does not cross-compile, so build the Windows `.exe` on Windows and the Linux `ELF` on Linux. In the environment above:

```bash
pip install pyinstaller==6.22.3
pyinstaller --noconfirm --clean samat.spec   # result: dist/SAMAT/ (SAMAT.exe and _internal/)
```

- The build is windowed; set `SAMAT_CONSOLE=1` before building to get a console window that shows errors.
- `assets/configs` is bundled inside the app. The SAM3 weights are not: each user downloads them as above and selects their folder when the app asks for it at the first start (or puts them in `assets/sam3` next to the exe).
- Ship the whole `dist/SAMAT` folder: it is about 6.5 GB (mostly the CUDA build of torch). On Linux the Qt xcb plugin needs the system library `libxkbcommon-x11`.

### Licences

- **SAMAT code**: MIT (see `LICENSE`). This is a rewrite based on the original SAMAT by Sergei Sergienko (MIT, 2023), with SAM3 support and added feature support to make annotations easier and consistent.
- **SAM3 weights**: They are under Meta's [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE) (gated on Hugging Face). It allows use, copying and redistribution, with conditions:
  - the built app does not contain the weights: each user downloads them after accepting the license, so SAMAT does not redistribute them (a redistributor must ship a copy of the SAM License with them);
  - use must comply with trade-control and sanctions laws, and military/warfare, nuclear, espionage and weapons uses are prohibited;
  - publications that use SAM3 output must acknowledge SAM;
  - the model and its output come "as is", without warranty.

## Future Ideas

Planned next steps:
- **Prompting in edit mode**: positive/negative points and a box for a single object (3 candidate masks), a text field and exemplar boxes ("find all similar") for many objects, Objects/Region variants, Add/Remove per object, Delete of a label piece, undo/redo. **Ignore rules** replace the fixed bottom strip (edge bands on any side, or a static mask image for fixed occluders such as a vehicle hood or a watermark).
- **Full workflow and usability**: undoable conflict resolution, tuning the class prompts on real data, and a usability pass with non-technical annotators.
- **Smarter Auto label**: seed it from neighbouring images (propagate the previous image's masks with the SAM3 tracker when frames are sequential, or reuse their recorded prompts) and warn when a class seen in neighbours is missing.
