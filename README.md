# Oxford Pets breed classifier

A single-file Streamlit app. Upload a photo of one cat or dog and it names the breed out of
37, showing the top five with probabilities.

The whole thing is one Python file and one process: the model loads in the app, there is no
API, no second server, nothing to run in parallel. That is what Streamlit Community Cloud
can host.

## What the model is

- `torchvision.models.vgg16`, ImageNet weights loaded at train time, `classifier[6]` replaced
  with `Linear(4096, 37)`. The checkpoint in `models/` is a plain state_dict: 39 tensors,
  `classifier.6.weight` is `[37, 4096]`, 32 tensors in all.
- The notebook's recipe, in two stages:
  1. Every convolutional layer frozen, the 37-way head trained for 5 epochs, Adam, lr 1e-4,
     weight decay 1e-4, batch 64, mixed precision. BatchNorm kept on its ImageNet statistics.
  2. `features[24:]` (the last conv block) unfrozen at lr 1e-5, head at 1e-4, 4 epochs,
     batch 32. Each stage keeps the epoch with the best validation accuracy.
- Training augmentation: `RandomResizedCrop(224, scale=(0.7, 1.0))`, horizontal flip, mild
  colour jitter. Inference: `Resize(256)`, `CenterCrop(224)`, `ToTensor`, ImageNet
  normalisation. The app reproduces the inference pipeline step for step.
- VGG16's classifier holds about 120M of its 134M parameters, so "freezing the backbone"
  freezes the small part of the network and trains the large one. The checkpoint is about
  **538 MB in float32**, or about 269 MB saved as float16 (see below).

## What it was trained on, and how well it does

- Dataset: **Oxford-IIIT Pet**, 7,349 photos of 37 breeds (25 dog, 12 cat), roughly 200
  images per breed. The official split is 3,680 trainval and 3,669 test.
- The cleaned notebook carves a stratified 10% validation split out of trainval (368
  images), picks each stage's epoch on that, and scores the test split once.
- **No measured result yet.** The original Colab run reported 89.04% test accuracy, but it
  chose the best of five epochs on the test set, so that figure is the best of five scores
  rather than an estimate for unseen images. The cleaned notebook has not been run, so the
  honest number does not exist yet: run it on Kaggle, and put its stage 1 and stage 2 test
  rows into the About panel and here.
- The app does not measure the checkpoint either. Whatever the About panel says is what the
  notebook reported for the run that produced the weights, and it stays that way until
  someone re-measures or updates the text.

## Run it locally

```bash
cd pets-streamlit
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

It opens on http://localhost:8501. The first run takes a minute: torch is a large download,
and the checkpoint is hundreds of megabytes.

## Put the weights in `models/`

The app looks for `*.pth` (or `*.pt`) inside `models/` next to `app.py`, and uses the most
recently modified one. Drop the file in and reload the page. This zip ships with `models/`
empty, so the page shows the "No checkpoint is loaded" message and stops there until you add
your file. It stops on purpose: VGG16 with random weights would still return confident
breed names.

Three shapes are accepted, detected automatically:

1. A plain `state_dict`, which is what `torch.save(model.state_dict(), path)` writes. This is
   what the notebook saves, and what ships here.
2. A small wrapper dict such as `{"model_state_dict": ...}`, and keys carrying a leading
   `module.` from `nn.DataParallel`. Both are unwrapped.
3. A whole pickled model, from `torch.save(model, path)`. The app uses it directly; it needs
   the same torchvision version family to unpickle.

Float16 checkpoints are upcast to float32 on load, one tensor at a time, so a half-precision
file works without any extra step. `export_weights_cell.py` shows how to save one.

Anything else, a corrupt file, an unzipped checkpoint, a different number of classes, a
`vgg16_bn` checkpoint or a different backbone, produces a plain message in the app instead
of a traceback.

**Never unzip a `.pth`.** It looks like a zip, because it is one, but torch needs the layout
intact. If you already unzipped one, you get a folder holding `data.pkl` and a `data/`
directory. Put that folder back together with:

```bash
python fix_unzipped_checkpoint.py models/<the unzipped folder>
```

That writes `models/<folder name>.pth`, a file torch can load again. The app also spots an
unzipped folder in `models/` and says so on the page.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repo, with `models/vgg16_pets_best.pth` in it. At 538 MB in
   float32 it is far over GitHub's 100 MiB per-file block, so it needs **Git LFS**
   (`git lfs track "*.pth"` before the first `git add`). Streamlit's own FAQ recommends LFS
   for large model files. The float16 file at about 269 MB still needs LFS, but it pushes
   faster and loads into less memory.
2. Go to https://share.streamlit.io, click **New app**, pick the repo and branch, and set
   **Main file path** to `app.py` (or `pets/app.py` if you are deploying from the combined
   repo).
3. Deploy. No secrets, no API keys, no environment variables.
4. Watch the memory. Streamlit Community Cloud gives an app 690 MB to 2.7 GB; VGG16 in
   float32 plus the torch runtime sits well inside the top of that range but above the
   bottom. If the app shows the resource-limit page, use the float16 checkpoint.

`requirements.txt` points pip at the CPU-only torch wheel index, so the build does not pull
in the ~2 GB of CUDA libraries the default PyPI wheel brings. Inference runs on the CPU: one
image takes roughly a second, which the free tier handles.

## Files and where they go

| File | Path in the repo | What it is |
| --- | --- | --- |
| `app.py` | `app.py` (repo root) | The whole app: model build, checkpoint loading, UI. |
| `requirements.txt` | `requirements.txt` | Pinned packages for Community Cloud. |
| `README.md` | `README.md` | This file. |
| `vgg16_pets_best.pth` | `models/vgg16_pets_best.pth` | The trained weights, about 538 MB (269 MB as fp16). Not in this zip; put your own file here. |
| `export_weights_cell.py` | not needed at runtime | Paste-in cell that saves the checkpoint from the notebook. |
| `fix_unzipped_checkpoint.py` | `fix_unzipped_checkpoint.py` | Not used at runtime. Rebuilds a `.pth` from an unzipped checkpoint folder. |
| `.gitignore` | `.gitignore` | Python and venv noise. |
| `models/.gitkeep` | `models/.gitkeep` | Keeps the empty `models/` folder in git until the weights land. |

The app resolves `models/` relative to `app.py`, so the two must stay next to each other.

## Limits

- **37 pure breeds, about 200 photos each.** A mixed-breed dog, a breed outside the 37, or an
  unusual angle still gets the nearest of the 37 with a probability attached. The
  probabilities are the model's own confidence, not evidence.
- **One animal, roughly centred.** Two pets in frame, an animal far away, or a screenshot of
  a pet will do worse than the test number.
- **The test number is not measured yet.** See above. Do not quote 89.04% as this app's
  accuracy.
- **538 MB of weights.** That is the cost of VGG16's two 4,096-wide layers. Nothing in the
  app trims them, and the checkpoint size follows.

## Data and licence

- **Oxford-IIIT Pet Dataset**, Parkhi, Vedaldi, Zisserman and Jawahar, CVPR 2012. Available
  for commercial and research use under CC BY-SA 4.0; the copyright of the images stays with
  their original owners. https://www.robots.ox.ac.uk/~vgg/data/pets/
- The starting weights are torchvision's VGG16, BSD-3-Clause.

## If something goes wrong

- **"No checkpoint is loaded"**: `models/` is empty, or the file is not a `.pth`/`.pt`. Drop
  the file in and reload.
- **"is an unzipped checkpoint"**: you unzipped the `.pth`. Run
  `python fix_unzipped_checkpoint.py models/<folder>`.
- **"This checkpoint outputs N classes"**: the head is not the 37-way head. Re-export from
  the notebook that trained it.
- **"does not fit the VGG16 architecture"**: usually a `vgg16_bn` checkpoint, or one saved
  from a different backbone. The message names the first mismatched key.
- **The page is slow to appear**: the container is loading 538 MB of weights into memory.
  The second load is cached.
