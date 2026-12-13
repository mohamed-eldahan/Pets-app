"""Oxford-IIIT Pets breed classifier: a single-file Streamlit app.

Rebuilds the VGG16 classifier from the Oxford Pets notebook, loads a checkpoint from
models/, and predicts one of 37 cat and dog breeds for an uploaded photo. Everything
runs in this one process: no API, no second server.
"""

from __future__ import annotations

import http.client
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms

# The 37 breeds in the dataset's class-id order (list.txt class ids 1..37). This order
# is load-bearing: reordering the list silently mislabels every prediction.
CLASS_NAMES = [
    "Abyssinian",                  # 1
    "American Bulldog",            # 2
    "American Pit Bull Terrier",   # 3
    "Basset Hound",                # 4
    "Beagle",                      # 5
    "Bengal",                      # 6
    "Birman",                      # 7
    "Bombay",                      # 8
    "Boxer",                       # 9
    "British Shorthair",           # 10
    "Chihuahua",                   # 11
    "Egyptian Mau",                # 12
    "English Cocker Spaniel",      # 13
    "English Setter",              # 14
    "German Shorthaired",          # 15
    "Great Pyrenees",              # 16
    "Havanese",                    # 17
    "Japanese Chin",               # 18
    "Keeshond",                    # 19
    "Leonberger",                  # 20
    "Maine Coon",                  # 21
    "Miniature Pinscher",          # 22
    "Newfoundland",                # 23
    "Persian",                     # 24
    "Pomeranian",                  # 25
    "Pug",                         # 26
    "Ragdoll",                     # 27
    "Russian Blue",                # 28
    "Saint Bernard",               # 29
    "Samoyed",                     # 30
    "Scottish Terrier",            # 31
    "Shiba Inu",                   # 32
    "Siamese",                     # 33
    "Sphynx",                      # 34
    "Staffordshire Bull Terrier",  # 35
    "Wheaten Terrier",             # 36
    "Yorkshire Terrier",           # 37
]

NUM_CLASSES = len(CLASS_NAMES)

MODELS_DIR = Path(__file__).resolve().parent / "models"

# --------------------------------------------------------------------------- #
# The one line to edit: where the weights come from
# --------------------------------------------------------------------------- #
# Paste the direct URL of the GitHub Release asset for
# `vgg16_pets_stage1_best.pth` between the quotes and nothing else in this file has
# to change. It should look like
#   https://github.com/<user>/<repo>/releases/download/<tag>/vgg16_pets_stage1_best.pth
# Left empty, the app behaves exactly as it always has: it only looks in `models/`
# and never touches the network.
WEIGHTS_URL = "https://github.com/mohamed-eldahan/Pets-app/releases/download/v1/vgg16_pets_stage1_best.pth"

# Used only if the link carries no file name of its own.
DEFAULT_WEIGHTS_NAME = "vgg16_pets_stage1_best.pth"
DOWNLOAD_TIMEOUT_SECONDS = 60
DOWNLOAD_CHUNK_BYTES = 1024 * 1024

# The notebook's evaluation pipeline, step for step: shorter side to 256, centre crop to
# 224, ImageNet normalisation. Resize-then-crop copes with any aspect ratio, so a phone
# photo goes through the same steps as an Oxford Pets test image.
EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

CHECKPOINT_HINT = (
    "Put the trained checkpoint (`vgg16_pets_best.pth`) in the `models/` folder next to "
    "`app.py`, then reload this page. Do not unzip it: a `.pth` is a zip on the inside, "
    "and unzipping breaks it."
)


class CheckpointError(Exception):
    """A problem with the checkpoint file. The message is shown to the user as it is."""


class WeightsDownloadError(Exception):
    """A problem fetching the weights over the network. Shown to the user as it is."""


# --------------------------------------------------------------------------- #
# Downloading the weights once, when the repo cannot hold them
# --------------------------------------------------------------------------- #


def _human_size(num_bytes: float) -> str:
    megabytes = num_bytes / (1024 * 1024)
    if megabytes >= 1024:
        return f"{megabytes / 1024:.1f} GB"
    if megabytes >= 10:
        return f"{megabytes:.0f} MB"
    return f"{megabytes:.1f} MB"


def _download_filename(url: str) -> str:
    """The name the download is saved under, always ending in `.pth` or `.pt`."""
    name = urllib.parse.unquote(Path(urllib.parse.urlparse(url).path).name)
    if name.lower().endswith((".pth", ".pt")) and len(name) > 4 and "\\" not in name:
        return name
    return DEFAULT_WEIGHTS_NAME


def _looks_like_a_torch_file(prefix: bytes) -> bool:
    """True when the first bytes could start a `torch.save` file.

    torch writes a zip archive (`PK\\x03\\x04`); very old checkpoints are a bare pickle
    stream, whose first byte is 0x80. An HTML page or an error message starts with
    neither, which is how a wrong link gets caught before torch ever reads the file.
    """
    return prefix.startswith(b"PK\x03\x04") or (bool(prefix) and prefix[0] == 0x80)


def _draw_download_progress(bar, status, received: int, total: int) -> None:
    if total:
        fraction = min(received / total, 1.0)
        bar.progress(
            fraction,
            text=(
                f"Downloading the weights: {_human_size(received)} of "
                f"{_human_size(total)} ({fraction:.0%})"
            ),
        )
    else:
        bar.progress(0.0, text="Downloading the weights")
        status.caption(f"{_human_size(received)} received so far.")


def download_weights(url: str, models_dir: Path = MODELS_DIR) -> Path:
    """Fetch the checkpoint into `models/` and return its path.

    The bytes land in a `.part` file and get their real name only once the transfer is
    complete and the file starts like a checkpoint, so a half-written file can never be
    picked up as one.
    """
    url = url.strip()
    filename = _download_filename(url)
    final = models_dir / filename
    partial = models_dir / (filename + ".part")
    host = urllib.parse.urlparse(url).netloc or url

    if final.is_file() and final.stat().st_size > 0:
        return final  # another session finished this download while this one started

    try:
        models_dir.mkdir(parents=True, exist_ok=True)
        partial.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise WeightsDownloadError(
            f"The app cannot write to `models/` ({exc.strerror or exc}), so the weights "
            "cannot be downloaded. That folder has to be writable inside the container."
        ) from exc

    note = st.empty()
    note.caption(
        "First load only: the app is downloading its weights once and keeping them in "
        "`models/` for the life of this container, so reloads and reruns reuse the file."
    )
    bar = st.progress(0.0, text=f"Connecting to {host}")
    status = st.empty()

    try:
        written = _fetch_checkpoint(url, partial, final, host, bar, status)
    except WeightsDownloadError:
        # Nothing is downloading any more, so take the progress display away with it.
        note.empty()
        bar.empty()
        status.empty()
        raise

    note.caption(
        "First load only: the weights were downloaded once and saved in `models/`, so "
        "reloads and reruns reuse the file until this container restarts."
    )
    bar.progress(1.0, text=f"Downloaded {_human_size(written)}")
    status.caption(f"Saved as `models/{filename}`.")
    return final


def _fetch_checkpoint(url: str, partial: Path, final: Path, host: str, bar, status) -> int:
    """Stream the URL into `partial`, check it, then move it to `final`.

    Returns the size in bytes. Every failure raises `WeightsDownloadError` with a
    sentence for the page and leaves no `.part` file behind.
    """
    request = urllib.request.Request(url, headers={"User-Agent": "pets-streamlit/1.0"})
    received = 0
    total = 0
    last_drawn = 0.0
    try:
        with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            total = int(response.headers.get("Content-Length") or 0)
            try:
                with open(partial, "wb") as out:
                    while True:
                        chunk = response.read(DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        out.write(chunk)
                        received += len(chunk)
                        now = time.monotonic()
                        if now - last_drawn >= 0.4:
                            last_drawn = now
                            _draw_download_progress(bar, status, received, total)
            except OSError as exc:
                raise WeightsDownloadError(
                    "The weights download could not be saved to `models/` "
                    f"({exc.strerror or exc}). The container may be out of disk space, "
                    "or the app folder may be read-only."
                ) from exc
    except urllib.error.HTTPError as exc:
        partial.unlink(missing_ok=True)
        raise WeightsDownloadError(
            f"The weights download failed: {host} answered HTTP {exc.code} "
            f"{exc.reason}. A 404 means the release asset is gone or WEIGHTS_URL points "
            f"at the release page instead of the file. The link used was {url}."
        ) from exc
    except http.client.IncompleteRead as exc:
        partial.unlink(missing_ok=True)
        raise WeightsDownloadError(
            "The weights download stopped early: the connection closed before the file "
            f"was complete ({len(exc.partial)} bytes in the last read). The partial file "
            "was deleted, so nothing incomplete is left in `models/`. Reload the page to "
            "try again."
        ) from exc
    except (urllib.error.URLError, http.client.HTTPException, socket.timeout, TimeoutError) as exc:
        partial.unlink(missing_ok=True)
        reason = getattr(exc, "reason", exc)
        raise WeightsDownloadError(
            f"The weights download failed: the app could not fetch {url} "
            f"({type(exc).__name__}: {reason}). That is a network problem on the "
            "container, not something in the app; reload the page to try again."
        ) from exc

    written = partial.stat().st_size if partial.exists() else 0
    if written == 0:
        partial.unlink(missing_ok=True)
        raise WeightsDownloadError(
            f"The weights download failed: {host} answered but sent no data. Reload the "
            "page to try again."
        )
    if total and written < total:
        partial.unlink(missing_ok=True)
        raise WeightsDownloadError(
            "The weights download stopped early: "
            f"{_human_size(written)} of the {_human_size(total)} the server announced "
            "arrived. The partial file was deleted, so nothing incomplete is left in "
            "`models/`. Reload the page to try again."
        )

    with open(partial, "rb") as handle:
        prefix = handle.read(4)
    if not _looks_like_a_torch_file(prefix):
        partial.unlink(missing_ok=True)
        raise WeightsDownloadError(
            "The download finished, but the file is not a PyTorch checkpoint: it starts "
            "with text rather than the bytes torch writes. WEIGHTS_URL most likely "
            "points at the GitHub release page, or at an error page, instead of the "
            "asset itself. Use the asset's direct link, the one ending in `.pth`. The "
            "file was deleted."
        )

    if final.is_file() and final.stat().st_size > 0:
        # Another session finished the same download while this one was running.
        partial.unlink(missing_ok=True)
        return written

    try:
        os.replace(partial, final)
    except OSError as exc:
        partial.unlink(missing_ok=True)
        raise WeightsDownloadError(
            "The weights downloaded but could not be moved into `models/` "
            f"({exc.strerror or exc})."
        ) from exc

    return written


# --------------------------------------------------------------------------- #
# Checkpoint loading
# --------------------------------------------------------------------------- #


def _state_dict_from_dict(obj: dict):
    """Return the flat tensor dict inside a state_dict, or inside a small wrapper dict."""
    if not obj:
        return None
    if all(torch.is_tensor(value) for value in obj.values()):
        return obj
    for key in ("state_dict", "model_state_dict", "model_state", "model", "net", "weights"):
        inner = obj.get(key)
        if isinstance(inner, dict) and inner and all(torch.is_tensor(v) for v in inner.values()):
            return inner
    return None


def _strip_module_prefix(state_dict: dict) -> dict:
    if any(key.startswith("module.") for key in state_dict):
        return {
            key[len("module.") :] if key.startswith("module.") else key: value
            for key, value in state_dict.items()
        }
    return state_dict


def _to_float32(state_dict: dict) -> dict:
    """Upcast half-precision weights one tensor at a time.

    A VGG16 checkpoint saved as fp16 is about 277 MB instead of 553 MB, which matters on
    a free Streamlit container. Popping each key as it is converted keeps the peak memory
    close to one copy instead of two.
    """
    out = {}
    for key in list(state_dict):
        value = state_dict.pop(key)
        if torch.is_tensor(value) and value.is_floating_point() and value.dtype != torch.float32:
            value = value.float()
        out[key] = value
    return out


def _first_line(text: str) -> str:
    for line in str(text).splitlines():
        if line.strip():
            return line.strip()
    return str(text)


def _build_vgg16() -> nn.Module:
    """VGG16 with a 37-way head, matching the notebook's model exactly.

    The notebook replaced `classifier[6]`, the final 1,000-way Linear, with a 37-way one
    and left the two 4,096-wide layers in front of it alone. Building it the same way
    means the saved keys line up.
    """
    model = models.vgg16(weights=None)
    model.classifier[6] = nn.Linear(4096, NUM_CLASSES)
    return model


def _module_out_features(module: nn.Module) -> int:
    head = getattr(module, "classifier", None)
    if head is None:
        raise CheckpointError(
            "The saved model has no `classifier` head, so it is not the VGG16 classifier "
            "from the notebook."
        )
    for layer in reversed(list(head.modules())):
        if isinstance(layer, nn.Linear):
            return int(layer.out_features)
    raise CheckpointError("Could not find a Linear head inside the saved model.")


def _model_from_state_dict(state_dict: dict):
    head_weight = state_dict.get("classifier.6.weight")
    head_bias = state_dict.get("classifier.6.bias")
    if head_weight is None or head_bias is None:
        raise CheckpointError(
            "This file holds tensors but not the VGG16 classifier from the notebook: the "
            "keys `classifier.6.weight` and `classifier.6.bias` are missing."
        )

    num_classes = int(head_weight.shape[0])
    if num_classes != NUM_CLASSES:
        raise CheckpointError(
            f"This checkpoint outputs {num_classes} classes, but this app expects "
            f"{NUM_CLASSES} Oxford Pets breeds. If it says 1000, the notebook saved the "
            "model before the head was replaced."
        )

    features = int(head_weight.shape[1])
    if features != 4096:
        raise CheckpointError(
            f"The head takes {features} features per image, but this VGG16 head takes "
            "4096. This looks like a different backbone, so it is not the model from the "
            "notebook."
        )

    if "features.0.weight" not in state_dict:
        raise CheckpointError(
            "The keys are not a VGG16 state_dict (no `features.0.weight`). Re-export it "
            "from the notebook that trained it."
        )

    # Build the shell on the meta device and hand the real tensors straight over. A
    # 538 MB VGG16 built the ordinary way holds a random copy and the checkpoint at the
    # same time, which peaks around 1.3 GB; this peaks around 870 MB, and on a free
    # Streamlit container that difference decides whether the app runs.
    try:
        with torch.device("meta"):
            model = _build_vgg16()
        model.load_state_dict(state_dict, strict=True, assign=True)
    except (TypeError, RuntimeError) as exc:
        # No `assign` on this torch, or the checkpoint does not fit: build for real and
        # let the ordinary path produce the readable error.
        model = _build_vgg16()
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc2:
            raise CheckpointError(
                "The checkpoint does not fit the VGG16 architecture this app builds: "
                + _first_line(exc2)
                + " A checkpoint from `vgg16_bn` will fail here, because its keys carry "
                "batch-norm layers that plain vgg16 does not have."
            ) from exc2
    return model, f"plain state_dict ({len(state_dict)} tensors)"


def load_checkpoint(path: Path):
    """Load a plain state_dict or a whole pickled nn.Module. Returns (model, description)."""
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # corrupt file, unzipped checkpoint, wrong torch version
        raise CheckpointError(
            f"`models/{path.name}` could not be read by torch ({type(exc).__name__}). "
            "If you unzipped it, that is the problem: torch saves a `.pth` as a zip and "
            "needs its layout intact. Re-export the weights from the notebook, or run "
            "`python fix_unzipped_checkpoint.py <unzipped folder>` to rebuild the file."
        ) from exc

    if isinstance(obj, nn.Module):
        num_classes = _module_out_features(obj)
        if num_classes != NUM_CLASSES:
            raise CheckpointError(
                f"The saved model outputs {num_classes} classes, but this app expects "
                f"{NUM_CLASSES} Oxford Pets breeds."
            )
        obj.eval()
        return obj, f"full saved model ({type(obj).__name__})"

    state_dict = _state_dict_from_dict(obj) if isinstance(obj, dict) else None
    if state_dict is None:
        raise CheckpointError(
            "This file is neither a state_dict nor a saved model. Save the weights with "
            "`torch.save(model.state_dict(), path)` or `torch.save(model, path)`."
        )

    state_dict = _strip_module_prefix(state_dict)
    state_dict = _to_float32(state_dict)
    model, label = _model_from_state_dict(state_dict)
    model.eval()
    return model, label


def find_checkpoint(models_dir: Path = MODELS_DIR):
    """Return the checkpoint to use: the newest .pth/.pt in models/, or None.

    A download still in flight is written as `<name>.part`, so it is never returned
    here and can never be loaded half-written.
    """
    if not models_dir.is_dir():
        return None
    candidates = [
        p for p in models_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".pth", ".pt"}
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def unzipped_checkpoint_dir(models_dir: Path = MODELS_DIR):
    """Return a directory in models/ (or one level below it) that is an unzipped checkpoint."""
    if not models_dir.is_dir():
        return None

    def looks_unzipped(path: Path) -> bool:
        return path.is_dir() and (path / "data.pkl").is_file() and (path / "data").is_dir()

    for entry in sorted(models_dir.iterdir()):
        if looks_unzipped(entry):
            return entry
        if entry.is_dir():
            for nested in sorted(entry.iterdir()):
                if looks_unzipped(nested):
                    return nested
    return None


@st.cache_resource(show_spinner="Loading the model")
def cached_model(path_str: str, modified: float):
    return load_checkpoint(Path(path_str))


def prepare_image(image: Image.Image) -> Image.Image:
    """EXIF-correct and RGB. Sizing is the eval transform's job, so any shape works."""
    return ImageOps.exif_transpose(image).convert("RGB")


def predict(model: nn.Module, image: Image.Image) -> torch.Tensor:
    tensor = EVAL_TRANSFORM(prepare_image(image)).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
    return torch.softmax(logits.squeeze(0), dim=0)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #


def about(loaded: str | None = None) -> None:
    st.markdown(
        """
**What this is.** A VGG16 image classifier fine-tuned on the Oxford-IIIT Pet dataset.
Give it a photo of one cat or dog and it names the breed: one of 37, 25 dog breeds and
12 cat breeds.

**How it was trained.** ImageNet weights, the 13 convolutional layers frozen, the
1,000-way head replaced with a 37-way one and trained for 5 epochs, then the last
convolutional block (`features[24:]`) unfrozen and trained for 4 more at a tenth of the
learning rate. Input is 224x224: random crops covering 70 to 100 percent of the image,
flips and colour jitter while training, resize to 256 then centre crop to 224 at
inference, ImageNet normalisation.

**How well it does.** The original Colab run reported 89.04% on the official test split,
but it picked the best of its five epochs on that test set, so the figure is the best of
five scores rather than an estimate for unseen images. The cleaned notebook carves a
10% validation split out of the training data, chooses each stage's epoch on that, and
scores the test split once, so its numbers are the ones to quote. That notebook has not
been run yet, and this app does not measure the checkpoint either: until it is, treat
89.04% as an upper bound, not a result.

**What it is not.** It is not a breed identification service and not veterinary advice.
It saw one animal per photo, roughly centred. A photo with two pets, an animal far from
the camera, or a mixed-breed dog still gets a confident answer from the nearest of the 37
breeds. The dataset holds about 200 images per breed, which is enough to tell a Beagle
from a Basset Hound and not much more.
"""
    )
    if loaded:
        st.caption(f"Loaded checkpoint: `models/{loaded}`.")


def main() -> None:
    st.set_page_config(page_title="Oxford Pets breed classifier", page_icon="🐕", layout="wide")

    st.title("Oxford Pets breed classifier")
    st.markdown(
        "Upload a photo of one cat or dog. The model picks its best guess out of 37 breeds "
        "and shows the top five with probabilities."
    )
    st.caption(
        "VGG16 fine-tuned on Oxford-IIIT Pets. 37 cat and dog breeds, not a general "
        "animal classifier."
    )

    checkpoint = find_checkpoint()
    downloaded_now = False
    if checkpoint is None and WEIGHTS_URL.strip():
        try:
            checkpoint = download_weights(WEIGHTS_URL)
            downloaded_now = True
        except WeightsDownloadError as exc:
            st.error(str(exc))
            with st.expander("About this model"):
                about()
            st.stop()

    if checkpoint is None:
        st.warning(
            "No checkpoint is loaded, so the model is not ready to predict. "
            f"{CHECKPOINT_HINT}"
        )
        unzipped = unzipped_checkpoint_dir()
        if unzipped is not None:
            st.error(
                f"`models/{unzipped.name}/` is an unzipped checkpoint: it has `data.pkl` "
                "and a `data/` folder. torch cannot load it in that state. Run "
                f"`python fix_unzipped_checkpoint.py models/{unzipped.name}` to rebuild a "
                "valid `.pth`."
            )
        st.info(
            "The app stops here on purpose. Without the trained weights, VGG16 would "
            "predict random breeds, and a random answer presented as a prediction is "
            "worse than no answer."
        )
        with st.expander("About this model"):
            about()
        st.stop()

    try:
        model, description = cached_model(str(checkpoint), checkpoint.stat().st_mtime)
    except CheckpointError as exc:
        message = str(exc)
        if downloaded_now:
            # A bad download must not become the file every later rerun loads.
            try:
                checkpoint.unlink()
            except OSError:
                pass
            else:
                message += (
                    " The file that was just downloaded has been deleted, so reloading "
                    "the page fetches it again instead of reusing a bad copy."
                )
        st.error(message)
        st.caption(f"File: `models/{checkpoint.name}`")
        with st.expander("About this model"):
            about()
        st.stop()

    left, right = st.columns([1, 1.1], gap="large")

    image = None
    with left:
        upload = st.file_uploader(
            "Photo of one cat or dog",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )
        if upload is not None:
            try:
                image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
            except (UnidentifiedImageError, OSError):
                st.error("That file could not be opened as an image. Try a JPEG or PNG.")
                image = None
        if image is not None:
            st.image(image, caption=f"Your photo ({image.width}x{image.height})", width=420)

    with right:
        if image is None:
            st.info("Add a photo to see the prediction.")
        else:
            probs = predict(model, image)
            order = torch.argsort(probs, descending=True).tolist()[:5]

            c1, c2 = st.columns(2)
            c1.metric("Top prediction", CLASS_NAMES[order[0]])
            c2.metric("Confidence", f"{probs[order[0]].item():.1%}")

            st.markdown("**Top 5 breeds**")
            for rank, index in enumerate(order, start=1):
                bar, pct = st.columns([4, 1])
                bar.progress(
                    probs[index].item(), text=f"{rank}. {CLASS_NAMES[index]}"
                )
                pct.markdown(f"{probs[index].item():.1%}")

            st.caption(
                "These are the model's guesses, not an identification. The dataset has "
                "about 200 photos per breed, and a mixed-breed animal still gets the "
                "nearest pure breed."
            )

    with st.expander("About this model"):
        about(f"{checkpoint.name} ({description})")

    st.divider()
    st.caption(
        "Data: Oxford-IIIT Pet Dataset (Parkhi, Vedaldi, Zisserman and Jawahar, CVPR 2012), "
        "7,349 photos of 37 breeds. Model: torchvision VGG16, fine-tuned."
    )


if __name__ == "__main__":
    main()
