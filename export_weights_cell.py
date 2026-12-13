# Paste this as the LAST cell of the Oxford Pets VGG16 notebook and run it.
# It writes a plain state_dict that app.py loads without any conversion.

import os
import torch

model.eval()
OUT = "/kaggle/working/vgg16_pets_best.pth"
torch.save(model.state_dict(), OUT)

state = model.state_dict()
print(f"saved {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")
print(f"tensors: {len(state)}")
print(f"head: {model.classifier[6]}")
print(f"classifier.6.weight shape: {tuple(state['classifier.6.weight'].shape)}   (expect (37, 4096))")

back = torch.load(OUT, map_location="cpu", weights_only=True)
print(f"reloads: {tuple(back['classifier.6.weight'].shape)}")

# Optional: VGG16 is 538 MB in float32, which is over GitHub's 100 MiB file limit and
# close to the memory a free Streamlit container has. Half precision halves both:
#   half = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}
#   torch.save(half, "/kaggle/working/vgg16_pets_best_fp16.pth")   # about 269 MB
# app.py reads fp16 weights and upcasts them, so either file works. Use the fp16 one if
# git push complains about file size, and keep the name ending in .pth.

print("Download it from the notebook's Output tab and put it in models/ as-is.")
print("Do not zip it, and never unzip a .pth.")
