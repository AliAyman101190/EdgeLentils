# Step 4, part 2: keep only the marked pixels that the CNN accepts as lane paint
#
# In your own code:
#     from lane_filter import fit_lanes_with_cnn, load_model
#     photo = cv2.imread("road_01.jpg")
#     result = fit_lanes_with_cnn(load_model(), photo)
import json
from pathlib import Path

import torch
from lane_fit import fit_lanes
from lane_patches import cut_patches, keep_cells, marked_cells
from lane_preprocess import find_lane_pixels
from torch import nn

MODEL_DIR = Path(__file__).resolve().parent / "models_lane"
THRESHOLD = json.loads((MODEL_DIR / "settings.json").read_text())["threshold"]


# The same network as in lane_cnn.ipynb
def conv_block(channels_in, channels_out):
    return nn.Sequential(nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1),
                         nn.BatchNorm2d(channels_out), nn.ReLU(), nn.MaxPool2d(2))


def build_lane_cnn():
    return nn.Sequential(
        conv_block(3, 16), conv_block(16, 32), conv_block(32, 64),
        nn.Flatten(), nn.Dropout(0.5), nn.Linear(64 * 6 * 6, 2),
    )


def load_model():
    model = build_lane_cnn()
    model.load_state_dict(torch.load(MODEL_DIR / "cnn.pt", map_location="cpu", weights_only=True))
    # eval() switches off dropout and uses the saved batch normalization values
    return model.eval()


# How sure the model is, from 0 to 1, that each patch shows lane paint
def lane_probabilities(model, patches):
    # OpenCV stores blue, green, red, so the colors are turned around like in training
    images = torch.from_numpy(patches[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        return model(images).softmax(1)[:, 1].numpy()


# The step 1 mask of a photo, without the cells that the CNN rejects
def filter_mask(model, photo):
    mask = find_lane_pixels(photo)
    cells = marked_cells(mask)
    if not cells:
        return mask
    accepted = lane_probabilities(model, cut_patches(photo, cells)) >= THRESHOLD
    return keep_cells(mask, [cell for cell, keep in zip(cells, accepted) if keep])


# Fit the lines on the filtered pixels. If that fails, for example because the CNN removed a curb,
# use all the pixels from step 1. "method" says which one was used
def fit_lanes_with_cnn(model, photo):
    if photo is not None:
        result = fit_lanes(photo, filter_mask(model, photo))
        if result["status"] == "fitted":
            return {**result, "method": "cnn"}
    return {**fit_lanes(photo), "method": "plain"}
