"""Module 3: global descriptors, and patch descriptors for module 6."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import ENCODER, ENCODER_SIDE, FOREGROUND_SHARE, GRAY, GRAY_TOLERANCE
from .device import best_device

# The four encoders of Table III. All of timm except CLIP, which uses the package of OpenAI.
CHECKPOINTS = {"dinov2_vitb14": ENCODER, "clip_vitl14": "ViT-L/14", "convnext_tiny": "convnext_tiny.fb_in1k", "resnet50": "resnet50.a1_in1k"}


class Encoder:
    def __init__(self, name="dinov2_vitb14", device=None):
        self.device = device or best_device()
        if name.startswith("clip"):
            import clip
            model, self.transform = clip.load(CHECKPOINTS[name], device=self.device)
            self.model = model.eval().encode_image
            return
        import timm
        self.model = timm.create_model(CHECKPOINTS[name], pretrained=True, num_classes=0).eval().to(self.device)
        config = timm.data.resolve_model_data_config(self.model)
        self.transform = timm.data.create_transform(**config, is_training=False)
        self.mean = torch.tensor(config["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(config["std"]).view(1, 3, 1, 1)

    @torch.no_grad()
    def descriptors(self, crops):
        """Unit-norm global descriptors, one row per crop (the CLS token in DINOv2)."""
        x = torch.stack([self.transform(c.convert("RGB")) for c in crops]).to(self.device)
        return F.normalize(self.model(x).float(), dim=1).cpu().numpy()

    @torch.no_grad()
    def patches(self, crops):
        """For each crop, (P, selected): unit-norm descriptors of the G x G patches of the
        crop padded to a square, and which of them belong to the foreground."""
        squares = [pad_to_square(c) for c in crops]
        x = torch.stack([torch.from_numpy(np.asarray(s).copy()).permute(2, 0, 1).float().div(255) for s in squares])
        tokens = self.model.forward_features(((x - self.mean) / self.std).to(self.device))
        tokens = F.normalize(tokens[:, self.model.num_prefix_tokens:].float(), dim=2).cpu().numpy()
        return [(t, foreground(s, int(round(len(t) ** 0.5)))) for t, s in zip(tokens, squares)]


def pad_to_square(crop, side=ENCODER_SIDE):
    crop, longest = crop.convert("RGB"), max(crop.size)
    out = Image.new("RGB", (longest, longest), GRAY)
    out.paste(crop, ((longest - crop.width) // 2, (longest - crop.height) // 2))
    return out.resize((side, side), Image.BILINEAR)


def foreground(square, grid):
    """Patches in which enough pixels differ from the background gray."""
    differs = (np.abs(np.asarray(square).astype("int16") - GRAY[0]).max(axis=2) > GRAY_TOLERANCE).astype("float32")
    step = differs.shape[0] // grid
    share = differs[:grid * step, :grid * step].reshape(grid, step, grid, step).mean(axis=(1, 3))
    return share.reshape(-1) > FOREGROUND_SHARE
