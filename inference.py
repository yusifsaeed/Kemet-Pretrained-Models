"""Load the Kaggle export once. No network calls or class sorting."""
import base64
import io
import json
import math
import os
import threading
import time
import zipfile
from pathlib import Path

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

ARCH = "maxvit_tiny_tf_224.in1k"
LIMIT = 10 * 1024 * 1024
FILES = {"config.json": 65536, "classes.json": 1048576, "model.pth": 256 * 1024**2}


class InvalidImage(ValueError):
    pass


def read_export(path):
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".pth":
        if path.stat().st_size > FILES["model.pth"]:
            raise ValueError("Unexpected weight file size")
        labels = Path(__file__).resolve().parent / "labels"
        return {"config.json": (labels/"config.json").read_bytes(),
                "classes.json": (labels/"classes.json").read_bytes(), "model.pth": path.read_bytes()}
    if path.is_dir():
        if any((path / k).stat().st_size > limit for k, limit in FILES.items()):
            raise ValueError("Unexpected export size")
        return {k: (path / k).read_bytes() for k in FILES}
    # Read only the three named entries, including exports wrapped in one directory.
    with zipfile.ZipFile(path) as z:
        data, parents = {}, set()
        for name, limit in FILES.items():
            entries = [e for e in z.infolist() if Path(e.filename).name == name
                       and "__MACOSX" not in e.filename and not e.is_dir()]
            if len(entries) != 1 or entries[0].file_size > limit:
                raise ValueError(f"Expected a single {name} within size limits")
            parents.add(Path(entries[0].filename).parent)
            data[name] = z.read(entries[0])
        if len(parents) != 1:
            raise ValueError("Files must be in the same directory")
        return data


class Classifier:
    def __init__(self, path):
        bundle = read_export(path)
        cfg = json.loads(bundle["config.json"])
        names = json.loads(bundle["classes.json"])
        ref = Path(__file__).resolve().parent / "labels"
        expected = json.loads((ref/"config.json").read_bytes())
        if names != json.loads((ref/"classes.json").read_bytes()) or any(
            cfg[k] != expected[k] for k in ("mean", "std", "num_classes", "image_size", "resize", "model_name")
        ):
            raise ValueError("The export must match the Egyptian Monuments 38-class project.")
        if not (isinstance(names, list) and 2 <= len(names) <= 10000 and
                all(isinstance(x, str) and x.strip() for x in names) and
                len(set(names)) == len(names) == cfg["num_classes"]):
            raise ValueError("Invalid class mapping")
        if (cfg["model_name"], cfg["image_size"], cfg["resize"]) != (ARCH, 224, 256):
            raise ValueError("Expected MaxViT Tiny at 224 pixels with resize 256")
        for key in ("mean", "std"):
            if len(cfg[key]) != 3 or not all(math.isfinite(x) for x in cfg[key]):
                raise ValueError("Invalid normalization configuration")
        if min(cfg["std"]) <= 0:
            raise ValueError("Expected a positive standard deviation")
        self.names = names
        self.lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        self.crop = transforms.Compose([
            transforms.Resize(cfg["resize"]), transforms.CenterCrop(cfg["image_size"]),
        ])
        self.normalize = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize(cfg["mean"], cfg["std"])
        ])
        try:
            import timm
        except ModuleNotFoundError as exc:
            if exc.name != "timm":
                raise
            from maxvit import maxvit_tiny
            self.model = maxvit_tiny(len(names))
            self.backend = "PyTorch"
        else:
            self.model = timm.create_model(ARCH, pretrained=False, num_classes=len(names), img_size=224)
            self.backend = f"timm {timm.__version__}"
        state = torch.load(io.BytesIO(bundle.pop("model.pth")), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, raw, *, include_crop=False):
        with self.lock:
            start = time.perf_counter()
            try:
                with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as img:
                    if img.width * img.height > 25000000 or max(img.size) > 12 * min(img.size):
                        raise InvalidImage("Use a photo under 25 megapixels with a regular aspect ratio.")
                    if getattr(img, "is_animated", False):
                        raise InvalidImage("Choose a still photo.")
                    crop = self.crop(ImageOps.exif_transpose(img).convert("RGB"))
                    tensor = self.normalize(crop).unsqueeze(0)
            except InvalidImage:
                raise
            except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                raise InvalidImage("Choose a readable JPEG, PNG or WebP photo.") from None
            logits = self.model(tensor.to(self.device))
            probs = logits.softmax(dim=1)[0].cpu()
            if not torch.isfinite(probs).all():
                raise RuntimeError("Invalid model output")
            scores, indices = probs.topk(min(3, len(self.names)))
            top = [{"label": self.names[i], "score": p} for p, i in zip(scores.tolist(), indices.tolist())]
            result = {
                "prediction": top[0]["label"], "confidence": top[0]["score"], "top_k": top,
                "inference_time_ms": round((time.perf_counter() - start) * 1000, 1),
            }
            if include_crop:
                # Return the RGB pixels before normalization, without the photo's metadata.
                buffer = io.BytesIO()
                crop.info.clear()
                crop.save(buffer, "PNG")
                result["crop_png"] = base64.b64encode(buffer.getvalue()).decode("ascii")
            return result
