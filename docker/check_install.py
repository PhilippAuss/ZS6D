"""Default command: checks the installation (CPU is enough) with one descriptor extraction by the upstream extractor."""
import os

import torch
from PIL import Image

from src.pose_extractor import PoseViTExtractor

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = PoseViTExtractor(model_type="dino_vits8", stride=4, device=device)
    img = Image.open(os.path.join(CODE, "test", "000001.png")).convert("RGB").crop((0, 0, 200, 200))
    prep, _, _ = extractor.preprocess(img, load_size=224)
    with torch.no_grad():
        desc = extractor.extract_descriptors(prep.to(device), layer=11, facet="key", bin=False, include_cls=True)
    ok = tuple(desc.shape) == (1, 1, 3026, 384)
    print(f"[check] device {device}, descriptor {tuple(desc.shape)}: {'OK' if ok else 'WRONG SHAPE'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
