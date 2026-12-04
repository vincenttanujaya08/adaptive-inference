import argparse
import sys
from contextlib import redirect_stdout
from pathlib import Path

import torch
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify one image on the CPU.")
    parser.add_argument("image", type=Path, help="Path to a local image")
    args = parser.parse_args()

    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    try:
        with Image.open(args.image) as image:
            input_tensor = weights.transforms()(image.convert("RGB")).unsqueeze(0)
    except OSError as error:
        parser.error(f"cannot read image {args.image}: {error}")

    torch.set_num_threads(1)
    # TorchVision writes its first-download notice to stdout.
    with redirect_stdout(sys.stderr):
        model = mobilenet_v3_small(weights=weights).cpu().eval()
    with torch.inference_mode():
        probabilities = model(input_tensor).softmax(dim=1)
        score, class_index = probabilities[0].max(dim=0)

    label = weights.meta["categories"][class_index.item()]
    print(f"{label}\t{score.item():.6f}")


if __name__ == "__main__":
    main()
