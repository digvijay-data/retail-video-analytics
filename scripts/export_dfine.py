"""Export a D-FINE checkpoint to an ONNX file for this project.

Only needed to rebuild the bundled model. Requires PyTorch and a clone of
https://github.com/Peterande/D-FINE (Apache-2.0). Example:

    python scripts/export_dfine.py --repo ../D-FINE --size n \
        --checkpoint dfine_n_coco.pth --height 384 --width 640 --out dfine_n_384x640.onnx

Use the *_coco checkpoints. The authors warn that the *_obj365 and *_obj2coco ones
may carry the Objects365 dataset terms, which are not cleared for commercial use.
"""

import argparse
import os
import sys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--repo", required=True, help="path to the D-FINE clone")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--size", default="n", choices=["n", "s", "m", "l", "x"])
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, ckpt = os.path.abspath(a.out), os.path.abspath(a.checkpoint)
    os.chdir(a.repo)
    sys.path.insert(0, os.getcwd())

    import torch
    from src.core import YAMLConfig

    shape = [a.height, a.width]
    cfg = YAMLConfig(f"configs/dfine/dfine_hgnetv2_{a.size}_coco.yml", eval_spatial_size=shape)
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = state["ema"]["module"] if "ema" in state else state["model"]
    # anchors are rebuilt for the new input shape
    state = {k: v for k, v in state.items() if k not in ("decoder.anchors", "decoder.valid_mask")}
    cfg.model.load_state_dict(state, strict=False)

    class PersonDetector(torch.nn.Module):
        """Image in (RGB, 0-1), person boxes (cx, cy, w, h in 0-1) and scores out."""

        def __init__(self):
            super().__init__()
            self.net = cfg.model.deploy()

        def forward(self, images):
            y = self.net(images)
            return y["pred_boxes"], y["pred_logits"][..., 0].sigmoid()

    net = PersonDetector().eval()
    x = torch.rand(1, 3, *shape)
    net(x)
    torch.onnx.export(
        net, (x,), out, input_names=["images"], output_names=["boxes", "scores"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    print("saved", out)


if __name__ == "__main__":
    main()
