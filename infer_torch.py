#!/usr/bin/env python3
"""Run Molmo3 with PyTorch, to compare with infer_onnx.py."""

from transformers import AutoModelForImageTextToText
from infer_onnx import parse_args
from infer_onnx import prepare
from infer_onnx import show

import torch

def main() -> None:
    args = parse_args()
    processor, inputs, images, video = prepare(args)
    model = AutoModelForImageTextToText.from_pretrained(args.model_dir, trust_remote_code=True, dtype=torch.float32)
    model = model.to(args.device).eval()
    with torch.no_grad():
        out = model.generate(
            **{k: torch.from_numpy(v).to(args.device) for k, v in inputs.items()},
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True
        )
    show(args, processor, inputs, images, video, out.sequences.cpu().numpy(), out.grounding)

if __name__ == "__main__":
    main()