from transformers import AutoModelForImageTextToText
from transformers import AutoProcessor
from typing import Any
from infer_onnx import Molmo3Onnx
from infer_onnx import messages

import gc
import pathlib
import PIL.Image
import pytest
import torch

ROOT = pathlib.Path(__file__).parent.parent
MODEL_DIR = ROOT / "molmo3_hf"
ONNX_DIR = ROOT / "models" / "Molmo3-4B-ONNX"
MAX_NEW_TOKENS = 64
MIN_MASK_IOU = 0.99
MAX_POINT_ERROR = 1.0
CASES = [
    (["chelsea.png"], "Point to the cat."),
    (["chelsea.png"], "Segment the cat."),
    (["coffee.png"], "Point to the spoon."),
    (["coffee.png"], "Segment the cup."),
    (["astronaut.png"], "Describe this image."),
    (["astronaut.png"], "How far is the astronaut from the camera, in meters?"),
    (["rocket.jpg"], "Point to the rocket."),
    (["chelsea.png", "coffee.png"], "Point to the cat in each image.")
    ]

pytestmark = pytest.mark.skipif(
    not any(MODEL_DIR.glob("*.safetensors")) or not (ONNX_DIR / "onnx").exists(),
    reason="needs the weights in molmo3_hf/ and the export in models/Molmo3-4B-ONNX/"
    )

def inputs(processor, names: list[str], prompt: str):
    images = [PIL.Image.open(ROOT / "assets" / name).convert("RGB") for name in names]
    return processor.apply_chat_template(messages(prompt, len(images)), images=images, tokenize=True, return_tensors="np"), images

def generate_all(processor, generate) -> list[dict]:
    results = []
    for names, prompt in CASES:
        x, images = inputs(processor, names, prompt)
        sequences, grounding = generate(**x, max_new_tokens=MAX_NEW_TOKENS)
        ids = list(sequences[0, x["input_ids"].shape[1] :].tolist())
        document = processor.decode(ids, grounding[0], images=images)
        print(f"{prompt!r} -> {document['text']!r}")
        results.append({"ids": ids, "point_ids": grounding[0].point_ids, "document": document})
    return results

def iou(a, b) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0

def test_real():
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    actual = generate_all(processor, Molmo3Onnx(ONNX_DIR).generate)
    gc.collect()
    model: Any = AutoModelForImageTextToText.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=torch.float32)

    def torch_generate(max_new_tokens, **x):
        with torch.inference_mode():
            out = model.eval().generate(
                **{k: torch.from_numpy(v) for k, v in x.items()},
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True
                )
        return out.sequences.numpy(), out.grounding

    expected = generate_all(processor, torch_generate)
    for (_, prompt), a, e in zip(CASES, actual, expected):
        assert a["ids"] == e["ids"], prompt
        assert a["point_ids"] == e["point_ids"], prompt
        for element, wanted in zip(a["document"]["multi_modal"], e["document"]["multi_modal"], strict=True):
            for c, w in zip(element.get("coordinates") or [], wanted.get("coordinates") or []):
                if "x" in c:
                    assert max(abs(c["x"] - w["x"]), abs(c["y"] - w["y"])) <= MAX_POINT_ERROR, prompt
            for rle, wanted_rle in zip(element.get("masks", []), wanted.get("masks", [])):
                mask, wanted_mask = (processor.rle_to_mask(r).astype(bool) for r in (rle, wanted_rle))
                assert iou(mask, wanted_mask) >= MIN_MASK_IOU, prompt