from infer_onnx import Molmo3Onnx
from infer_onnx import messages
from quantize_onnx import quantize_all

import shutil
import numpy as np

def test_quantize(tiny_onnx_dir, processor, image, tmp_path):
    model_dir = shutil.copytree(tiny_onnx_dir, tmp_path / "model")
    quantize_all(model_dir / "onnx")
    inputs = processor.apply_chat_template(messages("Point to the cat."), images=[image("chelsea.png")], tokenize=True, return_tensors="np")
    args = (inputs["input_ids"], inputs["attention_mask"], np.cumsum(inputs["attention_mask"], axis=-1) - 1, None)
    images = (inputs["pixel_values"], inputs["token_pooling"], inputs["patch_pos_ids"])
    expected, _ = Molmo3Onnx(model_dir).forward(*args, *images)
    quantized = Molmo3Onnx(model_dir, quantized=True)
    actual, _ = quantized.forward(*args, *images)
    assert np.corrcoef(actual.ravel(), expected.ravel())[0, 1] > 0.99
    sequences, _ = quantized.generate(**inputs, max_new_tokens=4)
    assert sequences.shape[1] == inputs["input_ids"].shape[1] + 4