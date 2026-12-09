from transformers import LogitsProcessor
from transformers import LogitsProcessorList
from unittest import mock
from infer_onnx import messages

import contextlib
import json
import pathlib
import sys
import infer_onnx
import infer_torch
import numpy as np
import pytest
import torch

ATOL = 1e-4
IMAGE = pathlib.Path(__file__).parent.parent / "assets" / "chelsea.png"

class ForceTokens(LogitsProcessor):
    def __init__(self, tokens: list[int], prompt_length: int):
        self.tokens = tokens
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores):
        forced = torch.full_like(scores, -float("inf"))
        forced[:, self.tokens[input_ids.shape[1] - self.prompt_length]] = 0
        return forced

def torch_generate(model, inputs, max_new_tokens=12, forced=None):
    kwargs = {}
    if forced:
        kwargs = {"logits_processor": LogitsProcessorList([ForceTokens(forced, inputs["input_ids"].shape[1])])}
        max_new_tokens = len(forced)
    with torch.no_grad():
        return model.generate(
            **{k: torch.from_numpy(v) for k, v in inputs.items()},
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            **kwargs
            )

def assert_same_generation(onnx_model, torch_model, inputs, forced=None):
    sequences, grounding = onnx_model.generate(**inputs, max_new_tokens=12, forced_tokens=forced)
    expected = torch_generate(torch_model, inputs, forced=forced)
    np.testing.assert_array_equal(sequences, expected.sequences.numpy())
    assert len(grounding) == len(expected.grounding)
    for actual, wanted in zip(grounding, expected.grounding):
        assert actual.point_ids == wanted.point_ids
        assert actual.mask_anchors == wanted.mask_anchors
        assert len(actual.mask_scores) == len(wanted.mask_scores)
        for scores, wanted_scores in zip(actual.mask_scores, wanted.mask_scores):
            np.testing.assert_allclose(scores, wanted_scores.numpy(), atol=ATOL)
        assert actual.no_point == (None if wanted.no_point is None else pytest.approx(wanted.no_point, abs=ATOL))
    return sequences, grounding

def grounding_tokens(config, eos: int) -> list[int]:
    text, patch, subpatch, loc = 11, config.point_patch_id, config.point_subpatch_id, config.point_loc_id
    return [
        text,
        *[patch, subpatch, loc],
        *[patch, subpatch, loc],
        patch,
        text,
        *[config.center_patch_id, subpatch, loc],
        text,
        *[patch, config.seg_mask_id],
        *[patch, config.seg_mask_id],
        text,
        eos
        ]

@contextlib.contextmanager
def presence_threshold(value: float, *models):
    saved = [m.config.presence_threshold for m in models]
    for m in models:
        m.config.presence_threshold = value
    try:
        yield
    finally:
        for m, v in zip(models, saved):
            m.config.presence_threshold = v

def test_prefill(onnx_model, torch_model, processor, image):
    inputs = processor.apply_chat_template(messages("Point to the cat."), images=[image("chelsea.png")], tokenize=True, return_tensors="np")
    logits, past = onnx_model.forward(
        inputs["input_ids"],
        inputs["attention_mask"],
        np.cumsum(inputs["attention_mask"], axis=-1) - 1,
        None,
        inputs["pixel_values"],
        inputs["token_pooling"],
        inputs["patch_pos_ids"]
        )
    with torch.no_grad():
        expected = torch_model(**{k: torch.from_numpy(v) for k, v in inputs.items()}, logits_to_keep=1)
    np.testing.assert_allclose(logits, expected.logits.numpy(), atol=ATOL)
    cache = getattr(expected, "past_key_values", None) or expected.cache
    for i, layer in enumerate(cache.layers):
        np.testing.assert_allclose(past[f"past_key_values.{i}.key"], layer.keys.numpy(), atol=ATOL)
        np.testing.assert_allclose(past[f"past_key_values.{i}.value"], layer.values.numpy(), atol=ATOL)

def test_text(onnx_model, torch_model, processor):
    inputs = processor.apply_chat_template(messages("What is ONNX?", num_images=0), tokenize=True, return_tensors="np")
    assert_same_generation(onnx_model, torch_model, inputs)

def test_image(onnx_model, torch_model, processor, image):
    inputs = processor.apply_chat_template(messages("Point to the cat."), images=[image("chelsea.png")], tokenize=True, return_tensors="np")
    assert_same_generation(onnx_model, torch_model, inputs)

def test_two_images(onnx_model, torch_model, processor, image):
    inputs = processor.apply_chat_template(
        messages("Which image has a cup?", num_images=2),
        images=[image("astronaut.png", (300, 200)), image("coffee.png", (200, 300))],
        tokenize=True,
        return_tensors="np"
        )
    assert_same_generation(onnx_model, torch_model, inputs)

def test_video(onnx_model, torch_model, processor, video):
    inputs = processor.apply_chat_template(messages("Track the cat.", num_images=0, video=True), videos=[video], tokenize=True, return_tensors="np")
    assert_same_generation(onnx_model, torch_model, inputs)

def test_padded_batch(onnx_model, torch_model, processor, image):
    inputs = processor.apply_chat_template(
        [messages("Point to the cat."), messages("Point to the cup.", num_images=2)],
        images=[image("chelsea.png"), image("astronaut.png", (200, 150)), image("coffee.png")],
        tokenize=True,
        return_tensors="np"
        )
    assert (inputs["attention_mask"] == 0).any()
    assert_same_generation(onnx_model, torch_model, inputs)

@pytest.mark.parametrize("threshold", [0.5, 0.0])
def test_grounding(onnx_model, torch_model, processor, image, threshold):
    inputs = processor.apply_chat_template(messages("Point to the cat."), images=[image("chelsea.png")], tokenize=True, return_tensors="np")
    forced = grounding_tokens(torch_model.config, onnx_model.generation_config["eos_token_id"])
    with presence_threshold(threshold, onnx_model, torch_model):
        _, grounding = assert_same_generation(onnx_model, torch_model, inputs, forced)
    assert grounding[0].mask_scores
    if threshold == 0.0:
        assert len(grounding[0].point_ids) == 3

def test_input_points(onnx_model, torch_model, processor, image):
    images = [image("chelsea.png")]
    first = messages("Point to the cat.")
    inputs = processor.apply_chat_template(first, images=images, tokenize=True, return_tensors="np")
    forced = grounding_tokens(torch_model.config, onnx_model.generation_config["eos_token_id"])
    with presence_threshold(0.0, onnx_model, torch_model):
        sequences, grounding = assert_same_generation(onnx_model, torch_model, inputs, forced)
        answer = processor.answer_message(sequences[0, inputs["input_ids"].shape[1] :], grounding[0])
        second = processor.apply_chat_template(
            [*first, answer, {"role": "user", "content": "And its tail?"}],
            images=images,
            tokenize=True,
            return_tensors="np"
            )
        assert "input_point_ids" in second
        assert_same_generation(onnx_model, torch_model, second)

def test_decode(onnx_model, torch_model, processor, image):
    images = [image("chelsea.png")]
    inputs = processor.apply_chat_template(messages("Segment the cat."), images=images, tokenize=True, return_tensors="np")
    forced = grounding_tokens(torch_model.config, onnx_model.generation_config["eos_token_id"])
    sequences, grounding = onnx_model.generate(**inputs, forced_tokens=forced)
    expected = torch_generate(torch_model, inputs, forced=forced)
    n = inputs["input_ids"].shape[1]
    document = processor.decode(sequences[0, n:], grounding[0], images=images)
    wanted = processor.decode(expected.sequences[0, n:], expected.grounding[0], images=images)
    assert document["text"] == wanted["text"]
    assert len(document["multi_modal"]) == len(wanted["multi_modal"])
    for element, wanted_element in zip(document["multi_modal"], wanted["multi_modal"]):
        assert element["type"] == wanted_element["type"]
        assert element.get("coordinates") == wanted_element.get("coordinates")
        assert element.get("masks") == wanted_element.get("masks")
    assert infer_onnx.visualize(np.asarray(images[0]), "Segment the cat.", document, processor).ndim == 3

def run(module, argv: list[str], capsys) -> dict:
    with mock.patch.object(sys, "argv", [f"{module.__name__}.py", *argv]):
        module.main()
    return json.loads(capsys.readouterr().out)

@pytest.mark.parametrize("prompt", ["Point to the cat.", "Segment the cat."])
def test_onnx_equals_torch(tiny_model_dir, tiny_onnx_dir, tmp_path, capsys, prompt):
    argv = ["--image", str(IMAGE), "--prompt", prompt, "--max-new-tokens", "8"]
    actual = run(infer_onnx, [*argv, "--model-dir", str(tiny_onnx_dir), "--output", str(tmp_path / "onnx.jpg")], capsys)
    expected = run(infer_torch, [*argv, "--model-dir", str(tiny_model_dir), "--output", str(tmp_path / "torch.jpg")], capsys)
    assert actual == expected
    assert (tmp_path / "onnx.jpg").exists()