from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from export_onnx import attention_mask_4d
from export_onnx import save_sharded
from infer_onnx import image_pos_ids
from infer_onnx import messages
from infer_onnx import vision_span_ids

import inspect
import numpy as np
import onnx
import onnxruntime
import torch

def padded_batch(processor, image):
    return processor.apply_chat_template(
        [messages("Point to the cat."), messages("Point to the cup.", num_images=2)],
        images=[image("chelsea.png"), image("coffee.png", (200, 150)), image("chelsea.png")],
        tokenize=True,
        return_tensors="np"
        )

def causal_mask(model, input_ids, attention_mask, past_length=0):
    text = model.config.text_config
    params = inspect.signature(create_causal_mask).parameters
    cache = None
    if past_length:
        cache = DynamicCache(config=text)
        kv = torch.zeros(input_ids.shape[0], text.num_key_value_heads, past_length, 4)
        for i in range(text.num_hidden_layers):
            cache.update(kv, kv, i)
    kwargs = {
        "config": text,
        "inputs_embeds": torch.zeros(*input_ids.shape, 8),
        "attention_mask": attention_mask,
        "cache" if "cache" in params else "past_key_values": cache
        }
    if "cache_position" in params:
        kwargs["cache_position"] = torch.arange(past_length, past_length + input_ids.shape[1])
    if not past_length:
        kwargs["or_mask_function"] = model.model.bidirectional_mask_fn(input_ids)
    return create_causal_mask(**kwargs)

def test_attention_mask_prefill(torch_model, processor, image):
    inputs = padded_batch(processor, image)
    assert (inputs["attention_mask"] == 0).any()
    input_ids = torch.from_numpy(inputs["input_ids"])
    attention_mask = torch.from_numpy(inputs["attention_mask"])
    spans = torch.from_numpy(vision_span_ids(inputs["input_ids"], torch_model.config))
    actual = attention_mask_4d(attention_mask, spans, 0)
    expected = causal_mask(torch_model, input_ids, attention_mask)
    torch.testing.assert_close(actual, expected.expand_as(actual))
    assert (actual & ~torch.ones_like(actual[0, 0]).tril()).any()

def test_attention_mask_decode(torch_model, processor, image):
    inputs = padded_batch(processor, image)
    past_length = inputs["input_ids"].shape[1]
    attention_mask = torch.cat([torch.from_numpy(inputs["attention_mask"]), torch.ones(2, 1, dtype=torch.long)], 1)
    actual = attention_mask_4d(attention_mask, torch.full((2, 1), -1), past_length)
    expected = causal_mask(torch_model, torch.full((2, 1), 11), attention_mask, past_length)
    if expected is None:  # sdpa returns None when nothing is masked
        expected = attention_mask.bool()[:, None, None, :]
    torch.testing.assert_close(actual, expected.expand_as(actual))

def test_image_pos_ids(torch_model, processor, image):
    input_ids = padded_batch(processor, image)["input_ids"]
    expected = torch_model.model.image_pos_ids(torch.from_numpy(input_ids))
    np.testing.assert_array_equal(image_pos_ids(input_ids, torch_model.config), expected.numpy())

def test_image_pos_ids_video(torch_model, processor, video):
    input_ids = processor.apply_chat_template(
        messages("Track the cat.", num_images=0, video=True), videos=[video], tokenize=True, return_tensors="np")["input_ids"]
    expected = torch_model.model.image_pos_ids(torch.from_numpy(input_ids))
    np.testing.assert_array_equal(image_pos_ids(input_ids, torch_model.config), expected.numpy())

def test_save_sharded(tiny_onnx_dir, tmp_path):
    path = tiny_onnx_dir / "onnx" / "decoder_model_merged.onnx"
    model = onnx.load(path)
    max_size = max(len(t.raw_data) for t in model.graph.initializer)
    shards = save_sharded(model, tmp_path / path.name, max_size)
    assert [s.name for s in shards[:2]] == ["decoder_model_merged.onnx_data", "decoder_model_merged.onnx_data_1"]
    assert all(s.stat().st_size <= max_size for s in shards)
    session = onnxruntime.InferenceSession(path)
    rng = np.random.default_rng(0)
    inputs = {}
    for i in session.get_inputs():
        shape = [d if isinstance(d, int) else 0 if d == "past_sequence_length" else 3 for d in i.shape]
        inputs[i.name] = (
            rng.normal(size=shape).astype(np.float32) if i.type == "tensor(float)" else np.ones(shape, np.int64)
            )
    inputs["position_ids"] = np.tile(np.arange(3), (3, 1))
    sharded = onnxruntime.InferenceSession(tmp_path / path.name)
    for actual, expected in zip(sharded.run(None, inputs), session.run(None, inputs)):
        np.testing.assert_array_equal(actual, expected)