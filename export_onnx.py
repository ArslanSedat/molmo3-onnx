#!/usr/bin/env python3

from loguru import logger
from onnx import external_data_helper
from transformers import AutoModelForImageTextToText
from transformers import AutoProcessor
from transformers.cache_utils import DynamicCache
from collections.abc import Callable
from typing import Any
from infer_onnx import Molmo3Onnx
from infer_onnx import image_pos_ids
from infer_onnx import messages

import argparse
import pathlib
import shutil
import sys
import types
import numpy as np
import onnx
import onnxruntime
import onnxslim
import PIL.Image
import torch

MAX_PROTOBUF_SIZE = 2**31 - 1
MAX_SHARD_SIZE = 2_000_000_000 #because of the github limit
MODEL_FILES = [
    "chat_template.jinja",
    "config.json",
    "configuration_molmo3.py",
    "generation_config.json",
    "modeling_molmo3.py",
    "processing_molmo3.py",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json"
    ]

class VisionEncoder(torch.nn.Module):
    """Molmo3Model.encode_images"""
    def __init__(self, model: Any):
        super().__init__()
        self.model = model.model
    def forward(self, pixel_values, token_pooling, patch_pos_ids):
        image_features, vit_features, conv, diffusion_weights = self.model.encode_images(pixel_values, token_pooling, patch_pos_ids)
        return image_features, self.model.subpatch_hidden(vit_features), conv, diffusion_weights

class EmbedTokens(torch.nn.Module):
    def __init__(self, model: Any):
        super().__init__()
        self.model = model.model
    def forward(self, input_ids):
        cfg = self.model.config
        input_ids = torch.where(input_ids == cfg.image_low_res_id, cfg.image_patch_id, input_ids)
        return self.model.transformer.wte(input_ids)

def attention_mask_4d(attention_mask, vision_span_ids, past_length):
    """Same mask as create_causal_mask in Molmo3Model.forward."""
    length = vision_span_ids.shape[1]
    total = attention_mask.shape[1]
    q_idx = torch.arange(length) + past_length
    kv_idx = torch.arange(total)
    causal = kv_idx[None, :] <= q_idx[:, None]
    kv_span = torch.cat([torch.full_like(attention_mask[:, : total - length], -1), vision_span_ids], dim=1)
    bidirectional = (vision_span_ids[:, :, None] >= 0) & (vision_span_ids[:, :, None] == kv_span[:, None, :])
    padding = attention_mask.bool()[:, None, :]
    return ((causal[None] | bidirectional) & padding)[:, None]

class Decoder(torch.nn.Module):
    """Molmo3TextModel.forward with a flat KV cache."""
    def __init__(self, model: Any):
        super().__init__()
        self.model = model
    def forward(self, inputs_embeds, attention_mask, position_ids, vision_span_ids, num_logits_to_keep, *past):
        model = self.model.model
        cache = DynamicCache(config=model.config.text_config)
        for i in range(len(past) // 2):
            cache.update(past[2 * i], past[2 * i + 1], i)
        mask = attention_mask_4d(attention_mask, vision_span_ids, past[0].shape[2])
        hidden = model.transformer(inputs_embeds, position_ids, mask, cache)
        logits = self.model.lm_head(model.transformer.ln_f(hidden[:, -num_logits_to_keep:]))
        layers: list[Any] = cache.layers
        presents = [t for layer in layers for t in (layer.keys, layer.values)]
        return logits, model.x_norm(hidden), *presents

class GroundingCache(torch.nn.Module):
    """Molmo3Model.build_image_cache"""
    def __init__(self, model: Any):
        super().__init__()
        self.model = model.model
        self.modeling = sys.modules[type(model).__module__]
    def forward(self, x_image, image_pos_ids, is_token, subpatch_features, conv):
        cfg = self.model.config
        B, P, S = subpatch_features.shape[:3]
        q, s, l = cfg.point_query_dims  # noqa: E741
        n_locs = cfg.subpatch_location_size**2
        patch_k = self.model.patch_k(x_image)
        sin, cos = self.modeling.rope_sin_cos(image_pos_ids, q, cfg.pointer_rope_theta)
        patch_k = self.modeling.apply_rope(patch_k, sin, cos) * is_token[..., None].to(patch_k.dtype)
        keys = self.model.subpatch_loc_k(subpatch_features + conv.to(subpatch_features.dtype), x_image[:, :, None])
        subpatch_k, loc_k = keys.split([s, l * n_locs], dim=-1)
        return patch_k, subpatch_k, loc_k.reshape(B, P, S, n_locs, l)

def row_state(rotate_by, patch, **cache):
    return types.SimpleNamespace(
        cache=types.SimpleNamespace(**{k: v[None] for k, v in cache.items()}),
        rotate_by=rotate_by[None],
        patch=patch[None]
        )

class GroundingHeads(torch.nn.Module):
    """Molmo3Model.patch_logits, subpatch_logits and loc_q"""
    def __init__(self, model: Any):
        super().__init__()
        self.model = model.model
    def forward(self, h, patch_k, patch_k_mask, subpatch_k, image_pos_ids, rotate_by, patch):
        state = row_state(
            rotate_by,
            patch,
            patch_k=patch_k,
            patch_k_mask=patch_k_mask,
            subpatch_k=subpatch_k,
            image_pos_ids=image_pos_ids
            )
        return (
            self.model.patch_logits(h, 0, state),
            self.model.subpatch_logits(h, 0, state),
            self.model.loc_q(h).float()
            )

class GroundingEmbeddings(torch.nn.Module):
    """Molmo3Model.build_subpatch_embeddings and build_location_embeddings"""
    def __init__(self, model: Any):
        super().__init__()
        self.model = model.model
    def forward(self, subpatch_features, loc):
        return self.model.build_subpatch_embeddings(subpatch_features), self.model.build_location_embeddings(loc)

class MaskHead(torch.nn.Module):
    """Molmo3Model.mask_scores"""
    def __init__(self, model: Any):
        super().__init__()
        self.model = model.model
    def forward(self, h, patch_k, patch_k_mask, subpatch_k, loc_k, image_pos_ids, token_pooling, diffusion_weights, patch):
        state = row_state(
            patch,
            patch,
            patch_k=patch_k,
            patch_k_mask=patch_k_mask,
            subpatch_k=subpatch_k,
            loc_k=loc_k,
            image_pos_ids=image_pos_ids,
            token_pooling=token_pooling
            )
        state.cache.diffusion_weights = diffusion_weights
        return self.model.mask_scores(h, 0, state)

def save_sharded(model: onnx.ModelProto, path: pathlib.Path, max_size: int = MAX_SHARD_SIZE) -> list[pathlib.Path]:
    shards: list[pathlib.Path] = []
    file, offset = None, 0
    for tensor in model.graph.initializer:
        data = tensor.raw_data
        if len(data) < 1024:
            continue
        if file is None or offset + len(data) > max_size:
            if file is not None:
                file.close()
            shards.append(path.parent / f"{path.name}_data{f'_{len(shards)}' if shards else ''}")
            file, offset = open(shards[-1], "wb"), 0
        file.write(data)
        external_data_helper.set_external_data(tensor, shards[-1].name, offset, len(data))
        tensor.data_location = onnx.TensorProto.EXTERNAL
        tensor.ClearField("raw_data")
        offset += len(data)
    if file is not None:
        file.close()
    onnx.save(model, path)
    return shards

def postprocess(exported: pathlib.Path, path: pathlib.Path) -> None:
    onnx.shape_inference.infer_shapes_path(str(exported), check_type=True)
    model: Any = onnxslim.slim(onnx.load(exported))
    if sum(t.ByteSize() for t in model.graph.initializer) > MAX_PROTOBUF_SIZE:
        save_sharded(model, path)
        onnx.checker.check_model(path)
    else:
        onnx.save(model, path)
        onnx.checker.check_model(model)

def export(
    output_dir: pathlib.Path,
    name: str,
    module: Callable[[], torch.nn.Module],
    inputs: dict[str, Any],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]]
    ) -> list[np.ndarray]:
    args = tuple(torch.from_numpy(np.asarray(v)) for v in inputs.values())
    with torch.no_grad():
        expected = module()(*args)
    expected = [t.numpy() for t in (expected if isinstance(expected, tuple) else (expected,))]
    path = output_dir / "onnx" / f"{name}.onnx"
    if path.exists():
        logger.info("{} exists, skipped", path)
    else:
        logger.info("exporting {}", path)
        temp = output_dir / "temp" / name
        temp.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            torch.onnx.export(
                module(),
                args=args,
                f=str(temp / path.name),  # str, or torch can't save weights over 2 GB
                input_names=list(inputs),
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=21,
                do_constant_folding=True,
                dynamo=False,
                verify=True
                )
        path.parent.mkdir(parents=True, exist_ok=True)
        postprocess(temp / path.name, path)
        shutil.rmtree(temp)
    session = onnxruntime.InferenceSession(path)
    for output, value, wanted in zip(session.get_outputs(), session.run(None, inputs), expected):
        diff = np.abs(np.asarray(value, np.float64) - wanted).max()
        logger.info("{} {}: max abs diff vs pytorch {:.3g}", name, output.name, diff)
    return expected

def export_all(model_dir: pathlib.Path, output_dir: pathlib.Path, image: pathlib.Path) -> None:
    logger.info("loading {}", model_dir)
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model: Any = AutoModelForImageTextToText.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.float32)
    model.eval()
    cfg = model.config
    text = cfg.text_config
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        shutil.copy(model_dir / name, output_dir / name)
    inputs = processor.apply_chat_template(messages("Point to the cat."), images=[PIL.Image.open(image).convert("RGB")], tokenize=True, return_tensors="np")
    input_ids = inputs["input_ids"]
    token_pooling = inputs["token_pooling"]
    rng = np.random.default_rng(0)
    _, subpatch_features, conv, diffusion_weights = export(
        output_dir,
        "vision_encoder",
        lambda: VisionEncoder(model),
        {k: inputs[k] for k in ["pixel_values", "token_pooling", "patch_pos_ids"]},
        ["image_features", "subpatch_features", "conv", "diffusion_weights"],
        {
            "pixel_values": {0: "batch_size", 1: "num_crops"},
            "token_pooling": {0: "batch_size", 1: "num_tokens", 2: "pooling_size"},
            "patch_pos_ids": {0: "batch_size", 1: "num_crops"},
            "image_features": {0: "num_image_tokens"},
            "subpatch_features": {0: "batch_size", 1: "num_tokens", 2: "pooling_size"},
            "conv": {0: "batch_size", 1: "num_tokens", 2: "pooling_size"},
            "diffusion_weights": {0: "batch_size * num_crops"}
        }
        )
    export(
        output_dir,
        "embed_tokens",
        lambda: EmbedTokens(model),
        {"input_ids": input_ids},
        ["inputs_embeds"],
        {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "inputs_embeds": {0: "batch_size", 1: "sequence_length"}
        }
        )
    past_length, length = 3, 4
    decoder_inputs: dict[str, Any] = {
        "inputs_embeds": rng.normal(size=(1, length, text.hidden_size)).astype(np.float32),
        "attention_mask": np.ones((1, past_length + length), dtype=np.int64),
        "position_ids": np.arange(past_length, past_length + length)[None],
        "vision_span_ids": np.array([[-1, 3, 3, -1]]),
        "num_logits_to_keep": np.array(1)
        }
    past_shape = (1, text.num_key_value_heads, past_length, text.head_dim)
    axes = {
        "inputs_embeds": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "total_sequence_length"},
        "position_ids": {0: "batch_size", 1: "sequence_length"},
        "vision_span_ids": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size", 1: "num_logits_to_keep"},
        "grounding_hidden_states": {0: "batch_size", 1: "sequence_length"}
        }
    presents = []
    for i in range(text.num_hidden_layers):
        for kv in ["key", "value"]:
            decoder_inputs[f"past_key_values.{i}.{kv}"] = rng.normal(size=past_shape).astype(np.float32)
            axes[f"past_key_values.{i}.{kv}"] = {0: "batch_size", 2: "past_sequence_length"}
            axes[f"present.{i}.{kv}"] = {0: "batch_size", 2: "total_sequence_length"}
            presents.append(f"present.{i}.{kv}")
    export(
        output_dir,
        "decoder_model_merged",
        lambda: Decoder(model),
        decoder_inputs,
        ["logits", "grounding_hidden_states", *presents],
        axes
    )
    with torch.no_grad():
        hidden, _ = model.model(
            torch.from_numpy(input_ids),
            attention_mask=torch.from_numpy(inputs["attention_mask"]),
            pixel_values=torch.from_numpy(inputs["pixel_values"]),
            token_pooling=torch.from_numpy(token_pooling),
            patch_pos_ids=torch.from_numpy(inputs["patch_pos_ids"]),
            use_cache=False
        )
        x_norm = model.model.x_norm(hidden).numpy()
    B, P, _ = token_pooling.shape
    is_image = (input_ids == cfg.image_patch_id) | (input_ids == cfg.image_low_res_id)
    is_token = np.asarray((token_pooling >= 0).any(-1))
    x_image = np.zeros((B, P, x_norm.shape[-1]), dtype=np.float32)
    x_image[is_token] = x_norm[is_image]
    pos_ids = image_pos_ids(input_ids, cfg)[:, :P]
    patch_k, subpatch_k, loc_k = export(
        output_dir,
        "grounding_cache",
        lambda: GroundingCache(model),
        {
            "x_image": x_image,
            "image_pos_ids": pos_ids,
            "is_token": is_token,
            "subpatch_features": subpatch_features,
            "conv": conv
        },
        ["patch_k", "subpatch_k", "loc_k"],
        {
            "x_image": {0: "batch_size", 1: "num_tokens"},
            "image_pos_ids": {0: "batch_size", 1: "num_tokens"},
            "is_token": {0: "batch_size", 1: "num_tokens"},
            "subpatch_features": {0: "batch_size", 1: "num_tokens", 2: "pooling_size"},
            "conv": {0: "batch_size", 1: "num_tokens", 2: "pooling_size"},
            "patch_k": {0: "batch_size", 1: "num_tokens"},
            "subpatch_k": {0: "batch_size", 1: "num_tokens", 2: "pooling_size"},
            "loc_k": {0: "batch_size", 1: "num_tokens", 2: "pooling_size"}
        }
    )
    is_high_token = np.zeros_like(is_token)
    is_high_token[is_token] = (input_ids == cfg.image_patch_id)[is_image]
    patch_k_mask = (token_pooling >= 0) & is_high_token[..., None]
    patch = int(patch_k_mask[0].any(-1).argmax())
    row = {
        "h": x_norm[0, -1],
        "patch_k": patch_k[0],
        "patch_k_mask": patch_k_mask[0],
        "subpatch_k": subpatch_k[0],
        "image_pos_ids": pos_ids[0]
    }
    row_axes = {
        "patch_k": {0: "num_tokens"},
        "patch_k_mask": {0: "num_tokens", 1: "pooling_size"},
        "subpatch_k": {0: "num_tokens", 1: "pooling_size"},
        "image_pos_ids": {0: "num_tokens"}
    }
    export(
        output_dir,
        "grounding_heads",
        lambda: GroundingHeads(model),
        {**row, "rotate_by": np.array(patch + 1), "patch": np.array(patch)},
        ["patch_logits", "subpatch_logits", "loc_logits"],
        {**row_axes, "patch_logits": {0: "num_tokens + 1"}, "subpatch_logits": {0: "pooling_size"}}
    )
    export(
        output_dir,
        "grounding_embeddings",
        lambda: GroundingEmbeddings(model),
        {"subpatch_features": subpatch_features[0, :2, 0], "loc": np.array([0, 5])},
        ["subpatch_embeddings", "location_embeddings"],
        {
            "subpatch_features": {0: "num_subpatches"},
            "loc": {0: "num_locations"},
            "subpatch_embeddings": {0: "num_subpatches"},
            "location_embeddings": {0: "num_locations"}
        }
    )
    export(
        output_dir,
        "mask_head",
        lambda: MaskHead(model),
        {
            "h": row["h"],
            "patch_k": row["patch_k"],
            "patch_k_mask": row["patch_k_mask"],
            "subpatch_k": row["subpatch_k"],
            "loc_k": loc_k[0],
            "image_pos_ids": row["image_pos_ids"],
            "token_pooling": token_pooling[0],
            "diffusion_weights": diffusion_weights,
            "patch": np.array(patch)
        },
        ["mask_scores"],
        {
            **row_axes,
            "loc_k": {0: "num_tokens", 1: "pooling_size"},
            "token_pooling": {0: "num_tokens", 1: "pooling_size"},
            "diffusion_weights": {0: "num_crops"},
            "mask_scores": {0: "num_tokens", 1: "pooling_size"}
        }
    )
    shutil.rmtree(output_dir / "temp", ignore_errors=True)
    sequences, _ = Molmo3Onnx(output_dir).generate(**inputs, max_new_tokens=16)
    with torch.no_grad():
        expected = model.generate(
            **{k: torch.from_numpy(v) for k, v in inputs.items()}, max_new_tokens=16, do_sample=False
        )
    n = input_ids.shape[1]
    logger.info("onnx: {}", sequences[0, n:].tolist())
    logger.info("pytorch: {}", expected[0, n:].tolist())
    logger.info("exported to {}", output_dir)

def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model-dir", type=pathlib.Path, default="molmo3_hf")
    parser.add_argument("--output-dir", type=pathlib.Path, default="models/Molmo3-4B-ONNX")
    parser.add_argument("--image", type=pathlib.Path, default="assets/chelsea.png", help="example input")
    args = parser.parse_args()
    export_all(args.model_dir, args.output_dir, args.image)

if __name__ == "__main__":
    main()