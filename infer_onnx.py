#!/usr/bin/env python3
"""Run Molmo3 with ONNX Runtime."""

from numpy.typing import NDArray
from transformers import AutoConfig
from transformers import AutoProcessor
from typing import Any

import argparse
import dataclasses
import json
import pathlib
import re
import sys
import imgviz
import numpy as np
import onnxruntime
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont

NAMES = [
    "vision_encoder",
    "embed_tokens",
    "decoder_model_merged",
    "grounding_cache",
    "grounding_heads",
    "grounding_embeddings",
    "mask_head"
    ]
QUANTIZED = {"vision_encoder": "fp16", "embed_tokens": "int8", "decoder_model_merged": "int8"}
SMALL_VALUE = -1000000

def softmax(x: NDArray) -> NDArray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def image_pos_ids(input_ids: NDArray, config: Any) -> NDArray:
    """Molmo3Model.image_pos_ids"""
    is_high = input_ids == config.image_patch_id
    is_image = is_high | (input_ids == config.image_low_res_id)
    starts = (input_ids == config.low_res_image_start_token_id) | (input_ids == config.frame_start_token_id)
    out = np.zeros((input_ids.shape[0], int(is_image.sum(-1).max())), dtype=np.int64)
    for b in range(input_ids.shape[0]):
        owner = (np.cumsum(starts[b].astype(np.int64)) - 1)[is_image[b]]
        high = is_high[b][is_image[b]].astype(np.int64)
        pos, offset = np.zeros_like(owner), 0
        for i in np.unique(owner).tolist():
            rows = owner == i
            local = np.clip(np.cumsum(high[rows]) - 1, 0, None)
            pos[rows] = local + offset
            offset += int(local.max()) + 1
        out[b, : len(pos)] = pos
    return out

def vision_span_ids(input_ids: NDArray, config: Any) -> NDArray:
    """Molmo3Model.bidirectional_mask_fn"""
    is_vision = np.isin(input_ids, config.vision_token_ids)
    span = np.cumsum((~is_vision) | (input_ids == config.frame_start_token_id), axis=-1)
    return np.where(is_vision, span, -1).astype(np.int64)

@dataclasses.dataclass
class ImageCache:
    """Molmo3ImageCache"""
    patch_k: NDArray
    patch_k_mask: NDArray
    subpatch_k: NDArray
    loc_k: NDArray
    vit_features: NDArray
    image_features: NDArray
    token_offset: NDArray
    image_pos_ids: NDArray
    token_pooling: NDArray
    diffusion_weights: NDArray

class GroundingState:
    """Molmo3GroundingState"""
    def __init__(self) -> None:
        self.cache: Any = None
    def reset(self, batch_size: int) -> None:
        self.patch = np.zeros(batch_size, dtype=np.int64)
        self.subpatch = np.zeros(batch_size, dtype=np.int64)
        self.loc = np.zeros(batch_size, dtype=np.int64)
        self.rotate_by = np.zeros(batch_size, dtype=np.int64)
        self.patch_resolved = np.zeros(batch_size, dtype=np.bool_)
        self.list_started = [False] * batch_size
        self.last_patch_token: list[int | None] = [None] * batch_size
        self.prev_token: Any = None
        self.point_triples: list[list] = [[] for _ in range(batch_size)]
        self.mask_scores: list[list] = [[] for _ in range(batch_size)]
        self.mask_anchors: list[list] = [[] for _ in range(batch_size)]
        self.first_no_point: list[float | None] = [None] * batch_size

class Molmo3Onnx:
    def __init__(self, model_dir: str | pathlib.Path, providers: list[str] | None = None, quantized: bool = False):
        model_dir = pathlib.Path(model_dir)
        self.config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
        self.generation_config = json.loads((model_dir / "generation_config.json").read_text())
        self.sessions = {}
        for name in NAMES:
            suffix = f"_{QUANTIZED[name]}" if quantized and name in QUANTIZED else ""
            path = model_dir / "onnx" / f"{name}{suffix}.onnx"
            self.sessions[name] = onnxruntime.InferenceSession(path, providers=providers or ["CPUExecutionProvider"])
        self.past_names = [
            i.name for i in self.sessions["decoder_model_merged"].get_inputs() if i.name.startswith("past_key_values.")
        ]

    def run(self, name: str, **inputs: Any) -> dict[str, NDArray]:
        session = self.sessions[name]
        outputs = session.run(None, inputs)
        return {o.name: np.asarray(v) for o, v in zip(session.get_outputs(), outputs)}

    def build_image_cache(
        self, input_ids, x_norm, token_pooling, image_features, subpatch_features, conv, diffusion_weights
    ) -> ImageCache:
        """Molmo3Model.build_image_cache"""
        cfg = self.config
        B, P, _ = token_pooling.shape
        is_high = input_ids == cfg.image_patch_id
        is_image = is_high | (input_ids == cfg.image_low_res_id)
        is_token = (token_pooling >= 0).any(-1)
        pos_ids = image_pos_ids(input_ids, cfg)
        pos_ids = np.pad(pos_ids, [(0, 0), (0, max(0, P - pos_ids.shape[1]))])[:, :P]
        x_image = np.zeros((B, P, x_norm.shape[-1]), dtype=x_norm.dtype)
        x_image[is_token] = x_norm[is_image]
        keys = self.run(
            "grounding_cache",
            x_image=x_image,
            image_pos_ids=pos_ids,
            is_token=is_token,
            subpatch_features=subpatch_features,
            conv=conv
        )
        patch_k_mask = token_pooling >= 0
        is_high_token = np.zeros_like(is_token)
        is_high_token[is_token] = is_high[is_image]
        patch_k_mask &= is_high_token[..., None]
        counts = is_token.sum(-1)
        return ImageCache(
            patch_k=keys["patch_k"],
            patch_k_mask=patch_k_mask,
            subpatch_k=keys["subpatch_k"],
            loc_k=keys["loc_k"],
            vit_features=subpatch_features,
            image_features=image_features,
            token_offset=np.pad(np.cumsum(counts)[:-1], [(1, 0)]).astype(np.int64),
            image_pos_ids=pos_ids,
            token_pooling=token_pooling,
            diffusion_weights=diffusion_weights
        )

    def grounding_embeddings(self, subpatch_features: NDArray, loc: NDArray) -> tuple[NDArray, NDArray]:
        out = self.run(
            "grounding_embeddings",
            subpatch_features=subpatch_features.reshape(-1, subpatch_features.shape[-1]),
            loc=loc.reshape(-1)
        )
        return out["subpatch_embeddings"], out["location_embeddings"]

    def add_grounding_feedback(self, x: NDArray, state: GroundingState) -> NDArray:
        """Molmo3Model.add_grounding_feedback"""
        cfg, cache, prev = self.config, state.cache, state.prev_token
        x = x.copy()
        is_patch = (prev == cfg.point_patch_id) | (prev == cfg.center_patch_id)
        rows = is_patch & state.patch_resolved
        x[rows, -1] += cache.image_features[(cache.token_offset + state.patch)[rows]]
        rows = prev == cfg.point_subpatch_id
        feats = cache.vit_features[rows, state.patch[rows], state.subpatch[rows]]
        x[rows, -1] += self.grounding_embeddings(feats, np.zeros(len(feats), dtype=np.int64))[0]
        rows = prev == cfg.point_loc_id
        feats = np.zeros((int(rows.sum()), cache.vit_features.shape[-1]), dtype=np.float32)
        x[rows, -1] += self.grounding_embeddings(feats, state.loc[rows])[1]
        return x

    def add_input_point_feedback(
        self, x, input_ids, input_point_ids, token_pooling, image_features, subpatch_features
    ) -> NDArray:
        """Molmo3Model.add_input_point_feedback"""
        cfg = self.config
        is_patch = np.isin(input_ids, [cfg.point_patch_id, cfg.center_patch_id])
        nxt = np.pad(input_ids[:, 1:], [(0, 0), (0, 1)], constant_values=-1)
        real_patch = is_patch & ((nxt == cfg.point_subpatch_id) | (nxt == cfg.seg_mask_id))
        counts = (token_pooling >= 0).any(-1).sum(-1)
        offsets = np.pad(np.cumsum(counts)[:-1], [(1, 0)])
        x = x.copy()
        for b in range(input_ids.shape[0]):
            ids = input_point_ids[b] if input_point_ids is not None else np.zeros((0, 3), np.int64)
            ids = ids[ids[:, 0] >= 0]
            patch_pos = np.nonzero(real_patch[b])[0]
            sub_pos = np.nonzero(input_ids[b] == cfg.point_subpatch_id)[0]
            loc_pos = np.nonzero(input_ids[b] == cfg.point_loc_id)[0]
            is_point = ids[:, 1] >= 0
            if not len(ids):
                continue
            x[b, patch_pos + 1] += image_features[offsets[b] + ids[:, 0]]
            if not len(sub_pos):
                continue
            patch, subpatch, loc = ids[is_point].T
            sub_emb, loc_emb = self.grounding_embeddings(subpatch_features[b, patch, subpatch], loc)
            x[b, sub_pos + 1] += sub_emb
            x[b, loc_pos + 1] += loc_emb
        return x

    def grounding_heads(self, h: NDArray, b: int, state: GroundingState) -> dict[str, NDArray]:
        """Molmo3Model.patch_logits, subpatch_logits and loc_q"""
        cache = state.cache
        return self.run(
            "grounding_heads",
            h=h,
            patch_k=cache.patch_k[b],
            patch_k_mask=cache.patch_k_mask[b],
            subpatch_k=cache.subpatch_k[b],
            image_pos_ids=cache.image_pos_ids[b],
            rotate_by=np.asarray(state.rotate_by[b]),
            patch=np.asarray(state.patch[b])
        )

    def mask_scores(self, h: NDArray, b: int, state: GroundingState) -> NDArray:
        """Molmo3Model.mask_scores"""
        cache = state.cache
        n_crops = cache.diffusion_weights.shape[0] // cache.token_pooling.shape[0]
        return self.run(
            "mask_head",
            h=h,
            patch_k=cache.patch_k[b],
            patch_k_mask=cache.patch_k_mask[b],
            subpatch_k=cache.subpatch_k[b],
            loc_k=cache.loc_k[b],
            image_pos_ids=cache.image_pos_ids[b],
            token_pooling=cache.token_pooling[b],
            diffusion_weights=cache.diffusion_weights[b * n_crops : (b + 1) * n_crops],
            patch=np.asarray(state.patch[b])
        )["mask_scores"]

    def resolve_grounding(self, tokens: NDArray, h: NDArray, logits: NDArray, state: GroundingState) -> NDArray:
        """Molmo3ForConditionalGeneration.resolve_grounding"""
        cfg = self.config
        grounding_ids = cfg.grounding_token_ids
        patch_tokens = (cfg.point_patch_id, cfg.center_patch_id)
        for b, token in enumerate(tokens.tolist()):
            row = logits[b, -1]
            if cfg.corresponding_patch_id is not None:
                row[cfg.corresponding_patch_id] = SMALL_VALUE
            if token in patch_tokens:
                state.last_patch_token[b] = token
                patch_logits = self.grounding_heads(h[b], b, state)["patch_logits"]
                eop = len(patch_logits) - 1
                if token == cfg.center_patch_id:
                    ix = int(patch_logits[:-1].argmax())
                else:
                    no_point = float(softmax(patch_logits)[-1])
                    if state.first_no_point[b] is None:
                        state.first_no_point[b] = no_point
                    continuing = token == cfg.point_patch_id and state.list_started[b]
                    if not continuing:
                        if 1.0 - no_point > cfg.presence_threshold:
                            patch_logits[-1] = SMALL_VALUE
                        else:
                            patch_logits[:-1] = SMALL_VALUE
                    ix = int(patch_logits.argmax())
                if token == cfg.point_patch_id:
                    state.list_started[b] = ix != eop
                if ix == eop:
                    state.patch[b] = 0
                    state.rotate_by[b] = 0
                    state.patch_resolved[b] = False
                    row[grounding_ids] = SMALL_VALUE
                else:
                    state.patch[b] = ix
                    state.patch_resolved[b] = True
                    if token != cfg.center_patch_id:
                        state.rotate_by[b] = ix
                    allowed = row[grounding_ids].copy()
                    row.fill(SMALL_VALUE)
                    row[grounding_ids] = allowed
            elif token == cfg.seg_mask_id:
                state.mask_scores[b].append(self.mask_scores(h[b], b, state))
                state.mask_anchors[b].append(int(state.patch[b]))
            elif token == cfg.point_subpatch_id:
                state.subpatch[b] = int(self.grounding_heads(h[b], b, state)["subpatch_logits"].argmax())
                row[cfg.point_loc_id] = 100000
            elif token == cfg.point_loc_id:
                state.loc[b] = int(self.grounding_heads(h[b], b, state)["loc_logits"].argmax())
                state.point_triples[b].append((int(state.patch[b]), int(state.subpatch[b]), int(state.loc[b])))
                if state.last_patch_token[b] == cfg.center_patch_id:
                    row[cfg.center_patch_id] = SMALL_VALUE
            else:
                row[[cfg.seg_mask_id, cfg.point_subpatch_id, cfg.point_loc_id]] = SMALL_VALUE
        return logits

    def empty_past(self, batch_size: int) -> dict[str, NDArray]:
        text = self.config.text_config
        shape = (batch_size, text.num_key_value_heads, 0, text.head_dim)
        return {name: np.zeros(shape, dtype=np.float32) for name in self.past_names}

    def forward(
        self,
        input_ids: NDArray,
        attention_mask: NDArray,
        position_ids: NDArray,
        past: dict[str, NDArray] | None,
        pixel_values: NDArray | None = None,
        token_pooling: NDArray | None = None,
        patch_pos_ids: NDArray | None = None,
        input_point_ids: NDArray | None = None,
        state: GroundingState | None = None
    ) -> tuple[NDArray, dict[str, NDArray]]:
        """Molmo3ForConditionalGeneration.forward with logits_to_keep=1"""
        cfg = self.config
        B, L = input_ids.shape
        is_prefill = past is None
        has_images = is_prefill and pixel_values is not None
        has_points = is_prefill and bool(np.isin(input_ids, cfg.grounding_token_ids).any())
        x = self.run("embed_tokens", input_ids=input_ids)["inputs_embeds"]
        if has_images:
            vision = self.run(
                "vision_encoder", pixel_values=pixel_values, token_pooling=token_pooling, patch_pos_ids=patch_pos_ids
            )
            image_features = vision["image_features"]
            is_image = (input_ids == cfg.image_patch_id) | (input_ids == cfg.image_low_res_id)
            x = x.copy()
            x[is_image] = image_features
            if has_points:
                x = self.add_input_point_feedback(
                    x, input_ids, input_point_ids, token_pooling, image_features, vision["subpatch_features"]
                )
        elif state is not None:
            x = self.add_grounding_feedback(x, state)
        outputs = self.run(
            "decoder_model_merged",
            inputs_embeds=x,
            attention_mask=attention_mask,
            position_ids=position_ids,
            vision_span_ids=vision_span_ids(input_ids, cfg) if is_prefill else np.full((B, L), -1, np.int64),
            num_logits_to_keep=np.array(1, dtype=np.int64),
            **(past if past is not None else self.empty_past(B))
        )
        logits, x_norm = outputs["logits"], outputs["grounding_hidden_states"]
        presents = {name: outputs[name.replace("past_key_values.", "present.")] for name in self.past_names}
        if state is not None and has_images:
            state.reset(B)
            state.cache = self.build_image_cache(
                input_ids,
                x_norm,
                token_pooling,
                image_features,
                vision["subpatch_features"],
                vision["conv"],
                vision["diffusion_weights"]
            )
        if state is not None:
            logits = self.resolve_grounding(input_ids[:, -1], x_norm[:, -1], logits, state)
            state.prev_token = input_ids[:, -1]
        return logits, presents

    def generate(
        self,
        input_ids: NDArray,
        attention_mask: NDArray,
        pixel_values: NDArray | None = None,
        token_pooling: NDArray | None = None,
        patch_pos_ids: NDArray | None = None,
        input_point_ids: NDArray | None = None,
        max_new_tokens: int = 512,
        forced_tokens: list[int] | None = None
    ) -> tuple[NDArray, list]:
        """Molmo3ForConditionalGeneration.generate with greedy decoding"""
        eos = self.generation_config["eos_token_id"]
        pad = self.generation_config["pad_token_id"]
        B = input_ids.shape[0]
        if forced_tokens is not None:
            max_new_tokens = len(forced_tokens)
        state = GroundingState() if pixel_values is not None else None
        position_ids = np.where(attention_mask == 0, 0, np.cumsum(attention_mask, axis=-1) - 1)
        sequences = input_ids
        unfinished = np.ones(B, dtype=np.bool_)
        logits, past = self.forward(
            input_ids,
            attention_mask,
            position_ids,
            None,
            pixel_values,
            token_pooling,
            patch_pos_ids,
            input_point_ids,
            state
        )
        for step in range(max_new_tokens):
            tokens = logits[:, -1].argmax(-1)
            if forced_tokens is not None:
                tokens = np.full(B, forced_tokens[step], dtype=np.int64)
            tokens = np.where(unfinished, tokens, pad)
            sequences = np.concatenate([sequences, tokens[:, None]], axis=-1)
            unfinished &= tokens != eos
            if not unfinished.any() or step == max_new_tokens - 1:
                break
            attention_mask = np.concatenate([attention_mask, np.ones((B, 1), attention_mask.dtype)], axis=-1)
            position_ids = position_ids[:, -1:] + 1
            logits, past = self.forward(tokens[:, None], attention_mask, position_ids, past, state=state)
        Grounding = modeling_module(self.config).Molmo3Grounding
        if state is None:
            return sequences, [Grounding([], [], []) for _ in range(B)]
        return sequences, [
            Grounding(state.point_triples[b], state.mask_anchors[b], state.mask_scores[b], state.first_no_point[b])
            for b in range(B)
        ]

def modeling_module(config: Any) -> Any:
    name = type(config).__module__.replace("configuration_molmo3", "modeling_molmo3")
    if name not in sys.modules:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        get_class_from_dynamic_module("modeling_molmo3.Molmo3Grounding", config._name_or_path)
    return sys.modules[name]

def messages(prompt: str, num_images: int = 1, video: bool = False) -> list[dict]:
    content = [{"type": "image"}] * num_images + [{"type": "video"}] * video
    return [{"role": "user", "content": [*content, {"type": "text", "text": prompt}]}]

POINT_TYPES = ("points", "points_3d", "points_normal")

def answer(document: dict) -> str:
    text = re.sub(r"<[^>]+>", "", document["text"]).strip()
    elements = document["multi_modal"]
    points = [c for e in elements if e["type"] in POINT_TYPES for c in e.get("coordinates") or []]
    boxes = [b for e in elements if e["type"] == "bounding_boxes_3d" for b in e.get("coordinates") or []]
    n_masks = sum(len(e.get("masks") or []) for e in elements)
    found = [f"{n} {kind}{'s' * (n > 1)}" for n, kind in [(len(points), "point"), (n_masks, "mask")] if n]
    found += [f"{c['depth']:.1f} m" for c in points if c.get("depth", -1) >= 0]
    n_normals = sum(c.get("nx") is not None for c in points)
    found += [f"{n_normals} surface normal{'s' * (n_normals > 1)}"] if n_normals else []
    found += ["box " + " x ".join(f"{s:.1f}" for s in b["size"]) + " m" for b in boxes if b.get("size") is not None]
    for e in elements:
        if e["type"] == "camera_intrinsics" and not boxes:
            found += [f"field of view {c['hfov']:.0f}° horizontal, {c['vfov']:.0f}° vertical" for c in e["coordinates"]]
    if not text:
        return ", ".join(found)
    return f"{text} ({', '.join(found)})" if found else text

def box_corners(box: dict, K: list) -> np.ndarray | None:
    if box.get("center") is None:
        return None
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    corners = np.asarray(box["center"]) + (signs * np.asarray(box["size"]) / 2) @ np.asarray(box["rotation"]).T
    if (corners[:, 2] <= 0).any():
        return None
    uv = corners @ np.asarray(K).T
    return uv[:, :2] / uv[:, 2:]

def caption(image: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
    width = image.shape[1]
    size = max(14, width // 32)
    font = PIL.ImageFont.load_default(size=size)
    wrapped = []
    for text, color in lines:
        words, line = text.split(), ""
        for word in words:
            if line and font.getlength(f"{line} {word}") > width - 20:
                wrapped.append((line, color))
                line = word
            else:
                line = f"{line} {word}".strip()
        wrapped.append((line, color))
    step = int(size * 1.4)
    band = PIL.Image.new("RGB", (width, step * len(wrapped) + 16), (255, 255, 255))
    draw = PIL.ImageDraw.Draw(band)
    for i, (line, color) in enumerate(wrapped):
        draw.text((10, 8 + i * step), line, font=font, fill=color)
    return np.concatenate([image, np.asarray(band)])

def draw_arrow(draw, start: tuple[float, float], direction: tuple[float, float], length: float, width: int) -> None:
    norm = float(np.hypot(*direction))
    d = np.asarray(direction) / max(norm, 1e-6)
    end = np.asarray(start) + d * length * min(1.0, 2 * norm)
    side = np.array([-d[1], d[0]]) * width * 1.5
    draw.line([start, tuple(end)], fill=(0, 200, 255), width=width)
    draw.polygon([tuple(end + d * width * 3), tuple(end + side), tuple(end - side)], fill=(0, 200, 255))

def visualize(image: np.ndarray, prompt: str, document: dict, processor) -> np.ndarray:
    masks, labels = [], []
    for element in document["multi_modal"]:
        rles = element.get("masks") or []
        for rle, mm_ix in zip(rles, element.get("mm_ids") or [0] * len(rles)):
            if mm_ix == 0:
                masks.append(processor.rle_to_mask(rle).astype(bool))
                labels.append(str(element.get("label")))
    if masks:
        image = imgviz.instances2rgb(
            image=image, masks=np.stack(masks), labels=np.arange(len(masks)) + 1, captions=labels
        )
    pil = PIL.Image.fromarray(image)
    draw = PIL.ImageDraw.Draw(pil)
    radius = max(3, min(image.shape[:2]) // 60)
    for element in document["multi_modal"]:
        if element["type"] == "bounding_boxes_3d":
            for box in element["coordinates"]:
                corners = box_corners(box, element.get("K")) if element.get("K") and box["mm_ix"] == 0 else None
                if corners is None:
                    continue
                for i in range(8):
                    for bit in (1, 2, 4):
                        if not i & bit:
                            draw.line([tuple(corners[i]), tuple(corners[i | bit])], fill=(0, 255, 0), width=3)
            continue
        if element["type"] not in POINT_TYPES:
            continue
        for c in element.get("coordinates") or []:
            if c.get("mm_ix", 0) != 0 or c.get("x") is None:
                continue
            x, y = c["x"], c["y"]
            if c.get("nx") is not None:
                draw_arrow(draw, (x, y), (c["nx"], c["ny"]), min(image.shape[:2]) / 5, radius)
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=(255, 0, 0), outline=(255, 255, 255))
    lines = [(f"User: {prompt}", (90, 90, 90)), (f"Molmo3: {answer(document)}", (0, 0, 0))]
    return caption(np.asarray(pil), lines)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--prompt", required=True, help="e.g. 'Point to the cat.' or 'Segment the cup.'")
    parser.add_argument("--image", type=pathlib.Path, action="append", default=[], help="repeatable")
    parser.add_argument("--video", type=pathlib.Path)
    parser.add_argument("--model-dir", type=pathlib.Path, default=pathlib.Path("models/Molmo3-4B-ONNX"))
    parser.add_argument("--quantized", action="store_true", help="int8 decoder and embedding, fp16 vision encoder")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output", type=pathlib.Path, help="save the visualization instead of showing it")
    return parser.parse_args()

def prepare(args: argparse.Namespace) -> tuple[Any, dict, list, dict | None]:
    processor = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)
    images = [PIL.Image.open(path).convert("RGB") for path in args.image]
    video = processor.load_video(str(args.video)) if args.video else None
    inputs = processor.apply_chat_template(
        messages(args.prompt, len(images), video is not None),
        images=images or None,
        videos=[video] if video else None,
        tokenize=True,
        return_tensors="np"
    )
    return processor, dict(inputs), images, video

def show(args, processor, inputs, images, video, sequences, grounding) -> None:
    ids = sequences[0, inputs["input_ids"].shape[1] :]
    document = processor.decode(ids, grounding[0], images=images or None, video=video)
    print(json.dumps(document, indent=2))
    if images:
        viz = visualize(np.asarray(images[0]), args.prompt, document, processor)
        if args.output:
            imgviz.io.imsave(args.output, viz)
        else:
            imgviz.io.imshow(viz)

def main() -> None:
    args = parse_args()
    processor, inputs, images, video = prepare(args)
    providers = None
    if args.device == "cuda":
        onnxruntime.preload_dlls()  # CUDA libraries installed by pip
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    model = Molmo3Onnx(args.model_dir, providers, args.quantized)
    sequences, grounding = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
    show(args, processor, inputs, images, video, sequences, grounding)

if __name__ == "__main__":
    main()