#!/usr/bin/env python3

from typing import Any
from loguru import logger
from onnxruntime.quantization import QuantType
from onnxruntime.quantization import quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from onnxruntime.transformers.float16 import convert_float_to_float16
from export_onnx import MAX_PROTOBUF_SIZE
from export_onnx import save_sharded

import argparse
import pathlib
import tempfile
import onnx

def save(model: onnx.ModelProto, path: pathlib.Path) -> None:
    if sum(t.ByteSize() for t in model.graph.initializer) > MAX_PROTOBUF_SIZE:
        save_sharded(model, path)
    else:
        onnx.save(model, path)

def quantize_all(onnx_dir: pathlib.Path) -> None:
    path = onnx_dir / "decoder_model_merged_int8.onnx"
    if not path.exists():
        logger.info("quantizing {}", path)
        quantizer: Any = MatMulNBitsQuantizer(onnx.load(onnx_dir / "decoder_model_merged.onnx"), bits=8, block_size=32, is_symmetric=True)
        quantizer.process()
        save(quantizer.model.model, path)
    path = onnx_dir / "embed_tokens_int8.onnx"
    if not path.exists():
        logger.info("quantizing {}", path)
        with tempfile.TemporaryDirectory(dir=onnx_dir) as temp:
            quantize_dynamic(
                onnx_dir / "embed_tokens.onnx",
                pathlib.Path(temp) / path.name,
                op_types_to_quantize=["Gather"],
                weight_type=QuantType.QInt8,
                per_channel=True
                )
            onnx.save(onnx.load(pathlib.Path(temp) / path.name), path)
    path = onnx_dir / "vision_encoder_fp16.onnx"
    if not path.exists():
        logger.info("converting {}", path)
        save(convert_float_to_float16(onnx.load(onnx_dir / "vision_encoder.onnx"), keep_io_types=True), path)

def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model-dir", type=pathlib.Path, default="models/Molmo3-4B-ONNX")
    quantize_all(parser.parse_args().model_dir / "onnx")

if __name__ == "__main__":
    main()