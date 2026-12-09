from huggingface_hub import snapshot_download
from transformers import AutoConfig
from transformers import AutoModelForImageTextToText
from transformers import AutoProcessor
from export_onnx import export_all
from infer_onnx import Molmo3Onnx

import json
import pathlib
import shutil
import numpy as np
import PIL.Image
import pytest
import torch

ROOT = pathlib.Path(__file__).parent.parent
REVISION = "652d8f8166420a34bab1cde0a841290eb1c43f4d"
IMAGES = ROOT / "assets"

CODE_FILES = [
    "chat_template.jinja",
    "configuration_molmo3.py",
    "generation_config.json",
    "modeling_molmo3.py",
    "processing_molmo3.py",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json"
    ]

ATTENTION = {"num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16}

def make_tiny_model(source: pathlib.Path, output_dir: pathlib.Path) -> pathlib.Path:
    if (output_dir / "model.safetensors").exists():
        return output_dir
    config = json.loads((source / "config.json").read_text())
    config["vision_config"].update(hidden_size=32, intermediate_size=64, num_hidden_layers=3, **ATTENTION)
    config["adapter_config"].update(vision_feature_layer=[2, 1], hidden_size=32, intermediate_size=64, text_hidden_size=64, **ATTENTION)
    config["text_config"].update(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16
        )
    config.update(point_query_dims=[32, 32, 8], subpatch_hidden_size=32)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    for name in CODE_FILES:
        shutil.copy(source / name, output_dir / name)
    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_config(AutoConfig.from_pretrained(output_dir, trust_remote_code=True), trust_remote_code=True, dtype=torch.float32)
    model.save_pretrained(output_dir)
    for name in CODE_FILES:  # overwritten by save_pretrained
        shutil.copy(source / name, output_dir / name)
    return output_dir

@pytest.fixture(scope="session")
def tiny_model_dir() -> pathlib.Path:
    source = snapshot_download(
        "allenai/Molmo3-4B",
        revision=REVISION,
        allow_patterns=[*CODE_FILES, "config.json"],
        local_dir=ROOT / "molmo3_hf"
        )
    return make_tiny_model(pathlib.Path(source), ROOT / "models" / "tiny-random-molmo3")

@pytest.fixture(scope="session")
def tiny_onnx_dir(tiny_model_dir) -> pathlib.Path:
    output_dir = ROOT / "models" / "tiny-random-molmo3-onnx"
    if not (output_dir / "onnx" / "mask_head.onnx").exists():
        export_all(tiny_model_dir, output_dir, IMAGES / "chelsea.png")
    return output_dir

@pytest.fixture(scope="session")
def torch_model(tiny_model_dir):
    model = AutoModelForImageTextToText.from_pretrained(tiny_model_dir, trust_remote_code=True, dtype=torch.float32)
    return model.eval()

@pytest.fixture(scope="session")
def onnx_model(tiny_onnx_dir) -> Molmo3Onnx:
    return Molmo3Onnx(tiny_onnx_dir)

@pytest.fixture(scope="session")
def processor(tiny_model_dir):
    return AutoProcessor.from_pretrained(tiny_model_dir, trust_remote_code=True)

@pytest.fixture
def image():
    def load(name: str, size: tuple[int, int] | None = None):
        image = PIL.Image.open(IMAGES / name).convert("RGB")
        return image.resize(size) if size else image
    return load

@pytest.fixture
def video() -> dict:
    rng = np.random.default_rng(0)
    return {
        "frames": rng.integers(0, 255, size=(3, 64, 80, 3), dtype=np.uint8),
        "timestamps": np.array([0.0, 0.5, 1.0])
        }