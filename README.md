# molmo3-onnx

[ONNX](https://onnx.ai/) export and inference for [Molmo3](https://huggingface.co/allenai/Molmo3-4B): pointing, counting, segmentation, depth, surface normals, 3D boxes, camera field of view and answers about images and videos, with the same outputs as PyTorch.

## Quick start

```sh
uv sync --no-dev

# the ONNX models from the release (or the --quantized ones from v0.1.0-quantized), the processor from Molmo3
gh release download v0.1.0 -D models/Molmo3-4B-ONNX/onnx
uvx hf download allenai/Molmo3-4B --revision 652d8f8166420a34bab1cde0a841290eb1c43f4d --include "*.json" --include "*.py" --include "*.jinja" --local-dir models/Molmo3-4B-ONNX

uv run --no-dev infer_onnx.py --image photo.jpg --prompt "Point to the cats."
uv run --no-dev infer_onnx.py --image a.jpg --image b.jpg --prompt "Point to the cat in each image."
uv run --no-dev infer_onnx.py --video video.mp4 --prompt "Track the person."
```

<table>
  <tr><td width="33%"><img src="assets/example_rocket_towers.jpg" /></td><td width="33%"><img src="assets/example_chelsea_eyes.jpg" /></td><td width="33%"><img src="assets/example_chairs_box3d.jpg" /></td></tr>
  <tr><td width="33%"><img src="assets/example_chairs_fov.jpg" /></td><td width="33%"><img src="assets/example_astronaut_flag.jpg" /></td><td width="33%"><img src="assets/example_astronaut_behind.jpg" /></td></tr>
</table>

| Option            |                                                            |
| ----------------- | ---------------------------------------------------------- |
| `--quantized`   | int8 decoder, fp16 vision encoder: 5.6 GB instead of 19 GB |
| `--device cuda` | an NVIDIA GPU, with `onnxruntime-gpu`                    |
| `--output`      | save the visualization instead of showing it               |

`infer_torch.py` takes the same arguments and runs the PyTorch model, with `--model-dir molmo3_hf`.

## Export

```sh
uv sync
uvx hf download allenai/Molmo3-4B --revision 652d8f8166420a34bab1cde0a841290eb1c43f4d --local-dir molmo3_hf

uv run export_onnx.py    # models/Molmo3-4B-ONNX/, with 64 GB of RAM
uv run quantize_onnx.py  # the --quantized models
```

The decoder takes `vision_span_ids` so that image tokens attend to each other in both directions, and its weights are split into files of 2 GB at most. The pointing and segmentation heads are four small models, run between decoding steps by `infer_onnx.py`.

## Tests

```sh
uv run pytest                            # a tiny random Molmo3, as the CI runs it
uv run pytest tests/test_real_parity.py  # the export against molmo3_hf/
```

The tests compare every model, the generated tokens, points and masks with PyTorch. On the 8 prompts of `tests/test_real_parity.py`, the export gives the tokens of PyTorch, its points to the pixel and its masks exactly. The `--quantized` models give the same tokens on 7 of them, the same points, and masks of IoU 0.9994 or more.

## License

Apache 2.0, as Molmo3. Images from [scikit-image](https://github.com/scikit-image/scikit-image/tree/v0.19.3/skimage/data): public domain (`astronaut.png`, `rocket.jpg`) and CC0 (`chelsea.png`, `coffee.png`). Images from the [WordPress Photo Directory](https://wordpress.org/photos/): CC0 (`chairs.jpg` by [Anis](https://wordpress.org/photos/photo/73967d7ca5/)).
