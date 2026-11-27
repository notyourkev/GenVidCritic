# Train the 4B model

The training script is the portable release of the single-GPU 4B training code. It starts from the pinned Qwen3.5-4B revision and initializes a new adapter and reward head. The published weights were trained for three epochs on 2,474 videos, with 611 validation videos held out by prompt and duplicate group. The original run made 179 updates per epoch. We report its third checkpoint.

```bash
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --data-dir data --output-dir runs/4b
```

Use a BF16-capable CUDA GPU and make `ffmpeg` and `ffprobe` available on your PATH. Set their paths with `--ffmpeg` and `--ffprobe` if needed. The script measures candidate microbatch sizes on one training group before training. The release run selected four videos per microbatch, with a complete same-prompt group per optimizer update. The effective training batch stays unchanged when the microbatch size changes. `--gpu-limit-gib` sets the allocator cap.

## Dataset manifests

Prepare these UTF-8 JSON Lines files under the data directory. This release supplies the code and checkpoint. Obtain and prepare the video data and labels separately.

| Manifest | Required fields for each row |
|---|---|
| `prompts.jsonl` | `sample_id`, `prompt`, and `autorubric.dimensions` with objects named `cinematography`, `purity`, `motion_smoothness`, and `physics_adherence` |
| `train.jsonl` and `validation.jsonl` | `record_id`, `prompt_uid` referring to a `sample_id`, `leakage_group`, `media_path` (absolute or relative to the data directory), `media_sha256`, and `scores` in `[Cin, Pur, Mot, Phy]` order |

Keep same-prompt videos and duplicates in the same split. For each video set `media_sha256` to the SHA-256 of its actual bytes. Grade each dimension from 1 to 5. Provide original per-prompt rubrics including their scoring instructions and anchors. The script derives pair labels from those grades within each training group.

The original recipe sampled native video frames at 2 FPS up to 14 frames with resolution capped at a 336-pixel short edge and 576-pixel long edge. It trained rank-8 LoRA on language attention projections, including gated linear-attention projections, with alpha 16 and no dropout. The vision encoder and base weights were frozen. The optimizer used learning rates of `1e-4` for the adapter and `3e-4` for the four-score head. The objective adds the Huber loss to 0.2 times the tie-aware ranking loss. See [`training_config.json`](../scripts/training_config.json) for the recipe parameters. The configured head bias contains the four original training-set means.

After training, point `scripts/score.py` at a checkpoint whose `adapter/` contents sit beside `reward_head.safetensors`, using the flat layout from the public ZIP. The training entry point writes checkpoints, aggregate validation metrics and per-video predictions to its output directory.
