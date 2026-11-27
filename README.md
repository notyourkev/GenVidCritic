# GenVidCritic

**Rubric-conditioned reward models for generated video.** GenVidCritic takes a video, its generation prompt, and a scoring rubric. It returns four scores in a single forward pass. The same scorer can rank two clips made for the same prompt, dimension by dimension.

[4B checkpoint](https://github.com/notyourkev/GenVidCritic/releases/tag/v0.1.0) · [Training](docs/training.md) · [Full 4B results](docs/results-4b.csv)

![GenVidCritic architecture and examples of scalar scoring and pairwise preference](assets/architecture.png)

## What the model evaluates

A well-composed clip can still miss the prompt, stutter, or show implausible contact between objects. A single overall rating hides these differences. GenVidCritic assigns a separate score to each of the following dimensions so they can be evaluated and compared individually.

| Output | Dimension | What the rubric asks about |
|---|---|---|
| `Cin` | Cinematography | Composition, lighting, framing, color, and camera work |
| `Pur` | Instruction following | Whether visible elements match the prompt, with particular attention to unrelated additions |
| `Mot` | Motion | The continuity and stability of subject and camera motion |
| `Phy` | Physics | Whether interactions, trajectories, and other visible events are physically plausible |

`Pur` is the checkpoint's name for the instruction-following dimension, shown as `Ins` in the architecture. The released model uses the final hidden state of Qwen3.5 and a learned four-output linear head. We train the head and language attention LoRA with a Huber score loss plus a tie-aware Bradley–Terry loss on same-prompt pairs. Pair targets come from comparing the original grades. The model emits real-valued scores trained against a 1–5 rubric and can return values outside that interval.

## Model family

| Model | Status | Backbone |
|---|---|---|
| **GenVidCritic-4B** | Available as LoRA + reward head | Qwen3.5-4B |
| **GenVidCritic-9B** | Training underway, with matched evaluation queued | Qwen3.5-9B |

We will continue to update the GenVidCritic family. We plan to publish future checkpoints and their verified evaluation results on both GitHub and Hugging Face.

## GenVidCritic-4B results

The 4B model improves over zero-shot Qwen3.5-4B on all four dimensions of the 611-video VGIF held-out validation split. The same checkpoint was also evaluated on seven external benchmarks. The table below shows a subset of their metrics. The [full 4B results](docs/results-4b.csv) contain both models' results for all eight benchmarks.

![VGIF validation Spearman correlation for the zero-shot backbone and GenVidCritic-4B, across four dimensions](assets/vgif-4b-srcc.png)

| Benchmark and dimension | Metric | Qwen3.5-4B zero-shot | GenVidCritic-4B |
|---|---|---:|---:|
| VS-Bench-v2 · Instruction following | SRCC | 0.458 | **0.611** |
| VideoPhy2 · Instruction following | SRCC | 0.217 | **0.510** |
| MJ-Video · Motion | Preference accuracy | 33.56% | **67.12%** |
| PhyGround · Physics | SRCC | 0.178 | **0.295** |
| Rapidata · Physics | Preference accuracy | 19.99% | **58.14%** |

SRCC is Spearman rank correlation. `Pref.` measures comparison accuracy on strict preferences. `Cls.` is the accuracy on the benchmark's classification labels using the corresponding score mapping. MJ-Video Motion `Cls.` uses a proxy mapping from physical commonsense or overall-quality labels. The VGIF result comes from held-out validation. Benchmarks use different annotation protocols, so compare models within each metric column.

## Quick start

Use Python 3.10 or newer, a BF16-capable CUDA GPU, and `ffmpeg` and `ffprobe` on your PATH. Install the CUDA-enabled Torch packages for your system and the dependencies in `requirements.txt`. Download and extract `GenVidCritic-4B-LoRA-v0.1.0.zip` from the [GitHub release](https://github.com/notyourkev/GenVidCritic/releases/tag/v0.1.0).

```bash
python -m pip install -r requirements.txt
python scripts/score.py \
  --checkpoint GenVidCritic-4B-LoRA-v0.1.0 \
  --video sample.mp4 \
  --prompt "A woman pours tea into a ceramic cup by a window."
```

The script downloads the pinned Qwen3.5-4B backbone and loads both `adapter_model.safetensors` and `reward_head.safetensors`. Both are required to reproduce the scorer. It prints a JSON object with four scores. The default rubric covers the four dimensions. Pass `--rubric path/to/rubric.json` for a prompt-specific rubric in the shape of [`generic_rubric.json`](scripts/generic_rubric.json). For ranking, score both clips with the same prompt and rubric, then compare the two values in the dimension of interest.

The demo accepts short clips, samples native frames at 2 FPS, and uses up to 64 sampled frames. It evaluates visible content without an audio input. Low frame rate sampling can miss brief defects. Use the scores as one signal in a video review workflow.

## Training

The training entry point uses the 4B recipe with full same-prompt groups, gradient replay, and validation after each epoch. See [training and data format](docs/training.md) for the CLI and expected dataset manifests.

## Acknowledgments

GenVidCritic builds on [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and uses the tie-aware ranking formulation used in [VideoAlign](https://github.com/KlingAIResearch/VideoAlign). Thanks to the creators of the benchmark datasets and evaluation protocols used in this release.
