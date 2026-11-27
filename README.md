<h1 align="center">GenVidCritic</h1>

<p align="center"><strong>Rubric-conditioned reward models for generated video</strong></p>

<p align="center">
  <a href="https://huggingface.co/Notyourkev/GenVidCritic-4B">Hugging Face</a> ·
  <a href="https://github.com/notyourkev/GenVidCritic/releases/tag/v0.1.0">GitHub Release</a> ·
  <a href="https://notyourkev.github.io/GenVidCritic/">Leaderboard</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/training.md">Training</a>
</p>

![GenVidCritic training architecture, scalar scores and same-prompt preferences](assets/architecture.png)

## Method

A generated clip can be visually strong and still miss the prompt, move unsteadily, or show implausible interactions. GenVidCritic takes the clip, its generation prompt, and a rubric, then scores each dimension in one forward pass. The same scores can rank videos made for the same prompt.

| Dimension | What the model evaluates |
| :--- | :--- |
| **Cinematography** | Composition, lighting, framing, color, and camera work |
| **Instruction following** | Match to the prompt and absence of unrelated elements |
| **Motion** | Continuity and stability of subject and camera motion |
| **Physics** | Plausibility of visible interactions, trajectories, and object behavior |

A shared four-output head reads the final hidden state of Qwen3.5. We train the head and language attention LoRA with a Huber score loss and a tie-aware Bradley–Terry loss on same-prompt pairs. Pair labels are derived from the original 1–5 grades. The model returns raw continuous scores.

## Evaluation leaderboard

The leaderboard compares 14 models across eight benchmarks for cinematography, instruction following, motion, and physics. On the 611-video VGIF validation split, GenVidCritic-4B improves over zero-shot Qwen3.5-4B in all four dimensions. Instruction following shows the largest gain in Spearman rank correlation, from 0.288 to 0.573.

**[Open the interactive leaderboard](https://notyourkev.github.io/GenVidCritic/)** · [Full CSV](docs/leaderboard.csv)

## Model family

| Model | Backbone | Status |
| :--- | :--- | :--- |
| **GenVidCritic-4B** | Qwen3.5-4B | [Hugging Face](https://huggingface.co/Notyourkev/GenVidCritic-4B) · [Release ZIP](https://github.com/notyourkev/GenVidCritic/releases/tag/v0.1.0) |
| **GenVidCritic-9B** | Qwen3.5-9B | In development |

We plan to release future family checkpoints and verified results on GitHub and Hugging Face.

## Quick start

Use Python 3.10 or newer, a BF16-capable CUDA GPU, and `ffmpeg` and `ffprobe` on your PATH. Install the CUDA-enabled Torch packages for your system and the dependencies in `requirements.txt`. Download and extract `GenVidCritic-4B-LoRA-v0.1.0.zip` from the [GitHub release](https://github.com/notyourkev/GenVidCritic/releases/tag/v0.1.0).

```bash
python -m pip install -r requirements.txt
python scripts/score.py \
  --checkpoint GenVidCritic-4B-LoRA-v0.1.0 \
  --video sample.mp4 \
  --prompt "A woman pours tea into a ceramic cup by a window."
```

The script downloads the pinned Qwen3.5-4B backbone and loads both `adapter_model.safetensors` and `reward_head.safetensors`. Both are required to reproduce the scorer. It prints the four scores as JSON with keys `Cin`, `Pur`, `Mot`, and `Phy`. The default rubric covers the four dimensions. Pass `--rubric path/to/rubric.json` for a prompt-specific rubric in the shape of [`generic_rubric.json`](scripts/generic_rubric.json). For ranking, score both clips with the same prompt and rubric, then compare the two values in the dimension of interest.

The demo accepts short clips, samples native frames at 2 FPS, and uses up to 64 sampled frames. It evaluates visible content without an audio input. Low frame rate sampling can miss brief defects. Use the scores as one signal in a video review workflow.

## Training

The training entry point uses the 4B recipe with full same-prompt groups, gradient replay, and validation after each epoch. See [training and data format](docs/training.md) for the CLI and expected dataset manifests.

## Acknowledgments

GenVidCritic builds on [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and uses the tie-aware ranking formulation used in [VideoAlign](https://github.com/KlingAIResearch/VideoAlign). Thanks to the creators of the benchmark datasets and evaluation protocols used in this release.
