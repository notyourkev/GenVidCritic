<h1 align="center">GenVidCritic</h1>

<p align="center"><strong>Rubric-conditioned reward models for generated video</strong></p>

<p align="center">
  <a href="https://huggingface.co/Notyourkev/GenVidCritic-4B"><img src="docs/media/nav-hugging-face.png" alt="Hugging Face" width="130" height="34"></a>
  <a href="https://github.com/notyourkev/GenVidCritic/releases/tag/v0.1.0"><img src="docs/media/nav-release.png" alt="GitHub Release" width="138" height="34"></a>
  <a href="https://notyourkev.github.io/GenVidCritic/"><img src="docs/media/nav-leaderboard.png" alt="Leaderboard" width="122" height="34"></a>
  <a href="#quick-start"><img src="docs/media/nav-quick-start.png" alt="Quick start" width="112" height="34"></a>
  <a href="docs/training.md"><img src="docs/media/nav-training.png" alt="Training" width="96" height="34"></a>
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

[![VGIF validation preview with four quality scores per model. Open the full leaderboard.](docs/media/leaderboard-preview.png)](https://notyourkev.github.io/GenVidCritic/)

[Open leaderboard](https://notyourkev.github.io/GenVidCritic/) · [Full CSV](docs/leaderboard.csv)

## Qualitative comparisons

### Pairwise preference

Six same-prompt pairs where GenVidCritic-4B agrees with the human preference. The preview shows VideoReward and the base Qwen3.5-4B alongside it. [Play the paired clips and inspect their scores](https://notyourkev.github.io/GenVidCritic/#pairwise).

[![Six A/B pairs showing human, GenVidCritic-4B, Qwen3.5-4B, and VideoReward preferences.](docs/media/case-preview.png)](https://notyourkev.github.io/GenVidCritic/#pairwise)

### Single-video scoring

Four clips with absolute scores for cinematography, instruction following, motion, and physics. Alongside GenVidCritic-4B and its Qwen base, the preview shows VideoPhy2-AutoEval, VideoScore2, VideoScore-v1.1, and UnifiedReward 2.0 APS on their native scales. The examples were selected so that GenVidCritic-4B’s scores round to the human grade on both dimensions annotated by VideoPhy2. [Play the clips and compare their scores](https://notyourkev.github.io/GenVidCritic/#single-video).

[![Four clips with absolute scores from six models and human grades for instruction following and physics.](docs/media/single-video-preview.png)](https://notyourkev.github.io/GenVidCritic/#single-video)

[VideoGen-RewardBench](https://huggingface.co/datasets/KlingTeam/VideoGen-RewardBench/tree/89761f427d55c9b84ec1d0899e250ae85678ceae) · [VideoPhy2](https://huggingface.co/datasets/videophysics/videophy2_test/tree/90b81ffa54f565d9e40e83b7a2c247ba1dccfa2b) · [Media credits](https://notyourkev.github.io/GenVidCritic/media/cases/ATTRIBUTION.md)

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
