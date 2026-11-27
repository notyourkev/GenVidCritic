# Media credits

## VideoGen-RewardBench

The clips and stills in this directory and in `../case-preview.png` come from [VideoGen-RewardBench](https://huggingface.co/datasets/KlingTeam/VideoGen-RewardBench/tree/89761f427d55c9b84ec1d0899e250ae85678ceae), released by KlingTeam under [Apache 2.0](LICENSE). The case labels come from the original CSV and refer to the full source clips. Source paths, hashes, row indices, and exact local predictions appear in [provenance.json](provenance.json).

The playback copies have been resized and re-encoded for web delivery. Audio was omitted, and the stills are sampled frames. The score figures are from local runs of the three named scoring models using the leaderboard's heads and pairwise comparison rule.

Please cite Liu et al., *Improving Video Generation with Human Feedback* ([arXiv:2501.13918](https://arxiv.org/abs/2501.13918)) when using the source benchmark.

## VideoPhy2

The single-video clips and the stills in `../single-video-preview.png` come from the [VideoPhy2 test set](https://huggingface.co/datasets/videophysics/videophy2_test/tree/90b81ffa54f565d9e40e83b7a2c247ba1dccfa2b) and its [test videos](https://huggingface.co/datasets/videophysics/videophy2_test_videos/tree/1b920c23525d460ec47c42a135cd2eeb805a64be). The source tags this dataset as MIT licensed. See [the license notice](VIDEOPHY2_LICENSE).

The clips were resized, re-encoded, and muted for web playback. Human scores come from the original `sa` and `pc` columns. [Source rows and exact scores](absolute-provenance.json)
