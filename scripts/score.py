"""Score a generated clip with the GenVidCritic-4B adapter and reward head."""
import argparse
import datetime
import json
import math
from pathlib import Path

BASE_MODEL = 'Qwen/Qwen3.5-4B'
BASE_REVISION = '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
DIMENSIONS = ('Cin', 'Pur', 'Mot', 'Phy')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Directory with the adapter and reward head')
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--rubric', type=Path, default=Path(__file__).with_name('generic_rubric.json'))
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--ffprobe', default='ffprobe')
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import media_helpers
    from video_input import read_video

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error('A CUDA GPU with BF16 support is required')
    for name in ('adapter_config.json', 'adapter_model.safetensors', 'reward_head.safetensors'):
        if not (args.checkpoint / name).is_file():
            parser.error(f'Missing checkpoint file: {name}')
    rubric = json.loads(args.rubric.read_text(encoding='utf-8'))
    if not isinstance(rubric, list) or tuple(item.get('dimension') for item in rubric) != DIMENSIONS:
        parser.error('Rubric must have four objects ordered Cin, Pur, Mot, Phy')
    video_path = args.video.resolve(strict=True)
    config = dict(media_root=str(video_path.parent), sampling_fps=2., maximum_sampled_frames=64,
                  short_edge=336, long_edge=576, ffmpeg=args.ffmpeg, ffprobe=args.ffprobe)
    video, metadata, _ = read_video(
        {'local_path': video_path.name, 'sha256': media_helpers.file_sha(video_path)},
        config, datetime.datetime.max.replace(tzinfo=datetime.timezone.utc), media_helpers,
    )
    text = (
        'Assess this generated video against the requested scene and the four rubrics. '
        'The four reward outputs are Cin, Pur, Mot, Phy, each on the original 1 to 5 scale. '
        'Pur is prompt element purity, not image sharpness. Judge what is visible in the video.\n'
        f'Requested scene:\n{args.prompt}\nRubrics:\n{json.dumps(rubric, ensure_ascii=False)}'
        '\nAssess the four dimensions in order: Cin, Pur, Mot, Phy.'
    )
    messages = [
        {'role': 'system', 'content': 'You evaluate generated videos using the provided scoring rubrics.'},
        {'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': text}]},
    ]
    processor = AutoProcessor.from_pretrained(BASE_MODEL, revision=BASE_REVISION, padding_side='left')
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    batch = processor(text=[rendered], videos=[video], video_metadata=[metadata], do_sample_frames=False,
                      input_data_format='channels_last', do_resize=False, return_tensors='pt', padding=False)
    if batch['input_ids'].shape[1] > 32768:
        parser.error('Model input exceeds 32,768 tokens')
    batch = {key: value.to('cuda', dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
             for key, value in batch.items()}
    base = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16,
                                                       attn_implementation='sdpa', device_map={'': 'cuda:0'})
    backbone = PeftModel.from_pretrained(base.model, str(args.checkpoint), is_trainable=False).eval()
    del base
    head = torch.nn.Linear(backbone.config.text_config.hidden_size, 4, dtype=torch.float32, device='cuda')
    head.load_state_dict(load_file(str(args.checkpoint / 'reward_head.safetensors')))
    head.eval()
    with torch.inference_mode():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = backbone(**batch, use_cache=False, return_dict=True).last_hidden_state[:, -1, :]
        scores = head(hidden.float())[0].cpu().tolist()
    if not all(map(math.isfinite, scores)):
        raise RuntimeError('Non-finite reward scores')
    print(json.dumps(dict(zip(DIMENSIONS, scores)), indent=2))


if __name__ == '__main__':
    main()
