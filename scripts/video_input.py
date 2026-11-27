"""Sample original decoded frames at a fixed requested rate; preserve native time."""
import json,math
import numpy as np
from pathlib import Path


def read_video(row,config,deadline,decoder):
    root=Path(config['media_root']).resolve();path=(root/row['local_path']).resolve()
    if not path.is_relative_to(root) or not path.is_file():raise ValueError('Missing or escaping media')
    actual_sha=decoder.file_sha(path)
    if actual_sha!=row['sha256']:raise ValueError('Media SHA mismatch')
    raw=decoder.run_process([config['ffprobe'],'-v','error','-threads','1','-select_streams','v:0',
        '-show_streams','-show_frames','-show_entries','stream=avg_frame_rate,width,height,duration:frame=best_effort_timestamp_time',
        '-of','json',str(path)],90,deadline)
    probe=json.loads(raw);stream=probe['streams'][0];frames=probe.get('frames',[])
    if not frames or len(frames)>4096:raise ValueError('Source outside short-clip bound')
    pts=np.array([float(f['best_effort_timestamp_time']) for f in frames])
    if not np.isfinite(pts).all() or (np.diff(pts)<0).any():raise ValueError('Invalid source PTS')
    numerator,denominator=stream['avg_frame_rate'].split('/');source_fps=float(numerator)/float(denominator)
    if not math.isfinite(source_fps) or source_fps<=0:raise ValueError('Invalid source fps')
    residual=float(np.abs((pts-pts[0])-np.arange(len(pts))/source_fps).max())
    if residual>.002:raise ValueError('Unsupported native timestamp residual: '+str(residual))
    requested=np.arange(0,float(pts[-1]-pts[0])+1e-9,1/config['sampling_fps'])
    indices=[int(np.abs(pts-pts[0]-t).argmin()) for t in requested]
    if len(indices)>config['maximum_sampled_frames']:raise ValueError('2fps sampling exceeds frozen frame cap')
    unique=sorted(set(indices))
    width,height=decoder.fit_size(int(stream['width']),int(stream['height']),config['short_edge'],config['long_edge'])
    select='+'.join(f'eq(n\\,{i})' for i in unique)
    filt=f'select={select},scale={width}:{height}:flags=bicubic'
    raw=decoder.run_process([config['ffmpeg'],'-nostdin','-v','error','-threads','1','-noautorotate','-i',str(path),
        '-map','0:v:0','-an','-sn','-dn','-vf',filt,'-filter_threads','1','-fps_mode','passthrough',
        '-frames:v',str(len(unique)),'-f','rawvideo','-pix_fmt','rgb24','pipe:1'],90,deadline)
    if len(raw)!=len(unique)*width*height*3:raise ValueError('Decoded sample byte count mismatch')
    decoded=np.frombuffer(raw,dtype=np.uint8).reshape(len(unique),height,width,3)
    lookup={n:decoded[i] for i,n in enumerate(unique)};video=np.stack([lookup[n] for n in indices])
    meta={'total_num_frames':len(pts),'fps':source_fps,'duration':float(stream.get('duration',len(pts)/source_fps)),
          'frames_indices':indices.copy(),'width':width,'height':height,'video_backend':'ffmpeg_original_2fps_nearest_pts'}
    audit={'media_sha256':actual_sha,'requested_sampling_fps':config['sampling_fps'],'sampled_frames':len(indices),
           'original_frame_count':len(pts),'native_source_fps':source_fps,'sampled_frame_indices':indices,
           'requested_relative_pts_seconds':requested.tolist(),'actual_pts_seconds':pts[indices].tolist(),
           'actual_relative_pts_seconds':(pts[indices]-pts[0]).tolist(),'sampled_width':width,'sampled_height':height,
           'nearest_frame_time_error_max_seconds':float(np.abs(pts[indices]-pts[0]-requested).max()),
           'source_width':stream['width'],'source_height':stream['height'],'max_cfr_residual_seconds':residual,
           'processor_metadata_uses_original_fps_and_indices':True,'no_audio_input':True,
           'odd_frame_padding':'native processor may duplicate final frame for temporal patch grouping'}
    return video,meta,audit
