"""Single-GPU native-video Qwen LoRA, shared pointwise/ranking reward heads."""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse
import collections, contextlib, datetime, gc, hashlib, json, math
import media_helpers
import random, signal, subprocess, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import AutoProcessor, AutoModelForImageTextToText
from objective import group_objective, validate_objective
from metrics import summarize, DIMENSIONS
from video_input import read_video as read_video_2fps
from batch_selection import choose_microbatch

RELEASE=Path(__file__).resolve().parent
ROOT=None
DATA=None
P=json.loads((RELEASE/'training_config.json').read_text(encoding='utf-8'))
START=time.monotonic()
# No run-level wall clock cap. Per-video ffmpeg subprocess timeout remains 90 seconds.
DEADLINE=datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)
STOP=False
ACTIVE_MICROBATCH=P['video_microbatch_size']
TRAIN_CONTEXT={}
STATE={'status':'starting','optimizer_updates':0,'completed_epochs':0,'video_gradient_replays':0,
       'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()


def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n', encoding='utf-8')
    os.replace(tmp,path)


def status(**kwargs):
    STATE.update(kwargs)
    STATE.update(elapsed_seconds=time.monotonic()-START,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    if torch.cuda.is_initialized():
        STATE.update(cuda_allocated_bytes=torch.cuda.memory_allocated(),cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     cuda_reserved_bytes=torch.cuda.memory_reserved())
    write(ROOT/'STATE.json',STATE)
    print(json.dumps({k:STATE[k] for k in ['status','optimizer_updates','completed_epochs','elapsed_seconds']}),flush=True)


def check(training=False):
    if STOP:raise InterruptedError('Own worker received stop signal')


def on_signal(signum,frame):
    global STOP
    STOP=True


for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,on_signal)


def load_jsonl(name):
    return [json.loads(line) for line in (DATA / name).read_text(encoding='utf-8').splitlines() if line.strip()]


class InputFactory:
    def __init__(self, processor):
        self.processor=processor
        prompts=load_jsonl('prompts.jsonl')
        self.prompts={p['sample_id']:p for p in prompts}
        self.decoder=media_helpers
        self.receipts=[];self.text={}

    def text_for(self,uid):
        if uid in self.text:return self.text[uid]
        p=self.prompts[uid]
        mapping=[('Cin','cinematography'),('Pur','purity'),('Mot','motion_smoothness'),('Phy','physics_adherence')]
        rubric=[]
        for label,key in mapping:
            d=p['autorubric']['dimensions'][key]
            # Preserve the complete sample-specific source rubric; never rewrite its criteria.
            rubric.append({'dimension':label,'name':key,'original_sample_rubric':d})
        text=('Assess this generated video against the requested scene and the four rubrics. '
              'The four reward outputs are Cin, Pur, Mot, Phy, each on the original 1 to 5 scale. '
              'Pur is prompt element purity, not image sharpness. Judge what is visible in the video.\n'
              'Requested scene:\n'+p['prompt']+'\nRubrics:\n'+json.dumps(rubric,ensure_ascii=False)+
              '\nAssess the four dimensions in order: Cin, Pur, Mot, Phy.')
        messages=[{'role':'system','content':'You evaluate generated videos using the provided scoring rubrics.'},
                  {'role':'user','content':[{'type':'video'},{'type':'text','text':text}]}]
        rendered=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        self.text[uid]=(rendered,text)
        return rendered,text

    def one(self,row):
        check()
        path=(DATA / row['media_path']).resolve()
        cfg={'media_root':str(path.parent),'sampling_fps':P['sampling_fps'],'maximum_sampled_frames':P['maximum_sampled_frames'],
             'short_edge':P['short_edge'],'long_edge':P['long_edge'],
             'ffmpeg':P['ffmpeg'],'ffprobe':P['ffprobe'],'subprocess_timeout_seconds':90,'cfr_tolerance_seconds':.002}
        video,meta,audit=read_video_2fps({'local_path':path.name,'sha256':row['media_sha256']},cfg,DEADLINE,self.decoder)
        rendered,text=self.text_for(row['prompt_uid'])
        batch=self.processor(text=[rendered],videos=[video],video_metadata=[dict(meta)],do_sample_frames=False,
                             input_data_format='channels_last',do_resize=False,return_tensors='pt',padding=False)
        if batch['input_ids'].shape[1]>P['max_tokens']:
            raise ValueError(f"Input tokens exceed frozen bound for {row['record_id']}: {batch['input_ids'].shape[1]}")
        if len(self.receipts)<20:
            self.receipts.append({'record_id':row['record_id'],'input_tokens':batch['input_ids'].shape[1],
                'text_sha256':hashlib.sha256(text.encode()).hexdigest(),'video_grid_thw':batch['video_grid_thw'].tolist(),'decoder':audit})
            write(ROOT/'INPUT_RECEIPTS.json',self.receipts)
        return {k:v.to(dtype=torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v for k,v in batch.items()}

    def group(self,rows):return [self.one(row) for row in rows]


class Reward(torch.nn.Module):
    def __init__(self):
        super().__init__()
        base=AutoModelForImageTextToText.from_pretrained(P['model_path'],dtype=torch.bfloat16,
                 attn_implementation='sdpa',device_map={'':'cuda:0'}, revision=P['revision'], trust_remote_code=False)
        base.config.use_cache=False;base.config.text_config.use_cache=False
        hidden=base.config.text_config.hidden_size
        backbone=base.model
        del base
        suffixes=set(P['target_suffixes'])
        targets=[name for name,module in backbone.named_modules() if name.startswith('language_model.')
                 and name.rsplit('.',1)[-1] in suffixes and isinstance(module,torch.nn.Linear)]
        if not targets:raise ValueError('No actual language attention LoRA targets found')
        self.backbone=get_peft_model(backbone,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,
                                     target_modules=targets,bias='none'))
        self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.head=torch.nn.Linear(hidden,4,device='cuda',dtype=torch.float32)
        with torch.no_grad():
            self.head.weight.normal_(0,.0001)
            self.head.bias.copy_(torch.tensor(P['initial_score_means'],device='cuda'))
        self.base_config=self.backbone.config.to_dict()
        self.trainable_names=[n for n,p in self.named_parameters() if p.requires_grad]
        if any('visual' in n for n in self.trainable_names):raise ValueError('Vision unexpectedly trainable')
        if not any('lora_' in n for n in self.trainable_names):raise ValueError('No trainable LoRA')
        write(ROOT/'TRAINABLE_PARAMETERS.json',{'target_modules':targets,'trainable_parameter_names':self.trainable_names,
              'trainable_parameters':sum(p.numel() for p in self.parameters() if p.requires_grad),
              'total_parameters':sum(p.numel() for p in self.parameters()),'base_config':self.base_config})

    def forward(self,batch):
        device_batch={k:v.to('cuda',non_blocking=True) if torch.is_tensor(v) else v for k,v in batch.items()}
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=self.backbone(**device_batch,use_cache=False,return_dict=True)
        h=out.last_hidden_state[:,-1,:].float()
        return self.head(h)


def collate_inputs(items,pad_id):
    """Native multimodal batch: left-pad language, concatenate original video grids."""
    if len(items)==1:return items[0]
    keys=set(items[0])
    if any(set(x)!=keys for x in items):raise ValueError('Inconsistent processor batch fields')
    allowed={'input_ids','attention_mask','mm_token_type_ids','pixel_values_videos','video_grid_thw'}
    if not keys.issubset(allowed):raise ValueError('Unexpected processor fields: '+str(keys-allowed))
    length=max(x['input_ids'].shape[1] for x in items);out={}
    for key in keys:
        if key in ['input_ids','attention_mask','mm_token_type_ids']:
            fill=pad_id if key=='input_ids' else 0
            out[key]=torch.cat([torch.nn.functional.pad(x[key],(length-x[key].shape[1],0),value=fill) for x in items])
        else:out[key]=torch.cat([x[key] for x in items],dim=0)
    return out


def checkpoint(model,name,extra):
    dest=ROOT/'checkpoints'/name;dest.mkdir(parents=True,exist_ok=False)
    model.backbone.save_pretrained(dest/'adapter',safe_serialization=True)
    save_file({k:v.detach().cpu().contiguous() for k,v in model.head.state_dict().items()},str(dest/'reward_head.safetensors'))
    write(dest/'state.json',dict(STATE,**extra))
    if 'optimizer' in TRAIN_CONTEXT:
        torch.save({'optimizer':TRAIN_CONTEXT['optimizer'].state_dict(),'scheduler':TRAIN_CONTEXT['scheduler'].state_dict(),
                    'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
                    'cuda_rng':torch.cuda.get_rng_state_all(),'worker_state':dict(STATE),
                    'protocol_sha256':sha(ROOT/'training_config.json'),'input_sha256':P['input_sha256']},dest/'training_state.pt')
    write(dest/'FILES.json',{str(f.relative_to(dest)):sha(f) for f in dest.rglob('*') if f.is_file()})
    return str(dest)


def evaluate(model,factory,rows,tag):
    status(status='evaluating_'+tag,evaluation_done=0,evaluation_total=len(rows))
    model.eval();scores=[]
    micro=min(ACTIVE_MICROBATCH,8);pad_id=factory.processor.tokenizer.pad_token_id
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending=pool.submit(factory.group,rows[:micro])
        for i in range(0,len(rows),micro):
            check();batch=collate_inputs(pending.result(),pad_id)
            if i+micro<len(rows):pending=pool.submit(factory.group,rows[i+micro:i+2*micro])
            with torch.inference_mode():scores.extend(model(batch).detach().cpu().tolist())
            if (i+micro)%50==0:status(evaluation_done=min(i+micro,len(rows)))
    result=summarize(rows,scores,P['loss']['btt_k'])
    dest=ROOT/'predictions';dest.mkdir(exist_ok=True)
    with (dest/(tag+'.jsonl')).open('w') as f:
        for row,pred in zip(rows,scores):
            f.write(json.dumps({'record_id':row['record_id'],'prompt_uid':row['prompt_uid'],'target':row['scores'],'prediction':pred})+'\n')
    write(ROOT/'metrics'/(tag+'.json'),result)
    model.train()
    return result


def make_report(results):
    lines=['# VGIF 四维标量与排序联合训练', '', '模型：Qwen3.5-4B，语言注意力 LoRA r8，加四维标量输出头。',
           '损失：Huber + 0.2 × BTT（含同分），3 轮为预设主结果。',
           '按 prompt 和重复视频分组；训练 2,474 视频，验证 611 视频。验证用于开发观察，没有独立测试集。',
           '监督来自已有 Gemini 3.1 Pro 四维评分；排序关系由同题视频的分数派生。', '',
           '|阶段|维度|MAE↓|RMSE↓|SRCC↑|非同分排序准确率↑|',
           '|---|---|---:|---:|---:|---:|']
    for tag,metrics in results.items():
        for dim,d in metrics['dimensions'].items():
            sr='—' if d['srcc'] is None else f"{d['srcc']:.4f}"
            lines.append(f"|{tag}|{dim}|{d['mae']:.4f}|{d['rmse']:.4f}|{sr}|{100*d['pair_accuracy_non_ties']:.2f}%|")
    lines+=['','标量误差按原始 1–5 档计算；预测不截断。排序仅比较同一 prompt 的视频，预测完全相同计半分。',
            'BTT 三分类准确率、同分召回、各档 MAE 和预测分布见 metrics/*.json。',
            '高分样本稀少，尤其物理遵循；需结合逐档误差阅读整体指标。结果衡量对现有机器评分的拟合。',
            '保存每轮权重，epoch3 为主结果，不按验证最好轮次替换预设结果。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    global TRAIN_START, ACTIVE_MICROBATCH
    torch.set_num_threads(4);random.seed(P['seed']);np.random.seed(P['seed']);torch.manual_seed(P['seed']);torch.cuda.manual_seed_all(P['seed'])
    props=torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1.0, P['gpu_allocator_limit_gib']*1024**3/props.total_memory),0)
    torch.backends.cuda.matmul.allow_tf32=True
    train=load_jsonl('train.jsonl');val=load_jsonl('validation.jsonl')
    assert set(r['leakage_group'] for r in train).isdisjoint(r['leakage_group'] for r in val)
    assert set(r['media_sha256'] for r in train).isdisjoint(r['media_sha256'] for r in val)
    write(ROOT/'OBJECTIVE_VALIDATION.json',validate_objective())
    status(status='loading_model')
    proc=AutoProcessor.from_pretrained(P['model_path'],revision=P['revision'],trust_remote_code=False)
    model=Reward();factory=InputFactory(proc)
    results={}
    means=np.asarray(P['initial_score_means'])
    results['mean_baseline_train']=summarize(train,np.tile(means,(len(train),1)))
    results['mean_baseline_validation']=summarize(val,np.tile(means,(len(val),1)))
    train_y=np.asarray([r['scores'] for r in train],dtype=float)
    lo=np.ones(4);hi=np.full(4,5.)
    for _ in range(60):
        mid=(lo+hi)/2
        slope=np.clip(mid[None,:]-train_y,-1,1).mean(0)
        hi=np.where(slope>0,mid,hi);lo=np.where(slope>0,lo,mid)
    constant=(lo+hi)/2
    results['huber_constant_train']=summarize(train,np.tile(constant,(len(train),1)))
    results['huber_constant_validation']=summarize(val,np.tile(constant,(len(val),1)))
    write(ROOT/'CONSTANT_BASELINE.json',{'training_only_huber_optimal_constant':constant.tolist(),'training_mean':means.tolist()})
    write(ROOT/'RESULTS.json',results)
    model.eval()
    # A full model forward/backward is a necessary new-architecture check, performed once.
    first_inputs=factory.group(train[:P['video_microbatch_size']])
    first=collate_inputs(first_inputs,proc.tokenizer.pad_token_id)
    model.train();initial=model(first)
    loss=torch.nn.functional.huber_loss(initial,torch.tensor([r['scores'] for r in train[:P['video_microbatch_size']]],device='cuda',dtype=torch.float32))
    loss.backward()
    lora_grad={n:float(p.grad.norm()) for n,p in model.named_parameters() if 'lora_' in n and p.grad is not None}
    if not any(v>0 and math.isfinite(v) for v in lora_grad.values()):raise RuntimeError('LoRA gradient absent')
    write(ROOT/'FIRST_BACKWARD.json',{'loss':loss.item(),'prediction':initial.detach().cpu().tolist(),
          'lora_gradient_norms':lora_grad,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
          'input_tokens':first['input_ids'].shape[1]})
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode():
        singles=torch.cat([model(item) for item in first_inputs])
        batching_error=float((singles-initial.detach()).abs().max())
    if batching_error>.03:raise RuntimeError('Native multimodal batch/single discrepancy: '+str(batching_error))
    write(ROOT/'NATIVE_BATCH_REVIEW.json',{'max_batch_vs_single_score_error':batching_error,
           'microbatch_size':P['video_microbatch_size'],'scope':'one new native variable-length batch and real backward'})
    del first,first_inputs,initial,loss,singles;gc.collect()
    # Choose batching strictly by runtime and memory on training inputs; labels only form the unchanged loss.
    benchmark_uid=max({r['prompt_uid'] for r in train},key=lambda uid:len(proc.tokenizer.encode(factory.text_for(uid)[0])))
    benchmark_rows=[r for r in train if r['prompt_uid']==benchmark_uid]
    status(status='benchmarking_microbatch',benchmark_prompt_uid=benchmark_uid)
    ACTIVE_MICROBATCH=choose_microbatch(model,factory.group(benchmark_rows),
        torch.tensor([r['scores'] for r in benchmark_rows],device='cuda',dtype=torch.float32),
        collate_inputs,proc.tokenizer.pad_token_id,ROOT,P,check)
    STATE['training_microbatch_size']=ACTIVE_MICROBATCH
    STATE['evaluation_microbatch_size']=min(ACTIVE_MICROBATCH,8)
    results['initial_validation']=evaluate(model,factory,val,'initial_validation')
    groups=collections.defaultdict(list)
    for row in train:groups[row['prompt_uid']].append(row)
    opt=torch.optim.AdamW([{'params':[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('backbone.')],'lr':P['learning_rate_lora']},
                           {'params':list(model.head.parameters()),'lr':P['learning_rate_head']}],weight_decay=P['weight_decay'])
    total=P['epochs']*len(groups);warmup=max(1,int(total*P['warmup_fraction']))
    def rate(step):
        return (step+1)/warmup if step<warmup else .5*(1+math.cos(math.pi*(step-warmup)/max(1,total-warmup)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,rate)
    TRAIN_CONTEXT.update(optimizer=opt,scheduler=scheduler)
    TRAIN_START=time.monotonic();history=[];replay_max=0.;model.train()
    initial_lora={n:p.detach().cpu().clone() for n,p in model.named_parameters() if 'lora_B' in n}
    for epoch in range(1,P['epochs']+1):
        order=list(groups);random.Random(P['seed']+epoch).shuffle(order)
        epoch_losses=[];epoch_start=time.monotonic()
        status(status='training',epoch=epoch,group_done=0,group_total=len(order))
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending=pool.submit(factory.group,groups[order[0]])
            for gi,uid in enumerate(order):
                check(training=True);rows=groups[uid];batches=pending.result()
                if gi+1<len(order):pending=pool.submit(factory.group,groups[order[gi+1]])
                opt.zero_grad(set_to_none=True)
                micro=ACTIVE_MICROBATCH
                microbatches=[collate_inputs(batches[start:start+micro],proc.tokenizer.pad_token_id) for start in range(0,len(batches),micro)]
                with torch.no_grad():cached=torch.cat([model(batch) for batch in microbatches])
                detached=cached.detach().requires_grad_(True)
                labels=torch.tensor([r['scores'] for r in rows],device='cuda',dtype=torch.float32)
                loss,point,rank=group_objective(detached,labels,P['loss']['rank_weight'],P['loss']['btt_k'])
                point_derivatives,=torch.autograd.grad(point,detached,retain_graph=True)
                rank_derivatives,=torch.autograd.grad(rank,detached)
                weighted_rank_derivatives=P['loss']['rank_weight']*rank_derivatives
                derivatives=point_derivatives+weighted_rank_derivatives
                point_norm=float(point_derivatives.norm());rank_norm=float(weighted_rank_derivatives.norm())
                gradient_alignment=float(torch.nn.functional.cosine_similarity(point_derivatives.flatten(),weighted_rank_derivatives.flatten(),dim=0))
                offset=0
                for batch in microbatches:
                    check(training=True)
                    pred=model(batch)
                    count=pred.shape[0]
                    err=float((pred.detach()-cached[offset:offset+count]).abs().max())
                    replay_max=max(replay_max,err)
                    if err>.03:raise RuntimeError(f'Gradient replay score mismatch {err}')
                    (pred*derivatives[offset:offset+count]).sum().backward()
                    STATE['video_gradient_replays']+=count;offset+=count
                norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],P['gradient_clip'],error_if_nonfinite=True)
                opt.step();scheduler.step();STATE['optimizer_updates']+=1
                STATE['training_group_cursor']=gi+1
                log={'epoch':epoch,'group':gi+1,'prompt_uid':uid,'videos':len(rows),'all_pairs':len(rows)*(len(rows)-1)//2,
                     'loss':float(loss.detach()),'huber':float(point.detach()),'btt':float(rank.detach()),'gradient_norm':float(norm),
                     'huber_score_gradient_norm':point_norm,'weighted_btt_score_gradient_norm':rank_norm,
                     'btt_fraction_of_sum_of_score_gradient_norms':rank_norm/max(point_norm+rank_norm,1e-12),
                     'point_rank_score_gradient_cosine':gradient_alignment,
                     'learning_rates':scheduler.get_last_lr(),'training_microbatch_size':ACTIVE_MICROBATCH,'elapsed_seconds':time.monotonic()-START}
                epoch_losses.append(log)
                with (ROOT/'TRAIN_LOG.jsonl').open('a') as f:f.write(json.dumps(log)+'\n')
                if gi<2 or (gi+1)%5==0:status(group_done=gi+1,last_loss=log,gradient_replay_max_score_error=replay_max)
                if STATE['optimizer_updates']==1:
                    changed={n:float((p.detach().cpu()-initial_lora[n]).abs().max()) for n,p in model.named_parameters() if n in initial_lora}
                    if max(changed.values())<=0:raise RuntimeError('Optimizer did not update LoRA B')
                    write(ROOT/'FIRST_UPDATE.json',{'lora_B_max_changes':changed,'gradient_norm':float(norm),
                         'actual_optimizer_updates':1,'replay_score_error':replay_max})
                if STATE['optimizer_updates'] % P['checkpoint_every_updates']==0:
                    checkpoint(model,f"step{STATE['optimizer_updates']:06d}",{'recovery_checkpoint':True,'optimizer_state_included':True})
                del cached,detached,labels,loss,point,rank,derivatives,pred,batches,microbatches
                del point_derivatives,rank_derivatives,weighted_rank_derivatives
        STATE['completed_epochs']=epoch
        path=checkpoint(model,f'epoch{epoch}',{'epoch':epoch,'primary':epoch==P['epochs']})
        history.append({'epoch':epoch,'training_seconds':time.monotonic()-epoch_start,
                        'mean_huber':float(np.mean([l['huber'] for l in epoch_losses])),
                        'mean_btt':float(np.mean([l['btt'] for l in epoch_losses])),
                        'mean_loss':float(np.mean([l['loss'] for l in epoch_losses])),'checkpoint':path})
        write(ROOT/'EPOCH_HISTORY.json',history)
        results[f'epoch{epoch}_validation']=evaluate(model,factory,val,f'epoch{epoch}_validation')
        write(ROOT/'RESULTS.json',results);make_report(results)
    results['epoch3_train']=evaluate(model,factory,train,'epoch3_train')
    write(ROOT/'RESULTS.json',results);make_report(results)
    # Clearing and restoring adapter/head must reproduce one real native-video prediction.
    row=val[0];batch=factory.one(row);model.eval()
    with torch.inference_mode():before=model(batch).cpu()
    lora={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for n,p in model.named_parameters():
            if n in lora:p.zero_()
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    last=ROOT/'checkpoints'/f"epoch{P['epochs']}"
    set_peft_model_state_dict(model.backbone,load_file(str(last/'adapter/adapter_model.safetensors')))
    model.head.load_state_dict(load_file(str(last/'reward_head.safetensors')))
    with torch.inference_mode():after=model(batch).cpu()
    difference=float((before-after).abs().max())
    if difference>1e-5:raise RuntimeError(f'Saved adapter reload mismatch {difference}')
    write(ROOT/'SAVE_RELOAD_REVIEW.json',{'cleared_trainable_parameters_first':True,'max_prediction_error':difference,'record_id':row['record_id'],
          'scope':'engineering save/load check on one native-video input'})
    checkpoint(model,'last',{'primary_epoch':P['epochs']})
    status(status='completed',primary_checkpoint=str(last),gradient_replay_max_score_error=replay_max)
    write(ROOT/'COMPLETION.json',dict(STATE,primary_epoch=P['epochs'],all_training_data_preserved=True))


def configure():
    global DATA, ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--ffprobe', default='ffprobe')
    parser.add_argument('--gpu-limit-gib', type=float, default=P['gpu_allocator_limit_gib'])
    args = parser.parse_args()
    if args.gpu_limit_gib <= 0:
        parser.error('--gpu-limit-gib must be positive')
    DATA = args.data_dir.resolve()
    ROOT = args.output_dir.resolve()
    P.update(model_path=P['base_model'], revision=P['base_revision'], ffmpeg=args.ffmpeg,
             ffprobe=args.ffprobe, gpu_allocator_limit_gib=args.gpu_limit_gib)
    P['input_sha256'] = {name: sha(DATA / name) for name in ('train.jsonl', 'validation.jsonl', 'prompts.jsonl')}
    if ROOT.is_dir() and any(ROOT.iterdir()):
        parser.error('--output-dir must be empty')
    write(ROOT/'training_config.json',P)


if __name__=='__main__':
    configure()
    model=None
    try:main()
    except BaseException as exc:
        write(ROOT/'FAILURE.json',{'error_type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc(),
              'optimizer_updates':STATE['optimizer_updates'],'completed_epochs':STATE['completed_epochs']})
        # Recover the live model from the main stack without hiding the original failure.
        tb=exc.__traceback__
        while tb:
            candidate=tb.tb_frame.f_locals.get('model')
            if isinstance(candidate,Reward):model=candidate
            tb=tb.tb_next
        if model is not None:
            try:checkpoint(model,'partial',{'failure':str(exc)})
            except BaseException as save_exc:write(ROOT/'PARTIAL_SAVE_FAILURE.json',{'error':str(save_exc)})
        status(status='failed',error_type=type(exc).__name__,error=str(exc))
        raise
