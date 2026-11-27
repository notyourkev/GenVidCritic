"""Measure equivalent prompt-group gradients with different native microbatches."""
import gc,json,time
from pathlib import Path
import torch
from objective import group_objective

def _measure(model,inputs,labels,collate,pad_id,micro,p,check):
    batches=[collate(inputs[i:i+micro],pad_id) for i in range(0,len(inputs),micro)]
    model.zero_grad(set_to_none=True);model.train()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    with torch.no_grad():cached=torch.cat([model(b) for b in batches])
    detached=cached.detach().requires_grad_(True)
    loss,point,rank=group_objective(detached,labels,p['loss']['rank_weight'],p['loss']['btt_k'])
    derivatives,=torch.autograd.grad(loss,detached)
    offset=0;error=0.
    for batch in batches:
        check();pred=model(batch);count=len(pred)
        error=max(error,float((pred.detach()-cached[offset:offset+count]).abs().max()))
        (pred*derivatives[offset:offset+count]).sum().backward();offset+=count
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
    free,total=torch.cuda.mem_get_info()
    return {'microbatch':micro,'videos':len(inputs),'seconds':seconds,'videos_per_second':len(inputs)/seconds,
            'peak_allocated_bytes':peak,'peak_reserved_bytes':reserved,'device_free_bytes_after_measurement':free,
            'replay_score_error':error,'loss':float(loss.detach()),'cached_scores':cached.detach().cpu().tolist()}

def choose_microbatch(model,inputs,labels,collate,pad_id,root,p,check):
    root=Path(root);trials=[];reference=None
    def save():
        tmp=root/'BATCH_BENCHMARK.json.tmp'
        tmp.write_text(json.dumps({'status':'benchmarking','scope':'One fixed training prompt group; forward plus all-video gradient replay, no optimizer step. Input decoding excluded from timing.','selection_uses_validation':False,'trials':trials},indent=2)+'\n')
        tmp.replace(root/'BATCH_BENCHMARK.json')
    for micro in p['batch_selection']['candidates']:
        check()
        try:
            trial=_measure(model,inputs,labels,collate,pad_id,micro,p,check)
            scores=torch.tensor(trial.pop('cached_scores'))
            if reference is None:reference=scores
            trial['batch_score_error_vs_microbatch2']=float((scores-reference).abs().max())
            trial['usable']=(trial['peak_allocated_bytes']<=60*1024**3 and trial['replay_score_error']<=.03
                             and trial['batch_score_error_vs_microbatch2']<=.03)
        except torch.OutOfMemoryError as exc:
            trial={'microbatch':micro,'usable':False,'error_type':'OutOfMemoryError','error':str(exc)[:1200]}
        finally:
            model.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
        trials.append(trial);save()
        print(json.dumps({'batch_benchmark_trial':trial}),flush=True)
    usable=[t for t in trials if t['usable']]
    if not usable:raise RuntimeError('No measured microbatch passed memory/native score checks')
    selected=min(usable,key=lambda t:t['seconds'])
    report=json.loads((root/'BATCH_BENCHMARK.json').read_text());report.update(status='completed',selected_microbatch=selected['microbatch'],
        measured_speedup_vs_2=trials[0]['seconds']/selected['seconds'],effective_update_unchanged=True,
        timing_uncertainty='One full group timing per candidate; actual training throughput is recorded separately.')
    (root/'BATCH_BENCHMARK.json').write_text(json.dumps(report,indent=2)+'\n')
    return selected['microbatch']
