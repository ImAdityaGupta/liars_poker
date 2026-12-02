"""Reload all regret/average frames of the isolated save; perform no update."""
import json,sys,time
from pathlib import Path
import torch
from scripts.pbs_six_frozen_game import frozen_game
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_checkpoint_resume import recover_direct

def main():
    work=Path(sys.argv[1]);info=json.loads((work/'restore.json').read_text());prod=Path(info['production'])
    torch.set_num_threads(8);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    d,t,c,net,model,_=frozen_game(prod,69);x=d.new_full((1,len(d)),1/len(d))
    metadata=json.loads((prod/'trace.json').read_text());writer=UpperTrace(prod,metadata['identity'])
    def progress(**kw):print(json.dumps(kw),flush=True)
    started=time.time()
    stream=StreamingOpening(d,t,net,x,x,target_nodes=1200000,max_batch=64,
        precision='fixed12',algorithm='ANS',leaf_rows=16384,max_host_gib=170,host_mode='slab',
        lazy_arena=True,early_average=True,raw_children=True,raw_child_limit=1073741824,
        fast_storage=True,fast_children=True,fast_readonly=True,fast_paths=True,
        child_pages=True,resident_averages=True,fused_pack=True,fast_cf=True,
        global_children=True,stable_children=True,merge_children=True,fast_calls=True)
    stream.codec.pool.max_bytes=192*2**30;stream.average_max_gib=70;stream.hand_counts=c;stream.frozen_environment=model
    result=recover_direct(stream,writer,progress=progress,max_tail=128,mode='replay')
    assert stream.iteration==4686 and stream.online_average.count==2424 and stream.online_average.start==2262
    result=dict(passed=True,iteration=stream.iteration,average_start=2262,average_count=2424,
        seconds=time.time()-started,restored_bytes=result['bytes'],tail_updates=result['tail_updates'],utc=time.time())
    (work/'reload_verified.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
