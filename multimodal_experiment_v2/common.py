"""Read-only official model loading and shared instrumentation for the v2 probes."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REV = '2fc06364715b967f1860aea9cf38778875588b17'
def snapshot():
    from huggingface_hub import snapshot_download
    if value := os.getenv('VLM_SNAPSHOT'):
        path = Path(value).expanduser().resolve()
        if not (path / 'config.json').is_file():
            raise FileNotFoundError(f'Not a local model snapshot: {path}')
        return path
    return Path(snapshot_download('Qwen/Qwen3.5-0.8B', revision=REV, local_files_only=True))


INPUTS = Path(os.getenv('VLM_INPUTS', HERE / '.inputs')).expanduser().resolve()
IMAGE_BUDGET = {'size': {'shortest_edge':1024,'longest_edge':1048576}}


def load(threads=8):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    snap = snapshot()
    p = AutoProcessor.from_pretrained(snap, local_files_only=True)
    m, info = Qwen3_5ForConditionalGeneration.from_pretrained(snap, local_files_only=True,
                     dtype=torch.float32, attn_implementation='sdpa', output_loading_info=True)
    assert not any(info.values()), info
    return p, m.eval().requires_grad_(False)


def render(p,prompt,modality=None):
    content = ([{'type':modality}] if modality else []) + [{'type':'text','text':prompt}]
    return p.apply_chat_template([{'role':'user','content':content}],tokenize=False,
                                 add_generation_prompt=True,enable_thinking=False)


def image_inputs(p,img,prompt):
    return p(text=[render(p,prompt,'image')],images=[img],return_tensors='pt',images_kwargs=IMAGE_BUDGET)


def memory_reset():
    try:
        Path('/proc/self/clear_refs').write_text('5\n')
        return True
    except OSError:
        return False


def peak_mib():
    return next(int(s.split()[1])/1024 for s in Path('/proc/self/status').read_text().splitlines() if s.startswith('VmHWM:'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def emit(f,row):
    f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n'); f.flush()


class GenerationProbe:
    def __init__(self,m,p):
        self.m,self.p=m,p
        self.times=[]; self.vision_times=[]; self.visual=[]
        self.handles=[m.register_forward_pre_hook(self.start,with_kwargs=True),m.register_forward_hook(self.stop),
                      m.model.visual.register_forward_pre_hook(self.start_vision),m.model.visual.register_forward_hook(self.stop_vision)]

    def start(self,_,_a,kw):
        self.times.append([perf_counter(),None,kw['input_ids'].shape[-1],
                           kw.get('pixel_values') is not None or kw.get('pixel_values_videos') is not None])

    def stop(self,*_):
        self.times[-1][1]=perf_counter()

    def start_vision(self,*_):
        self.vision_times.append([perf_counter(),None])

    def stop_vision(self,_m,_a,out):
        self.vision_times[-1][1]=perf_counter(); self.visual.append(list(out.pooler_output.shape))

    @torch.inference_mode()
    def run(self,inp,cap):
        self.times.clear(); self.vision_times.clear(); self.visual.clear()
        n=inp.input_ids.shape[-1]; t=perf_counter()
        ids=self.m.generate(**inp,max_new_tokens=cap,do_sample=False,use_cache=True)[0,n:].tolist()
        elapsed=perf_counter()-t
        assert len(self.times)==len(ids) and len(ids)>0 and self.times[0][2]==n
        dense=self.times[0][3]
        assert len(self.visual)==int(dense) and all(x[2]==1 and not x[3] for x in self.times[1:])
        decode_s=self.times[-1][1]-self.times[0][1] if len(ids)>1 else None
        visual_tokens=self.visual[0][0] if self.visual else 0
        assert visual_tokens==int((inp.mm_token_type_ids!=0).sum())
        return dict(output=self.p.decode(ids,skip_special_tokens=True).strip(),token_ids=ids,visual_tokens=visual_tokens,
                    input_tokens=n,output_tokens=len(ids),cap_hit=len(ids)==cap and ids[-1] not in (248044,248046),
                    visual_shapes=self.visual.copy(),generate_s=elapsed,prefill_s=self.times[0][1]-self.times[0][0],
                    vision_encode_s=sum(b-a for a,b in self.vision_times),
                    decode_toks_s=(len(ids)-1)/decode_s if decode_s else None)
