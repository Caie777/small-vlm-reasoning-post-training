"""One real optimizer step per arm; never save weights or alter historical assets."""
import argparse
import os
from pathlib import Path
from time import perf_counter as now
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPooling
from common import INPUTS, emit, image_inputs, load, memory_reset, peak_mib, sha


def setup_lora(model):
    lin=model.model.language_model.layers[23].mlp.down_proj
    rank=8
    lora=nn.ModuleDict({'A':nn.Linear(lin.in_features,rank,bias=False),
                        'B':nn.Linear(rank,lin.out_features,bias=False)})
    nn.init.zeros_(lora['B'].weight)
    lin.add_module('probe_lora',lora)
    orig=lin.forward
    lin.forward=lambda x: orig(x)+2*lora['B'](lora['A'](x))


def make_sample(p,m,sample):
    if sha(sample) != "16277716dbf3a8e68963348a05de53d07f3e19c75818cc51db4829778b7dcf18":
        raise ValueError("Training probe requires the original held-out ChartQA image bytes")
    with Image.open(sample) as img:
        image=img.convert('RGB').resize((288,320),Image.Resampling.BICUBIC)
    prompt="What's the value of the lowest bar? Answer with only the number."
    e=image_inputs(p,image,prompt)
    prefix=e.input_ids.shape[-1]
    reply=p.tokenizer.encode('23',add_special_tokens=False)+[p.tokenizer.convert_tokens_to_ids('<|im_end|>')]
    response=torch.tensor([reply],dtype=torch.long)
    for k in ('input_ids','attention_mask','mm_token_type_ids'):
        extra={'input_ids':response,'attention_mask':torch.ones_like(response),'mm_token_type_ids':torch.zeros_like(response)}[k]
        e[k]=torch.cat((e[k],extra),dim=1)
    labels=torch.full_like(e.input_ids,-100); labels[:,prefix:]=response
    assert labels.ne(-100).sum()==len(reply) and (labels[e.mm_token_type_ids!=0]==-100).all()
    pos,delta=m.model.get_rope_index(input_ids=e.input_ids,mm_token_type_ids=e.mm_token_type_ids,
                                    attention_mask=e.attention_mask,image_grid_thw=e.image_grid_thw)
    assert pos.shape==(3,1,e.input_ids.shape[-1]) and not torch.equal(pos[1],pos[2])
    return e,labels,prefix,dict(path=sample.name,sha256=sha(sample),image_grid=e.image_grid_thw.tolist(),
                modality_positions=list(pos.shape),rope_delta=delta.tolist(),prefix=prefix,assistant_tokens=reply,
                supervised_count=len(reply),input_tokens=e.input_ids.shape[-1],visual_tokens=int((e.mm_token_type_ids==1).sum()))


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('arm',choices=['lora','merger']); ap.add_argument('out',type=Path); a=ap.parse_args()
    sample=Path(os.getenv("VLM_PROBE_IMAGE", INPUTS / "chart_4.jpg")).expanduser().resolve()
    if not sample.is_file():
        ap.error(f"Missing training probe image: {sample}")
    torch.manual_seed(521)
    p,m=load()
    if a.arm=='lora': setup_lora(m)
    else: m.model.visual.merger.requires_grad_(True)
    m.train()  # zero configured decoder attention dropout in the pinned model
    trainable={k:v for k,v in m.named_parameters() if v.requires_grad}
    frozen={k:(v,v._version) for k,v in m.named_parameters() if not v.requires_grad}
    assert trainable and all(('probe_lora' if a.arm=='lora' else 'model.visual.merger') in k for k in trainable)
    e,labels,prefix,sample=make_sample(p,m,sample)
    opt=torch.optim.SGD(list(trainable.values()),lr=1e-3)
    first=m.model.language_model.layers[0]
    edge=[]
    hook=first.register_forward_pre_hook(lambda _, x: edge.append(x[0].requires_grad))
    vision=m.model.visual
    with torch.no_grad():
        cache_clock=now()
        feature=vision(e.pixel_values,grid_thw=e.image_grid_thw,return_dict=True)
        if a.arm=='lora':
            cached=BaseModelOutputWithPooling(pooler_output=feature.pooler_output.detach())
        else:
            cached=BaseModelOutputWithPooling(last_hidden_state=feature.last_hidden_state.detach())
        del feature
        cache_time=now()-cache_clock
    # Qwen3_5Model.get_image_features always splits the visual.forward pooled tensor.
    # For merger only, reuse frozen ViT output but recompute trainable merger with grad.
    def cached_vision(*_a,**_kw):
        return BaseModelOutputWithPooling(pooler_output=(cached.pooler_output if a.arm=='lora'
                        else vision.merger(cached.last_hidden_state)))

    def compare_run():
        reset=memory_reset(); start=now()
        out=m(**e,labels=labels,use_cache=False)
        fwd=now()-start
        supervised=out.logits[:,prefix-1:-1,:]
        manual=F.cross_entropy(supervised.reshape(-1,supervised.shape[-1]).float(),labels[:,prefix:].flatten())
        torch.testing.assert_close(manual,out.loss,atol=1e-6,rtol=1e-6)
        logits=supervised.detach().clone(); loss=float(out.loss.detach()); assert out.loss.requires_grad
        start=now(); out.loss.backward(); bwd=now()-start
        gs={k:v.grad.detach().clone() for k,v in trainable.items() if v.grad is not None}
        assert gs.keys()==trainable.keys() and all(z.isfinite().all() for z in gs.values()) and any(torch.count_nonzero(z)>0 for z in gs.values())
        assert all(v.grad is None for v,_ in frozen.values())
        return logits,gs,dict(loss=loss,fwd_s=fwd,backward_s=bwd,peak_rss_mib=peak_mib(),peak_reset=reset,
                              first_language_input_requires_grad=edge[-1],grad_norm={k:float(g.norm()) for k,g in gs.items()})

    full,fg,fr=compare_run()
    opt.zero_grad(set_to_none=True)
    with patch.object(vision,'forward',cached_vision):
        replay,rg,rr=compare_run()
    torch.testing.assert_close(full,replay,rtol=1e-5,atol=2e-6)
    for k in fg:
        torch.testing.assert_close(fg[k],rg[k],rtol=1e-5,atol=2e-6)
    checks=dict(logits_max_abs=float((full-replay).abs().max()),gradient_max_abs=max(float((fg[k]-rg[k]).abs().max()) for k in fg))
    assert fr['first_language_input_requires_grad']==rr['first_language_input_requires_grad']==(a.arm=='merger')
    del fg,rg,full,replay
    before={k:v.detach().clone() for k,v in trainable.items()}
    reset_step=memory_reset(); t=now(); opt.step(); step_s=now()-t; step_rss=peak_mib()
    changed=[k for k,v in trainable.items() if not torch.equal(v,before[k])]
    assert changed and all(v._version==version and v.grad is None for v,version in frozen.values())
    opt.zero_grad(set_to_none=True); hook.remove()
    orig=first.forward
    # Historical frozen prefix uses no_grad. Applying it to L0 alone is sufficient to cut merger's path.
    with patch.object(first,'forward',torch.no_grad()(orig)):
        detached=m(**e,labels=labels,use_cache=False).loss.requires_grad
    assert detached==(a.arm=='lora')
    with a.out.open('x',encoding='utf8') as f:
        emit(f,dict(arm=a.arm,sample=sample,optimizer='SGD(lr=0.001)',optimizer_steps=1,trainable_parameters=sum(x.numel() for x in trainable.values()),
                    changed=changed,frozen_unchanged=len(frozen),full=fr,cached=rr,cache_delta=checks,cache_build_s=cache_time,
                    optimizer_s=step_s,optimizer_peak_mib=step_rss,optimizer_peak_reset=reset_step,
                    loss_requires_grad_with_language_layer0_no_grad=detached,weights_saved=False))
    print(a.arm,'passed',fr['loss'],rr['loss'],checks,changed,flush=True)


if __name__=='__main__': main()
