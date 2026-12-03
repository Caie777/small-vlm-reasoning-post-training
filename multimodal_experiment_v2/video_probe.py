"""Test the narrow upstream RoPE fix without changing the installed Transformers."""
import argparse
from functools import wraps
from pathlib import Path
from time import perf_counter as now
from unittest.mock import patch

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw
import torch
import transformers
from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
from common import INPUTS, snapshot, GenerationProbe, emit, load, memory_reset, peak_mib, render, sha

WIDTH, HEIGHT = 192, 128
UPSTREAM = '5a098a1e01034095f037c8a37f7fe87c31118e26'
ORIGINAL = Qwen3_5Model.get_rope_index
SOURCES = {
    'demo': ('https://huggingface.co/datasets/raushan-testing-hf/videos-test/resolve/main/sample_demo_1.mp4',
             (0.,1.,2.,3.,4.,5.,6.,7.)),
    'tennis': ('https://huggingface.co/datasets/hf-internal-testing/fixtures_videos/resolve/main/tennis.mp4',
               (0.,0.4,0.8,1.2,2.9,3.3,3.7,4.1))}
CLIP_SHA256 = {
    'demo': 'fc6562a172eb9cb3c760a3c9992349c1faa2c793c112b7b9e50bd5cb17c2164d',
    'tennis': 'cc0868023eb6fa2d68338406964396b2cb1123610fdc6af05ba37c539ee9e92a',
}
CONTENT = 'What is the main activity in the clip? (A) Looking through a book. (B) Playing tennis. Answer only A or B.'
ORDER = 'Compare the player’s horizontal position on the screen in the first and second half. Which half shows the player farther to the right, or is the position the same? Reply only FIRST, SECOND, or SAME.'
CASES = [('demo','ordered','activity',CONTENT,'A'),('tennis','ordered','activity',CONTENT,'B'),
         ('none','none','activity',CONTENT,None),('tennis','ordered','order',ORDER,'SECOND'),
         ('tennis','reversed','order',ORDER,'FIRST'),('tennis','repeated','order',ORDER,'SAME')]


@wraps(ORIGINAL)
def with_video_segments(self,input_ids,mm_token_type_ids,image_grid_thw=None,video_grid_thw=None,attention_mask=None,**kw):
    if video_grid_thw is not None:
        video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:,0],dim=0)
        video_grid_thw[:,0] = 1  # position-only, independent storage
    return ORIGINAL(self,input_ids,mm_token_type_ids,image_grid_thw=image_grid_thw,video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask,**kw)


def process(p,prompt,frames=None,fps=None,indices=None,total=None):
    if frames is None:
        return p(text=[render(p,prompt)],return_tensors='pt')
    meta=[dict(total_num_frames=total,fps=fps,frames_indices=indices,duration=total/fps)]
    return p(text=[render(p,prompt,'video')], videos=[frames],
             videos_kwargs=dict(do_sample_frames=False,do_resize=False,video_metadata=meta),return_tensors='pt')


def position(m,e):
    args={k:e[k] for k in ('input_ids','mm_token_type_ids','attention_mask')}
    for k in ('video_grid_thw','image_grid_thw'):
        if k in e: args[k]=e[k]
    return m.get_rope_index(**args)


def regression(out):
    assert transformers.__version__=='5.3.0','This backport is only validated on 5.3.0'
    snap=snapshot()
    p=AutoProcessor.from_pretrained(snap,local_files_only=True)
    config=AutoConfig.from_pretrained(snap,local_files_only=True)
    with torch.device('meta'):
        core=Qwen3_5ForConditionalGeneration(config).model
    e=process(p,'What changes?',torch.zeros((4,3,64,64),dtype=torch.uint8),2.,[0,1,2,3],4)
    original=e.video_grid_thw.clone()
    try:
        position(core,e)
    except StopIteration:
        pass
    else:
        raise AssertionError('Baseline must reproduce StopIteration')
    i=p(text=[render(p,'What is shown?','image')],images=[Image.new('RGB',(256,256))],return_tensors='pt')
    unpatched=position(core,i)
    with patch.object(Qwen3_5Model,'get_rope_index',with_video_segments):
        corrected=position(core,e)
        patched=position(core,i)
    assert torch.equal(original,e.video_grid_thw) and all(torch.equal(a,b) for a,b in zip(unpatched,patched))
    assert corrected[0].shape==(3,1,e.input_ids.shape[-1])
    visual_t=corrected[0][0,0,e.mm_token_type_ids[0]==2].unique().tolist()
    assert len(visual_t)==2
    emit(out,dict(type='regression',transformers=transformers.__version__,upstream=UPSTREAM,original='StopIteration',
             corrected_positions=list(corrected[0].shape),video_grid_unchanged=original.tolist(),
             temporal_positions=visual_t, image_position_bitwise_equal=True))


def decode(clip,times):
    t=now(); last=times[-1]
    gen=ff.read_frames(str(clip),output_params=['-vf',f'scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,'
                        f'pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2','-t',str(last+0.2),'-threads','2'])
    try:
        meta=next(gen); fps=meta['fps']; wanted=[round(x*fps) for x in times]; selected=[]
        assert .5<=fps<=120 and len(set(wanted))==len(wanted)
        wanted_set=set(wanted)
        for i, raw in enumerate(gen):
            if i in wanted_set: selected.append(raw)
            if i>=wanted[-1]: break
        assert len(selected)==len(wanted), (clip,wanted,len(selected))
    finally:
        gen.close()
    proc=now()
    array=np.frombuffer(b''.join(selected),dtype=np.uint8).reshape(len(wanted),HEIGHT,WIDTH,3).copy()
    return torch.from_numpy(array).permute(0,3,1,2), wanted, meta, proc-t, now()-proc


def sheet(frames, indices, source_fps, dst):
    grid=Image.new('RGB',(WIDTH*4,(HEIGHT+18)*2)); pen=ImageDraw.Draw(grid)
    for j, frame in enumerate(frames):
        x,y=(j%4)*WIDTH,(j//4)*(HEIGHT+18)
        grid.paste(Image.fromarray(frame.permute(1,2,0).contiguous().numpy()),(x,y))
        pen.text((x+3,y+HEIGHT),f'slot {j+1}: source {indices[j]/source_fps:.2f}s',fill='white')
    grid.save(dst)


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('out',type=Path); ap.add_argument('--regression-only',action='store_true'); a=ap.parse_args()
    with a.out.open('x',encoding='utf8') as f:
        regression(f)
        if a.regression_only: return
        p,m=load(); probe=GenerationProbe(m,p)
        with patch.object(Qwen3_5Model,'get_rope_index',with_video_segments):
            clips={}
            for name,variant,kind,prompt,expected in CASES:
                reset=memory_reset(); sources=None; meta=None; decoding=stack=0.; digest=None
                if name!='none':
                    if name not in clips:
                        path=INPUTS/f'{name}.mp4'
                        if sha(path) != CLIP_SHA256[name]:
                            raise ValueError(f'Unexpected historical clip bytes: {name}')
                        clips[name]=(*decode(path,SOURCES[name][1]),CLIP_SHA256[name])
                        frames,_,_,decoding,stack,_=clips[name]
                    frames,indices,meta,_,_,digest=clips[name]
                    order={'ordered':list(range(8)),'reversed':list(range(7,-1,-1)),'repeated':[0]*8}[variant]
                    frames=frames[order]; sources=[indices[i] for i in order]
                    t=now(); e=process(p,prompt,frames,meta['fps'],indices,round(meta['duration']*meta['fps'])); process_s=now()-t
                    grid=e.video_grid_thw.tolist(); raw=list(e.pixel_values_videos.shape)
                    assert grid==[[4,HEIGHT//16,WIDTH//16]] and raw==[4*HEIGHT*WIDTH//256,1536]
                else:
                    t=now(); e=process(p,prompt); process_s=now()-t; grid=raw=None
                r=probe.run(e,12)
                normal=r['output'].strip().upper().rstrip('.')
                if name!='none' and kind=='order': sheet(frames,sources,meta['fps'],a.out.parent/f'tennis_{variant}.png')
                emit(f,dict(type='case',clip=name,source_url=SOURCES[name][0] if name in SOURCES else None,
                            video_sha256=digest,variant=variant,kind=kind,prompt=prompt,expected=expected,
                            correct=(normal==expected) if expected else None,source_frame_indices=sources,
                            timestamp_slot_indices=indices if sources else None,metadata=meta, grid=grid,video_pixel_shape=raw,
                            decode_and_select_s=decoding if decoding else None,stack_s=stack if decoding else None,
                            processor_s=process_s,peak_rss_mib=peak_mib(),peak_reset=reset,**r))
                print(name,variant,kind,repr(r['output']),flush=True)


if __name__=='__main__': main()
