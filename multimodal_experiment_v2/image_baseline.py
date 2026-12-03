"""Fixed-budget, resumable official-0.8B ChartQA and RefCOCO inference."""
import argparse
from pathlib import Path
import json
import re
from time import perf_counter as now

from PIL import Image
import torch
from common import GenerationProbe, REV, emit, image_inputs, load, memory_reset, peak_mib, sha

NUMBER=r'[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)\s*%?'
BOX=r'\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]'
COMPUTE=r'\b(sum|add|total|combined|difference|more than|less than|times|ratio|average|mean|subtract)\b'


def clean(x):
    return ' '.join(x.strip().casefold().split())


def val(x):
    if not re.fullmatch(NUMBER,x.strip()): return None
    x=x.strip().replace(',',''); intrinsic=x.endswith('%')
    return float(x[:-1] if intrinsic else x)/(100 if intrinsic else 1)


def chart_match(x,y):
    p,q=val(x),val(y)
    if p is not None and q is not None:
        return abs(p-q)<=abs(q)*.05 if q else p==q
    return clean(x)==clean(y)


def chart_score(text,labels,question):
    raw=text.strip()
    numeric=any(val(l) is not None for l in labels)
    compliant=bool(re.fullmatch(NUMBER,raw)) if numeric else bool(raw and '\n' not in raw and len(raw)<=120
                 and not re.match(r'(?i)(answer\s*:|the answer is\b|```|\*\*)',raw))
    sem=any(chart_match(raw,l) for l in labels)
    extracted=None
    if not compliant:
        one=[z.group().strip() for z in re.finditer(r'(?<![\w.])'+NUMBER+r'(?![\w.])',raw)]
        if numeric and len(one)==1: extracted=one[0]
        if not numeric:
            m=re.fullmatch(r'(?is)\s*(?:answer\s*:|the answer is\b)\s*(.{1,120})',raw)
            if m: extracted=m[1].strip().rstrip('.')
    if extracted is not None:
        sem=sem or any(chart_match(extracted,l) for l in labels)
    kind='arithmetic-question miss (cause unverified)' if re.search(COMPUTE,question,re.I) else 'reading/counting-question miss (cause unverified)'
    return dict(correct=compliant and sem,compliant=compliant,recoverable_correct=sem,extracted=extracted,
                diagnosis='pass' if compliant and sem else ('format' if not compliant else kind))


def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0])); y=max(0,min(a[3],b[3])-max(a[1],b[1])); both=x*y
    return both/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-both)


def ref_score(text,target):
    candidates=re.findall(BOX,text)
    pred=list(map(int,candidates[0])) if len(candidates)==1 else None
    valid=bool(pred and 0<=pred[0]<pred[2]<=1000 and 0<=pred[1]<pred[3]<=1000)
    score=iou(pred,target) if valid else None
    compliant=valid and bool(re.fullmatch(BOX,text.strip()))
    return dict(correct=compliant and score>=.5,compliant=compliant,iou=score,pred_box=pred,target_box=target,
                diagnosis=('format' if not compliant else 'spatial localization miss' if score<.5 else 'pass'))


def prepare(p,item,path):
    if item['task']=='chart':
        prompt=item['question']+' Reply with only the answer, without explanation.'
    else:
        expression=item['expression']
        prompt=f'Locate the object described by: "{expression}". Reply only with [x1,y1,x2,y2], integer coordinates normalized to 0-1000, top left then bottom right.'
    with Image.open(path) as source:
        w,h=source.size
        new=tuple(max(32,32*round(v*448/max(w,h)/32)) for v in (w,h))
        img=source.convert('RGB').resize(new,Image.Resampling.BICUBIC)
    return prompt,new,image_inputs(p,img,prompt)


def evaluate(item,path,p,probe):
    assert sha(path)==item['sha256'],path
    reset=memory_reset(); t=now(); prompt,wh,e=prepare(p,item,path); prep=now()-t
    r=probe.run(e,24 if item['task']=='chart' else 40)
    assert r['visual_tokens']==wh[0]*wh[1]//1024
    if item['task']=='chart':
        score=chart_score(r['output'],item['labels'],item['question'])
    else:
        x,y,w,h=item['xywh']; iw,ih=item['wh']; box=[1000*x/iw,1000*y/ih,1000*(x+w)/iw,1000*(y+h)/ih]
        score=ref_score(r['output'],box)
    return dict(**item,**r,**score,prompt=prompt,input_wh=wh,prep_s=prep,grid=e.image_grid_thw.tolist(),
                peak_rss_mib=peak_mib(),peak_reset=reset)


def main():
    a=argparse.ArgumentParser(description=__doc__); a.add_argument('run',type=Path); a.add_argument('--limit',type=int); args=a.parse_args()
    path=args.run/'manifest.json'; manifest=json.loads(path.read_text()); assert len(manifest)==128
    out=args.run/'images.jsonl'; mid=sha(path)
    identity=dict(type='identity',manifest_sha256=mid,model=REV,threads=8,dtype='float32',edge=448,chart_cap=24,ref_cap=40)
    seen=set(); has_identity=out.exists() and out.stat().st_size>0
    if has_identity:
        with out.open() as f:
            assert json.loads(next(f))==identity
            for i,line in enumerate(f):
                row=json.loads(line); assert (row['id'],row['sha256'])==(manifest[i]['id'],manifest[i]['sha256']); seen.add(row['id'])
    if len(seen)==len(manifest): return
    p,m=load(); probe=GenerationProbe(m,p)
    with out.open('a',encoding='utf8') as f:
        if not has_identity: emit(f,identity)
        remaining=[item for item in manifest if item['id'] not in seen]
        if args.limit is not None: remaining=remaining[:args.limit]
        # warmup is inferential only and not scored; same first asset without reading answer.
        _,_,warm=prepare(p,remaining[0],args.run/'images'/remaining[0]['image']); probe.run(warm,1); del warm
        for item in remaining:
            row=evaluate(item,args.run/'images'/item['image'],p,probe); emit(f,row)
            print(item['id'],row['diagnosis'],repr(row['output']),flush=True)


if __name__=='__main__': main()
