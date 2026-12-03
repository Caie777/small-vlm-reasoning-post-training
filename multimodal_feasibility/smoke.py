#!/usr/bin/env python3
"""Round 1 official-model smoke probe with caller-supplied image cases."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from time import perf_counter as now

import PIL
from PIL import Image, ImageOps
import torch
import transformers
import torchvision
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

REV = '2fc06364715b967f1860aea9cf38778875588b17'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rss():
    fields = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:', 'VmHWM:')):
            fields[line.split(':')[0]] = int(line.split()[1]) / 1024
    return fields


def resize(img, edge):
    w, h = img.size
    wh = tuple(max(32, 32 * round(x * edge / max(w, h) / 32)) for x in (w, h))
    return img.resize(wh, Image.Resampling.BICUBIC)


def score(raw, expected):
    kind = expected['kind']
    clean = raw.strip().rstrip('.').casefold()
    target = expected['value']
    if kind == 'term':
        return {'correct': any(re.search(r'\b'+re.escape(t)+r'\b', clean) for t in target)}
    if kind == 'choice':
        return {'correct': bool(re.fullmatch(r'(?:\(?'+target.lower()+r'\)?)[.)]?', clean))}
    if kind in ('number', 'chart'):
        found = re.fullmatch(r'[-+]?\d+(?:\.\d+)?', clean.removesuffix('%'))
        return {'correct': bool(found and (float(found.group()) == target if kind == 'number' else abs(float(found.group())-target) <= abs(target)*.05))}
    if kind == 'box':
        m = re.fullmatch(r'\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*', raw)
        if not m:
            return {'correct': False, 'iou': None}
        box = list(map(int, m.groups()))
        if not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
            return {'correct': False, 'iou': None, 'box': box}
        inter = max(0, min(target[2], box[2]) - max(target[0], box[0])) * max(0, min(target[3], box[3]) - max(target[1], box[1]))
        area = lambda z: (z[2]-z[0]) * (z[3]-z[1])
        iou = inter / (area(target) + area(box) - inter)
        return {'correct': iou >= .5, 'iou': iou, 'box': box}
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--snapshot', type=Path, required=True)
    ap.add_argument('--cases', type=Path, required=True)
    ap.add_argument('--samples', type=Path, required=True)
    ap.add_argument('--select', help='comma-separated exact case ids')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    processor = AutoProcessor.from_pretrained(args.snapshot, local_files_only=True)
    result = Qwen3_5ForConditionalGeneration.from_pretrained(args.snapshot, local_files_only=True,
                dtype=torch.float32, attn_implementation='sdpa', output_loading_info=True)
    model, loading = result
    if any(loading.values()):
        raise RuntimeError(f'Unexpected checkpoint load diagnostics: {loading}')
    model.eval().requires_grad_(False)
    cases = json.loads(args.cases.read_text())
    if args.select:
        selected = set(args.select.split(','))
        cases = [c for c in cases if c['id'] in selected]
        if {c['id'] for c in cases} != selected:
            raise ValueError('Unknown case id')
    gen = dict(do_sample=False, use_cache=True, pad_token_id=processor.tokenizer.eos_token_id)

    def prepare(prompt, image):
        content = ([{'type': 'image'}] if image is not None else []) + [{'type':'text','text':prompt}]
        text = processor.apply_chat_template([{'role':'user','content':content}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        return processor(text=[text], images=[image] if image is not None else None, return_tensors='pt',
                         images_kwargs={'size': {'shortest_edge': 1024, 'longest_edge': 1048576}})

    times, projected = [], []
    def stamp(_m, _a, kw):
        times.append([now(), None, kw['input_ids'].shape[-1], kw.get('pixel_values') is not None])
    def finish(_m, _a, _out):
        times[-1][1] = now()
    def vision(_m, _a, out):
        projected.append(list(out.pooler_output.shape))
    with torch.inference_mode():
        model.generate(**prepare('Say hello.', Image.new('RGB', (128, 128))), max_new_tokens=2, **gen)
        model.register_forward_pre_hook(stamp, with_kwargs=True)
        model.register_forward_hook(finish)
        model.model.visual.register_forward_hook(vision)
        with args.out.open('x', encoding='utf-8') as f:
            def emit(row):
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'); f.flush()
                print(row.get('id', 'metadata'), row.get('output', ''), flush=True)
            emit(dict(snapshot=str(args.snapshot), revision=REV, flavor="official", threads=args.threads,
                      torch=torch.__version__, transformers=transformers.__version__, pillow=PIL.__version__,
                      torchvision=torchvision.__version__, dtype='float32', attn='sdpa',
                      loading={k: [] for k in loading},
                      processor=[type(x).__name__ for x in (processor, processor.image_processor, processor.video_processor)]))
            for c in cases:
                times.clear(); projected.clear()
                try:
                    Path('/proc/self/clear_refs').write_text('5\n'); reset = True
                except OSError:
                    reset = False
                start_rss = rss()
                img = None; image_hash = None; orig = None
                if c.get('image'):
                    path = args.samples / c['image']; image_hash = sha(path)
                    with Image.open(path) as source:
                        orig = source.size
                        img = resize(source.convert('RGB'), c['edge'])
                    if c.get('flip'):
                        img = ImageOps.mirror(img)
                start = now(); inputs = prepare(c['prompt'], img); processed = now()
                prefix = inputs.input_ids.shape[-1]
                count = int((inputs.input_ids == model.config.image_token_id).sum())
                grid = inputs.image_grid_thw.tolist() if img else None
                if img:
                    patches = grid[0][0]*grid[0][1]*grid[0][2]
                    assert count == patches//4 and inputs.pixel_values.shape == (patches,1536)
                out = model.generate(**inputs, max_new_tokens=c.get('cap', 16), **gen)[0, prefix:].tolist()
                gen_end = now()
                assert len(times) == len(out) and times[0][2] == prefix
                assert times[0][3] == bool(img) and all(x[2] == 1 and not x[3] for x in times[1:])
                assert projected == ([[count,1024]] if img else [])
                decoded = processor.decode(out, skip_special_tokens=True)
                dec_s = times[-1][1] - times[0][1] if len(times)>1 else None
                emit(dict(**c, image_sha256=image_hash, original_wh=orig, input_wh=img.size if img else None,
                          grid_thw=grid, pixel_shape=list(inputs.pixel_values.shape) if img else None,
                          projected=projected, visual_tokens=count, input_tokens=prefix, output_tokens=len(out), token_ids=out,
                          output=decoded, prep_s=processed-start, prefill_s=times[0][1]-times[0][0],
                          decode_toks_s=(len(out)-1)/dec_s if dec_s else None, generate_s=gen_end-processed,
                          start_rss_mib=start_rss['VmRSS'], peak_rss_mib=rss()['VmHWM'], peak_reset=reset,
                          **score(decoded,c['expected'])))


if __name__ == '__main__':
    main()
