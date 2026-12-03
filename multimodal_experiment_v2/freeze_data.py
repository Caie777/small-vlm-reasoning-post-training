"""Lock item selection before downloading images, then materialize selected bytes only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit

from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = Path(os.getenv('VLM_INPUTS', HERE / '.inputs')).expanduser().resolve()
LIMIT = 2_000_000


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows(task):
    return json.loads((DATA / f'{task}.json').read_text())['rows']


def candidate(task, x):
    i, r = x['row_idx'], x['row']
    img = r['image']
    signed = img['src']
    endpoint = signed.split('?', 1)[0]
    assert urlsplit(endpoint).hostname == 'datasets-server.huggingface.co'
    if task == 'chart':
        return (dict(task=task, id=f'chart-{i:03}', row=i, dataset='HuggingFaceM4/ChartQA', split='test',
                     question=r['query'], labels=r['label'], human_or_machine=r['human_or_machine'],
                     reference_asset=endpoint, image=f'chart-{i:03}.img', wh=[img['width'], img['height']]), signed)
    coco = re.fullmatch(r'(COCO_train2014_\d{12})_\d+\.jpg', r['file_name'])[1]
    expression = r['answer'][0].strip()
    return (dict(task=task, id=f'ref-{i:03}', row=i, dataset='lmms-lab-encoder/RefCOCO', split='testA',
                 question_id=r['question_id'], expression=expression, references=r['answer'],
                 xywh=r['bbox'], wh=[img['width'], img['height']],
                 reference_asset=endpoint, image=f'{coco}.jpg',
                 original=f'https://images.cocodataset.org/train2014/{coco}.jpg'), None)


def plan():
    picked = []
    for task in ('chart', 'ref'):
        seen = set(); n = 0
        for data in rows(task):
            r, _ = candidate(task, data)
            if task == 'chart':
                if r['row'] in (2, 4) or not r['labels']:
                    continue
                key = (r['question'].strip().casefold(), tuple(r['labels']))
            else:
                if '000000580668' in r['image'] or not r['expression'] or r['xywh'][2] <= 0 or r['xywh'][3] <= 0:
                    continue
                key = (r['image'], r['expression'].casefold())
            if key in seen:
                continue
            seen.add(key); n += 1; picked.append(r)
            if n == 64:
                break
        assert n == 64, (task,n)
    return picked


def materialize(locked, run, images_sha256):
    dest = run/'images'; dest.mkdir(exist_ok=True)
    source = {y['row_idx']: candidate('chart', y) for y in rows('chart')}
    refs = {}
    for item in locked:
        if item['task'] == 'chart':
            row, signed = source[item['row']]
            if row != item:
                raise ValueError(f'public dataset differs from locked plan: {item["id"]}')
            url = signed
        else:
            url = item['original']
        entry = refs.setdefault(item['image'], (url, item['wh']))
        assert entry == (url, item['wh'])

    def fetch(pair):
        name, (url, wh) = pair
        path = dest/name
        if path.exists():
            data = path.read_bytes()
        else:
            ans = subprocess.run([os.getenv('VLM_CURL', 'curl'),'-fsSL','--retry','1','--retry-max-time','45','--max-time','20',
                                  '--max-filesize',str(LIMIT),url],capture_output=True,check=True,timeout=65)
            data = ans.stdout
        if len(data)>LIMIT:
            raise ValueError(f'{name} over single-file budget')
        with Image.open(io.BytesIO(data)) as img:
            assert list(img.size) == wh, (name, img.size, wh)
            img.verify()
        if not path.exists():
            temp = path.with_suffix('.pending'); temp.write_bytes(data); temp.replace(path)
        return name, {'sha256':digest(data),'bytes':len(data)}

    with ThreadPoolExecutor(5) as pool:
        items = dict(pool.map(fetch, refs.items()))
    if plan_digest(items) != images_sha256:
        raise ValueError('Image bytes differ from the historical manifest; no manifest was written')
    total = sum(v['bytes'] for v in items.values())
    assert total < 70_000_000, total
    final = [dict(item, **items[item['image']]) for item in locked]
    with (run/'manifest.json').open('x', encoding='utf8') as h:
        json.dump(final,h,ensure_ascii=False,indent=2); h.write('\n')
    print(f'Frozen manifest: {len(final)} items, {len(items)} unique files, {total} bytes',flush=True)


def plan_digest(locked):
    return digest(json.dumps(locked, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))


def main():
    a=argparse.ArgumentParser(description=__doc__); a.add_argument('action',choices=['lock','materialize']); a.add_argument('--run',type=Path); args=a.parse_args()
    lock = DATA/'sample_plan.json'
    if args.action=='lock':
        with lock.open('x',encoding='utf8') as f:
            json.dump(plan(),f,ensure_ascii=False,indent=2); f.write('\n')
    else:
        assert args.run
        locked = json.loads(lock.read_text()) if lock.is_file() else plan()
        # Older local plans used HTTP for COCO. Normalize before checking the public seal.
        for row in locked:
            if row['task'] == 'ref':
                row['original'] = row['original'].replace('http://images.cocodataset.org/', 'https://images.cocodataset.org/', 1)
        protocol = json.loads((HERE / 'sample_plan_seal.json').read_text())
        if plan_digest(locked) != protocol['sha256']:
            raise ValueError('Sample plan differs from the frozen historical selection; do not silently substitute rows')
        materialize(locked, args.run, protocol['images_sha256'])


if __name__ == '__main__':
    main()
