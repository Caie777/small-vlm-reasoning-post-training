"""Emit a concise report from actual receipts; never count unrun cases as failures."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median, mean

from PIL import Image, ImageDraw


def rows(p):
    result=[]
    if not p.exists(): return result
    for line in p.read_text().splitlines():
        try: result.append(json.loads(line))
        except json.JSONDecodeError: break
    return result


def fmt(x):
    return f'{x:.3f}' if x is not None else '—'


def ratio(val,n):
    return f'{val}/{n} ({100*val/n:.1f}%)' if n else '未执行'


def literal(x):
    return str(x).replace('`','′').replace('|','\\|').replace('\n',' / ')[:190]


def evidence(r,d):
    name='evidence-'+r['id']+'.png'
    with Image.open(d/'images'/r['image']) as source:
        img=source.convert('RGB'); img.thumbnail((640,640))
    if 'target_box' in r:
        pen=ImageDraw.Draw(img); w,h=img.size
        for b,c in [(r['target_box'],'lime'),(r['pred_box'],'red')]:
            if b and len(b)==4 and b[0]<b[2] and b[1]<b[3]:
                pen.rectangle(tuple((w if i%2==0 else h)*x/1000 for i,x in enumerate(b)),outline=c,width=3)
    img.save(d/name); return name


def main():
    a=argparse.ArgumentParser(description=__doc__); a.add_argument('run',type=Path); d=a.parse_args().run
    text=['# 第二轮多模态基础能力实测','','固定官方 0.8B，CPU FP32；图像评测各 64 题，不使用 adapter，不选最终研究题。','',
          '## 状态与资源护栏','','| 环节 | 返回码 | wall s | 进程树采样峰值 MiB | 护栏 |','|---|---:|---:|---:|---|']
    for key in ('materialize','video','lora','merger','images'):
        p=d/f'{key}.guard.json'
        if p.exists():
            t=json.loads(p.read_text()); text.append(f'| {key} | {t["exit_code"]} | {t["elapsed_s"]:.1f} | {t["peak_tree_rss_mib"]:.0f} | {t["guard_reason"] or "—"} |')
        else: text.append(f'| {key} | 未执行 | — | — | — |')
    text+=['','子进程未运行/中断不计作评测答错；原始 stdout 和 guard JSON 在同一运行目录。','',
           '## 视频：真实解码、抽帧、视觉编码及生成','','[Transformers 上游修复 PR #44474](https://github.com/huggingface/transformers/pull/44474/files)。5.3.0 按连续视频占位段逐个消费 grid；时间戳隔开多段，但 grid 只有每部视频一行。只把位置计算的 grid 展开成每时间片一行（T=1），不改视觉特征使用的原始 `video_grid_thw`。','']
    video=rows(d/'video.jsonl'); fix=next((r for r in video if r['type']=='regression'),None)
    if fix:
        text.append(f'合成回归：原版 `{fix["original"]}`，修复后 position shape `{fix["corrected_positions"]}`，原 grid 不变，纯图像位置逐位一致。')
    clips=[r for r in video if r['type']=='case']
    if clips:
        text+=['','| 视频/变换/题型 | 输出 → 参考 | Vi tokens | 解码抽帧 s¹ | Tensor 预处理 s | ViT s | 总生成 s | 峰值 MiB |',
                '|---|---|---:|---:|---:|---:|---:|---:|']
        for r in clips:
            text.append(f'| {r["clip"]}/{r["variant"]}/{r["kind"]} | `{literal(r["output"])}` → {r["expected"] or "无图对照"} | {r["visual_tokens"]} | {fmt(r["decode_and_select_s"])} | {fmt(r["processor_s"])} | {fmt(r["vision_encode_s"])} | {fmt(r["generate_s"])} | {r["peak_rss_mib"]:.0f} |')
        act=[r for r in clips if r['kind']=='activity' and r['expected']]; order=[r for r in clips if r['kind']=='order']
        text+=['', '¹ 同源仅解码一次；重排帧沿用原抽帧的递增时间戳槽位。没有把倒序作为倒序时间戳 metadata 输入。',
               f'画面内容选择正确：{ratio(sum(r["correct"] for r in act),len(act))}；时间顺序/重复控制正确：{ratio(sum(r["correct"] for r in order),len(order))}。这只能说明当前极少数对照，不是视频 benchmark。']
        for mode in ('ordered','reversed','repeated'):
            if (d/f'tennis_{mode}.png').exists():text.append(f'- [{mode} 接触图](<tennis_{mode}.png>)')
    else: text.append('真实视频生成结果未产出。')
    text+=['','## 训练探针：仅各一步 SGD，无权重导出','','| Arm | 正常/缓存 loss | 正常 forward/backward 秒 | 缓存 forward/backward 秒 | 两路径较高峰值 MiB | cache logits/grad 最大差 | 更新 tensor |',
           '|---|---|---:|---:|---:|---|---:|']
    for arm in ('lora','merger'):
        z=rows(d/f'{arm}.jsonl')
        if not z: text.append(f'| {arm} | 未通过或未执行 | — | — | — | — | — |'); continue
        r=z[0]; f,c=r['full'],r['cached']
        text.append(f'| {arm} | {f["loss"]:.6f}/{c["loss"]:.6f} | {f["fwd_s"]:.2f}/{f["backward_s"]:.2f} | {c["fwd_s"]:.2f}/{c["backward_s"]:.2f} | {max(f["peak_rss_mib"],c["peak_rss_mib"],r["optimizer_peak_mib"]):.0f} | {r["cache_delta"]["logits_max_abs"]:.2g}/{r["cache_delta"]["gradient_max_abs"]:.2g} | {len(r["changed"])} |')
    text+=['','仅对产生成功 JSON 的 arm：assistant token + EOS 参与 loss，且和按 causal shift 手算 CE 一致；视觉占位/用户 prompt 屏蔽。冻结视觉时缓存最终视觉特征；Merger-only 只缓存脱图的 ViT 特征、每次重新走 merger。两个缓存都是固定单样本的数值检查，不代表跨 renderer、增强、训练权重版本或视频安全命中。语言首层 `no_grad` 最小反例见 JSON：Merger 要求梯度穿过冻结语言层，不能使用历史整段脱图优化。','',
           '## 图像固定基线','','| 任务 | 进度 | 严格准确率 | 输出合规 | 次级指标 | 中位 token / prefill s / 端到端 s | 峰值 MiB |',
           '|---|---:|---:|---:|---|---:|---:|']
    image=[r for r in rows(d/'images.jsonl') if r.get('type')!='identity']
    for task in ('chart','ref'):
        sel=[r for r in image if r['task']==task]; n=len(sel)
        if not n: text.append(f'| {task} | 0/64 | — | — | — | — | — |'); continue
        if task=='chart': extra=f'宽松抽取后参考吻合 {ratio(sum(r["recoverable_correct"] for r in sel),n)}'
        else:
            valid=[r['iou'] for r in sel if r['iou'] is not None]
            extra=f'mean IoU（不可解析=0）{mean(r["iou"] or 0 for r in sel):.3f}；可解析 {len(valid)}/{n}'
            if valid: extra+=f'，可解析均值 {mean(valid):.3f}'
        text.append(f'| {task} | {n}/64 | {ratio(sum(r["correct"] for r in sel),n)} | {ratio(sum(r["compliant"] for r in sel),n)} | {extra} | {median(r["visual_tokens"] for r in sel):.0f} / {median(r["prefill_s"] for r in sel):.2f} / {median(r["prep_s"]+r["generate_s"] for r in sel):.2f} | {max(r["peak_rss_mib"] for r in sel):.0f} |')
    text+=['','### 代表性错误','','按预定规则从每种症状挑首两例。图表的查读/计数题与算术题只按题型区分：若没有独立读出中间量，不把错误直接归因为视觉识别或语言推理。定位叠图中绿色为真值、红色为预测。','',
           '| 类型 | 样本 / 输入 | 输出 | 参考、判读 |','|---|---|---|---|']
    counts=Counter()
    for r in image:
        label=r['diagnosis']
        if label=='pass': continue
        key=r['task']+' '+label; counts[key]+=1
        if counts[key]>2: continue
        if r['task']=='chart': extra=f'标签 {literal(r["labels"])}；抽取恢复正确={r["recoverable_correct"]}'
        else: extra=f'IoU {fmt(r["iou"])}；gt 框 {literal(r["target_box"])}'
        if r['cap_hit']: extra+='；命中生成上限'
        name=evidence(r,d)
        text.append(f'| {label} | [{r["id"]}](<{name}>) {literal(r.get("question",r.get("expression")))} | `{literal(r["output"])}` | {extra} |')
    text+=['', '错误计数：'+(literal(dict(counts)) if counts else '无或未运行。'),'',
           '原始记录：[视频](<video.jsonl>) · [语言 LoRA](<lora.jsonl>) · [Merger](<merger.jsonl>) · [图像逐题](<images.jsonl>) · [冻结清单](<manifest.json>)（未执行的环节对应文件可能不存在）。']
    (d/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf8')


if __name__=='__main__': main()
