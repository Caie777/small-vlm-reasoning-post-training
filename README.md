# Small VLM Reasoning & Post-Training

CPU-only image and video reasoning research with Qwen3.5-0.8B. The project studies visual perception, spatial and temporal reasoning, multimodal post-training, and the cost of processing visual tokens under a limited memory budget. Historical text-only research lives in [Qwen3.5 Mathematical Reasoning Efficiency](https://github.com/Caie777/qwen3.5-math-reasoning-efficiency); neither checkout is required by the other.

| Archived CPU experiment | Observed result |
|---|---|
| Round 1: image swaps, mirrored grounding, visual budget | Image replacements changed recognition; a mirrored grounding box followed its target. The two visual-math pilots did not yield a scorable final answer within budget. |
| Round 2: ChartQA / RefCOCO | 30/64 strict, and 49/64 strict with mean IoU 0.675, respectively. |
| Round 2: two short videos | 2/2 content controls, 1/3 order/repeated-frame controls. |
| Round 2: assistant-only CE + vision caching | A single sample and one SGD step each for language LoRA and visual Patch Merger; cached/full logits and gradients matched in this check. |

These are fixed local samples and diagnostics, not full benchmark scores or evidence of completed multimodal SFT/GRPO. RefCOCO counts expressions, not independent images. See the [research ledger](research/experiments.md), [vision architecture](research/architecture.md), and [reproduction guide](REPRODUCIBILITY.md). The Git repository does not redistribute model weights, adapters, checkpoints, third-party media or annotations, raw output, or dependency wheels.
