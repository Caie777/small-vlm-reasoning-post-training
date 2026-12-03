# CPU multimodal foundations · 2026-12-03

Historical evidence, not rerun for this release. The independent repository includes the first-round official model smoke, second-round pipeline, and the aggregate evidence below, not the private original run directories.

## VLM-R1: interface and feasibility

- The complete Qwen3.5-0.8B VLM dispatch has 153 visual parameter tensors; the `AutoModelForCausalLM` text dispatch had zero. Image swaps changed recognition (astronaut vs. cats); an original/mirrored RefCOCO probe produced IoUs 0.902 / 0.746. One chart was unreadable without the image or at low resolution, correct at 90 visual tokens, and unchanged at 360 while prefill rose from 1.44 to 3.53 s. These are individual examples.
- Two visual-math probes (CLEVR-Math and Geometry3K via MathVista) ran out of generation budget without scorable final answers; this is not a capability upper bound. A historical text adapter compatibility comparison found 4 passes and 1 truncation in each of four five-case arms (official, CLC, SFT, GRPO); it provides no evidence of gain. Those custom-adapter arms, plus the separate two-image 4B llama.cpp smoke, remain local archival experiments, not public runnable entry points.

## VLM-R2: fixed baseline, video and cache probes

| Task | Strict | Additional evidence | Median visual tokens / prefill / end-to-end | Peak RSS |
|---|---:|---|---|---:|
| ChartQA (`default/test`) | 30/64 | 62/64 format compliant; relaxed extraction still 30/64 | 140 / 1.50 s / 1.98 s | 5508 MiB |
| RefCOCO (`default/testA` mirror, original COCO images) | 49/64 | 64/64 compliant; mean IoU 0.675 | 126 / 1.63 s / 3.60 s | 5511 MiB |

The 64 examples per task are deterministic first eligible rows, not random or the full split. Some RefCOCO expressions share images. Both tasks use CPU FP32, unedited Qwen3.5-0.8B, greedy decode, 448-pixel long edge rounded to the nearest 32 per axis, and 24/40 new-token caps respectively. Chart scoring requires compliance plus ≤5% relative numeric error (exact for zero) or normalized text match; RefCOCO uses a valid integer box in [0,1000] plus IoU ≥ 0.5. This is not the complete official evaluator. Error bins: 20 chart reading/counting, 12 chart arithmetic, 2 chart format, 15 spatial localization; chart categories do not establish causal attribution.

- **Video.** Two actual video files were decoded and sampled. The content control was 2/2; temporal ordering/repetition was 1/3. Real clips used 96 visual tokens. A position-only patch for Transformers 5.3.0 fixed synthetic `StopIteration` ([upstream PR #44474](https://github.com/huggingface/transformers/pull/44474)); corrected positions had shape `[3, 1, 39]`, input grid was unchanged and image-only positions were bitwise equal. Adjusting position grids must not change the grid passed to the visual encoder.
- **Training probes.** Language LoRA and visual Patch Merger were tested on the same held-out chart, one SGD step each. Full/cached assistant loss was 0.059611, with max logits/gradient differences 0/0 at recorded precision. Peaks: 5973 / 6788 MiB. Frozen vision permits caching its final features for language LoRA; Merger-only instead caches detached ViT output and reruns the trainable Merger. `no_grad` on the first frozen decoder layer broke Merger gradient flow in the minimal check. No adapters were exported; no cross-sample, cross-augmentation, or cross-version cache equivalence was demonstrated.
