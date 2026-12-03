# Reproducing the CPU probes

The public code uses Python 3.12 on Linux/WSL and `/proc` resource accounting. Historic package versions are in [requirements-cpu.txt](requirements-cpu.txt). Install in a venv or point `VLM_PYTHON` at an existing compatible CPU environment. Third-party downloads are subject to their original terms. The release didn't rerun inference/training or download new assets.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -B -m unittest discover -s tests
```

## Model and minimal checks

Use the full [Qwen3.5-0.8B snapshot at `2fc06364715b967f1860aea9cf38778875588b17`](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17), not text-only or GGUF. Obtain it separately; set `VLM_SNAPSHOT` to its local directory or populate the standard Hugging Face cache (also configurable with `HF_HUB_CACHE`). The V2 loader is offline. When overriding `VLM_SNAPSHOT`, you are responsible for using the correct snapshot. Source data and environments can be reused by path without copying or linking either Git checkout. Keep run paths outside Git.

```bash
mkdir -p runs/synthetic
# No checkpoint tensors are loaded for this configuration/processor regression.
python -B multimodal_experiment_v2/video_probe.py runs/synthetic/rope.jsonl --regression-only
# Optional round-one-style single synthetic image generation; loads model weights.
python -c 'from PIL import Image; Image.new("RGB", (128,128), "red").save("runs/synthetic/red.png")'
python -B multimodal_feasibility/smoke.py --snapshot "$VLM_SNAPSHOT" \
    --samples runs/synthetic --cases multimodal_feasibility/synthetic_cases.json \
    --out runs/synthetic/image.jsonl
```

The first-round model dispatch/processor probe takes the snapshot as a positional argument (`python -B multimodal_feasibility/inspect_interfaces.py "$VLM_SNAPSHOT"`). Historical image cases used local copies from scikit-image, ChartQA, COCO, RefCOCO and MathVista. They are not redistributed. The supplied synthetic case is new validation input, not original evidence.

## Round two fixed data and video

`VLM_INPUTS` points at a private input directory (default `multimodal_experiment_v2/.inputs`). Prepare:

- `chart.json` and `ref.json`: Hugging Face dataset-server `first-rows` responses for [ChartQA default/test](https://datasets-server.huggingface.co/first-rows?dataset=HuggingFaceM4%2FChartQA&config=default&split=test) and [RefCOCO default/testA](https://datasets-server.huggingface.co/first-rows?dataset=lmms-lab-encoder%2FRefCOCO&config=default&split=testA). The latter contributes annotations only; the scoring image comes from the unmarked COCO original. The code takes the first 64 eligible, deduplicated rows in each task, excluding ChartQA rows 2/4 and RefCOCO image 580668. A [frozen seal](multimodal_experiment_v2/sample_plan_seal.json) contains only row IDs and hashes. Plan or media drift fails explicitly; signed ChartQA URLs expire and can be refreshed without changing rows. An existing private `sample_plan.json` is optional. The materializer needs `curl` (set `VLM_CURL` if needed); Hub offline flags do not prevent its explicit HTTP downloads.
- `demo.mp4` and `tennis.mp4`: [demo source](https://huggingface.co/datasets/raushan-testing-hf/videos-test/resolve/main/sample_demo_1.mp4) and [tennis source](https://huggingface.co/datasets/hf-internal-testing/fixtures_videos/resolve/main/tennis.mp4). The video entry point verifies both byte hashes before decoding. It uses a process-local compatibility patch only for Transformers 5.3.0; the upstream fix is in v5.4.0, so do not also apply this patch to later versions.
- `chart_4.jpg`: ChartQA first-rows row 4, the held-out visual training-probe input. Can set `VLM_PROBE_IMAGE` to an existing copy; the script verifies the original byte hash. This chart is not in the second-round evaluation.

```bash
mkdir -p runs
# Optional and compute-intensive: writes receipts only to a new run directory.
bash multimodal_experiment_v2/run.sh runs/new-v2
```

The guarded pipeline serializes data materialization, video, one LoRA step, one Merger step, and image scoring. Each stage records time/resources. Allow at least the historical process peak (~6.7 GiB) plus OS and guard headroom. Do not reuse a completed run directory; the image stage alone can resume from an intact manifest and JSONL prefix with identical SHA-verified inputs. Initial layouts remain private; a clone needs external assets but not the LLM repository. A different upstream response or unavailable fixture may prevent exact historical reruns.
