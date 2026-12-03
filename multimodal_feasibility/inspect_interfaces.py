"""Inspect AutoModel dispatch and video inputs on meta weights; no video decoding."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

snapshot = Path(sys.argv[1])
config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
with patch.object(Qwen3_5ForCausalLM, 'from_pretrained', return_value=None) as loader:
    AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True)
    text_config = loader.call_args.kwargs['config']
with torch.device('meta'):
    text = Qwen3_5ForCausalLM(text_config)
    full = Qwen3_5ForConditionalGeneration(config)
for model in (text, full):
    print(type(model).__name__, type(model.config).__name__,
          'vision parameters:',sum(n.startswith('model.visual.') for n, _ in model.named_parameters()))
processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
prompt = processor.apply_chat_template([{'role':'user','content':[{'type':'video'},{'type':'text','text':'What changes?'}]}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
frames = torch.zeros((4, 3, 64, 64), dtype=torch.uint8)
metadata = [dict(total_num_frames=4, fps=2., frames_indices=[0, 1, 2, 3], duration=2)]
enc = processor(text=[prompt], videos=[frames], videos_kwargs=dict(do_sample_frames=False, do_resize=False,
                video_metadata=metadata), return_tensors='pt')
print('synthesized 4 frames (no decode):', {k:tuple(v.shape) for k,v in enc.items()}, 'grid', enc.video_grid_thw.tolist())
print('prompt:',processor.tokenizer.decode(enc.input_ids[0]))
try:
    print('position shapes', [v.shape for v in full.model.get_rope_index(input_ids=enc.input_ids,
          mm_token_type_ids=enc.mm_token_type_ids, video_grid_thw=enc.video_grid_thw, attention_mask=enc.attention_mask)])
except StopIteration:
    print('get_rope_index: StopIteration')
