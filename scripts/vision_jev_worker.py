"""Persistent local Vision-Jev process. JSON lines in/out; diagnostics on stderr.

Run with the isolated MJZ_vision_jev interpreter, not the simulation interpreter.
Only predownloaded, pinned safetensors are used. No automatic model downloads.
"""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import time


def choice_token_prefixes(tokenizer, options):
    """Keep generation within the offered candidate IDs and the choice schema."""
    prefixes = {}
    longest = 0
    for option in options:
        response = json.dumps({'choice': option['id']}, separators=(',', ':'))
        tokens = tokenizer.encode(response, add_special_tokens=False)+[tokenizer.eos_token_id]
        longest = max(longest, len(tokens))
        for i, token in enumerate(tokens):
            prefixes.setdefault(tuple(tokens[:i]), set()).add(token)
    return {prefix: sorted(tokens) for prefix, tokens in prefixes.items()}, longest


class VisionJev:
    def __init__(self, source, weights, device):
        sys.path.insert(0, str(source))
        import torch
        from peft import PeftModel
        from safetensors.torch import load_file
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        from vision_jev.train.rlcd import DecisionHeads, FeatureExtractor, calibrated_probabilities

        torch.set_num_threads(2)
        self.torch, self.device = torch, device
        if device == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('Selected GPU is unavailable; no implicit device change')
            torch.cuda.set_per_process_memory_fraction(.45, 0)
        release = weights/'release/vision-jev-0.8b'
        config = json.loads((release/'rlcd_config.json').read_text())
        processor = AutoProcessor.from_pretrained(release, local_files_only=True, trust_remote_code=False)
        processor.tokenizer.padding_side = 'right'
        dtype = torch.bfloat16 if device == 'cuda' else torch.float32
        base = AutoModelForMultimodalLM.from_pretrained(weights/'base', local_files_only=True,
                                                       trust_remote_code=False, dtype=dtype)
        self.model = PeftModel.from_pretrained(base, release, local_files_only=True).to(device).eval()
        self.heads = DecisionHeads(int(base.config.text_config.hidden_size), int(config.get('head_width', 256)),
                                   int(config.get('head_attention_heads', 4))).to(device).eval()
        self.heads.load_state_dict(load_file(str(release/'decision_heads.safetensors'), device=device))
        self.temperatures = json.loads((release/'temperatures.json').read_text())
        self.extractor = FeatureExtractor(self.model, processor, config, torch.device(device))
        self.probabilities = calibrated_probabilities

    def direct_targets(self, sample):
        """Ask the same local model for numbers instead of a candidate ID."""
        processor = self.extractor.processor
        messages = [dict(role='user', content=[dict(type='image', image=sample['image']),
                                               dict(type='text', text=sample['prompt'])])]
        batch = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors='pt').to(self.device)
        start = time.monotonic()
        with self.torch.inference_mode():
            output = self.model.generate(**batch, max_new_tokens=72, do_sample=False)
        raw = processor.decode(output[0, batch['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        return dict(raw_output=raw, latency_s=time.monotonic()-start)

    def predict(self, sample, backend='heads'):
        if sample['task_type'] == 'direct_targets':
            return self.direct_targets(sample)
        if sample['task_type'] != 'choice' or not 2 <= len(sample['options']) <= 50:
            raise ValueError('Worker requires 2..50 explicit choice candidates')
        if not Path(sample['image']).is_file():
            raise ValueError('Missing local RGB snapshot')
        torch = self.torch
        started = time.monotonic()
        if backend == 'sft':
            from vision_jev.train.sft import conversation
            processor = self.extractor.processor
            batch = processor.apply_chat_template(
                conversation(sample, include_answer=False), tokenize=True, add_generation_prompt=True,
                enable_thinking=False, return_dict=True, return_tensors='pt',
                processor_kwargs={'images_kwargs': {'size': {'shortest_edge': 65536,
                    'longest_edge': self.extractor.budget.visual_budget([sample])*16*16*4}}}).to(self.device)
            length = batch['input_ids'].shape[1]
            prefixes, longest = choice_token_prefixes(processor.tokenizer, sample['options'])
            eos = processor.tokenizer.eos_token_id

            def allowed_tokens(_, sequence):
                return prefixes.get(tuple(sequence[length:].tolist()), [eos])

            with torch.inference_mode():
                output = self.model.generate(**batch, max_new_tokens=longest, do_sample=False,
                                             eos_token_id=eos, prefix_allowed_tokens_fn=allowed_tokens)
            raw = processor.decode(output[0, length:], skip_special_tokens=True).strip()
            parsed = json.loads(raw)
            if not isinstance(parsed, dict) or set(parsed) != {'choice'}:
                raise ValueError('SFT returned invalid choice fields')
            if parsed['choice'] not in {item['id'] for item in sample['options']}:
                raise ValueError('SFT selected an unavailable candidate')
            return dict(action=parsed['choice'], probabilities=None, confidence=None, source='sft',
                        raw_output=raw, latency_s=time.monotonic()-started,
                        peak_gpu_bytes=torch.cuda.max_memory_allocated() if self.device == 'cuda' else 0)
        with torch.inference_mode(), torch.autocast(device_type=self.device, dtype=torch.bfloat16,
                                                    enabled=self.device == 'cuda'):
            question, candidates, mask = self.extractor(sample)
            logits, _ = self.heads('choice', question, candidates, mask)
            values = self.probabilities('choice', logits, float(self.temperatures['choice'])).float().cpu()[0].tolist()
        scores = {item['id']: value for item, value in zip(sample['options'], values, strict=True)}
        return dict(action=max(scores, key=scores.get), probabilities=scores, source='heads',
                    latency_s=time.monotonic()-started,
                    peak_gpu_bytes=torch.cuda.max_memory_allocated() if self.device == 'cuda' else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--backend', choices=['heads', 'sft'], default='heads')
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        model = VisionJev(args.source.resolve(), args.weights.resolve(), args.device)
    print(json.dumps({'ready': True}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with redirect_stdout(sys.stderr):
                result = model.predict(request['sample'], args.backend)
            result['id'] = request['id']
        except Exception as exc:
            result = {'error': type(exc).__name__, 'message': str(exc)[:400]}
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
