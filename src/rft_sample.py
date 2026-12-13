"""Rejection sampling on the TRAIN split: the model writes its own worked solutions.

For each training question we sample n completions and mark each one correct or not
against the provided training answer. Correct, well-formatted completions become the
SFT warm-start targets. No trace is written by code: only the model's own text is kept,
and only the provided training answers are used to filter it.
"""
import argparse, json, os, time
from common import load_rows, load_model, render, generate, save_jsonl, parse_answer, pattern

ap = argparse.ArgumentParser()
ap.add_argument('--prompt', default='shots')
ap.add_argument('--adapter', default=None)
ap.add_argument('--n', type=int, default=8)
ap.add_argument('--temperature', type=float, default=0.8)
ap.add_argument('--bs', type=int, default=32, help='questions per batch (x n sequences)')
ap.add_argument('--out', default='out/rft_samples.jsonl')
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)

import torch
torch.manual_seed(a.seed)
rows = load_rows('train.csv')
model, tok = load_model(a.adapter)
t0 = time.time()
outs = generate(model, tok, [render(tok, a.prompt, r['expression']) for r in rows],
                sample=True, temperature=a.temperature, n=a.n, bs=a.bs)
recs, stats = [], {}
for i, r in enumerate(rows):
    comps = outs[i * a.n:(i + 1) * a.n]
    ok = [parse_answer(c) == int(r['answer']) for c in comps]
    recs.append({'id': r['id'], 'expression': r['expression'], 'difficulty': r['difficulty'],
                 'answer': int(r['answer']), 'completions': comps, 'correct': ok})
    s = stats.setdefault(pattern(r['expression']), [0, 0, 0])
    s[0] += sum(ok); s[1] += len(ok); s[2] += any(ok)
save_jsonl(a.out, recs)
print(f'sampled {len(outs)} completions in {time.time() - t0:.0f}s')
for p, (c, n, anyc) in sorted(stats.items()):
    print(f'{p:16} pass@1 {c / n:.3f}  questions with >=1 correct {anyc}/{n // a.n}')
