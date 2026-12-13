"""Greedy accuracy of a model (frozen base, or base + adapter) under one or more prompt templates.

Example: python eval_prompts.py --configs starter:1.1,shots:1.0 --out out/base_eval
Each config is <prompt name>:<repetition penalty>. 1.0 is plain greedy decoding;
1.1 reproduces the starter predict script, which inherits Qwen's generation_config.
"""
import argparse, json, os, time
from common import load_rows, load_model, render, generate, score, save_jsonl

ap = argparse.ArgumentParser()
ap.add_argument('--configs', default='starter:1.1,starter:1.0,steps:1.0,shots:1.0,shots_sys:1.0')
ap.add_argument('--split', default='validation.csv')
ap.add_argument('--adapter', default=None)
ap.add_argument('--max_new_tokens', type=int, default=128)
ap.add_argument('--out', default='out/eval')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

rows = load_rows(a.split)
model, tok = load_model(a.adapter)
summary = {}
for cfg in a.configs.split(','):
    prompt, rep = cfg.split(':')
    t0 = time.time()
    outs = generate(model, tok, [render(tok, prompt, r['expression']) for r in rows],
                    max_new_tokens=a.max_new_tokens, bs=50, repetition_penalty=float(rep))
    res, preds, ok = score(rows, outs)
    lens = [len(tok(o)['input_ids']) for o in outs]
    res.update(mean_tokens=sum(lens) / len(lens), at_limit=sum(n >= a.max_new_tokens for n in lens), seconds=time.time() - t0)
    summary[cfg] = res
    print(cfg, json.dumps(res), flush=True)
    save_jsonl(f'{a.out}/{prompt}_rep{rep}.jsonl',
               [{'id': r['id'], 'expression': r['expression'], 'answer': int(r['answer']), 'pred': p, 'ok': k, 'completion': o}
                for r, p, k, o in zip(rows, preds, ok, outs)])
json.dump(summary, open(f'{a.out}/summary.json', 'w'), indent=2)
