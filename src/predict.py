"""Exact inference script used for the Kaggle submission.

One greedy completion per question (do_sample=False, repetition_penalty=1.0), at most 128 new
tokens, one fixed prompt template, and the unchanged starter parser (reward.parse_answer).
No arithmetic is done in Python: the answer is whatever the model writes after FINAL:.

python predict.py --adapter final_adapter --data test.csv --out submission.csv
python predict.py --adapter final_adapter --data validation.csv --out validation_predictions.csv
"""
import argparse, csv, json, os
from common import load_rows, load_model, render, generate, score, save_jsonl, parse_answer

ap = argparse.ArgumentParser()
ap.add_argument('--adapter', default=None, help='LoRA adapter dir (omit for the frozen base model)')
ap.add_argument('--prompt', default='shots')
ap.add_argument('--data', default='test.csv')
ap.add_argument('--out', default='submission.csv')
a = ap.parse_args()

rows = load_rows(a.data)
model, tok = load_model(a.adapter)
n_lora = sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n)
print(f'LoRA (trainable) parameters in adapter: {n_lora:,}')
outs = generate(model, tok, [render(tok, a.prompt, r['expression']) for r in rows], max_new_tokens=128, bs=50)
preds = [parse_answer(o) for o in outs]
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
with open(a.out, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['id', 'answer']); w.writerows([(r['id'], p) for r, p in zip(rows, preds)])
save_jsonl(os.path.splitext(a.out)[0] + '_traces.jsonl',
           [{'id': r['id'], 'expression': r['expression'], 'completion': o, 'pred': p} for r, o, p in zip(rows, outs, preds)])
if 'answer' in rows[0]:
    res, _, _ = score(rows, outs)
    print('validation accuracy overall:', f"{res['all']:.4f}")
    for d, v in res['difficulty'].items():
        print(f'  {d}: {v:.4f}')
    print('format rate:', res['format'])
print(f'wrote {len(preds)} predictions to {a.out}')
