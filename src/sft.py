"""Optional SFT warm start on supplied training rows, using formatted working or accepted rollouts.

Input: jsonl files from rft_sample.py. For each training question we keep up to k distinct
completions that the provided training answer marks correct (shortest first). Questions with
no correct sample are skipped. --show_scale expands the existing tens line.
Loss: next-token cross-entropy on completion tokens + <|im_end|> only (prompt masked).
"""
import argparse, json, math, os, random, re, time
from common import load_rows, load_model, render, generate, score, save_jsonl, parse_answer
from lora_util import add_lora
from curriculum import load_samples, scale_trace

ap = argparse.ArgumentParser()
source = ap.add_mutually_exclusive_group(required=True)
source.add_argument('--working', help='train-only response formatting method')
ap.add_argument('--product_weight', type=int, default=1)
source.add_argument('--samples', help='comma-separated rft jsonl files')
ap.add_argument('--k', type=int, default=2)
ap.add_argument('--prompt', default='final', help='prompt template used for training and evaluation')
ap.add_argument('--require_split', type=int, default=1, help='2-digit x 2-digit targets must use the tens/ones split')
ap.add_argument('--show_scale', action='store_true', help='expand the tens product into digit and scale steps')
ap.add_argument('--reserve', action='store_true', help='exclude a fixed internal review set from optimization')
ap.add_argument('--compact', action='store_true', help='remove spaces in working lines only')
ap.add_argument('--init_adapter', default=None, help='continue from an adapter instead of a fresh LoRA')
ap.add_argument('--targets', default='q_proj,v_proj,o_proj')
ap.add_argument('--rank', type=int, default=8)
ap.add_argument('--alpha', type=int, default=16)
ap.add_argument('--epochs', type=int, default=2)
ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--micro', type=int, default=4)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default='out/sft')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

import torch
random.seed(a.seed); torch.manual_seed(a.seed)

# ---- pick targets: the model's own correct completions that also have a clean step format.
# These checks only SELECT among model outputs (text shape); they never compute or edit a value.
EQ = re.compile(r'-?\d+ [-+*] -?\d+ = (-?\d+)')            # one operation per line: a op b = c
SPLIT = re.compile(r'(\d+) \* \d+ = \1 \* \d0 \+ \1 \* \d')  # place-value split line: a * b = a * T0 + a * O
HARD_MULT = re.compile(r'\d+ \* \d[1-9] - \d+')


def clean(expr, comp):
    lines = [l.strip() for l in comp.strip().splitlines()]
    if len(lines) < 2 or not re.fullmatch(r'FINAL: -?\d+', lines[-1]):
        return False
    body = lines[:-1]
    if not all(EQ.fullmatch(l) or SPLIT.fullmatch(l) for l in body):
        return False
    last = EQ.fullmatch(body[-1])
    if not last or last.group(1) != lines[-1].split()[-1]:  # FINAL repeats the last line's result
        return False
    if a.require_split and HARD_MULT.fullmatch(expr) and not any(SPLIT.fullmatch(l) for l in body):
        return False
    return True


train = load_rows('train.csv')
fit = train
if a.reserve:
    from reserve import split_train
    fit, _ = split_train(train)
allowed = {r['id'] for r in fit}
by_id = {}
if a.working:
    from train_working import worked
    for r in fit:
        by_id[r['id']] = {**r, 'good': {worked(r, a.working)}}
for path in (a.samples.split(',') if a.samples else []):
    for r in load_samples(train, path).values():
        if r['id'] not in allowed:
            continue
        d = by_id.setdefault(r['id'], {'expression': r['expression'], 'answer': r['answer'], 'difficulty': r['difficulty'], 'good': set()})
        for c, ok in zip(r['completions'], r['correct']):
            if not ok or not clean(r['expression'], c):
                continue
            target = scale_trace(r['expression'], c.strip()) if a.show_scale else c.strip()
            if target and a.compact:
                work, final = target.rsplit('\n', 1)
                target = work.replace(' ', '') + '\n' + final
            if target and parse_answer(target) == r['answer']:
                d['good'].add(target)
examples = []
for qid, d in by_id.items():
    for c in sorted(d['good'], key=lambda s: (len(s), s))[:a.k]:
        from curriculum import product
        examples.extend([(d['expression'], c)] * (a.product_weight if product(d) else 1))
with open(f'{a.out}/fit_ids.json', 'w') as f:
    json.dump([k for k,d in by_id.items() if d['good']], f)
covered = {}
for d in by_id.values():
    covered.setdefault(d['difficulty'], [0, 0]); covered[d['difficulty']][0] += bool(d['good']); covered[d['difficulty']][1] += 1
print(f'{len(examples)} SFT examples; questions covered per difficulty: {covered}', flush=True)
if not examples:
    raise ValueError('No accepted training examples')
if a.reserve:
    assert all(q in {r['expression'] for r in fit} for q, _ in examples)

model, tok = load_model()
model, n_train = add_lora(model, a.targets, a.rank, a.alpha, a.init_adapter)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
eos = tok.convert_tokens_to_ids('<|im_end|>')
data = []
for expr, comp in examples:
    p = tok(render(tok, a.prompt, expr), add_special_tokens=False)['input_ids']
    c = tok(comp, add_special_tokens=False)['input_ids'] + [eos]
    if len(c) <= 128:
        data.append((p + c, [-100] * len(p) + c))

if a.working:
    assert len(examples) == len(data), 'Completion exceeds 128 tokens'
fp16 = torch.cuda.get_device_capability()[0] < 8
dtype = torch.float16 if fp16 else torch.bfloat16
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
steps = a.epochs * math.ceil(len(data) / a.bs)
warm = max(1, steps // 20)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
scaler = torch.amp.GradScaler('cuda', enabled=fp16)
model.train(); torch.cuda.reset_peak_memory_stats(); t0 = time.time(); step = 0; log = []
for ep in range(a.epochs):
    random.shuffle(data)
    for i in range(0, len(data), a.bs):
        batch, tot = data[i:i + a.bs], 0.0
        for j in range(0, len(batch), a.micro):  # micro-batches keep the 152k-vocab logits in memory on a T4
            mb = batch[j:j + a.micro]; L = max(len(x) for x, _ in mb)
            ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x, _ in mb], device='cuda')
            lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in mb], device='cuda')
            att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in mb], device='cuda')
            # Avoid the 152k-vocabulary projection at masked prompt positions.
            # Keep one predecessor token for the first supervised prediction.
            keep = L - min(y.count(-100) for _, y in mb) + 1
            with torch.autocast('cuda', dtype=dtype):
                logits = model(input_ids=ids, attention_mask=att, use_cache=False,
                               logits_to_keep=keep).logits
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)), lab[:, 1-keep:].reshape(-1),
                    ignore_index=-100) * len(mb) / len(batch)
                del logits
            scaler.scale(loss).backward(); tot += loss.item()
        loss = torch.tensor(tot)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
        log.append((step, loss.item()))
        if step % 20 == 0:
            print(f'epoch {ep + 1} step {step}/{steps} loss {sum(l for _, l in log[-20:]) / 20:.4f}', flush=True)
train_s = time.time() - t0
model.save_pretrained(f'{a.out}/adapter')

# ---- greedy validation accuracy of the SFT-only model (reported separately, as the rules ask)
model.gradient_checkpointing_disable()
model.eval()
rows = load_rows('validation.csv')
outs = generate(model, tok, [render(tok, a.prompt, r['expression']) for r in rows], max_new_tokens=128, bs=50)
res, preds, ok = score(rows, outs)
stats = dict(vars(a), trainable_parameters=n_train, sft_examples=len(data), steps=steps, train_seconds=train_s,
             peak_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30, gpu=torch.cuda.get_device_name(),
             validation=res, loss_log=log)
json.dump(stats, open(f'{a.out}/stats.json', 'w'), indent=1)
save_jsonl(f'{a.out}/validation_traces.jsonl', [{'id': r['id'], 'expression': r['expression'], 'answer': int(r['answer']),
                                                  'pred': p, 'ok': k, 'completion': o} for r, p, k, o in zip(rows, preds, ok, outs)])
print('SFT validation', json.dumps(res), flush=True)
