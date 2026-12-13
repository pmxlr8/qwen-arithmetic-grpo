"""LoRA + GRPO with TRL, starting from the frozen base model or from an SFT warm-start adapter.

Every --eval_every optimizer steps we run greedy decoding on the validation set (model
selection only, never training) and keep the adapter with the best validation accuracy.
"""
import argparse, json, os, random, time
from common import PROMPTS, load_rows, load_model, render, generate, score
from curriculum import focus_rows, product
from reward import arithmetic_reward, parse_answer, INVALID
from lora_util import add_lora

ap = argparse.ArgumentParser()
ap.add_argument('--prompt', default='shots')
ap.add_argument('--init_adapter', default=None, help='SFT adapter to start from (default: fresh LoRA)')
ap.add_argument('--targets', default='q_proj,v_proj,o_proj')
ap.add_argument('--rank', type=int, default=8)
ap.add_argument('--alpha', type=int, default=16)
ap.add_argument('--steps', type=int, default=400)
ap.add_argument('--lr', type=float, default=2e-5)
ap.add_argument('--G', type=int, default=8, help='group size (completions per question)')
ap.add_argument('--bs', type=int, default=16, help='completions per micro-batch')
ap.add_argument('--ga', type=int, default=2, help='gradient accumulation steps')
ap.add_argument('--temperature', type=float, default=1.0)
ap.add_argument('--beta', type=float, default=0.0, help='KL penalty to the base model')
ap.add_argument('--loss_type', default='grpo', choices=['grpo', 'bnpo', 'dr_grpo'])
ap.add_argument('--scale_rewards', type=int, default=1)
ap.add_argument('--reward', default='starter', choices=['starter', 'binary'])
ap.add_argument('--max_completion', type=int, default=128)
ap.add_argument('--drop_solved', default=None, help='rft jsonl: drop questions whose samples were all correct')
ap.add_argument('--focus', help='train sample file for product curriculum with rehearsal')
ap.add_argument('--reserve', action='store_true', help='exclude a fixed internal review set from optimization')
ap.add_argument('--scheduler', default='constant_with_warmup', choices=['constant_with_warmup','cosine'])
ap.add_argument('--product_weight', type=int, default=1)
ap.add_argument('--require_update', action='store_true')
ap.add_argument('--hard_weight', type=int, default=1, help='repeat hard questions this many times')
ap.add_argument('--eval_every', type=int, default=25)
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--out', default='out/grpo')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

import torch
from datasets import Dataset
from transformers import TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer
set_seed(a.seed)


def binary_reward(completions, answer, **kw):
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    return [1.0 if parse_answer(t) == int(y) else 0.0 for t, y in zip(texts, answer)]


# ---- training questions (train split only), optional filtering and reweighting
rows = load_rows('train.csv')
all_rows = rows
eligible = None
if a.reserve:
    from reserve import split_train
    rows, reserved = split_train(all_rows)
    eligible = {r['id'] for r in rows}
probe = [r for r in rows if product(r)] if (a.focus or a.product_weight > 1) else []
if a.focus:
    if a.drop_solved or a.hard_weight != 1:
        ap.error('Use --focus by itself for curriculum selection')
    rows = focus_rows(all_rows, a.focus, a.seed, eligible=eligible)
if a.drop_solved:
    solved = {json.loads(l)['id'] for l in open(a.drop_solved) if all(json.loads(l)['correct'])}
    rows = [r for r in rows if r['id'] not in solved]
rows = rows + [r for r in rows if r['difficulty'] == 'hard'] * (a.hard_weight - 1)
rows += [r for r in rows if product(r)] * (a.product_weight - 1)
random.Random(a.seed).shuffle(rows)
if a.reserve:
    assert not {r['id'] for r in reserved}.intersection(r['id'] for r in rows)
    with open(f'{a.out}/fit_ids.json', 'w') as f:
        json.dump([r['id'] for r in rows], f)
print(f'{len(rows)} training prompts', {d: sum(r["difficulty"] == d for r in rows) for d in ("easy", "medium", "hard")}, flush=True)
ds = Dataset.from_list([{'prompt': PROMPTS[a.prompt](r['expression']), 'answer': int(r['answer'])} for r in rows])

model, tok = load_model()
model.train()
model, n_train = add_lora(model, a.targets, a.rank, a.alpha, a.init_adapter)
bf16 = torch.cuda.get_device_capability()[0] >= 8
val = load_rows('validation.csv')
val_texts = [render(tok, a.prompt, r['expression']) for r in val]
probe_texts = [render(tok, a.prompt, r['expression']) for r in probe]
if max(len(t) for t in tok(val_texts, add_special_tokens=False).input_ids) > 512:
    raise ValueError('Prompt would be truncated by GRPO')
evals, best = [], {'acc': -1}


class ValEval(TrainerCallback):
    def evaluate(self, model, step):
        model.eval()
        with torch.autocast('cuda', dtype=torch.bfloat16 if bf16 else torch.float16, enabled=not probe):
            outs = generate(model, tok, val_texts, max_new_tokens=128, bs=50)
            if probe:
                diagnostic = generate(model, tok, probe_texts, max_new_tokens=128, bs=50)
        model.train()
        res, _, _ = score(val, outs)
        res['step'] = step; evals.append(res)
        tie = 0
        if probe:
            tie = sum(score(probe, diagnostic)[2])
            res['train_product_correct'] = tie
            print(f'[train product] step {step}: {tie}/{len(probe)}', flush=True)
        if (step > 0 or not a.require_update) and (res['all'], tie) > (best['acc'], best.get('train_product_correct', 0)):
            best.update(acc=res['all'], step=step)
            if probe:
                best['train_product_correct'] = tie
            model.save_pretrained(f'{a.out}/best_adapter')
        print(f'[val] step {step}: {res["all"]:.4f} {res["difficulty"]} format {res["format"]:.3f}', flush=True)

    def on_train_begin(self, args, state, control, model=None, **kw):
        self.evaluate(model, 0)

    def on_step_end(self, args, state, control, model=None, **kw):
        if state.global_step % a.eval_every == 0 or state.global_step == a.steps:
            self.evaluate(model, state.global_step)


cfg = GRPOConfig(output_dir=a.out, max_steps=a.steps, per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.ga,
                 num_generations=a.G, max_prompt_length=512, max_completion_length=a.max_completion,
                 learning_rate=a.lr, lr_scheduler_type=a.scheduler, warmup_steps=10, max_grad_norm=1.0,
                 temperature=a.temperature, top_p=1.0, top_k=None, repetition_penalty=1.0,
                 beta=a.beta, loss_type=a.loss_type, scale_rewards=bool(a.scale_rewards), num_iterations=1,
                 fp16=not bf16, bf16=bf16, gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
                 use_vllm=False, logging_steps=5, save_strategy='no', report_to='none', remove_unused_columns=False, seed=a.seed)
trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok, train_dataset=ds,
                      reward_funcs=arithmetic_reward if a.reward == 'starter' else binary_reward, callbacks=[ValEval()])
torch.cuda.reset_peak_memory_stats(); t0 = time.time()
trainer.train()
secs = time.time() - t0
model.save_pretrained(f'{a.out}/final_adapter')
stats = dict(vars(a), trainable_parameters=n_train, train_seconds=secs, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
             gpu=torch.cuda.get_device_name(), best=best, evals=evals, log_history=trainer.state.log_history)
json.dump(stats, open(f'{a.out}/stats.json', 'w'), indent=1)
print('best', best, f'{secs / 60:.1f} min', flush=True)
