"""Shared helpers: data loading, prompt templates, batched generation and scoring.

The answer parser comes unchanged from the starter kit (reward.py), so every
accuracy number here uses the same rule as the leaderboard script.
"""
import csv, glob, json, os, re
from reward import parse_answer, INVALID, messages as starter_messages
from place import TEMPLATES

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000


def data_path(name):
    """Find a CSV in the working dir, ./data, or any mounted Kaggle input."""
    for cand in [name, f'data/{name}'] + glob.glob(f'/kaggle/input/**/{name}', recursive=True):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(name)


def load_rows(name):
    with open(data_path(name), newline='') as f:
        return list(csv.DictReader(f))


def pattern(expr):
    """'66 * 78 - 26' -> 'NN * NN - NN' (the 6 question types in this dataset)."""
    return re.sub(r'\d+', lambda m: 'N' * len(m.group()), expr)


# ---------------------------------------------------------------- prompts
# Every prompt is a fixed template of the expression only (no id, no difficulty).
METHOD = ('Work step by step, one operation per line in the form a op b = c. '
          'Do multiplication before addition and subtraction. '
          'To multiply by a two-digit number, split it into tens and ones, '
          'multiply each part, then add the two results. '
          'End with a separate line FINAL: followed by the integer answer.')

SHOTS = ('Example: 36 + 7 * 8\n7 * 8 = 56\n36 + 56 = 92\nFINAL: 92\n\n'
         'Example: 47 * 36 - 25\n47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n'
         '1692 - 25 = 1667\nFINAL: 1667')

FINAL_RULES = ('Calculate the expression. Write one step per line as a op b = c, doing multiplication before '
               'addition and subtraction. For a two-digit times two-digit product, split the second number into '
               'tens and ones. End with a separate line FINAL: followed by the integer answer.')
# Worked examples use the expressions printed in the course handout (none is in train/validation/test).
FINAL_SHOTS = ('83 - 56\n83 - 56 = 27\nFINAL: 27\n\n'
               '36 + 7 * 8\n7 * 8 = 56\n36 + 56 = 92\nFINAL: 92\n\n'
               '(43 - 17) * 6\n43 - 17 = 26\n26 * 6 = 156\nFINAL: 156\n\n'
               '23 * 14 - 37\n23 * 14 = 23 * 10 + 23 * 4\n23 * 10 = 230\n23 * 4 = 92\n230 + 92 = 322\n322 - 37 = 285\nFINAL: 285')


def final_prompt(e):
    """The fixed inference template: rules + 4 worked examples + the expression. Nothing else."""
    return [{'role': 'user', 'content': f'{FINAL_RULES}\n\nExamples:\n{FINAL_SHOTS}\n\nNow: {e}'}]


def hint_prompt(e):
    """SAMPLING ONLY (never used for validation or test). Adds a place-value hint built from the
    question's own digits, e.g. '66 * 78 = 66 * 70 + 66 * 8'. It does no arithmetic; the model still
    computes every value, and only samples whose FINAL answer matches the training label are kept."""
    m = re.fullmatch(r'(\d+) \* (\d\d) - (\d+)', e)
    hint = ''
    if m and m.group(2)[1] != '0':
        a, b = m.group(1), m.group(2)
        hint = f'\nHint: start with {a} * {b} = {a} * {b[0]}0 + {a} * {b[1]}'
    m = re.fullmatch(r'(\d+) \+ (\d) \* (\d)', e)
    if m:
        hint = f'\nHint: start with {m.group(2)} * {m.group(3)}'
    msgs = final_prompt(e)
    msgs[0]['content'] += hint
    return msgs


SPLIT_SHOTS = ('83 - 56\n83 - 56 = 27\nFINAL: 27\n\n'
               '36 + 7 * 8\n7 * 8 = 56\n36 + 56 = 92\nFINAL: 92\n\n'
               '(43 - 17) * 6\n43 - 17 = 26\n26 * 6 = 156\nFINAL: 156\n\n'
               '23 * 14 - 37\n23 * 10 = 230\n23 * 4 = 92\n230 + 92 = 322\n322 - 37 = 285\nFINAL: 285\n\n'
               '58 * 47 - 19\n58 * 40 = 2320\n58 * 7 = 406\n2320 + 406 = 2726\n2726 - 19 = 2707\nFINAL: 2707')


def split_prompt(e):
    """Variant of the inference template with two worked tens/ones splits (handout examples + one more)."""
    return [{'role': 'user', 'content': f'{FINAL_RULES}\n\nExamples:\n{SPLIT_SHOTS}\n\nNow: {e}'}]


CHAT_RULES = ('You solve arithmetic expressions. Work step by step, one operation per line in the form a op b = c. '
              'Do multiplication before addition and subtraction. Never multiply two two-digit numbers in one line: '
              'split the second number into tens and ones, multiply by each part, then add the two results. '
              'End with a separate line FINAL: followed by the integer answer.')
# One worked example per question type, given as earlier chat turns. Three come from the course handout;
# none of the seven expressions appears in train, validation or test (checked with grep).
CHAT_TURNS = [('83 - 56', '83 - 56 = 27\nFINAL: 27'),
              ('47 * 36 - 25', '47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n1692 - 25 = 1667\nFINAL: 1667'),
              ('57 + 68', '57 + 68 = 125\nFINAL: 125'),
              ('36 + 7 * 8', '7 * 8 = 56\n36 + 56 = 92\nFINAL: 92'),
              ('38 * 9', '38 * 9 = 342\nFINAL: 342'),
              ('(43 - 17) * 6', '43 - 17 = 26\n26 * 6 = 156\nFINAL: 156'),
              ('58 * 47 - 19', '58 * 40 = 2320\n58 * 7 = 406\n2320 + 406 = 2726\n2726 - 19 = 2707\nFINAL: 2707')]


# Same turns, but two of the four subtractions need no borrow. In CHAT_TURNS every subtraction borrows,
# and the trained model then also "borrowed" on no-borrow subtractions (e.g. 2236 - 32 = 2104).
CHAT_TURNS_BAL = [('79 - 34', '79 - 34 = 45\nFINAL: 45'),
                  ('47 * 36 - 21', '47 * 30 = 1410\n47 * 6 = 282\n1410 + 282 = 1692\n1692 - 21 = 1671\nFINAL: 1671')] + CHAT_TURNS[2:]


def chat_prompt(e, rules=True, turns=CHAT_TURNS):
    """Few-shot as a conversation: system rules, 7 solved user/assistant turns, then the question."""
    msgs = [{'role': 'system', 'content': CHAT_RULES}] if rules else []
    for q, ans in turns:
        msgs += [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': ans}]
    return msgs + [{'role': 'user', 'content': e}]


PROMPTS = {
    **TEMPLATES,
    'chat': chat_prompt,
    'chat_bal': lambda e: chat_prompt(e, turns=CHAT_TURNS_BAL),
    'chat_ns': lambda e: chat_prompt(e, rules=False),
    'final': final_prompt,
    'split': split_prompt,
    'hint': hint_prompt,
    'starter': starter_messages,
    'steps': lambda e: [{'role': 'user', 'content': f'Calculate {e}.\n{METHOD}'}],
    'shots': lambda e: [{'role': 'user', 'content': f'Calculate the expression. {METHOD}\n\n{SHOTS}\n\nNow: {e}'}],
    'shots_sys': lambda e: [{'role': 'system', 'content': f'You solve arithmetic. {METHOD}\n\n{SHOTS}'},
                            {'role': 'user', 'content': e}],
}


def render(tok, prompt, expr):
    return tok.apply_chat_template(PROMPTS[prompt](expr), tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------- model
def device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'mps'  # mps: local checks on a Mac only


def load_model(adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8  # T4/V100: FP16, A100: BF16
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16 if bf16 else torch.float16, attn_implementation='sdpa').to(device())
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def generate(model, tok, texts, max_new_tokens=128, bs=64, sample=False, temperature=1.0, n=1,
             repetition_penalty=1.0):
    """Greedy (sample=False) or sampled completions; returns a flat list, n per input."""
    import torch
    outs = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, add_special_tokens=False, return_tensors='pt').to(device())
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, use_cache=True,
                  repetition_penalty=repetition_penalty, num_return_sequences=n)
        kw.update(dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if sample else
                  dict(do_sample=False, temperature=None, top_p=None, top_k=None))
        with torch.inference_mode():
            ids = model.generate(**enc, **kw)
        outs += tok.batch_decode(ids[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
    return outs


def score(rows, outs):
    """Accuracy overall, per difficulty and per question type, plus format rate."""
    preds = [parse_answer(o) for o in outs]
    ok = [p == int(r['answer']) for r, p in zip(rows, preds)]
    res = {'all': sum(ok) / len(ok), 'format': sum(p != INVALID for p in preds) / len(preds)}
    for key, f in (('difficulty', lambda r: r['difficulty']), ('pattern', lambda r: pattern(r['expression']))):
        groups = {}
        for r, k in zip(rows, ok):
            groups.setdefault(f(r), []).append(k)
        res[key] = {g: round(sum(v) / len(v), 4) for g, v in sorted(groups.items())}
    return res, preds, ok


def save_jsonl(path, records):
    with open(path, 'w') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')
