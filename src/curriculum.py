"""Training-only selection and formatting. No examples or predictions for inference."""
from collections import defaultdict
import json
import random
import re

from reward import parse_answer

PRODUCT = re.compile(r'(\d\d) \* (\d)(\d) - (\d\d)')


def product(row):
    return PRODUCT.fullmatch(row['expression']) is not None


def load_samples(rows, path):
    """Accept only a complete sample file from the supplied train split."""
    by_id = {r['id']: r for r in rows}
    if not by_id or any(not k.startswith('train_') for k in by_id):
        raise ValueError('Expected training data')
    samples = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            key = d['id']
            row = by_id[key]
            if (key in samples or row['expression'] != d['expression'] or
                    int(row['answer']) != d['answer'] or not d['completions']):
                raise ValueError(f'Inconsistent training record {key}')
            ok = [parse_answer(t) == int(row['answer']) for t in d['completions']]
            if ok != d['correct']:
                raise ValueError(f'Invalid reward flags for {key}')
            samples[key] = d
    if samples.keys() != by_id.keys():
        raise ValueError('Incomplete sample file')
    return samples


def focus_rows(rows, path, seed, *, eligible=None):
    """Keep all 300 long products and sampled failures. Rehearse the other five types."""
    samples = load_samples(rows, path)
    keep, rest = [], defaultdict(list)
    for r in rows:
        if eligible is not None and r['id'] not in eligible:
            continue
        failed = not all(samples[r['id']]['correct'])
        if product(r) or failed:
            keep.append(r)
            if failed and product(r):
                keep.append(r)  # these were frequently uncertain, but avoid exclusively training on them
        else:
            rest[re.sub(r'\d+', 'N', r['expression'])].append(r)
    rng = random.Random(seed)
    for key in sorted(rest):
        keep.extend(rng.sample(rest[key], min(24, len(rest[key]))))
    return keep


def scale_trace(expr, text):
    """Show the first product before the decimal shift in accepted model traces.

    This only reformats an existing train completion. The two trailing zeros on
    'a * b0 = c0' expose 'a * b = c' and 'c * 10 = c0'. No new question or
    answer label is created. Exclude incomplete splits and operand mismatches.
    """
    m = PRODUCT.fullmatch(expr)
    if not m:
        return text
    a, tens, ones, sub = m.groups()
    lines = text.splitlines()
    if len(lines) != (3 if ones == '0' else 5):
        return None
    first = re.fullmatch(rf'{a} \* {tens}0 = (\d+)0', lines[0])
    if not first:
        return None
    high = first.group(1)
    total = high + '0'
    if ones != '0':
        low = re.fullmatch(rf'{a} \* {ones} = (\d+)', lines[1])
        if not low:
            return None
        addition = re.fullmatch(rf'{total} \+ {low.group(1)} = (\d+)', lines[2])
        if not addition:
            return None
        total = addition.group(1)
    if not lines[-2].startswith(f'{total} - {sub} = '):
        return None
    lines[0] = f'{a} * {tens} = {high}\n{high} * 10 = {high}0'
    return '\n'.join(lines)
