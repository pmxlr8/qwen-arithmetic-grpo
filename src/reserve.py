"""Extra evaluation split for the adapter-placement comparison, drawn from TRAIN only."""
from collections import defaultdict
from random import Random

from common import pattern


def split_train(rows):
    if len(rows) != 1800 or not all(r['id'].startswith('train_') for r in rows):
        raise ValueError('Expected the 1800 supplied training questions')
    by_type = defaultdict(list)
    for r in rows:
        by_type[pattern(r['expression'])].append(r['id'])
    rng = Random(2513)
    ids = set()
    for name in sorted(by_type):
        ids.update(rng.sample(sorted(by_type[name]), 100 if name == 'NN * NN - NN' else 20))
    fit = [r for r in rows if r['id'] not in ids]
    probe = [r for r in rows if r['id'] in ids]
    if (len(fit),len(probe)) != (1600,200):
        raise ValueError('Unexpected data composition')
    return fit,probe
