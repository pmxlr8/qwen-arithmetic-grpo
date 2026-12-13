"""Format working inside the response for each supplied *training* question.

The input expression and supervised FINAL always come from the original row.
No intermediate equation is a separate example. Never imported at inference.
"""
import re
from curriculum import PRODUCT
from reward import parse_answer

METHODS = ('early', 'comp', 'tail', 'low', 'direct', 'flip', 'units', 'flipunits')


def worked(row, method):
    if method not in METHODS or not row['id'].startswith('train_') or not row['answer'].isdigit():
        raise ValueError('Expect a supplied, labeled training record and a known method')
    expr, y = row['expression'], row['answer']
    m = PRODUCT.fullmatch(expr)
    if m:
        a, t, u, c = map(int, m.groups())
        if method in ('flip','flipunits'):
            a, t, u = 10*t+u, a//10, a%10
            method = 'early' if method == 'flip' else 'units'
        h, l = a*t, a*u
        high = [f'{a} * {t} = {h}', f'{h} * 10 = {h}0']
        units = f'{a} * {u} = {l}'
        if method == 'early':
            lines = high + [f'{h}0 - {c} = {10*h-c}', units, f'{10*h-c} + {l} = {y}']
        elif method == 'units':
            signed = '+' if l >= c else '-'
            lines = [units, f'{l} - {c} = {l-c}'] + high + [f'{h}0 {signed} {abs(l-c)} = {y}']
        elif method == 'direct':
            lines = high + [units, f'{h}0 + {l} = {10*h+l}', f'{10*h+l} - {c} = {y}']
        elif method == 'low':
            lines = [high[0], f'{h} - 10 = {h-10}', units, f'{l} + 100 = {l+100}',
                     f'{l+100} - {c} = {l+100-c}', f'{h-10}0 + {l+100-c} = {y}']
        else:
            r = l + (100-c)
            lines = [high[0], f'{h} - 10 = {h-10}', units, f'100 - {c} = {100-c}',
                     f'{l} + {100-c} = {r}']
            if method == 'comp':
                lines.append(f'{h-10}0 + {r} = {y}')
            elif method == 'tail':
                lines += [f'{r} = {r//10} * 10 + {r%10}', f'{h-10} + {r//10} = {y[:-1]}',
                          f'{y[:-1]} * 10 + {r%10} = {y}']
    elif m := re.fullmatch(r'(\d\d) \+ (\d) \* (\d)', expr):
        a,b,c = map(int,m.groups())
        lines = [f'{b} * {c} = {b*c}', f'{a} + {b*c} = {y}']
    elif m := re.fullmatch(r'\((\d\d) - (\d\d)\) \* (\d)', expr):
        a,b,c = map(int,m.groups())
        lines = [f'{a} - {b} = {a-b}', f'{a-b} * {c} = {y}']
    elif re.fullmatch(r'\d\d (?:[+-] \d\d|\* \d)', expr):
        lines = [f'{expr} = {y}']
    else:
        raise ValueError(row['id'])
    text = '\n'.join(lines + [f'FINAL: {y}'])
    assert parse_answer(text) == int(row['answer'])
    return text
