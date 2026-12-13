"""Fixed demonstration questions and answers from page 1 of the project handout."""

_RULES = ('You solve arithmetic expressions. Work step by step, one operation per line in the form a op b = c. '
          'Do multiplication before addition and subtraction. For two-digit multiplication, '
          '{} End with a separate line FINAL: followed by the integer answer.')
_METHOD = {
    'place': 'split the second number into tens and ones, multiply each part, then add.',
    'scale': 'multiply by the tens digit, multiply that result by 10, then add the ones product.',
}
_EXAMPLES = (
    ('83 - 56', '83 - 56 = 27\nFINAL: 27'),
    ('47 + 38', '47 + 38 = 85\nFINAL: 85'),
    ('36 + 7 * 8', '7 * 8 = 56\n36 + 56 = 92\nFINAL: 92'),
    ('17 * 6', '17 * 6 = 102\nFINAL: 102'),
    ('(43 - 17) * 6', '43 - 17 = 26\n26 * 6 = 156\nFINAL: 156'),
)
_FIRST = {'place': '23 * 10 = 230', 'scale': '23 * 1 = 23\n23 * 10 = 230'}


def prompt(expr, name):
    turns = _EXAMPLES + (('23 * 14 - 37', _FIRST[name] +
                          '\n23 * 4 = 92\n230 + 92 = 322\n322 - 37 = 285\nFINAL: 285'),)
    msgs = [{'role': 'system', 'content': _RULES.format(_METHOD[name])}]
    for q, a in turns:
        msgs += [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': a}]
    return msgs + [{'role': 'user', 'content': expr}]


TEMPLATES = {name: (lambda expr, key=name: prompt(expr, key)) for name in _METHOD}


def short_scale(expr):
    # No solved examples in the context. Only the expression changes.
    return [{'role': 'system', 'content': _RULES.format(_METHOD['scale'])},
            {'role': 'user', 'content': expr}]


TEMPLATES['short_scale'] = short_scale


def compact_scale(expr):
    return [{'role': 'system', 'content':
             'Solve the expression. Write one equation per line without spaces. '
             'For a two-digit multiplier, multiply by the tens digit, then by 10. '
             'Add the ones product. End with a separate line FINAL: followed by the integer answer.'},
            {'role': 'user', 'content': expr}]


TEMPLATES['compact_scale'] = compact_scale


def working(expr):
    return [{'role': 'system', 'content': 'Solve the arithmetic expression. Write the equations step by step. '
             'For a two-digit multiplier, work with its tens and ones digits separately. '
             'End with a separate line FINAL: followed by the integer answer.'},
            {'role': 'user', 'content': expr}]


TEMPLATES['working'] = working
