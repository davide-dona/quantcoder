import ast

OUTCOMES = ('passed', 'failed_tests', 'timeout', 'syntax_error', 'empty')


def classify_outcome(*, completion: str, base_status: str, plus_status: str) -> str:
    """Assign one of `OUTCOMES` to a generated completion and its test verdicts.

    A completion passes only if it passes both the base and the plus tests. The other
    outcomes say how it failed, judged on the raw completion: no code at all, code that
    does not parse, code that ran out of time, or code that ran and gave a wrong result
    or raised.
    """
    if base_status == plus_status == 'pass':
        return 'passed'
    code = completion.rstrip().removesuffix('```')
    if not code.strip():
        return 'empty'
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return 'syntax_error'
    if 'timeout' in (base_status, plus_status):
        return 'timeout'
    return 'failed_tests'
