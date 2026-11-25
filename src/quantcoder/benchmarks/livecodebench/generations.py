from quantcoder.parquet import ParquetTable


class Generations(ParquetTable):
    """The table of every sampled answer of one run, one row per problem and sample, with its grade."""

    FILE_NAME = 'generations.parquet'
    COLUMNS = {
        'question_id': 'string',
        'platform': 'string',
        'difficulty': 'string',
        'contest_date': 'datetime64[ns]',
        'sample_index': 'int64',
        'output': 'string',
        'code': 'string',
        'prompt_tokens': 'int64',
        'completion_tokens': 'int64',
        'finish_reason': 'string',
        'passed': 'bool',
        'failure_type': 'string',  # what `classify_failure` returns
    }
