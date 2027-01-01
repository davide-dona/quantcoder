from quantcoder import tables


class Responses(tables.Table):
    """Every response of one run, one row per problem and response, before it is graded."""

    FILE_NAME = "responses.jsonl"
    COLUMNS = {
        "question_id": "string",
        "response_index": "int64",  # which of the problem's responses, from 0
        "output": "string",
        "code": "string",
        "prompt_tokens": "int64",
        "completion_tokens": "int64",
        "finish_reason": "string",
    }
