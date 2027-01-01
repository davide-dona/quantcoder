from quantcoder import tables

# How a response did on its tests: `passed`, or why it failed.
OUTCOMES = (
    "passed",
    "output_limit",
    "no_code",
    "syntax_error",
    "wrong_answer",
    "runtime_error",
    "time_limit",
)


class ResponseGrades(tables.Table):
    """The grade of every response of one run, one row per problem and response."""

    FILE_NAME = "response_grades.jsonl"
    COLUMNS = {
        "question_id": "string",
        "response_index": "int64",
        "outcome": "string",  # one of `OUTCOMES`, or null when the test runner itself failed
        "passed": "bool",
    }
