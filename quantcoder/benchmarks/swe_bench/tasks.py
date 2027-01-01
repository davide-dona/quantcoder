import dataclasses


@dataclasses.dataclass
class TaskSet:
    """The SWE-bench dataset that both the agent and the harness load the tasks from."""

    hf_id: str
    split: str
