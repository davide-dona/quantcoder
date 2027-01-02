import dataclasses


@dataclasses.dataclass
class Decoding:
    """The sampling settings sent with every request, by their vLLM names."""

    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    repetition_penalty: float
