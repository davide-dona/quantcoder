# Towards Local Coding Agents: How Much Precision Does a Small Code LLM Really Need?

Open-source agent harnesses are freely available, so what keeps a coding agent off consumer hardware is the model. Quantization shrinks a model by storing each weight in fewer bits. This project measures how far that can go for small code LLMs before they stop writing correct code.

We quantize Qwen2.5-Coder-7B-Instruct, Qwen2.5-Coder-3B-Instruct, and Qwen2.5-Coder-1.5B-Instruct to 8, 4, 3, and 2 bits with three methods (RTN, GPTQ, AWQ) and compare each result with the unquantized model on HumanEval+ and MBPP+, and on how closely its next-token predictions match the original's.

- [Research questions](docs/research_questions.md)
- [Experiment design](docs/experiment_design.md)
- [Related papers](docs/papers/README.md)
