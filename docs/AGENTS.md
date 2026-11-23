# docs

The research side of the project: what is asked, how it is tested, and what it builds on.

- `research_questions.md`: the questions in scope with their hypotheses.
- `future_works.md`: the questions the current sweep leaves for later.
- `experiment_design.md`: every choice of the sweep and the reason for it.
- `papers/README.md`: related work, with one line per paper on what it shows and how it relates.

Rules:

- `experiment_design.md` is the design that the configs and code follow. When a design choice changes, update it first.
- A new research question goes into `research_questions.md` with a hypothesis and the evidence that would answer it, before any code for it.
- State what a paper shows only after reading it or its abstract. Never cite from memory.
- The research documents describe the research, independent of the code: no file paths, config names, or stage names.
- Results do not belong here. The reporting stage produces them under `outputs/reporting/`.
