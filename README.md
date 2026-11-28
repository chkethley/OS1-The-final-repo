# OS1 / Lint

**An experimental habitat for a small language model that learns over time.**

Lint is a 4,978,880-parameter character Transformer descended from our Shakespeare and synthetic Stinc experiments. OS1 is the environment around it: a brain, memory bank, experience journal, and a bounded offline learning process.

## Nursery v0.1

- `model.py`: the checkpoint-compatible neural architecture.
- `chat.py`: greedy inference and model-initiated Search routing.
- `memory.py`: persistent SQLite key-value memory.
- `habitat.py`: encounter logging, evidence recording, and dream candidate selection.
- `test_habitat.py`: persistence, duplicate evidence, and contradiction tests.
- `experiments/habitat-001.json`: actual local inference and planning results.
- `GROWTH.md`: developmental milestones and limitations.

## Run

Use Python and PyTorch. Place the trusted Dream Cycle 001 checkpoint (`lint.pt`) and optionally its original `memory.sqlite` next to the source. These binaries are distributed separately; GitHub contains source only.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python habitat.py ask "What is your name?"
python chat.py remember Milo gold
python habitat.py ask "What color is Milo's box?"
python habitat.py observe fern jade dawn
python habitat.py observe fern jade noon
python habitat.py observe fern jade dusk
python habitat.py dream-plan
```

The planner proposes facts for future consolidation when at least three distinct source labels agree and no conflicting observation exists. It does not update weights. Different labels are not proof of independent evidence. The current retrieval protocol is restricted to box-color questions.

## Research principles

1. Preserve lineage; never silently overwrite a successful checkpoint.
2. Test retention and abstention before promoting any new brain.
3. Keep volatile or contradictory facts external.
4. Separate actual neural inference from scripted orchestration.
5. Keep private experiences and binary checkpoints out of public Git history.
6. No unattended execution; every experiment has a bounded, explicitly invoked runtime.

## Next milestone

Teach Lint to propose memory writes, then implement a reusable offline consolidation trainer that compares a candidate checkpoint with its parent and supports rollback.

This is a miniature continual-learning research project, not a claim of sentience or AGI. The first dream was a supervised experiment on synthetic observations. The new planner is deterministic Python.
