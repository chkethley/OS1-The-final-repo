"""Greedy CPU inference and model-initiated memory lookup."""

import torch

from .checkpoints import limit_cpu_threads, load_checkpoint
from .memory import MemoryBank, evidence, key, prompt
from .paths import state_dir


class Lint:
    def __init__(self, checkpoint=None, database=None):
        limit_cpu_threads()
        path = state_dir() / "lint.pt" if checkpoint is None else checkpoint
        self.brain, self.chars = load_checkpoint(path)
        self.brain.eval()
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.bank = MemoryBank(database)

    @torch.inference_mode()
    def generate(self, p):
        if not p or any(c not in self.stoi for c in p):
            raise ValueError(
                "Expected a nonempty prompt containing only tokenizer characters"
            )
        context = self.brain.config.context
        seq = torch.tensor([[self.stoi[c] for c in p[-context:]]], dtype=torch.long)
        result = []
        for _ in range(20):
            logits = self.brain(seq)
            token = logits[:, -1, :].argmax(-1, keepdim=True)
            char = self.chars[token.item()]
            result.append(char)
            if char in ".\n":
                break
            seq = torch.cat((seq, token), dim=1)[:, -context:]
        return "".join(result).strip().rstrip(".")

    def ask(self, q):
        decision = self.generate(prompt(q))
        name = key(q)
        value = None
        answer = decision
        if decision == "Search" and name:
            value = self.bank.recall(name)
            answer = self.generate(evidence(q, value))
        return dict(question=q, decision=decision, retrieved=value, answer=answer)
