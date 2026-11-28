# Runtime architecture

OS1 has three kinds of state. A checkpoint stores neural weights and the ordered character vocabulary. SQLite stores remembered values, observations and encounters. A training run writes a new candidate checkpoint. The package itself contains only code and two reproducible, untrained fixtures.

## Module boundaries

| Module | Responsibility |
| --- | --- |
| `os1.model` | `GPT`, `Block` and configurable dimensions with original defaults |
| `os1.checkpoints` | Strict CPU loading, packaged fixture access and atomic candidate publication |
| `os1.inference` | `Lint.generate` and `Lint.ask` implement greedy decoding and tool routing |
| `os1.memory` | `MemoryBank`, legacy prompt formats, name extraction and transactional SQLite access |
| `os1.habitat` | `Habitat.observe`, `Habitat.ask` and evidence-gated `Habitat.dream_plan` |
| `os1.training` | Bounded, streaming next-character updates from an explicit parent or synthetic seed |
| `os1.paths` | State-directory precedence and writable-path checks |
| `os1.cli`, `os1.demo` | Explicit user entry points and the disposable end-to-end example |

Importing modules defines APIs. Work starts when a caller constructs a runtime or invokes a command. Memory operations, planning and CLI help use the standard library. Neural commands import PyTorch on demand and cap CPU intra-op threads at four, honoring smaller existing limits. For example, set `OMP_NUM_THREADS=1` before starting a process to use one.

## Neural compatibility

The original model uses a context of 96 characters, width 320, five heads and four pre-normalized Transformer blocks. Each block has bias-free QKV and attention projections, causal scaled dot-product attention, and a 4× feed-forward expansion with GELU. The final LayerNorm feeds a bias-free projection tied to the character embedding. The package preserves layer order, initialization, tensor names and the weight tie. The optional dimensions let the bundled fixtures use the same implementation at a much smaller width.

| Checkpoint field | Meaning |
| --- | --- |
| `chars` | A nonempty ordered string, list or tuple of distinct single characters |
| `model` | PyTorch state dictionary for the model |
| `os1_model_config` | Optional mapping of `context`, `width`, `heads` and `layers`. Absent in nursery checkpoints. Omission selects the original dimensions. |

Loading uses `map_location="cpu"`, `weights_only=True` and strict state-dictionary matching. Other legacy metadata is ignored. The regression suite compares synthetic logits against values recorded from the original model. New checkpoints with nursery dimensions are compatible with the original loader. Smaller demo models require the packaged loader.

## One encounter

1. `Lint.ask` formats the question as `Q: <question>\nA: `. Greedy decoding looks at the last context window and emits up to 20 characters, stopping at a period or newline.
2. The model's exact decision `Search` and a question containing `<name>'s box` trigger a lookup. The newest matching memory is selected by row ID. Other decisions return directly.
3. The runtime prepends `Memory: <value>.\n` and asks the same model to decode again. A missing value uses the literal `missing`. The result includes `question`, `decision`, `retrieved` and `answer`.
4. `Habitat.ask` appends that successful result to the encounter journal. Direct `Lint.ask` leaves the journal alone.

## SQLite and planning

| Table | Write behavior | Read behavior |
| --- | --- | --- |
| `memories` | Append a lowercase name, lowercase ASCII value and SQLite timestamp | Latest ID wins for recall. History returns all rows ordered by ID. |
| `observations` | Normalize ASCII labels to lowercase. A uniqueness constraint deduplicates the subject/value/source triple. | Group by subject and value, with distinct source labels sorted for stable output. |
| `encounters` | Append each completed habitat question, decision, retrieved value and answer | Available locally for inspecting runtime behavior. |

The planner proposes a value when exactly one value has been observed for a subject and at least three distinct source labels agree. Competing values produce a conflict even if one has more supporting labels. Fewer than three labels defer the subject. A later contradiction removes an earlier candidate. The plan is a read-only view of observations. Source labels are user-supplied and independence is unverified.

## Training and resource use

`train` performs next-character cross-entropy updates with AdamW at a learning rate of 0.0003, batch size one, for the requested positive number of steps. Each window holds at most `context + 1` characters. Consecutive windows share their boundary character. Reading restarts at the beginning if the requested steps outlast the corpus. The corpus must be UTF-8 text, contain at least two characters and use the parent's vocabulary. Working memory scales with the model and context, independently of corpus length.

The parent stays in place. After all steps finish, the trainer serializes to a temporary file alongside the requested output, closes it, and publishes it with an atomic, no-replace hard link. A second writer receives a file-exists error. Use a local filesystem with hard-link support. The candidate contains weights and tokenizer metadata. Optimizer state and a training cursor are outside this format. Selecting a candidate for further use requires supplying its path explicitly.

## Synthetic fixtures

Both shipped checkpoints use 96 positions, width 16, two heads, one block and a made-up character vocabulary. Their construction uses only source constants and the pinned PyTorch version.

| Resource | Construction and purpose |
| --- | --- |
| `seeded-init.pt` | Seed 17 and the normal GPT initializer, with zero optimizer steps. Used for a bounded training smoke test. |
| `search-demo.pt` | Analytically assigned token and position embeddings with inactive Transformer sublayers. Its fixed synthetic probe emits `Search`, then `jade` at the evidence-prompt positions. The runtime genuinely calls the model twice and reads SQLite between calls. |

The fixed probe tests integration and cannot establish learned retrieval or generalization. Rebuild the fixtures in a fresh directory and compare both to the packaged bytes.

```sh
out=$(mktemp -d)
uv run --locked python tools/make_demo_checkpoints.py "$out"
cmp "$out/search-demo.pt" src/os1/fixtures/search-demo.pt
cmp "$out/seeded-init.pt" src/os1/fixtures/seeded-init.pt
```

The test suite creates every database, training candidate and legacy-format test checkpoint locally in temporary directories. The old flat module names remain available in the checkout as compatibility entry points. Installed applications should import from `os1`.
