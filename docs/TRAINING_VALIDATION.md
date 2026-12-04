# Distributed training validation

This document defines proposed acceptance criteria for a reusable distributed training engine. It is not a claim that a production trainer has passed them.

## Offline contracts

- A deterministic global permutation assigns each training window exactly once per pass. All ranks participate in every step, including uneven tails with masked dummy slots.
- When distributed gradient reduction averages across ranks, scale each local summed valid-token loss by world size divided by the global valid-target count. Reject a globally empty batch.
- Any rank reporting nonfinite gradients must cause all ranks to skip the update. Retry the same batch with bounded scale backoff; advance the cursor only after a successful update.
- Publish immutable checkpoint generations atomically. Verify schema, recipe, world size, integrity and a trusted minimum generation on restoration. Retain previous generations if publication fails.

## Integration gates

1. Compare actual distributed gradients with a single-process reference on uneven synthetic target counts, including zero-target ranks.
2. Force overflow on one rank; verify synchronized skip, unchanged model and optimizer state, matching scaler state and one successful retry.
3. Restore optimizer, scaler, cursor and RNG state and compare subsequent updates against an uninterrupted synthetic run.
4. Inject interrupted writes, corrupt payloads and incompatible metadata. Distinguish atomic visibility from filesystem durability and reject uncertain recovery states.
5. Validate actual GPU collectives, numerical stability, memory bounds and throughput before authorizing production training.

Use synthetic fixtures exclusively in this repository. Keep private research inputs, operational evidence, actual checkpoints and account-specific configuration outside Git. No automatic external compute submission.
