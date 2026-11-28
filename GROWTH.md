# Lint's growth journal

## Habitat 001
A tiny character-level transformer with 4,978,880 parameters. Context 96, width 320, four layers, five attention heads. Lineage: ShakespeareGPT, StincGPT-B, identity, question answering, abstention, memory retrieval, and offline consolidation.

The current checkpoint is Dream Cycle 001. Its SHA-256 is 19e122809dcddfaccbfc0f03b03cad7b05e0c8b99b3f63b8cb41f9659626a383.

The first dream experiment reported 7/8 consolidated tag facts, 6/6 ordinary control questions, 10/10 memory questions, and 4/4 abstentions on deferred tags. These were small, related synthetic tests.

Habitat 001 adds append-only observation records, source-label deduplication, encounter logging, and a read-only dream candidate planner. A unit test checked conflict detection, deduplication, restart persistence, and invalidation of a candidate on contradictory evidence. Three inference probes returned pearl, gold (via Search), and Lint. No weights changed.

Next: teach write requests, add held-out tests for memory routing, build a reusable candidate training loop with promotion gates, then compare generated rehearsal with curated replay.

The source labels are not authenticated or proven independent. The planner does not train or establish truth. Lint is a research model, not a demonstrated conscious system. No always-on processes or autonomous network access.
