# First RTX 3090 sweep, kept for the n-gram finding

These files come from the first sweep, which sent every prompt twice to the same llama-server. The model-draft and baseline rows here are fine. The `ngram-mod` rows are not a fair measurement.

llama-server keeps one n-gram table for the life of the process, shared by every request (`common/speculative.cpp`, `common_speculative_impl_ngram_mod`). On the second pass each prompt found its own first answer in that table, so it ran far faster than on the first:

| Target | Prompt | First pass tok/s | Second pass tok/s |
|---|---|---|---|
| Qwen2.5-7B Q4_K_M | edit_text | 277 | 1442 |
| Qwen2.5-7B Q4_K_M | edit_code | 213 | 1315 |
| Qwen2.5-32B Q4_K_M | list | 37 | 516 |
| Qwen3.8-27B Q4_K_M | code | 42 | 438 |

The second-pass speed is real (the server really did generate that fast), but it only happens when the model writes something it has already written. The sweep now restarts the server before every scored n-gram request. The fair n-gram numbers are in `../rtx3090/`.
