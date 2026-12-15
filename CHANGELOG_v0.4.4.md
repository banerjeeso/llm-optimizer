### v0.4.4 — Bug fixes (reported by Vihaan Chowdhury, ComputeIQ)

- **Fixed:** batched requests (`OptimizedClient.queue()`) now get `cache_control` injected, so batch (50%) and prompt-cache discounts can stack.
- **Fixed:** Anthropic `usage.input_tokens` excludes cache reads; `_extract_usage` now returns total prompt tokens (input + cache read + cache write), which removes negative cost/savings on real responses.
- **Hardened:** `CostTracker.record()` clamps `cached_tokens` to `input_tokens`; `estimate_cost()`, `cache_savings()` and `summary()` can no longer return negative values.
- **Changed:** cache minimum is model-aware (Haiku 2,048 tokens vs 1,024), so short prefixes are no longer marked cacheable on Haiku, where the API ignores them.
- **Tests:** updated two Bedrock model-ID tests to the `global.` inference-profile IDs already in `pricing.json`; added 9 regression tests (`tests/test_v044_fixes.py`).
- **Added:** `OptimizedClient._cache_key_fn` hook so the enterprise package can substitute salted cache keys (default behaviour unchanged).
