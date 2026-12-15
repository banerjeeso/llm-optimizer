"""Regression tests for v0.4.4: batch cache injection and negative-cost guards."""
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

from llm_optimizer import OptimizedClient, CostTracker, MODELS
from llm_optimizer.caching import CacheManager

LONG = "You are a meticulous support analyst. " * 400  # well over 2,048 tokens


def _batch_client():
    c = OptimizedClient(anthropic_client=MagicMock(), enable_batching=True, enable_caching=True)
    return c


def test_queue_injects_cache_control_on_long_system():
    c = _batch_client()
    c.queue("a", [{"role": "user", "content": "hi"}], system=LONG,
            model="claude-sonnet-4-5-20250929")
    req = c.batcher._queue[0]
    assert isinstance(req.system, list)
    assert req.system[-1].get("cache_control") == {"type": "ephemeral"}


def test_queue_skips_cache_control_on_short_system():
    c = _batch_client()
    c.queue("a", [{"role": "user", "content": "hi"}], system="Be brief.", model="claude-haiku-4-5-20251001")
    assert not any("cache_control" in b for b in c.batcher._queue[0].system)


def test_queue_respects_caching_disabled():
    c = OptimizedClient(anthropic_client=MagicMock(), enable_batching=True, enable_caching=False)
    c.queue("a", [{"role": "user", "content": "hi"}], system=LONG, model="claude-sonnet-4-5-20250929")
    s = c.batcher._queue[0].system
    assert isinstance(s, str) or not any("cache_control" in b for b in s)


def test_haiku_needs_longer_prefix_than_sonnet():
    mid = "word " * 1500  # ~1.5k tokens: cacheable on Sonnet, not on Haiku
    mgr = CacheManager(enabled=True)
    _, sonnet = mgr.prepare_anthropic_messages([], system=mid, model_id="claude-sonnet-4-5-20250929")
    _, haiku = mgr.prepare_anthropic_messages([], system=mid, model_id="claude-haiku-4-5-20251001")
    assert any("cache_control" in b for b in sonnet)
    assert not any("cache_control" in b for b in haiku)


def test_extract_usage_anthropic_adds_cache_reads_to_input():
    r = NS(usage=NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=2000,
                    cache_creation_input_tokens=0))
    assert OptimizedClient._extract_usage(r) == (2010, 5, 2000)


def test_extract_usage_openai_shape():
    r = NS(usage=NS(prompt_tokens=300, completion_tokens=7, prompt_tokens_details=NS(cached_tokens=100)))
    assert OptimizedClient._extract_usage(r) == (300, 7, 100)


def test_tracker_never_negative_when_cached_exceeds_input():
    t = CostTracker()
    key = next(iter(MODELS))
    rec = t.record(key, input_tokens=100, output_tokens=50, cached_tokens=5000)
    assert rec.cached_tokens == 100
    assert rec.cost_usd >= 0 and rec.cost_saved >= 0
    s = t.summary()
    assert s["total_cost_usd"] >= 0 and s["total_cost_saved_usd"] >= 0 and s["savings_pct"] >= 0


def test_model_estimate_cost_clamps():
    m = next(iter(MODELS.values()))
    assert m.estimate_cost(100, 0, 5000) >= 0
    assert m.cache_savings(-5) == 0


def test_explicit_cost_saved_is_kept():
    t = CostTracker()
    key = next(iter(MODELS))
    rec = t.record(key, 0, 0, request_type="output_cache_hit", cost_saved=0.42)
    assert rec.cost_saved == 0.42
