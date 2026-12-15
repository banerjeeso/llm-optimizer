"""v0.4.5: no utcnow() deprecation warnings; timestamps keep their naive-UTC ISO format."""
import warnings
from datetime import datetime, timezone

from llm_optimizer import CostTracker, MODELS
from llm_optimizer.batcher import BatchRequest
from llm_optimizer.budget import BudgetGuard


def test_no_deprecation_warnings_from_timestamps(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        t = CostTracker()
        t.record(next(iter(MODELS)), 100, 10)
        BudgetGuard(monthly_budget=10.0, persist_path=str(tmp_path / "b.json"))
        BatchRequest(custom_id="a", model="m", messages=[])


def test_timestamp_format_unchanged_naive_iso():
    rec = CostTracker().record(next(iter(MODELS)), 10, 1)
    parsed = datetime.fromisoformat(rec.timestamp)
    assert parsed.tzinfo is None            # same naive-UTC shape as before, so saved files still load
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    assert abs((now - parsed).total_seconds()) < 5
