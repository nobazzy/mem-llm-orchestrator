from __future__ import annotations

import re
from pathlib import Path

from runtime.controller.degradation_detector import DegradationDetector, DegradationMetrics
from runtime.controller.lane_manager import LaneManager

README = Path(__file__).resolve().parents[2] / "README.md"


def _integration_snippet() -> str:
    text = README.read_text(encoding="utf-8")
    section = text.split("Programmatic Integration", 1)[1]
    match = re.search(r"```python\n(.*?)```", section, flags=re.S)
    assert match, "README integration section must contain a python snippet"
    return match.group(1)


def test_readme_integration_example_uses_real_api():
    snippet = _integration_snippet()
    # The example must not reference API that does not exist.
    assert "target_vram_gb" not in snippet
    assert "evaluate_headroom" not in snippet
    assert "patience=" not in snippet
    # Every LaneManager / DegradationDetector call in the snippet exists.
    for name in re.findall(r"lane_mgr\.(\w+)", snippet):
        assert hasattr(LaneManager, name), f"LaneManager.{name} does not exist"
    for name in re.findall(r"detector\.(\w+)", snippet):
        assert hasattr(DegradationDetector, name), f"DegradationDetector.{name} does not exist"
    compile(snippet, "README.md integration example", "exec")


def test_readme_integration_flow_runs():
    """The documented lane-switch flow works with the real classes."""
    lane_mgr = LaneManager()
    detector = DegradationDetector(required_bad_windows=4)
    current_lane = lane_mgr.get_lane("fast_seq256_zero0_gacc4")
    assert current_lane.batch_size == 8

    verdict = detector.update(
        DegradationMetrics(
            step=10,
            tokens_per_second=30000.0,
            steps_per_second=1.0,
            optimizer_ratio=0.2,
            gpu_utilization=0.9,
            loss=2.0,
            nan_or_inf=True,
        )
    )
    assert verdict["should_switch"] is True
    recovery = lane_mgr.next_recovery_lane(current_lane.name)
    assert recovery.name == "safe_seq256"
    assert lane_mgr.can_promote("safe_seq256", 20000.0, 0.3) is True
