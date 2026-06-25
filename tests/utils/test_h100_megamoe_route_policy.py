from __future__ import annotations

import importlib.util
from math import isclose
from pathlib import Path


def _load_route_policy_module():
    repo_root = Path(__file__).resolve().parents[2]
    module_path = repo_root / "h100_megamoe_route_policy.py"
    spec = importlib.util.spec_from_file_location("h100_megamoe_route_policy", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_glm5_route_policy_default_ladder():
    policy = _load_route_policy_module()

    cases = [
        (128, "small_m_no_auto", "small-M", 32.0),
        (256, "current_auto", "small-M", 64.0),
        (512, "current_auto", "medium-M", 128.0),
        (1024, "current_auto", "transition-M", 256.0),
        (2048, "deepep", "large-M", 512.0),
        (4096, "deepep", "large-M", 1024.0),
        (8192, "deepep", "large-M", 2048.0),
    ]

    for tokens_per_rank, route, bucket, tokens_per_expert in cases:
        decision = policy.select_h100_glm5_route(tokens_per_rank=tokens_per_rank)
        assert decision.route == route
        assert decision.bucket == bucket
        assert isclose(decision.expected_tokens_per_expert, tokens_per_expert)


def test_glm5_route_policy_override_and_fallback():
    policy = _load_route_policy_module()

    decision = policy.select_h100_glm5_route(tokens_per_rank=8192, allow_deepep=False)
    assert decision.route == "large_m_grouped_epw16"
    assert decision.mega_route == "large_m_grouped_epw16"
    assert not decision.uses_deepep

    decision = policy.select_h100_glm5_route(tokens_per_rank=512, override="deepep")
    assert decision.route == "deepep"
    assert decision.uses_deepep

    decision = policy.select_h100_glm5_route(tokens_per_rank=512, override="deepep", allow_deepep=False)
    assert decision.route == "current_auto"
    assert decision.mega_route == "current_auto"

    decision = policy.select_h100_glm5_route(tokens_per_rank=4096, override="deepep", allow_deepep=False)
    assert decision.route == "large_m_grouped_epw16"
    assert decision.mega_route == "large_m_grouped_epw16"

    decision = policy.select_h100_glm5_route(tokens_per_rank=4096, override="large_m_grouped_dense")
    assert decision.route == "large_m_grouped_dense"
    assert decision.mega_route == "large_m_grouped_dense"


def test_non_glm5_shape_defaults_to_current_auto():
    policy = _load_route_policy_module()

    decision = policy.select_h100_glm5_route(
        tokens_per_rank=2048,
        hidden=8192,
    )
    assert decision.route == "current_auto"
    assert decision.mega_route == "current_auto"


if __name__ == "__main__":
    test_glm5_route_policy_default_ladder()
    test_glm5_route_policy_override_and_fallback()
    test_non_glm5_shape_defaults_to_current_auto()
    print("h100 mega route policy tests passed")
