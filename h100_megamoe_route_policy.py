"""GLM5/H100 MegaMoE route policy.

This module is policy only.

It does not import :mod:`deep_ep`, does not launch kernels, and does not decide
performance from profiled traces.  The intent is to keep a reusable, host-side
route decision that can steer benchmark harnesses and serving glue:

- small / medium GLM5 shapes stay on fused Mega routes
- large-M GLM5 shapes fall back to DeepEP
- explicit overrides remain available for replaying experiments
- large_m_grouped_epw16 remains available as the structural fused large-M candidate

The current default reflects the latest local evidence:

- 128 tokens/rank -> small-M no-auto candidate
- 256 / 512 / 1024 -> current_auto
- 2048 / 4096 / 8192 -> DeepEP fallback
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Optional

GLM5_HIDDEN = 6144
GLM5_INTERMEDIATE_HIDDEN = 2048
GLM5_NUM_EXPERTS = 256
GLM5_NUM_LOCAL_EXPERTS = 32
GLM5_TOPK = 8
GLM5_EP = 8
GLM5_LARGE_M_THRESHOLD = 2048


@dataclass(frozen=True)
class MegaMoeRouteDecision:
    """Host-visible route decision for GLM5/H100 MegaMoE."""

    route: str
    mega_route: Optional[str]
    expected_tokens_per_expert: float
    bucket: str
    reason: str

    @property
    def uses_deepep(self) -> bool:
        return self.route in {"deepep", "deep_ep"}


def expected_tokens_per_expert(
    tokens_per_rank: int,
    *,
    ep_size: int,
    topk: int,
    num_experts: int,
) -> float:
    return float(tokens_per_rank) * float(ep_size) * float(topk) / float(num_experts)


def bucket_expected_tokens_per_expert(value: float) -> str:
    if value <= 64:
        return "small-M"
    if value <= 128:
        return "medium-M"
    if value <= 256:
        return "transition-M"
    return "large-M"


def is_glm5_fp8_shape(
    *,
    hidden: int,
    intermediate_hidden: int,
    num_experts: int,
    num_local_experts: int,
    topk: int,
) -> bool:
    return (
        hidden == GLM5_HIDDEN
        and intermediate_hidden == GLM5_INTERMEDIATE_HIDDEN
        and num_experts == GLM5_NUM_EXPERTS
        and num_local_experts == GLM5_NUM_LOCAL_EXPERTS
        and topk == GLM5_TOPK
    )


def select_h100_glm5_route(
    *,
    tokens_per_rank: int,
    hidden: int = GLM5_HIDDEN,
    intermediate_hidden: int = GLM5_INTERMEDIATE_HIDDEN,
    num_experts: int = GLM5_NUM_EXPERTS,
    num_local_experts: int = GLM5_NUM_LOCAL_EXPERTS,
    topk: int = GLM5_TOPK,
    ep_size: int = GLM5_EP,
    allow_deepep: bool = True,
    override: Optional[str] = None,
) -> MegaMoeRouteDecision:
    """Return the current opt-in GLM5/H100 route decision.

    The route names intentionally stay small:

    - ``small_m_no_auto``: the retained small-M fused candidate
    - ``current_auto``: the current fused split-L1/L2 default
    - ``deepep``: host-level DeepEP + grouped GEMM fallback
    - ``large_m_grouped_epw16``: explicit structural large-M fused candidate
    - ``large_m_grouped`` / ``large_m_grouped_dense``: replay routes for the
      all-local-expert large-M probes

    Explicit overrides are still accepted so benchmark runners can replay the
    rejected candidates without changing the default policy.
    """

    override = override if override is not None else os.environ.get("DG_SM90_MOE_HOST_ROUTE")
    value = expected_tokens_per_expert(
        tokens_per_rank,
        ep_size=ep_size,
        topk=topk,
        num_experts=num_experts,
    )
    bucket = bucket_expected_tokens_per_expert(value)

    is_large_glm5 = (
        tokens_per_rank >= GLM5_LARGE_M_THRESHOLD
        and is_glm5_fp8_shape(
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            topk=topk,
        )
    )

    if override and override not in ("auto", ""):
        if override in ("deepep", "deep_ep"):
            if allow_deepep:
                return MegaMoeRouteDecision(
                    route="deepep",
                    mega_route=None,
                    expected_tokens_per_expert=value,
                    bucket=bucket,
                    reason="explicit DG_SM90_MOE_HOST_ROUTE override",
                )
            if is_large_glm5:
                return MegaMoeRouteDecision(
                    route="large_m_grouped_epw16",
                    mega_route="large_m_grouped_epw16",
                    expected_tokens_per_expert=value,
                    bucket=bucket,
                    reason="explicit DeepEP override ignored because allow_deepep=False; using structural large-M EPW16 candidate",
                )
            return MegaMoeRouteDecision(
                route="current_auto",
                mega_route="current_auto",
                expected_tokens_per_expert=value,
                bucket=bucket,
                reason="explicit DeepEP override ignored because allow_deepep=False",
            )

        mega_route = {
            "current_auto": "current_auto",
            "small_m_no_auto": "small_m_no_auto",
            "pr352_like_no_auto": "small_m_no_auto",
            "large_m_grouped": "large_m_grouped",
            "large_m_grouped_epw16": "large_m_grouped_epw16",
            "large_m_grouped_dense": "large_m_grouped_dense",
            "bn128": "bn128",
            "bm128_bn256": "bm128_bn256",
            "single_kernel": "single_kernel",
        }.get(override)
        if mega_route is None:
            raise ValueError(f"unknown DG_SM90_MOE_HOST_ROUTE={override!r}")
        return MegaMoeRouteDecision(
            route=override,
            mega_route=mega_route,
            expected_tokens_per_expert=value,
            bucket=bucket,
            reason="explicit DG_SM90_MOE_HOST_ROUTE override",
        )

    if not is_glm5_fp8_shape(
        hidden=hidden,
        intermediate_hidden=intermediate_hidden,
        num_experts=num_experts,
        num_local_experts=num_local_experts,
        topk=topk,
    ):
        return MegaMoeRouteDecision(
            route="current_auto",
            mega_route="current_auto",
            expected_tokens_per_expert=value,
            bucket=bucket,
            reason="non-GLM5 shape; no local winner map yet",
        )

    if tokens_per_rank <= 128:
        return MegaMoeRouteDecision(
            route="small_m_no_auto",
            mega_route="small_m_no_auto",
            expected_tokens_per_expert=value,
            bucket=bucket,
            reason="GLM5 route sweep: small-M no-auto candidate won at 128 tokens/rank",
        )

    if tokens_per_rank < GLM5_LARGE_M_THRESHOLD:
        return MegaMoeRouteDecision(
            route="current_auto",
            mega_route="current_auto",
            expected_tokens_per_expert=value,
            bucket=bucket,
            reason="GLM5 route sweep: current_auto won small/medium/transition buckets",
        )

    if allow_deepep:
        return MegaMoeRouteDecision(
            route="deepep",
            mega_route=None,
            expected_tokens_per_expert=value,
            bucket=bucket,
            reason="GLM5 route sweep: DeepEP won large-M buckets",
        )

    if is_large_glm5:
        return MegaMoeRouteDecision(
            route="large_m_grouped_epw16",
            mega_route="large_m_grouped_epw16",
            expected_tokens_per_expert=value,
            bucket=bucket,
            reason="GLM5 route sweep: structural large-M EPW16 candidate retained when DeepEP fallback is unavailable",
        )

    return MegaMoeRouteDecision(
        route="current_auto",
        mega_route="current_auto",
        expected_tokens_per_expert=value,
        bucket=bucket,
        reason="large-M DeepEP route unavailable; falling back to best fused Mega route",
    )
