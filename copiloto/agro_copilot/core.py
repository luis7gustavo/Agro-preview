from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal
from uuid import UUID

from mcp import ClientSession
from mcp.shared.exceptions import McpError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

TOOLS = {
    "consultar_produtividade": "yield",
    "consultar_custo": "cost",
    "consultar_preco": "price",
}
Kind = Literal["yield", "cost", "price"]
UNITS = {"yield": "kg/ha", "cost": "BRL/ha", "price": "BRL/kg"}
Planner = Callable[[list[str], list[str]], Awaitable[str]]
LOG = logging.getLogger(__name__)


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    kind: Kind
    analysis_id: UUID
    value: float | None = Field(default=None, gt=0, le=1e9)
    unit: str
    source: str | None = None
    periods: list[str] = Field(default_factory=list)
    nature: str | None = None
    coverage: str | None = None
    scope: str | None = None
    issue: str | None = None
    demo: bool = False


class Report(BaseModel):
    status: Literal["estimated", "blocked"]
    conclusion: str
    analysis_id: UUID
    target_year: int
    scope: str | None
    demo: bool
    evidence: list[Evidence]
    issues: list[str]
    trace: list[str]
    planner_fallback: bool
    revenue_brl_ha: float | None = None
    margin_brl_ha: float | None = None


def period_years(periods: list[str]) -> set[int] | None:
    years: set[int] = set()
    for period in periods:
        for point in period.split("/"):
            if not re.fullmatch(r"(?:19|20)\d{2}(?:-(?:0[1-9]|1[0-2]))?", point):
                return None
            years.add(int(point[:4]))
    return years or None


def absent(
    kind: Kind, analysis_id: UUID, issue: str, *, demo: bool = False
) -> Evidence:
    return Evidence(
        kind=kind, analysis_id=analysis_id, unit=UNITS[kind], issue=issue, demo=demo
    )


async def analyze(
    session: ClientSession,
    analysis_id: UUID,
    year: int,
    *,
    planner: Planner | None = None,
) -> Report:
    await session.initialize()
    offered = {item.name for item in (await session.list_tools()).tools}
    remaining = list(TOOLS)
    evidence: list[Evidence] = []
    trace: list[str] = []
    fallback = False
    while remaining:
        tool = remaining[0]
        if planner and not fallback:
            try:
                candidate = await planner(list(remaining), [x.kind for x in evidence])
                if candidate not in remaining:
                    raise ValueError("ferramenta não autorizada ou repetida")
                tool = candidate
            except (ValueError, RuntimeError, TimeoutError):
                fallback = True
                LOG.warning("Planejador indisponível; ordem local aplicada")
        kind = TOOLS[tool]
        remaining.remove(tool)
        trace.append(tool)
        try:
            if tool not in offered:
                raise ValueError("ferramenta ausente")
            reply = await session.call_tool(tool, {"analysis_id": str(analysis_id)})
            if reply.isError:
                raise ValueError("erro na ferramenta")
            data = reply.structuredContent
            if data is None and len(reply.content) == 1:
                item = Evidence.model_validate_json(reply.content[0].text)
            else:
                item = Evidence.model_validate(data)
            if item.analysis_id != analysis_id or item.kind != kind:
                raise ValueError("resposta não corresponde à consulta")
        except (
            ValidationError,
            ValueError,
            AttributeError,
            TimeoutError,
            RuntimeError,
            McpError,
        ):
            item = absent(
                kind, analysis_id, "Falha ou resposta inválida da ferramenta MCP."
            )
        evidence.append(item)
        LOG.info("%s: %s", tool, "indisponível" if item.issue else "evidência recebida")

    issues: list[str] = []
    scopes = {item.scope for item in evidence}
    demo_modes = {item.demo for item in evidence}
    for item in evidence:
        label = {"yield": "Produtividade", "price": "Preço", "cost": "Custo"}[item.kind]
        if item.issue or item.value is None or not item.source:
            issues.append(f"{label}: {item.issue or 'valor ou fonte ausente.'}")
            continue
        if item.unit != UNITS[item.kind]:
            issues.append(f"{label}: unidade incompatível.")
        if period_years(item.periods) != {year}:
            issues.append(
                f"{label}: referência não confirmada para {year} ({', '.join(item.periods) or 'sem período'})."
            )
    if len(scopes) != 1 or None in scopes or len(demo_modes) != 1:
        issues.append(
            "As evidências não confirmam o mesmo município, cultura e sistema."
        )
    report = Report(
        status="blocked" if issues else "estimated",
        conclusion=(
            "Não há evidências compatíveis para estimar a margem."
            if issues
            else "Há evidências compatíveis para estimar a margem por hectare."
        ),
        analysis_id=analysis_id,
        target_year=year,
        scope=next(iter(scopes)) if len(scopes) == 1 else None,
        demo=True in demo_modes,
        evidence=evidence,
        issues=issues,
        trace=trace,
        planner_fallback=fallback,
    )
    if not issues:
        values = {item.kind: Decimal(str(item.value)) for item in evidence}
        gross = values["yield"] * values["price"]

        def round_money(n: Decimal) -> float:
            return float(n.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

        report.revenue_brl_ha = round_money(gross)
        report.margin_brl_ha = round_money(gross - values["cost"])
    return report
