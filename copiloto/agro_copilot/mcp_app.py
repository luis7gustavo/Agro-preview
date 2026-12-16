from __future__ import annotations

import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from uuid import UUID

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp import FastMCP
from pydantic import ValidationError

from .core import UNITS, Evidence, Kind, absent
from .demo import CASES, ID, snapshot

server = FastMCP("Agro Preview Copiloto")


def parse(kind: Kind, analysis_id: UUID, body: dict, *, demo: bool = False) -> Evidence:
    try:
        if (
            body["analysis_id"] != str(analysis_id)
            or body["production_system"] != "rainfed"
        ):
            raise ValueError(
                "A análise precisa corresponder ao ID solicitado e ao sistema de sequeiro."
            )
        location = body["location"]
        scope = f"{location['municipio']}/{location['uf']} ({location['codigo_ibge']}) · soja de sequeiro"
        rows = [
            row
            for row in body["recommendations"]
            if row.get("crop") == "soja" and row.get("eligible") is True
        ]
        if len(rows) != 1:
            raise ValueError("Não há uma recomendação elegível e inequívoca de soja.")
        data = rows[0][kind]
        if kind == "yield":
            value = data["p50"]
            year = data.get("target_year")
            periods = [str(year)] if type(year) is int else []
        elif kind == "cost":
            value = data["total_brl_ha"]
            periods = data.get("reference_periods") or [data["reference_period"]]
        else:
            if data["unit"] != UNITS[kind]:
                raise ValueError("Preço não está em BRL/kg.")
            value = data["p50"]
            periods = [data["reference_period"]]
        source = data.get("source")
        if (
            value is None
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
        ):
            raise ValueError("Valor numérico ausente ou inválido.")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Fonte faltante.")
        return Evidence(
            kind=kind,
            analysis_id=analysis_id,
            value=value,
            unit=UNITS[kind],
            periods=periods,
            source=source,
            nature=data.get("type"),
            coverage=data.get("coverage_level"),
            scope=scope,
            demo=demo,
        )
    except ValidationError:
        return absent(kind, analysis_id, "Dados fora do contrato esperado.", demo=demo)
    except ValueError as exc:
        return absent(kind, analysis_id, str(exc), demo=demo)
    except (KeyError, IndexError, TypeError, AttributeError):
        return absent(
            kind, analysis_id, "Campo ausente ou formato inesperado na API.", demo=demo
        )


@lru_cache(maxsize=1)
def load_snapshot(url: str, analysis_id: UUID) -> dict:
    with httpx.Client(timeout=5.0, follow_redirects=False, trust_env=False) as client:
        response = client.get(f"{url.rstrip('/')}/v1/recommendations/{analysis_id}")
        response.raise_for_status()
        return response.json()


def fetch(kind: Kind, analysis_id: UUID) -> Evidence:
    demo = os.getenv("AGRO_DEMO")
    if demo in CASES:
        if demo == "api-error" or analysis_id != ID:
            return absent(
                kind,
                analysis_id,
                "API indisponível no cenário de demonstração.",
                demo=True,
            )
        return parse(kind, analysis_id, snapshot(demo), demo=True)
    try:
        return parse(
            kind,
            analysis_id,
            load_snapshot(
                os.environ.get("AGRO_API_URL", "http://127.0.0.1:8000"), analysis_id
            ),
        )
    except httpx.HTTPStatusError as exc:
        return absent(
            kind, analysis_id, f"API retornou HTTP {exc.response.status_code}."
        )
    except (httpx.RequestError, ValueError):
        return absent(kind, analysis_id, "API indisponível ou resposta inválida.")


@server.tool()
def consultar_produtividade(analysis_id: UUID) -> Evidence:
    """Lê a produtividade central e seu ano-alvo de uma análise de soja existente."""
    return fetch("yield", analysis_id)


@server.tool()
def consultar_custo(analysis_id: UUID) -> Evidence:
    """Lê o custo total em reais por hectare, períodos e fonte registrados."""
    return fetch("cost", analysis_id)


@server.tool()
def consultar_preco(analysis_id: UUID) -> Evidence:
    """Lê o preço mediano em reais por kg, janela e abrangência da referência."""
    return fetch("price", analysis_id)


@asynccontextmanager
async def session_for(*, demo: str | None = None) -> AsyncIterator[ClientSession]:
    env = dict(os.environ)
    env.pop("OPENAI_API_KEY", None)
    env.pop("AGRO_DEMO", None)
    if demo:
        env["AGRO_DEMO"] = demo
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "agro_copilot.mcp_app"], env=env
    )
    async with (
        stdio_client(params) as (read, write),
        ClientSession(read, write) as session,
    ):
        yield session


if __name__ == "__main__":
    server.run(transport="stdio")
