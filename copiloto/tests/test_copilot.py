import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agro_copilot.core import TOOLS, analyze
from agro_copilot.demo import ID, YEAR, snapshot
from agro_copilot.mcp_app import parse, session_for


@pytest.mark.parametrize(
    "case,status,margin",
    [
        ("aligned", "estimated", 1700.0),
        ("missing-price", "blocked", None),
        ("mismatch", "blocked", None),
        ("api-error", "blocked", None),
    ],
)
def test_mcp_end_to_end(case, status, margin):
    async def run():
        async with session_for(demo=case) as session:
            return await analyze(session, ID, YEAR)

    report = asyncio.run(run())
    assert report.status == status
    assert report.margin_brl_ha == margin
    assert len(report.trace) == 3
    assert report.demo
    if margin is not None:
        assert report.revenue_brl_ha == 5700
        assert all(item.source for item in report.evidence)
    else:
        assert report.revenue_brl_ha is None
        assert report.issues


def test_bad_unit_fails_closed():
    body = snapshot()
    body["recommendations"][0]["price"]["unit"] = "BRL/sc"

    result = parse("price", ID, body)
    assert result.value is None
    assert result.issue


def test_mixed_price_years_block():
    async def run():
        async with session_for(demo="mismatch") as session:
            return await analyze(session, ID, 2026)

    assert asyncio.run(run()).margin_brl_ha is None


def test_wrong_snapshot_id():
    body = snapshot()
    body["analysis_id"] = str(ID).replace("1", "2")
    assert parse("yield", ID, body).value is None


def test_planner_failure_continues_without_guessing():
    calls = []

    async def planner(remaining, seen):
        calls.append(remaining)
        raise RuntimeError("indisponível")

    async def run():
        async with session_for(demo="aligned") as session:
            return await analyze(session, ID, YEAR, planner=planner)

    report = asyncio.run(run())
    assert report.status == "estimated"
    assert report.planner_fallback
    assert len(calls) == 1
    assert set(report.trace) == set(TOOLS)


@pytest.mark.parametrize("code", [200, 503])
def test_http_contract_read_only_and_single_snapshot(monkeypatch, code):
    paths = []

    class FixtureHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(snapshot()).encode())

        def log_message(self, *args):
            pass

    async def run():
        async with session_for() as session:
            return await analyze(session, ID, YEAR)

    with ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler) as http:
        worker = threading.Thread(target=http.serve_forever, daemon=True)
        worker.start()
        monkeypatch.setenv("AGRO_API_URL", f"http://127.0.0.1:{http.server_port}")
        try:
            report = asyncio.run(run())
        finally:
            http.shutdown()
            worker.join()
    assert not report.demo  # é o adaptador HTTP real, com servidor-fixture local
    assert set(paths) == {f"/v1/recommendations/{ID}"}
    if code == 200:
        assert len(paths) == 1
        assert report.margin_brl_ha == 1700.0
    else:
        assert report.status == "blocked"
        assert report.margin_brl_ha is None
        assert any("HTTP 503" in issue for issue in report.issues)


def test_openai_tool_call_via_mocked_provider():
    import httpx
    from openai import AsyncOpenAI

    from agro_copilot.cli import openai_planner

    requested = []

    def response(request):
        body = json.loads(request.content)
        names = [tool["function"]["name"] for tool in body["tools"]]
        assert body["parallel_tool_calls"] is False
        assert str(ID) not in request.content.decode()
        name = names[-1]
        requested.append(name)
        return httpx.Response(
            200,
            json={
                "id": "fake",
                "object": "chat.completion",
                "created": 0,
                "model": "test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_test",
                                    "type": "function",
                                    "function": {"name": name, "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
            },
        )

    async def run():
        async with (
            AsyncOpenAI(
                api_key="fake",
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(response)),
            ) as provider,
            session_for(demo="aligned") as session,
        ):
            return await analyze(
                session, ID, YEAR, planner=openai_planner(provider, "test", "soja")
            )

    report = asyncio.run(run())
    assert report.trace == requested == list(reversed(TOOLS))
    assert report.status == "estimated"
    assert report.margin_brl_ha == 1700
    assert not report.planner_fallback
