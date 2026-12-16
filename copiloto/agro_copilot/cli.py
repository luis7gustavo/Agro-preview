import argparse
import asyncio
import logging
import os
from uuid import UUID

from .core import analyze
from .demo import CASES, ID, YEAR
from .mcp_app import session_for

DESCRIPTIONS = {
    "consultar_produtividade": "Lê produtividade e ano-alvo.",
    "consultar_custo": "Lê custo de produção e período de referência.",
    "consultar_preco": "Lê preço, abrangência e período de referência.",
}


def openai_planner(client, model, question):
    async def choose(remaining, seen):
        from openai import OpenAIError

        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Escolha a próxima ferramenta para investigar uma estimativa de margem "
                            "da soja. Já consultado: "
                            + (", ".join(seen) or "nenhuma")
                            + ". "
                            "Use uma única ferramenta por vez. Você não calcula nem responde."
                        ),
                    },
                    {"role": "user", "content": question},
                ],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": DESCRIPTIONS[name],
                            "strict": True,
                            "parameters": {
                                "type": "object",
                                "properties": {},
                                "additionalProperties": False,
                            },
                        },
                    }
                    for name in remaining
                ],
                tool_choice="required",
                parallel_tool_calls=False,
            )
        except OpenAIError as exc:
            raise RuntimeError("planejador indisponível") from exc
        calls = response.choices[0].message.tool_calls
        if not calls or len(calls) != 1 or calls[0].function.arguments.strip() != "{}":
            raise ValueError("seleção de ferramenta inválida")
        return calls[0].function.name

    return choose


async def run(args):
    async with session_for(demo=args.demo) as mcp_session:
        if not args.model:
            return await analyze(mcp_session, args.analysis_id, args.year)
        from openai import AsyncOpenAI

        async with AsyncOpenAI(timeout=12, max_retries=0) as client:
            return await analyze(
                mcp_session,
                args.analysis_id,
                args.year,
                planner=openai_planner(client, args.model, args.question),
            )


def main():
    parser = argparse.ArgumentParser(
        description="Investiga a margem de soja de sequeiro, com evidências da API Agro Preview."
    )
    parser.add_argument(
        "--demo", choices=CASES, help="usa exclusivamente exemplos sintéticos"
    )
    parser.add_argument(
        "--analysis-id", type=UUID, help="ID de análise já criada no Agro Preview"
    )
    parser.add_argument("--year", type=int, help="ano civil de referência a validar")
    parser.add_argument(
        "--model", help="planejador OpenAI opcional; envia a pergunta ao provedor"
    )
    parser.add_argument(
        "--question", default="Há evidência para estimar a margem da soja?"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="mostra chamadas de ferramentas no stderr",
    )
    args = parser.parse_args()
    if args.demo:
        if args.analysis_id is not None:
            parser.error("--demo não aceita --analysis-id")
        args.analysis_id = ID
        args.year = YEAR if args.year is None else args.year
    if args.analysis_id is None or args.year is None or not 1900 <= args.year <= 2099:
        parser.error("use --demo ou informe --analysis-id e --year entre 1900 e 2099")
    if args.model and not os.getenv("OPENAI_API_KEY"):
        parser.error(
            "--model requer OPENAI_API_KEY; omita --model para rodar localmente"
        )
    logging.basicConfig(level=logging.WARNING)
    if args.verbose:
        logging.getLogger("agro_copilot.core").setLevel(logging.INFO)
    report = asyncio.run(run(args))
    print(report.model_dump_json(indent=2))
    return 0 if report.status == "estimated" else 2


if __name__ == "__main__":
    raise SystemExit(main())
