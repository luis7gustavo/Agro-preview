# Agro Preview Copiloto

Protótipo separado do [Agro Preview](https://github.com/luis7gustavo/Agro-preview).
Pergunta de demonstração: **a API tem evidência suficiente para estimar a margem
da soja de sequeiro em um município e ano?** O copiloto lê uma análise existente,
sem atualizar dados ou disparar treinamento. Não é orientação de investimento
ou recomendação de plantio.

## Rodar em um comando

```sh
docker build -t agro-copiloto .
docker run --rm agro-copiloto
docker run --rm agro-copiloto --demo mismatch
```

Sem Docker, com Python 3.11+:

```sh
python -m pip install -e ".[dev]"
python -m agro_copilot.cli --demo aligned --verbose
python -m agro_copilot.cli --demo mismatch
python -m agro_copilot.cli --demo missing-price
python -m agro_copilot.cli --demo api-error
python -m pytest -q
```

Use uma venv se desejar isolar as dependências. Todos os cenários de demonstração
são **sintéticos**, inclusive o exemplo com o nome Sorriso. Não são estimativas
para o município. `aligned` mostra o cálculo ilustrativo; os demais omitem
receita e margem e explicam o motivo. O código de saída é 0 para estimativa,
2 para bloqueio do cálculo. O JSON vai para stdout e os logs para stderr.

## Conectar à API real

1. Suba a API do Agro Preview com dados materializados, conforme o README de origem.
2. No Swagger do Agro Preview, rode `POST /v1/recommendations` com
   `codigo_ibge`, `production_system: "rainfed"` e `profile: "balanced"`.
   Esse passo cria uma análise **no Agro Preview**, fora do copiloto.
3. Copie o `analysis_id`. Defina `AGRO_API_URL` com o endereço da API; o
   padrão é `http://127.0.0.1:8000`. Dentro do Docker, a URL deve ser alcançável a
   partir do contêiner (no Docker Desktop, use `host.docker.internal` se aplicável).
4. Rode `python -m agro_copilot.cli --analysis-id SEU_UUID --year 2025 --verbose`.
   O ano é um filtro, não uma ordem para a API gerar outra safra.

O servidor MCP também pode ser registrado em clientes MCP por stdio com
`python -m agro_copilot.mcp_app`. Ele oferece três ferramentas somente de leitura:
`consultar_produtividade`, `consultar_custo` e `consultar_preco`, todas limitadas
ao UUID da análise. O servidor não aceita URLs, SQL, comandos ou caminhos
propostos pelo modelo. A URL base é configuração do operador.

## Agente e cálculo

Por padrão, a CLI usa uma ordem local reproduzível e não usa LLM. Para a seleção
de ferramentas via LLM, instale `.[llm]`, configure `OPENAI_API_KEY` por variável
de ambiente e acrescente `--model SEU_MODELO --question "sua pergunta"`. Esse modo
envia a pergunta e os nomes/estado das ferramentas à API da OpenAI, mas não
envia a chave ao servidor MCP, o UUID, valores ou registros do Agro Preview.
O modelo escolhe só entre ferramentas restantes, sem argumentos. O programa
injeta o UUID. São até três chamadas; erro do planejador ativa a ordem local.

O Python valida unidade, valor, fonte, escopo e período de cada evidência.
Para autorizar o cálculo, todos os anos registrados para produtividade, custo
e preço devem corresponder ao ano civil pedido. Se o preço atravessar dois
anos, houver apenas quantis históricos sem ano-alvo ou a API não der cobertura,
o cálculo é bloqueado. Esse critério conservador **não** valida equivalência
agronômica de uma safra que cruza anos. Fontes estaduais e estimativas devem
ser lidas com a abrangência indicada e não como preço/custo observado na fazenda.
O demonstrativo calcula `produtividade × preço - custo total` em BRL/ha, não
usa a margem pré-calculada pela API e não estima risco de lucro.

### Roteiro de 90 segundos

- Rode `--demo aligned --verbose`. Mostre as três ferramentas e as fontes,
  depois a receita fictícia de R$ 5.700/ha e margem fictícia de R$ 1.700/ha.
- Rode `--demo mismatch`. A única diferença é que o custo passa a 2026; a
  margem sai como `null`.
- Mostre os testes, incluindo ausência de preço e erro de conexão. O protótipo
  faz triagem; não substitui avaliação de campo.

A execução de testes não exige chave, base agrícola ou rede externa. O modo
LLM pode ser validado com resposta simulada; o uso ao vivo exige credencial
própria. O projeto não inclui arquivos do banco nem cópias dos dados agrícolas.
