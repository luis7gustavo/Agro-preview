FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY agro_copilot ./agro_copilot
RUN pip install --no-cache-dir '.[llm]' && useradd -u 10001 -M runner
USER runner
ENTRYPOINT ["agro-copiloto"]
CMD ["--demo", "aligned"]
