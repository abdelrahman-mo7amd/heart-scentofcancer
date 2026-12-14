FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .
COPY scripts ./scripts
ENTRYPOINT ["python"]
CMD ["scripts/predict.py", "--help"]
