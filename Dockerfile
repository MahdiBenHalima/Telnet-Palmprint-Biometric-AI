FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml .
COPY src ./src
RUN pip install --no-cache-dir .
USER 10001
EXPOSE 8000
CMD ["uvicorn","palmprint_ai.api:app","--host","0.0.0.0","--port","8000"]
