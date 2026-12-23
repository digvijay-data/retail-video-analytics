FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY shopfloor shopfloor
COPY configs configs
COPY demo demo
COPY eval eval
COPY results results
RUN pip install --no-cache-dir -e . && useradd --create-home app && mkdir data && chown app data
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
ENTRYPOINT ["shopfloor"]
CMD ["demo", "--host", "0.0.0.0"]
