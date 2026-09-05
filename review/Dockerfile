FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py store.py server.py ./
COPY static ./static
# Built offline by build_cache.py — see README.md. Run that (and re-run
# `docker build`) whenever the negation table or transcripts change.
COPY data/predicted.sqlite ./data/predicted.sqlite

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/api/annotators')" || exit 1

CMD ["gunicorn", "-b", "0.0.0.0:8000", "-w", "2", "server:app"]
