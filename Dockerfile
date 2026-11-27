FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}"

RUN useradd -m -u 1000 user
WORKDIR /app

COPY --chown=user:user . /app

RUN pip install --upgrade pip && \
    pip install -r requirements.txt

USER user

EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true"]
