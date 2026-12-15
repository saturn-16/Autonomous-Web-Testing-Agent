FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    FORCE_HEADLESS=1 \
    HOST=0.0.0.0 \
    PORT=7860

WORKDIR /tmp/build

# Install Python dependencies first for better Docker layer caching
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && playwright install chromium --with-deps \
    && chmod -R a+rX /ms-playwright \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (required/recommended by Hugging Face Spaces)
RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Copy application source owned by non-root user
COPY --chown=user:user . $HOME/app

RUN mkdir -p $HOME/app/reports $HOME/app/recon_memory \
    && chown -R user:user $HOME/app

USER user

EXPOSE 7860

CMD ["sh", "-c", "python -u app.py --ui --host 0.0.0.0 --port ${PORT:-7860}"]
