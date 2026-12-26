FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 TORCH_THREADS=2 DATA_DIR=/home/user/app/data
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image small (about 200 MB instead of 2 GB+).
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=user:user app ./app
COPY --chown=user:user static ./static
COPY --chown=user:user models ./models
RUN mkdir -p data && chown -R user:user /home/user/app
USER user

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:7860/healthz')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
