# Sandbox image for applying LLM-written edits (CPU only: edits are light).  Build once:
#   docker build -t pinn-sandbox pinn_tomo/llm_harness
# then run the harness with --sandbox docker.  The container gets no network and a read-only stage.
FROM python:3.13-slim
RUN pip install --no-cache-dir "numpy>=2.5" "scipy" "scikit-fmm>=2025.6" \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN useradd -m sandbox
USER sandbox
WORKDIR /stage
