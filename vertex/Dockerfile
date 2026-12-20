# The audit replay on one GPU, as a Vertex AI custom job.
# Same code as the CPU runs; torch is swapped for the CUDA build the audit recorded
# (environment/qr_b200.txt: torch 2.12.1+cu130), because the organizers' generator draws
# from the CUDA random stream and the vendor QR is a CUDA routine.
# The two inputs are cloned at their pinned commits into the image, never into this repo.
#   gcloud builds submit --config vertex/cloudbuild.yaml --substitutions=_IMAGE=<registry>/tolerance-map-replay,_COMMIT=<sha> <git archive of the commit>
FROM python:3.12-slim
ARG UV_VERSION=0.8.9
ARG TORCH_VERSION=2.12.1
ARG REFKERNELS_COMMIT=5b8c7e99bf1fb04d20f23cd30e6da324330c33df
ARG AUDIT_COMMIT=edb3b479e041be67fa06225688a771c45634c09b
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir "uv==${UV_VERSION}"
COPY pyproject.toml uv.lock pins.toml ./
COPY src ./src
RUN uv sync --frozen --no-dev
RUN uv pip install --python .venv/bin/python --reinstall-package torch "torch==${TORCH_VERSION}" \
      --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple \
    && .venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
RUN git clone -q https://github.com/gpu-mode/reference-kernels /opt/refkernels \
    && git -C /opt/refkernels checkout -q "${REFKERNELS_COMMIT}" \
    && git clone -q https://github.com/the-numerical-proving-ground/gpumode-kernel-audit-2026 /opt/audit \
    && git -C /opt/audit checkout -q "${AUDIT_COMMIT}"
ENV TOLERANCE_MAP_REFKERNELS=/opt/refkernels
# The image has no .git: the build passes the commit it was built from, and result headers report it.
ARG CODE_COMMIT
RUN test -n "${CODE_COMMIT}"
ENV TOLERANCE_MAP_CODE_COMMIT=${CODE_COMMIT}
# Vertex mounts the host's NVIDIA driver at /usr/local/nvidia; a plain Python base image
# does not put it on the library path, and torch then finds no driver.
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib PATH=/usr/local/nvidia/bin:$PATH
COPY vertex/replay.sh /app/replay.sh
ENTRYPOINT ["bash", "/app/replay.sh"]
