ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:25.06-py3
FROM ${BASE_IMAGE}
WORKDIR /srv/phanmovie-ha

# Isolate the cu128 wheels from the NGC image's preinstalled PyTorch libraries.
ENV VIRTUAL_ENV=/opt/phanmovie-venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}" \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/compat/lib
RUN python3 -m venv "${VIRTUAL_ENV}"
COPY deploy/runtime-requirements.txt deploy/runtime-requirements.txt
COPY phanmovie_executor/requirements.txt phanmovie_executor/requirements.txt
RUN PIP_CONSTRAINT= python -m pip install --no-cache-dir \
        -r deploy/runtime-requirements.txt -r phanmovie_executor/requirements.txt \
    && python -m pip check
RUN python - <<'PY'
import sys
from pathlib import Path
from portable_ffmpeg import get_ffmpeg

bin_dir = Path(sys.executable).parent
for binary in get_ffmpeg():
    (bin_dir / binary.name).symlink_to(binary)
PY
COPY app/__init__.py app/config.py app/jobs.py app/media.py app/recipe.py app/
COPY app/cluster app/cluster
COPY app/workflows app/workflows
COPY phanmovie_router/protocol phanmovie_router/protocol
COPY phanmovie_executor/*.py phanmovie_executor/entrypoint.sh phanmovie_executor/
COPY phanmovie_executor/worker phanmovie_executor/worker
COPY phanmovie_executor/models phanmovie_executor/models
COPY phanmovie_executor/pipelines phanmovie_executor/pipelines
EXPOSE 8100
ENTRYPOINT ["./phanmovie_executor/entrypoint.sh"]
CMD ["executor"]
