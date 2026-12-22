ARG BASE_IMAGE=python:3.12-slim-bookworm
FROM ${BASE_IMAGE}
WORKDIR /srv
COPY requirements.txt /tmp/router-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/router-requirements.txt
COPY __init__.py server.py ./phanmovie_router/
COPY protocol ./phanmovie_router/protocol/
COPY entrypoint.sh ./entrypoint.sh
# Let glibc return large media buffers to the OS instead of growing thread heaps.
ENV MALLOC_MMAP_THRESHOLD_=131072
EXPOSE 8080
ENTRYPOINT ["./entrypoint.sh"]
