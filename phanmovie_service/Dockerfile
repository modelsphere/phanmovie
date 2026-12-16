ARG BASE_IMAGE=python:3.12-slim-bookworm
FROM ${BASE_IMAGE}
WORKDIR /srv/phanmovie-ha
COPY deploy/runtime-requirements.txt deploy/runtime-requirements.txt
COPY phanmovie_service/requirements.txt phanmovie_service/requirements.txt
RUN python -m pip install --no-cache-dir -r deploy/runtime-requirements.txt -r phanmovie_service/requirements.txt
COPY app/__init__.py app/config.py app/jobs.py app/media.py app/recipe.py app/
COPY app/cluster app/cluster
COPY app/workflows app/workflows
COPY phanmovie_router/protocol phanmovie_router/protocol
COPY _assets_ _assets_
COPY phanmovie_service/*.py phanmovie_service/entrypoint.sh phanmovie_service/
COPY phanmovie_service/api phanmovie_service/api
EXPOSE 8000
ENTRYPOINT ["./phanmovie_service/entrypoint.sh"]
CMD ["service"]
