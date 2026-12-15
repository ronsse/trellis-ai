# Multi-stage build for the Trellis REST API + UI.
#
# Stage 1 (builder): install dependencies into a venv using uv.
# Stage 2 (runtime): copy the venv + source into a slim image.
#
# Build:   make docker-build          (stamps the image with its git sha)
#          docker build -t trellis-ai .   (unstamped — see TRELLIS_BUILD_VERSION)
# Run:     docker run --rm -p 8420:8420 \
#            -e TRELLIS_CONFIG_DIR=/etc/trellis \
#            -v $PWD/config:/etc/trellis:ro \
#            trellis-ai

# ---------- builder ----------
FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

RUN pip install --no-cache-dir uv

WORKDIR /build

# Copy only what hatchling needs to build the wheel.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# The build context has no ``.git`` (see .dockerignore), so hatch-vcs cannot
# derive a version and every image would otherwise bake the same
# ``fallback-version`` — making one image indistinguishable from another,
# which is exactly the drift the write-provenance stamp exists to detect.
# Pass the working tree's git-derived version in and the image carries the
# sha it was built from; ``make docker-build`` computes it for you. Left
# empty, resolution reports ``version_source="fallback-version"`` rather
# than asserting a version it cannot vouch for.
ARG TRELLIS_BUILD_VERSION=""

# Both reference LLM providers ship in the image, so a tier in the llm: block
# can name either provider without a rebuild. Without llm-anthropic, a route
# with `provider: anthropic` raises BackendNotInstalledError in the container.
RUN uv venv /opt/venv \
 && if [ -n "$TRELLIS_BUILD_VERSION" ]; then \
      export SETUPTOOLS_SCM_PRETEND_VERSION="$TRELLIS_BUILD_VERSION"; \
    fi \
 && uv pip install ".[cloud,llm-openai,llm-anthropic]"

# ---------- runtime ----------
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    TRELLIS_LOG_FORMAT=json \
    TRELLIS_CONFIG_DIR=/etc/trellis

RUN groupadd --system --gid 1000 trellis \
 && useradd --system --uid 1000 --gid trellis --home /home/trellis --create-home trellis \
 && mkdir -p /var/lib/trellis /etc/trellis \
 && chown trellis:trellis /var/lib/trellis /etc/trellis

COPY --from=builder /opt/venv /opt/venv

USER trellis
WORKDIR /home/trellis

# Declare the data volume so docker named-volume mounts inherit the
# trellis:trellis ownership set above. Without this, a fresh
# ``docker volume create`` lands as root:root and the trellis user
# can't write to it (RegistryValidationError on first boot).
VOLUME ["/var/lib/trellis"]

EXPOSE 8420

# Container-level healthcheck. Orchestrators (ECS, K8s) should use
# /healthz (liveness) and /readyz (readiness) on their own probes;
# this HEALTHCHECK is a fallback for docker-compose and plain docker run.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8420/healthz', timeout=2).status==200 else 1)"

ENTRYPOINT ["trellis", "serve"]
# Binds every interface inside the container's own network namespace —
# the normal shape for an orchestrator (ECS, K8s, compose) that publishes
# the port itself. The fail-closed bind check (#189) refuses this combination
# unless TRELLIS_AUTH_MODE=required is set (mint a key with 'trellis admin
# api-keys create') or TRELLIS_API_ALLOW_INSECURE_BIND=1 is set for a
# deployment where the listener is genuinely on a trusted interface. Set one
# of those in the orchestrator's task/pod env — this image sets neither.
CMD ["--host", "0.0.0.0", "--port", "8420"]
