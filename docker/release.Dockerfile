# syntax=docker/dockerfile:1.7
# Build with the extracted release archive as the context; no compiler is needed. Volta-only fork:
# the archive carries the single sm_70 backend, bundled under /opt/ninfer/sm70 (no `multi`).
FROM debian:13-slim
ARG DEBIAN_FRONTEND=noninteractive
ARG CUDA_REQUIREMENT="cuda>=12.0"
COPY packages/ /tmp/ninfer-packages/
RUN apt-get update \
    && sort -u /tmp/ninfer-packages/*.txt | xargs apt-get install -y --no-install-recommends ca-certificates curl aria2 \
    && rm -rf /var/lib/apt/lists/* /tmp/ninfer-packages
COPY backends/ /opt/ninfer/sm70/backends/
COPY help/ /opt/ninfer/sm70/help/
# The runtime links FFmpeg (LGPL 2.1 or later) and dav1d: their licences and exact sources.
COPY LICENSE* /opt/ninfer/licenses/
COPY sources/ /opt/ninfer/sources/
COPY --chmod=0755 ninfer ninfer-serve ninfer_bench ninfer-calibrate ninfer-perplexity ninfer-ngram-profile /opt/ninfer/sm70/
COPY --chmod=0755 run.sh download-model.sh entrypoint.sh /opt/ninfer/
COPY configs/ /opt/ninfer/configs/
ENV NINFER_IMAGE_ARCH=sm70 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    NVIDIA_REQUIRE_CUDA=${CUDA_REQUIREMENT} \
    NINFER_MODEL_DIR=/models \
    NINFER_DEVICE_PROFILES=/cache/device-profiles.json \
    NINFER_HOST=0.0.0.0 \
    NINFER_PORT=8080
VOLUME ["/models", "/grafts", "/cache"]
WORKDIR /models
EXPOSE 8080
STOPSIGNAL SIGTERM
ENTRYPOINT ["/opt/ninfer/entrypoint.sh"]
CMD ["run", "qwen38-27b", "v100"]
