# syntax=docker/dockerfile:1.7
#
# ninfer-volta server image -- the Volta-only fork of NInfer-all. The single supported target is
# sm_70 (Tesla V100); the parent engine's other architectures (sm_75, sm_80, sm_86, sm_89, 120a)
# are removed and CMake rejects any build that is not 70, so there is no `multi` build here -- one
# architecture, one route set. ninfer, ninfer-serve, ninfer-perplexity, ninfer-calibrate and
# ninfer-ngram-profile are built once as one multi-call executable (NINFER_MULTICALL), next to the
# launcher and the downloader. The entrypoint verifies the GPUs are V100 (compute capability 7.0)
# and runs the sm_70 build (docker/entrypoint.sh).
#
#   docker build -t ninfer-volta .                                build the sm_70 image from source
#   docker build --build-context dist=<dir> -t ninfer-volta .     package a local prebuilt distribution
#
# A prebuilt dist directory has the layout docker/stage-dist.sh writes: bin/sm70/ and
# packages/sm70.txt.

# CUDA 12.9.1 on Ubuntu 24.04: the toolkit line the parent supports for sm_70 ("CUDA 12.x only",
# CUDA 12.8 or newer), and a toolkit the V100 reference image (tuxKOH/ninfer-v100xN) builds and
# runs on. CUDA 13 dropped sm_70, so 12.9.1 is the supported ceiling for this target. The build
# host keeps nvidia/cuda:12.9.1-devel-ubuntu24.04 locally, so the toolkit layer costs no pull.
#
# The image links the CUDA runtime and cuBLAS into the binary (NINFER_STATIC_CUDA_LIBS): the sm_70
# GEMM route calls cuBLAS (src/ops/linear/sm70/sm70_gemm.cu), so an image that ships the engine
# must ship cuBLAS. The shared libraries carry the device code of every card CUDA 12 supports
# (libcublasLt alone is 752 MB); the static archives pruned for sm_70 are 590 MB before the
# linker takes from them, and the binary keeps 271 MB of that, so the image carries no CUDA
# library at all. The runtime stage therefore needs nothing from the 5.58 GB CUDA runtime image,
# and the driver supplies libcuda.so.1 as usual.
ARG CUDA_VERSION=12.9.1
ARG UBUNTU_VERSION=24.04

# --- toolchain: local source builds and build-cache regression tests ------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS toolchain
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        ccache \
        cmake \
        file \
        git \
        make \
        meson \
        nasm \
        ninja-build \
        pkg-config \
        python3 \
        python3-jinja2 \
        rsync \
        libzstd-dev \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# --- build -----------------------------------------------------------------------------------------
FROM toolchain AS build
# Volta-only fork: one architecture. CMake rejects anything but 70, so ARCHS stays a single value.
ARG ARCHS="70"
ARG JOBS=""
WORKDIR /src

# Keep source mtimes stable only when contents match; restored/older checkouts must still rebuild
# changed inputs. Packages, the Dockerfile, the build script, CMake scripts and the architecture
# identify the configuration: removed flags and changed defaults must not reuse CMakeCache.txt.
# Lock the mutable Ninja trees and copy deliverables out of the transient cache mount.
#
# The source is bind-mounted, not copied: the build context then never lands in an image layer and
# the build cache holds only the build tree and the compiler cache. The tree is copied into the
# cache mount because the build script builds from its own directory, and the stale trees of other
# configurations are removed there before the build: they are the bulk of the cache and the next
# build has no use for them.
RUN --mount=type=cache,id=ninfer-build,target=/build,sharing=locked \
    --mount=type=cache,target=/ccache \
    --mount=type=bind,source=.,target=/src \
    export CCACHE_DIR=/ccache CCACHE_MAXSIZE=20G NINFER_TESTS=OFF NINFER_MULTICALL=ON \
           NINFER_MEDIA_SOURCES=/build/media-sources NINFER_STATIC_CUDA_LIBS=ON \
    && if [ -n "$JOBS" ]; then export NINFER_JOBS="$JOBS"; fi \
    && find . -type f \( -path ./Dockerfile -o -path ./scripts/build-native.sh \
        -o -name CMakeLists.txt -o -name '*.cmake' \) -exec sha256sum {} + > /build/configuration \
    && dpkg-query -W >> /build/configuration \
    && echo "static cuda libs on" >> /build/configuration \
    && LC_ALL=C sort -o /build/configuration /build/configuration \
    && rsync --recursive --links --checksum --delete /src/ /build/src/ \
    && for arch in $ARCHS; do \
         build_dir="/build/$( { cat /build/configuration; echo "arch $arch"; } | sha256sum | cut -d ' ' -f 1)" \
         && for stale in /build/*/; do \
              [ -d "$stale" ] || continue; \
              case "$stale" in /build/src/|/build/media-sources/|"$build_dir"/) ;; *) rm -rf "$stale" ;; esac; \
            done \
         && NINFER_CUDA_ARCH="$arch" NINFER_BUILD_DIR="$build_dir" /build/src/scripts/build-native.sh configure \
         && NINFER_BUILD_DIR="$build_dir" /build/src/scripts/build-native.sh target ninfer-multicall \
         && /build/src/docker/stage-dist.sh "$build_dir" "$arch" /dist || exit 1; \
       done \
    && ccache --show-stats

FROM scratch AS dist
COPY --from=build /dist/ /

# --- runtime ---------------------------------------------------------------------------------------
# Ubuntu 24.04 with no CUDA library of its own: the build links the CUDA runtime and cuBLAS into
# the binary (see the header), so only the driver's libcuda.so.1 comes from outside, through the
# Container Toolkit, as in every CUDA image; a V100 uses it directly and needs no
# forward-compatibility libraries.
FROM ubuntu:${UBUNTU_VERSION} AS runtime
ARG DEBIAN_FRONTEND=noninteractive
# zlib1g and libzstd1 are linked by the engine (libz.so.1, libzstd.so.1); the rest are the
# download and TLS helpers the scripts use: download-model.sh prefers aria2c (16 parallel ranges)
# over curl, and both need ca-certificates for TLS.
# The manual pages, the package documentation and the message catalogs are of no use to a server
# image and are removed in the same layer as the packages that brought them.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        ca-certificates curl aria2 libzstd1 zlib1g tini \
    && rm -rf /var/lib/apt/lists/* \
    && rm -rf /usr/share/doc/* /usr/share/man/* /usr/share/info/* /usr/share/locale/*

# --chmod: a dist that went through a CI artifact has lost its executable bits, and a chmod in a
# later layer would store every binary a second time.
COPY --from=dist --chmod=0755 /bin/ /opt/ninfer/
# Volta-only: the dist carries a single sm70 build directory (no `multi`).
RUN for build in /opt/ninfer/sm70; do \
      [ -d "$build" ] || continue; \
      for name in ninfer ninfer-serve ninfer-calibrate ninfer-perplexity ninfer-ngram-profile; do \
        ln -s ninfer-multicall "$build/$name"; \
      done; \
    done
COPY scripts/run.sh scripts/download-model.sh scripts/model-catalog.txt /opt/ninfer/
COPY configs/ /opt/ninfer/configs/
COPY docker/entrypoint.sh /usr/local/bin/ninfer-entrypoint

# nvidia-smi (the "utility" capability) is how the entrypoint reads the GPU's compute capability.
# The image is built with the CUDA 12.8 toolkit for sm_70, so any driver of the CUDA 12 branch runs
# these binaries through minor-version compatibility; a Tesla V100 needs no forward-compatibility
# libraries, its driver's libcuda is used directly.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    NVIDIA_REQUIRE_CUDA="cuda>=12.0" \
    NINFER_MODEL_DIR=/models \
    NINFER_DEVICE_PROFILES=/cache/device-profiles.json \
    NINFER_HOST=0.0.0.0 \
    NINFER_PORT=8080
VOLUME ["/models", "/grafts", "/cache"]
WORKDIR /models
EXPOSE 8080
STOPSIGNAL SIGTERM
ENTRYPOINT ["ninfer-entrypoint"]
# The v100 profile is the fork's Tesla V100 route: INT8 KV cache, because the default `tuned`
# profile's rk4v4 KV has no sm_70 route. Reference host is 2x V100-SXM2-16GB (see compose.yaml).
CMD ["run", "qwen38-27b", "v100"]
