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

# CUDA 12.8.1 on Ubuntu 24.04: the toolkit line the parent supports for sm_70 ("CUDA 12.x only",
# CUDA 12.8 or newer), and the exact devel/runtime pair the V100 reference image (tuxKOH/ninfer-v100xN)
# builds and runs on. CUDA 13 dropped sm_70, so 12.8.1 is the supported ceiling for this target.
ARG CUDA_VERSION=12.8.1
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
COPY . .

# Keep source mtimes stable only when contents match; restored/older checkouts must still rebuild
# changed inputs. Packages, the Dockerfile, the build script, CMake scripts and the architecture
# identify the configuration: removed flags and changed defaults must not reuse CMakeCache.txt.
# Lock the mutable Ninja trees and copy deliverables out of the transient cache mount.
RUN --mount=type=cache,id=ninfer-build,target=/build,sharing=locked \
    --mount=type=cache,target=/ccache \
    export CCACHE_DIR=/ccache CCACHE_MAXSIZE=20G NINFER_TESTS=OFF NINFER_MULTICALL=ON \
           NINFER_MEDIA_SOURCES=/build/media-sources \
    && if [ -n "$JOBS" ]; then export NINFER_JOBS="$JOBS"; fi \
    && find . -type f \( -path ./Dockerfile -o -path ./scripts/build-native.sh \
        -o -name CMakeLists.txt -o -name '*.cmake' \) -exec sha256sum {} + > /build/configuration \
    && dpkg-query -W >> /build/configuration \
    && LC_ALL=C sort -o /build/configuration /build/configuration \
    && rsync --recursive --links --checksum --delete /src/ /build/src/ \
    && for arch in $ARCHS; do \
         build_dir="/build/$( { cat /build/configuration; echo "arch $arch"; } | sha256sum | cut -d ' ' -f 1)" \
         && NINFER_CUDA_ARCH="$arch" NINFER_BUILD_DIR="$build_dir" /build/src/scripts/build-native.sh configure \
         && NINFER_BUILD_DIR="$build_dir" /build/src/scripts/build-native.sh target ninfer-multicall \
         && /build/src/docker/stage-dist.sh "$build_dir" "$arch" /dist || exit 1; \
       done \
    && ccache --show-stats

FROM scratch AS dist
COPY --from=build /dist/ /

# --- runtime ---------------------------------------------------------------------------------------
# CUDA 12.8.1 on Ubuntu 24.04, the toolkit line the parent supports for sm_70 ("CUDA 12.x only",
# CUDA 12.8 or newer) and the exact runtime the V100 reference image (tuxKOH/ninfer-v100xN) runs
# on. CUDA 13 dropped sm_70, so 12.8.1 is the supported ceiling for this target.
#
# The runtime stage carries the three CUDA libraries the binaries link against and nothing else
# from the toolkit: libcudart, libcublas and libcublasLt. The full CUDA runtime image is 5.58 GB
# of which those three are 869 MB (libcublasLt alone is 752 MB); the rest -- the compiler, the
# math libraries, cuFFT, cuSPARSE, cuSOLVER, NCCL, the samples -- is never loaded by this engine.
# The libraries keep the toolkit's own path (/usr/local/cuda/targets/x86_64-linux/lib) because the
# binaries carry no RPATH and resolve them through ld.so.conf.d, so the slim image carries the
# same ld.so.conf.d entry.
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS cudalibs

FROM ubuntu:${UBUNTU_VERSION} AS runtime
ARG DEBIAN_FRONTEND=noninteractive
# zlib1g and libzstd1 are linked by the engine (libz.so.1, libzstd.so.1); the rest are the
# download and TLS helpers the scripts use: download-model.sh prefers aria2c (16 parallel ranges)
# over curl, and both need ca-certificates for TLS.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        ca-certificates curl aria2 libzstd1 zlib1g \
    && rm -rf /var/lib/apt/lists/*
# The driver's libcuda.so.1 comes from the host through the Container Toolkit, as it does in the
# full toolkit image; a V100 uses it directly and needs no forward-compatibility libraries.
COPY --from=cudalibs /usr/local/cuda/targets/x86_64-linux/lib/libcudart.so.12.8.90 /usr/local/cuda/targets/x86_64-linux/lib/
COPY --from=cudalibs /usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.12.8.4.1 /usr/local/cuda/targets/x86_64-linux/lib/
COPY --from=cudalibs /usr/local/cuda/targets/x86_64-linux/lib/libcublasLt.so.12.8.4.1 /usr/local/cuda/targets/x86_64-linux/lib/
RUN ln -sf libcudart.so.12.8.90 /usr/local/cuda/targets/x86_64-linux/lib/libcudart.so.12 \
    && ln -sf libcublas.so.12.8.4.1 /usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.12 \
    && ln -sf libcublasLt.so.12.8.4.1 /usr/local/cuda/targets/x86_64-linux/lib/libcublasLt.so.12 \
    && printf '/usr/local/cuda/targets/x86_64-linux/lib\n' > /etc/ld.so.conf.d/zz-cuda.conf \
    && ldconfig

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
COPY scripts/run.sh scripts/download-model.sh /opt/ninfer/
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
