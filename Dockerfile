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
# CUDA runtime base, not plain Ubuntu. This Volta-only fork targets the Tesla V100, and the CUDA base
# ships cuBLAS and the CUDA runtime at the exact 12.8.1 versions the binaries link against, so their
# library closure (cuda-cudart-12-8, libcublas-12-8, libc6, libgcc-s1, libstdc++6, zlib1g) is already
# satisfied. The parent line stays on plain Ubuntu + NVIDIA's apt repository to keep the image slim and
# to avoid the forward-compatibility libraries that break GeForce cards; neither motive applies here --
# a V100 uses the host driver's libcuda directly and the compat libraries stay inert -- and that
# repository proved unusably slow from the build host, stalling a 463 MB libcublas download. The cost
# is a larger image (~2.5 GB); the driver library still comes from the host via the Container Toolkit.
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime
ARG DEBIAN_FRONTEND=noninteractive
# Only the download and TLS helpers the scripts use: download-model.sh prefers aria2c (16 parallel
# ranges) over curl, and both need ca-certificates for TLS. The CUDA libraries are already in the image.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends ca-certificates curl aria2 \
    && rm -rf /var/lib/apt/lists/*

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
