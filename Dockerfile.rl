# Dockerfile.rl — Build Armagetron Advanced with RL_MODE support
#
# Produces a minimal image with the RL-bridge-enabled dedicated binary.
# The binary listens on a TCP port (printed to stdout as RL_PORT=<port>)
# for lockstep control from a Python RL agent.
#
# Build:
#   docker build -f Dockerfile.rl -t arma-rl .
#
# Run:
#   docker run --rm -p 0:0 arma-rl
#
# The container prints RL_PORT=<port> on startup; the Python client connects.

ARG BASE=docker.io/ubuntu:22.04

# ── stage 1: build dependencies ──────────────────────────────────────
FROM ${BASE} AS builder

RUN apt-get -y update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    autoconf \
    automake \
    libtool \
    g++ \
    make \
    bison \
    pkg-config \
    patch \
    bash \
    wget \
    python3 \
    libboost-all-dev \
    libxml2-dev \
    protobuf-compiler \
    libprotobuf-dev \
    && rm -rf /var/lib/apt/lists/*

# ── stage 2: compile RL_MODE binary ──────────────────────────────────
FROM builder AS build

ENV SOURCE_DIR=/root/armagetronad
ENV BUILD_DIR=/root/build

COPY armagetron/ ${SOURCE_DIR}/
WORKDIR ${SOURCE_DIR}

# generate configure if needed
RUN (test -r configure && test -f missing) || ./bootstrap.sh

# out-of-tree build
RUN mkdir -p ${BUILD_DIR}
WORKDIR ${BUILD_DIR}

RUN ${SOURCE_DIR}/configure \
        --prefix=/usr/local \
        --disable-glout \
        --enable-rlmode \
        --disable-sysinstall \
        --disable-useradd \
        --disable-master \
        --disable-uninstall \
        --disable-desktop \
    && make -j $(nproc) \
    && DESTDIR=/root/destdir make install \
    && rm -rf ${SOURCE_DIR} ${BUILD_DIR}

# ── stage 3: minimal runtime ─────────────────────────────────────────
FROM ${BASE} AS runtime

RUN apt-get -y update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    libboost-thread1.74.0 \
    libxml2 \
    libprotobuf23 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /root/destdir /

# The binary's name depends on configure; find and symlink it.
RUN ln -sf $(find /usr/local -name 'armagetronad*' -type f -executable | head -1) \
    /usr/local/bin/arma-rl

# TCP bridge port (dynamic, but we expose a range for convenience)
EXPOSE 9900-9999

ENTRYPOINT ["/usr/local/bin/arma-rl"]


