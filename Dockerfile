FROM --platform=linux/amd64 python:3.10-bullseye

# System dependencies for ctcdecode (C++/Boost) and OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    gcc \
    g++ \
    git \
    libboost-all-dev \
    libboost-dev \
    libboost-system-dev \
    libboost-thread-dev \
    libboost-test-dev \
    swig \
    # OpenCV dependencies
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    # sctk build dependencies
    wget \
    perl \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch 2.0.0 (CPU-only wheels for linux/amd64 — add CUDA index if needed)
RUN pip install --no-cache-dir \
    torch==2.0.0 \
    torchvision==0.15.1 \
    torchaudio==2.0.1

# Install ctcdecode from source
RUN git clone --recursive https://github.com/parlance/ctcdecode.git /tmp/ctcdecode \
    && cd /tmp/ctcdecode \
    && pip install --no-cache-dir . \
    && rm -rf /tmp/ctcdecode

# Install remaining Python dependencies
RUN pip install --no-cache-dir \
    numpy \
    opencv-python \
    tqdm \
    matplotlib \
    pyyaml \
    scipy

# Build and install sctk (sclite)
RUN git clone https://github.com/usnistgov/SCTK.git /tmp/sctk \
    && cd /tmp/sctk \
    && make config \
    && make all \
    && make check \
    && make install \
    && cp bin/sclite /usr/local/bin/sclite \
    && rm -rf /tmp/sctk

WORKDIR /workspace

# Create software directory and symlink sclite so the project finds it at ./software/sclite
RUN mkdir -p /workspace/software \
    && ln -s /usr/local/bin/sclite /workspace/software/sclite

CMD ["/bin/bash"]
