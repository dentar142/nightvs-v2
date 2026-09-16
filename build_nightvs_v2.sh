#!/bin/bash
# Build the C++/CUDA pipeline on Jetson, from this script's directory.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

NVCC_BIN=nvcc
if [ -x /usr/local/cuda/bin/nvcc ]; then
    NVCC_BIN=/usr/local/cuda/bin/nvcc
elif [ -x /usr/local/cuda-11.4/bin/nvcc ]; then
    NVCC_BIN=/usr/local/cuda-11.4/bin/nvcc
fi

"$NVCC_BIN" -O2 -c nightvs_v2_kernel.cu -o nightvs_v2_kernel.o

g++ -O2 -std=c++17 -c nightvs_v2_main.cpp -o nightvs_v2_main.o \
    $(pkg-config --cflags gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0 opencv4) \
    -I/usr/include/aarch64-linux-gnu \
    -I/usr/local/cuda/include \
    -I/usr/local/cuda-11.4/targets/aarch64-linux/include \
    -I/usr/src/jetson_multimedia_api/include

g++ -o nightvs_v2 nightvs_v2_kernel.o nightvs_v2_main.o \
    $(pkg-config --libs gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0 opencv4) \
    -L/usr/lib/aarch64-linux-gnu -lnvinfer \
    -L/usr/lib/aarch64-linux-gnu/tegra -lnvbufsurface \
    -L/usr/local/cuda/lib64 -lcudart -lcuda \
    -lEGL -lX11 -lpthread -lstdc++ -lm

echo "Build complete: nightvs_v2"
