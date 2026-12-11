# SASS from NVIDIA's Vulkan pipeline cache

`blackwell-probe measure DIR --cache-dir C/` saves each pipeline's VkPipelineCache data. On NVIDIA
(621.24, RTX 5070 Ti) each entry is a zstd frame compressed with a dictionary stored in the same blob
(`_NVDICT_`, zstd dict magic 37 a4 30 ec); the payload is `NVDANVVM` + a `cuVN` container that
`nvdisasm -b SM120` (CUDA 13.x) reads directly. Section type 1 is the code, type 3 the register count.

    pip install zstandard nvidia-cuda-nvdisasm
    python3 analyze.py <nvdisasm> out.csv base=C/:measure.json

Writes per program: registers, SASS count, op classes, loops (backward branches) and in-loop counts.
Listings go to ./sass/<set>/ and are derived from the shaders measured: keep them private.
