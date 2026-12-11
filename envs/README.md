# Locked inference environments

The inference stack is deliberately split into three projects. The known-good
Hugging Face Qwen stack is Python 3.10 / PyTorch 2.13, current vLLM requires
Python 3.11+ / PyTorch 2.14, and pinned LoQI requires PyTorch 2.12 plus its
matching PyG CUDA 13.2 operators. Combining these would make at least two
engines ABI-incompatible.

All three locks were created and verified with `uv 0.11.3`. The PyPI Linux
PyTorch wheels are CUDA builds: the locks include the exact CUDA 13 toolkit,
cuDNN, and NCCL packages. LoQI additionally uses the upstream PyG wheel index
for PyTorch 2.12 / CUDA 13.2 custom operators.

Online installation from a clean clone:

```bash
uv sync --project envs/qwen-hf --frozen --no-dev
uv sync --project envs/qwen-vllm --frozen --no-dev
uv sync --project envs/loqi --frozen --no-dev
```

Qwen also needs the minimal `casf-molgen3d-inference` wheel represented in the
artifact manifest. After artifact staging, install it without dependency
resolution into each Qwen environment:

```bash
uv pip install --python envs/qwen-hf/.venv/bin/python --no-deps \
  "$CASF_ARTIFACT_ROOT/sources/casf_molgen3d_inference-0.1.0+8c5bb570-py3-none-any.whl"
uv pip install --python envs/qwen-vllm/.venv/bin/python --no-deps \
  "$CASF_ARTIFACT_ROOT/sources/casf_molgen3d_inference-0.1.0+8c5bb570-py3-none-any.whl"
```

The release wheelhouse mirrors every distribution in these locks and the
minimal inference wheel, so the same commands can use `--offline` on a node
without package internet access.
