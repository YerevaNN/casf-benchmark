#!/bin/bash

# Source this file before importing Triton/vLLM on minimal Firebird GPU images.
install_root="${CASF_INSTALL_ROOT:-/mnt/fs2/casf-chembl34/node-runtime/b200-4c}"
toolchain_root="${CASF_TOOLCHAIN_ROOT:-${install_root}/toolchain/ubuntu-noble-gcc13}"
cuda_toolchain_root="${CASF_CUDA_TOOLCHAIN_ROOT:-${install_root}/toolchain/cuda-13.0.88}"

if [[ ! -x "${toolchain_root}/usr/bin/gcc-13" ]]; then
  echo "locked Firebird GCC toolchain is missing: ${toolchain_root}" >&2
  return 2 2>/dev/null || exit 2
fi
if [[ ! -x "${cuda_toolchain_root}/nvidia/cu13/bin/nvcc" ]]; then
  echo "locked Firebird CUDA toolchain is missing: ${cuda_toolchain_root}" >&2
  return 2 2>/dev/null || exit 2
fi

export CC="${toolchain_root}/usr/bin/gcc-13"
export CXX="${toolchain_root}/usr/bin/g++-13"
export PATH="${toolchain_root}/usr/bin:${PATH}"
export GCC_EXEC_PREFIX="${toolchain_root}/usr/libexec/gcc/x86_64-linux-gnu/13/"
export COMPILER_PATH="${toolchain_root}/usr/bin:${GCC_EXEC_PREFIX}"
export LIBRARY_PATH="${toolchain_root}/usr/lib/gcc/x86_64-linux-gnu/13:${toolchain_root}/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="${toolchain_root}/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export C_INCLUDE_PATH="${toolchain_root}/usr/lib/gcc/x86_64-linux-gnu/13/include:${toolchain_root}/usr/lib/gcc/x86_64-linux-gnu/13/include-fixed:${toolchain_root}/usr/include:${toolchain_root}/usr/include/x86_64-linux-gnu:${toolchain_root}/usr/include/python3.12:${toolchain_root}/usr/include/x86_64-linux-gnu/python3.12"
export CPLUS_INCLUDE_PATH="${toolchain_root}/usr/include/c++/13:${toolchain_root}/usr/include/x86_64-linux-gnu/c++/13:${C_INCLUDE_PATH}"
export CUDA_HOME="${cuda_toolchain_root}/nvidia/cu13"
export CUDA_PATH="${CUDA_HOME}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LIBRARY_PATH="${CUDA_HOME}/lib64:${LIBRARY_PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"
export TRITON_CACHE_DIR="${CASF_TRITON_CACHE_DIR:-${install_root}/runtime-cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${CASF_TORCHINDUCTOR_CACHE_DIR:-${install_root}/runtime-cache/torchinductor}"
mkdir -p "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"
