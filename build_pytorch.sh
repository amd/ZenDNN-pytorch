#!/bin/bash
# Link CMake to your active Conda environment
export CMAKE_PREFIX_PATH=${CONDA_PREFIX:-"$(dirname $(which conda))/../"}

# (Optional Linux adjustment) Compile with the new C++ ABI enabled
export _GLIBCXX_USE_CXX11_ABI=1
export USE_CUDA=0
export USE_CUDNN=0
export USE_MKLDNN=1
export USE_STATIC_MKL=1

#python setup.py install
python -m pip install --no-build-isolation -v -e .
