from setuptools import setup, find_packages

from torch.utils.cpp_extension import (
    BuildExtension,
    CUDAExtension,
    CUDA_HOME,
)

PACKAGE_NAME = "higgs_quantization"

ext_modules = []

ext_modules.append(
    CUDAExtension(
        name="higgs_quantization_cuda",
        sources=[
            "csrc/higgs_quantizer.cpp",
            "csrc/higgs_quantizer_cuda.cu",
        ],
        extra_compile_args={
            "cxx": ["-O3", "-DTORCH_USE_CUDA_DSA"], # , '-w'
            "nvcc": ["-O3", "-DTORCH_USE_CUDA_DSA"], # '-G' - debug , '-w' - ignore warnings, "-maxrregcount=32"
        },
        # include_dirs=[this_dir],
    )
)

setup(
    name=PACKAGE_NAME,
    packages=find_packages(
        exclude=(
            "build",
            "csrc",
            "tests",
            "benchmarks",
        )
    ),
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.7",
    install_requires=["torch"],
)