from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


setup(
    name="polynomial_cuda",
    ext_modules=[
        CUDAExtension(
            name="polynomial_cuda",
            sources=["polynomial_cuda.cu"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
