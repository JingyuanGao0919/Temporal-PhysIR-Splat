from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

native = Path("native")
raster = native / "rasterizer"
knn = native / "knn"

setup(
    name="temporal-physir-splat",
    packages=["physir_beer_rasterization"],
    ext_modules=[
        CUDAExtension(
            "physir_knn", [str(knn / name) for name in ("ext.cpp", "spatial.cu", "simple_knn.cu")]
        ),
        CUDAExtension(
            "physir_beer_rasterization._C",
            [
                str(raster / name)
                for name in (
                    "ext.cpp",
                    "rasterize_points.cu",
                    "cuda_rasterizer/rasterizer_impl.cu",
                    "cuda_rasterizer/forward.cu",
                    "cuda_rasterizer/backward.cu",
                )
            ],
            include_dirs=[str((native / "glm").resolve())],
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
