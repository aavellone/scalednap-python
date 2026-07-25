import os
import sys
from setuptools import setup, Extension

extra_link_args = []
if sys.platform == "win32":
    extra_compile_args = ["/std:c++20", "/O2", "/EHsc"]
else:
    extra_compile_args = ["-std=c++20", "-O2"]
    if sys.platform == "darwin":
        # Il core usa std::format/std::to_chars, disponibili nella libc++
        # di sistema solo da macOS 13.3: senza questo minimo il deployment
        # target ereditato dal build di Python fa fallire la compilazione.
        os.environ.setdefault("MACOSX_DEPLOYMENT_TARGET", "13.3")
        extra_compile_args.append("-mmacosx-version-min=13.3")
        extra_link_args.append("-mmacosx-version-min=13.3")

setup(
    ext_modules=[
        Extension(
            "persistence._core",
            sources=["src/cpp/pywrapper.cpp"],
            include_dirs=["src/cpp"],
            language="c++",
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        )
    ]
)
