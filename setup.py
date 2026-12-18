import os
import sys
from setuptools import setup, Extension

extra_link_args = []
# No fused multiply-add: a score must be the same double wherever it is
# computed (the termination argument of the engines needs it). MSVC does not
# fuse by default (/fp:precise); GCC and clang do unless told not to.
if sys.platform == "win32":
    extra_compile_args = ["/std:c++20", "/O2", "/EHsc"]
else:
    extra_compile_args = ["-std=c++20", "-O2", "-ffp-contract=off"]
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
            "scalednap._core",
            sources=["src/cpp/pywrapper.cpp"],
            include_dirs=["src/cpp"],
            language="c++",
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        )
    ]
)
