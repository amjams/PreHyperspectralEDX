"""emedx: preprocessing and analysis of EM-EDX hyperspectral data."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("emedx")
except PackageNotFoundError:  # running from source without installing
    __version__ = "unknown"

from .EDX import EM_EDX

__all__ = ["EM_EDX", "__version__"]
