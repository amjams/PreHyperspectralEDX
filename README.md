# PreHyperspectralEDX

This repository contains the class that handles EM/EDX data. It should take you from the EDX/HAADF data stored in the Velox .emd file all through the preprocessing steps, including alignment with [sofima](https://github.com/google-research/sofima) and denoising with NGMeet, which needs Matlab. The scripts in demos show how this class function, step-by-step.

## Installation

The code is installable as the `emedx` package (`src/emedx/`). The core install covers the `EM_EDX` class; heavier parts are optional extras (this breakdown done by Claude. To align and denoise, just install `all`):

| Extra | Adds | Needed for |
|---|---|---|
| `align` | jax, tensorstore, sofima, connectomics | `EM_EDX.sofima_align`, `emedx.utils_sofima` |
| `denoise` | torch, torchvision, torchmetrics, tensorstore | `emedx.utils_noise` |
| `analysis` | pacmap, phate, pysptools, seaborn, ... | analysis notebooks |
| `notebooks` | ipywidgets, ipympl | interactive notebooks |
| `all` | everything above | |

**Developing (editable install, if you want to change the class and play around with new functions):**
```bash
git clone https://github.com/amjams/PreHyperspectralEDX.git
cd PreHyperspectralEDX
pip install -e ".[all]"
```

**Just to install and use:**
```bash
pip install "emedx[all] @ git+https://github.com/amjams/PreHyperspectralEDX.git@v0.1.0"
# or the latest main:
pip install "emedx @ git+https://github.com/amjams/PreHyperspectralEDX.git"
```

```python
from emedx import EM_EDX
from emedx.utils import *
```

## NGMeet denoising (MATLAB)

`EM_EDX.NGMeet_matlab()` calls MATLAB's own `denoiseNGMeet` function through the MATLAB Engine for Python.
You need Matlab on your own machine:

1. **MATLAB** with the **Image Processing Toolbox** (developed with R2025b).
2. The **Image Processing Toolbox Hyperspectral Imaging Library** support package, which provides `denoiseNGMeet`.
   Install it in MATLAB via *Home → Add-Ons → Get Add-Ons*, search "Hyperspectral Imaging Library".
   Check it in MATLAB with `which denoiseNGMeet`. This should print a path, not "not found".
3. The **MATLAB Engine API for Python**, installed into the same Python environment as `emedx`.
   Its version must match your MATLAB release (e.g. `matlabengine==25.2.*` for R2025b):
   ```bash
   pip install "matlabengine==25.2.*"
   ```
   Your Python version must also be supported by your MATLAB release; see MathWorks' "Versions of Python Compatible with MATLAB Products" table.

Check it from Python:
```python
import matlab.engine
eng = matlab.engine.start_matlab()
print(eng.which("denoiseNGMeet"))   # should print a path
```

If the engine is missing, `import emedx` still works. It prints `Matlab engine not loaded. Cannot run NGMeet denoising`, and only `NGMeet_matlab()` fails.
On machines without MATLAB, use the Python-only parts of the package (so no NGMeet for now).
