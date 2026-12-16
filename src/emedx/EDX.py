"""The EM-EDX class

   and the corresponding preprocessing methods.
"""

# Authors: Ahmad Alsahaf
import sys, os
import numpy as np
from sklearn.decomposition import PCA
import sys
import shutil
import matplotlib.pyplot as plt
from scipy.optimize import nnls 
from matplotlib import cm
import cv2 as cv
import os
from scipy import signal
import math
import hyperspy.api as hs
import copy
import pandas as pd
from .utils import *
# utils_sofima (jax/sofima) and tensorstore are imported lazily in sofima_align,
# so the core class works without the [align] extras installed.
import pathlib
import gc
import tracemalloc


try:      # for Habrok, where matlab hasn't been set up yet
    import matlab.engine
except ImportError:
    print('Matlab engine not loaded. Cannot run NGMeet denoising')





class EM_EDX:
    """
    A class to define a tile of co-registered HAADF and EDX data with provenance tracking.
    """

    def __init__(self, haadf, EDX, xray_energies, metadata=None):
        self.haadf = haadf
        self.EDX = EDX
        self.xray_energies = xray_energies
        self.metadata = metadata if metadata else {}
        self.processing_history = []


    @property
    def haadf_dim(self):
        return self.haadf.shape

    @property
    def EDX_dim(self):
        return self.EDX.shape
    
    @property
    def EDX_2D(self):
        h,w,b = self.EDX_dim
        return self.EDX.reshape((h*w,b))

    @property
    def EDX_means(self):
        return self.EDX.mean(axis=(0, 1))

    @property
    def EDX_stds(self):
        return self.EDX.std(axis=(0, 1))

    def log_step(self, operation, parameters=None, notes=None):
        """Log a preprocessing step."""
        self.processing_history.append({
            "operation": operation,
            "parameters": parameters or {},
            "haadf size": self.haadf_dim,
            "EDX size": self.EDX_dim,
            "notes": notes or None,
        })

    def apply(self, method_name, parameters=None, notes=None, copy_instance=False):
        """
        Apply a preprocessing method (by name) to this dataset, optionally copying first.

        Parameters
        ----------
        method_name : str
            Name of the method to apply
        parameters : dict, optional
            Parameters passed to the method.
        notes : str, optional
            Free-form text for provenance.
        copy_instance : bool, default False
            Whether to apply on a deepcopy or in place.

        Returns
        -------
        EM_EDX
            The modified or new dataset instance.
        """
        parameters = parameters or {}

        # Decide whether to work on a copy
        obj = copy.deepcopy(self) if copy_instance else self

        # Get the method and apply
        if not hasattr(obj, method_name):
            raise AttributeError(f"Method '{method_name}' not found in EM_EDX")
        method = getattr(obj, method_name)
        result = method(**parameters)
        
        #if not isinstance(result, EM_EDX):
        #    raise TypeError(f"Method {method_name} must return an EM_EDX instance.")

        # Log the operation on the modified object
        result.log_step(method_name, parameters, notes)
        return result


    # Preprocessing methods
    def crop(self, crop_idx=None):
        """
        Jointly crop the HAADF, EDX, and xray_energies arrays.
        
        Parameters
        ----------
        crop_idx : tuple of slices, ints, or None
            A tuple specifying the crop region.
            For example:
            (slice(y0, y1), slice(x0, x1)) for spatial
            (slice(y0, y1), slice(x0, x1), slice(z0, z1)) for spatial spectral.

            or ints:
            (y0, y1, x0, x1[, z0, z1]) defining crop bounds.
        """
        if crop_idx is None:
            return self
        
        elif isinstance(crop_idx[0], slice):
            y_slice, x_slice = crop_idx[:2]
            self.haadf = self.haadf[y_slice, x_slice]
            self.EDX = self.EDX[crop_idx]
            self.xray_energies = self.xray_energies[crop_idx[2]] if len(crop_idx) == 3 else self.xray_energies

        else:
            if len(crop_idx) == 4:
                y0, y1, x0, x1 = crop_idx
                self.haadf = self.haadf[y0:y1, x0:x1]
                self.EDX = self.EDX[y0:y1, x0:x1, :]
            elif len(crop_idx) == 6:
                y0, y1, x0, x1, z0, z1 = crop_idx
                self.haadf = self.haadf[y0:y1, x0:x1]
                self.EDX = self.EDX[y0:y1, x0:x1, z0:z1]
                self.xray_energies = self.xray_energies[z0:z1]
            else:
                raise ValueError("crop_idx must be a 4-tuple or 6-tuple of ints.")
        return self


    def binning(self, dim = None):
        """
        Jointly bin the HAADF, EDX, and xray_energies arrays.
        according to the given new dimensions.
        
        Parameters
        ----------
        dim : tuple of ints, specifying the new x,y,b dimensions.
            A tuple specifying the crop region.
        """
        if dim is None:
            return self

        if len(dim) != 3:
            raise ValueError('dim must be a 3-tuple: x,y,b new dimensions.')    
            
        if any(self.EDX_dim[i] % dim[i] != 0 for i in range(3)):
            raise ValueError("Ensure old dims are divisible by new dims.")
            
        
        # original and new dimensions
        old_y, old_x, old_b = self.EDX_dim
        new_y, new_x, new_b = dim
    
        # binning factors
        fy, fx, fb = old_y // new_y, old_x // new_x, old_b // new_b
    
        # HAADF 
        self.haadf = self.haadf.reshape(new_y, fy, new_x, fx)
        self.haadf = self.haadf.mean(axis=(1, 3))
    
        # EDX 
        self.EDX = self.EDX.reshape(new_y, fy, new_x, fx, new_b, fb)
        self.EDX = self.EDX.mean(axis=(1, 3, 5))
    
        # xray energies 
        self.xray_energies = self.xray_energies.reshape(new_b, fb)
        self.xray_energies = self.xray_energies.mean(axis=-1)
            
        return self

    def MeanFilterEDX(self,kernel_size=3):
        """
        Apply a mean filter per band on the EDX cube
        
        Parameters
        ----------
        kernel_size: size (width/height) of the kernel
        """

        # apply a mean filter per band
        for k in range(self.EDX_dim[2]):
            self.EDX[:,:,k] = mean_filter(self.EDX[:,:,k],kernel_size=kernel_size)
            
        return self

    def MinMaxEDX(self, bandwise = False):
        """
        min-max normalize the EDX datacube.
        
        Parameters
        ----------
        bandwise: if True, normalize per band.
        """

        b = self.EDX_dim[2]

        if bandwise:
            for k in range(b):
                self.EDX[:,:,k] = MinMax(self.EDX[:,:,k])
        else:
            self.EDX = MinMax(self.EDX)    
        return self



    def zscoreEDX(self):
        """z-score each energy channel; freezes the statistics used, for the inverse."""
        self.zscore_means = self.EDX_means          # frozen snapshot (new arrays)
        self.zscore_stds = self.EDX_stds
        safe_stds = np.where(self.zscore_stds == 0, 1, self.zscore_stds)  # empty channels
        self.EDX = (self.EDX - self.zscore_means) / safe_stds
        return self

    def zscoreEDX_inverse(self):
        """Undo zscoreEDX using the statistics frozen when it ran."""
        if getattr(self, "zscore_means", None) is None:
            raise RuntimeError("zscoreEDX has not been applied; nothing to invert.")
        safe_stds = np.where(self.zscore_stds == 0, 1, self.zscore_stds)
        self.EDX = self.EDX * safe_stds + self.zscore_means
        self.zscore_means = self.zscore_stds = None   # prevents a double inverse
        return self


    def FalseColor(self,bands=[4,25,28]):
        ## return a false color of three selected bands
        r = Normalize_uint8(self.EDX[:,:,bands[0]])
        g = Normalize_uint8(self.EDX[:,:,bands[1]])
        b = Normalize_uint8(self.EDX[:,:,bands[2]])
        
        return cv.merge([r,g,b])

    
    def NGMeet_matlab(self, sigma = 0.3, nEM=10, nIter=2, poisson_scaling=True):
        """
        Apply the NGMeet algorithm on an HSI (needs matlab

        Parameters:
        -----------
        sigma: noise standard deviation
        nEM: spectral subspace, i.e. number of 'endmembers'
        when this is isn't high enough, you get bad spectral fidelity
        nIter: number of iterations in NGMeet (2 seems enough)
        """

        # Start matlab engine (denoiseNGMeet comes from the Hyperspectral Imaging Library add-on)
        eng = matlab.engine.start_matlab()

        # Set dataset to be denoised
        hsi_noisy = np.ascontiguousarray(self.EDX)
        hsi_noisy, min, max = MinMax(hsi_noisy, return_extra=True)
        h,w,b = self.EDX_dim
        
        
        # Optional variance stablilzation
        if poisson_scaling:
            G = np.mean(hsi_noisy,axis=2).reshape(h*w,1)
            #G = np.ones_like(G)   # optional
            H = np.mean(np.mean(hsi_noisy,axis=0),axis=0).reshape(b,-1)
            W = G@np.transpose(H)
            W = np.sqrt(W)    
            W[W == 0] = 1    # avoids errors of empty regions
            hsi_noisy = np.divide(hsi_noisy,W.reshape((h,w,b)))

        hsi_clean =  eng.denoiseNGMeet(hsi_noisy, 'Sigma', sigma, 'SpectralSubspace', nEM, 'NumIterations', nIter, nargout=1)
        hsi_clean =  np.asarray(hsi_clean)


        # Optional undo variance scaling 
        if poisson_scaling:
            hsi_clean = np.multiply(hsi_clean, W.reshape((h,w,b)))

        # undo minmax 
        hsi_clean = MinMaxInverse(hsi_clean, min, max)

        # output
        self.EDX = hsi_clean

        return self

    def FastHyMix_matlab(self, k_subspace=10, poisson_scaling=True,
                         fasthymix_path=None, return_extra=False):
        """
        Apply the FastHyMix algorithm on an HSI (needs MATLAB).
        FastHyMix (Zhuang & Ng, IEEE TNNLS 2021) 
        Written initially by claude based on NGMeet_matlab in this file

        Parameters:
        -----------
        k_subspace: spectral subspace dimension. Equivalent to nEM in NGMeet
        poisson_scaling: variance stabilization 
        fasthymix_path: path to the HSI-MixedNoiseRemoval-FastHyMix repo
        return_extra: if True, also return the sparse-noise mask M (h,w,b) and the
            per-band Gaussian noise std estimated by FastHyMix
        """

        # Start matlab engine and set path (scripts/ and BM3D/ are both needed)
        if fasthymix_path is None:
            # default: repo root (works with an editable install; src/emedx/ -> ../..)
            fasthymix_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          '..', '..', 'HSI-MixedNoiseRemoval-FastHyMix')
        eng = matlab.engine.start_matlab()
        eng.pyenv('Version', sys.executable, nargout=0) 
        eng.addpath(eng.genpath(fasthymix_path), nargout=0)

        # Set dataset to be denoised
        hsi_noisy = np.ascontiguousarray(self.EDX, dtype=np.float64)
        hsi_noisy, mn, mx = MinMax(hsi_noisy, return_extra=True)
        h, w, b = self.EDX_dim

        # Optional variance stabilization (same as NGMeet_matlab)
        if poisson_scaling:
            G = np.mean(hsi_noisy, axis=2).reshape(h*w, 1)
            H = np.mean(np.mean(hsi_noisy, axis=0), axis=0).reshape(b, -1)
            W = np.sqrt(G @ np.transpose(H))
            W[W == 0] = 1    # avoids errors of empty regions
            hsi_noisy = np.divide(hsi_noisy, W.reshape((h, w, b)))

        # FastHyMix returns [denoised, mask, noise_std_per_band]
        hsi_clean, M, noise_std = eng.FastHyMix(hsi_noisy, float(k_subspace), nargout=3)
        eng.quit()
        hsi_clean = np.asarray(hsi_clean)
        M = np.asarray(M)
        noise_std = np.asarray(noise_std).ravel()

        # Optional undo variance scaling
        if poisson_scaling:
            hsi_clean = np.multiply(hsi_clean, W.reshape((h, w, b)))

        # undo minmax
        hsi_clean = MinMaxInverse(hsi_clean, mn, mx)

        # output
        self.EDX = hsi_clean

        if return_extra:
            return self, M, noise_std
        return self

        
        

    def sofima_align(self, hsi_stack_path, alignment, data_type,   # check the save_aligned False option
                    save_aligned=False, hsi_stack_aligned_path=None, delete_after= False):   
    
        """
        Apply a sofima alignment on a stack of HSIs
    
        Parameters:
        -----------
        hsi_stack_path: location to the stack of TensorStore of 
                            HSI to apply the alignment to (h, w, n_frames, b)
        alignment: the alignment object
        data_type: of the input and output
        save_aligned: Whether to save a tensorstore of the aligned (non-summed) stack of HSIs
        hsi_stack_aligned_path: Where to save the above
        delete_after: for memory management, delete the hsi_stack after completion
    
        Returns: the sum of the aligned HSIs
        """
        import tensorstore as ts
        from . import utils_sofima
    
        # load the stack
        store = ts.open({
            "driver": "n5",
            "kvstore": {
                "driver": "file",
                "path": hsi_stack_path,
            },
            "open": True
        }).result()
            
        # Get dimensions
        h, w, n_align, b = store.shape
        pad_remove = alignment.pad_remove
    
        # Initialize a summed (and aligned frame)
        hsi_summed_aligned = np.full((h, w, b), np.nan, dtype=data_type)

        # Optional: prepare aligned TensorStore
        if save_aligned:
            aligned_stack = np.full((h, w, n_align, b), np.nan, dtype=data_type)
    
    
        # Align channel by channel using the sofima alignment and add
        for k in range(b):
            # a single stack of images to be aligned
            img_stack = store[:,:,:,k].read().result()
            img_stack_reshaped = np.transpose(img_stack, [2, 0, 1])
            img_stack_aligned = utils_sofima.apply_alignment_2D(img_stack_reshaped, alignment, data_type)
            img_stack_aligned_summed = img_stack_aligned.sum(axis=2)
            hsi_summed_aligned[pad_remove:h-pad_remove, pad_remove:w-pad_remove,k] = img_stack_aligned_summed

            # Measure memory usage before deletion (commenting because possibly useless overhead)
            #tracemalloc.start()
            #snapshot1 = tracemalloc.take_snapshot()
            
            # memory tricks that might not work
            del img_stack, img_stack_reshaped, img_stack_aligned, img_stack_aligned_summed

            # Force garbage collection to ensure memory release
            gc.collect()
            
            # Measure memory usage after deletion (commenting because possibly useless overhead)
            #snapshot2 = tracemalloc.take_snapshot()
            #stats = snapshot2.compare_to(snapshot1, 'lineno')
            #print(f"Released memory: {stats[0].size_diff / 10**6:.2f} MB")
            
            
            # Optional: write to in-RAM aligned stack with NaN padding
            if save_aligned:
                # Transpose back to (h, w, n_align)
                padded = np.full((h, w, n_align), np.nan, dtype=data_type)
                padded[pad_remove:h-pad_remove, pad_remove:w-pad_remove, :] = img_stack_aligned
                aligned_stack[:, :, :, k] = padded
            
            print("Channel %03d out of %03d has been aligned" % (k+1,b))

        
        if delete_after:
            del store
            shutil.rmtree(hsi_stack_path)

        # Save the aligned stack
        if save_aligned:
            if hsi_stack_aligned_path is None:
                raise ValueError("Provide hsi_stack_aligned_path if save_aligned=True")
            out_path = pathlib.Path(hsi_stack_aligned_path)
            out_path.mkdir(parents=True, exist_ok=True)
    
            store_aligned = ts.open({
                "driver": "n5",
                "kvstore": {"driver": "file", "path": str(out_path)},
                "metadata": {
                    "compression": {"type": "gzip"},
                    "dataType": data_type,
                    "dimensions": aligned_stack.shape,
                    "blockSize": [64, 64, 1, 1],  # spatial blocks per frame
                },
                "create": True,
                "delete_existing": True,
            }).result()
    
            # Write
            store_aligned.write(aligned_stack).result()
            print(f"Saved aligned HSI stack to: {str(out_path)}")

        self.EDX = hsi_summed_aligned

        return self

     
  
    
    def summary(self):
        """Return a pandas DataFrame summarizing the preprocessing history."""
        if not self.processing_history:
            print("No preprocessing steps recorded.")
            return pd.DataFrame(columns=["operation", "parameters", "notes"])

        df = pd.DataFrame(self.processing_history)
        # Make parameters easier to read
        df["parameters"] = df["parameters"].apply(
            lambda p: ", ".join(f"{k}={v}" for k, v in p.items()) if p else ""
        )
        return df

    def __repr__(self):
        return f"<EM_EDX | {len(self.processing_history)} steps logged>"


