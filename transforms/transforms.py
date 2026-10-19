from __future__ import annotations
import numpy as np
import torch
import time
from scipy.signal import savgol_filter as savgol
import torch.nn.functional as F
import matplotlib.pyplot as plt
import scipy.interpolate as interpolate
from scipy.signal import medfilt
from scipy.optimize import curve_fit
from scipy.ndimage import uniform_filter1d
import os
os.system("pip install wotan statsmodels")
from statsmodels.tsa.stattools import acf as A
from numpy.lib.stride_tricks import sliding_window_view
# try:
#     from wotan import flatten
#     HAS_WOTAN = True
# except ImportError:
HAS_WOTAN = False
from scipy.ndimage import median_filter




class Compose:
    """Composes several transforms together. 
    Adapted from https://pytorch.org/vision/master/_modules/torchvision/transforms/transforms.html#Compose

    Args:
        transforms (list of ``Transform`` objects): list of transforms to compose.

    """

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x, mask=None, info=dict(), step=None):
        new_info = info.copy() if info else {}
        if len(x.shape) == 1:
                x = x[:, np.newaxis]
        out = x
        t0 = time.time()
        # print(f"Initial type: {out.dtype}")
        for t in self.transforms:
            # t1 = time.time()
            out, mask, info = t(out, mask=mask, info=info)
            # print(f"after {t}: ", out.shape, out.sum(), np.median(out), out.max())
            # t2 = time.time()
            
            # print(f"{t} took : ", t2 - t1)
        return out, mask, info

    def __repr__(self):
        format_string = self.__class__.__name__ + "("
        for t in self.transforms:
            format_string += "\n"
            format_string += f"    {t}"
        format_string += "\n)"
        return format_string


class FilterByQualityFlag:
    """
    Filter samples according to a per-timestamp quality flag stored in ``info``.
    When the flag array is missing or mismatched, this transform becomes a no-op
    and records that it was skipped.
    """

    def __init__(self, keep_values=(0,), key="quality"):
        if isinstance(keep_values, (int, float)):
            keep_values = (keep_values,)
        self.keep_values = tuple(int(k) for k in keep_values)
        self.key = key

    def __call__(self, x, mask=None, info=dict(), step=None):
        data = x
        info = info.copy() if isinstance(info, dict) else {}
        quality = info.get(self.key)
        if quality is None:
            info["filter_by_quality_skipped"] = True
            return data, mask, info

        if torch.is_tensor(data):
            return self._torch_impl(data, mask, info)
        return self._numpy_impl(data, mask, info)

    def _filter_aligned_arrays(self, info, keep_mask):
        for key, value in list(info.items()):
            if isinstance(value, np.ndarray) and value.ndim >= 1 and len(value) == len(keep_mask):
                info[key] = value[keep_mask]
            elif isinstance(value, list) and len(value) == len(keep_mask):
                info[key] = [v for v, keep in zip(value, keep_mask) if keep]
        return info

    def _numpy_impl(self, x, mask, info):
        quality = np.asarray(info.get(self.key))
        if quality.shape[0] != len(x):
            info["filter_by_quality_skipped"] = True
            return x, mask, info
        keep = np.isin(quality, self.keep_values)
        if keep.all():
            info["kept_fraction"] = 1.0
            return x, mask, info
        info = self._filter_aligned_arrays(info, keep)
        info["kept_fraction"] = float(np.mean(keep))
        x_out = x[keep]
        mask_out = mask[keep] if mask is not None else None
        return x_out, mask_out, info

    def _torch_impl(self, x, mask, info):
        quality = torch.as_tensor(info.get(self.key), device=x.device)
        if quality.shape[0] != x.shape[0]:
            info["filter_by_quality_skipped"] = True
            return x, mask, info
        keep = torch.isin(quality, torch.tensor(self.keep_values, device=x.device))
        if bool(keep.all()):
            info["kept_fraction"] = 1.0
            return x, mask, info
        info = self._filter_aligned_arrays(info, keep.cpu().numpy())
        info["kept_fraction"] = float(keep.float().mean().item())
        x_out = x[keep]
        mask_out = mask[keep] if mask is not None else None
        return x_out, mask_out, info

    def __repr__(self):
        return f"FilterByQualityFlag(keep_values={self.keep_values}, key='{self.key}')"


class RollingSigmaClip:
    """
    Rolling sigma-clipping transform that flags outliers using a sliding window.
    Outliers are set to NaN (to be handled by later gap-filling transforms) and
    the clipped indices are recorded in ``info``.
    """

    def __init__(self, window=50, sigma=3.0, robust=True, max_iter=1, eps=1e-6):
        self.window = max(1, int(window))
        self.sigma = float(sigma)
        self.robust = robust
        self.max_iter = max(1, int(max_iter))
        self.eps = eps

    def __call__(self, x, mask=None, info=dict(), step=None):
        if torch.is_tensor(x):
            return self._torch_impl(x, mask, info)
        return self._numpy_impl(x, mask, info)

    def _fast_rolling_median(self, arr, window):
        """Fast rolling median using scipy's medfilt for better performance"""
        # medfilt is much faster than sliding window + median
        return medfilt(arr, kernel_size=window)
    
    def _fast_rolling_mad(self, arr, medians, window):
        """Fast rolling MAD calculation using vectorized operations"""
        if self.robust:
            # Use medfilt for rolling MAD calculation - much faster
            abs_deviations = np.abs(arr - medians)
            mad = medfilt(abs_deviations, kernel_size=window) * 1.4826
            
            # Fallback for very small MAD values
            global_std = np.nanstd(arr) if np.nanstd(arr) > self.eps else 1.0
            mad = np.where(mad > self.eps, mad, global_std)
            return mad
        else:
            # For non-robust case, use a fast rolling std approximation
            # Rolling variance ≈ E[X²] - E[X]² using uniform filters
            mean_sq = uniform_filter1d(arr**2, size=window, mode='nearest')
            mean_val = uniform_filter1d(arr, size=window, mode='nearest')
            var = mean_sq - mean_val**2
            return np.sqrt(np.maximum(var, self.eps**2))

    def _rolling_median(self, arr, window):
        return self._fast_rolling_median(arr, window)

    def _rolling_sigma(self, arr, medians, window):
        return self._fast_rolling_mad(arr, medians, window)

    def _clip_array(self, arr):
        data = arr.astype(np.float64, copy=True)
        if arr.ndim == 1:
            total_clipped = np.zeros_like(data, dtype=bool)
            
            # Handle NaN values more efficiently
            finite_mask = np.isfinite(data)
            if not np.any(finite_mask):
                return data, total_clipped
            
            work = data.copy()
            if not np.all(finite_mask):
                global_median = np.nanmedian(data)
                work[~finite_mask] = global_median
            
            window = min(self.window, len(work))
            if window % 2 == 0:
                window = max(1, window - 1)
            if window <= 1:
                return data, total_clipped
            
            # Pre-compute arrays to avoid repeated allocations
            for iteration in range(self.max_iter):
                med = self._rolling_median(work, window)
                sigma = self._rolling_sigma(work, med, window)
                
                # Vectorized sigma thresholding
                sigma = np.maximum(sigma, self.eps)
                
                # Vectorized outlier detection
                z = np.abs((work - med) / sigma)
                clipped = z > self.sigma
                
                # Early exit if no outliers found
                if not np.any(clipped):
                    break
                
                # Update masks and data
                total_clipped |= clipped
                work[clipped] = med[clipped]
            
            data[total_clipped] = np.nan
            return data, total_clipped
        else:
            # For 2D arrays, vectorize the column processing when possible
            data_out = data.copy()
            total_clipped = np.zeros_like(data, dtype=bool)
            
            # Process multiple columns efficiently
            if data.shape[1] <= 10:  # For small number of columns, process individually
                for col in range(data.shape[1]):
                    col_data, col_clipped = self._clip_array(data[:, col])
                    data_out[:, col] = col_data
                    total_clipped[:, col] = col_clipped
            else:
                # For many columns, try to process in batches (if memory allows)
                batch_size = min(10, data.shape[1])
                for start_col in range(0, data.shape[1], batch_size):
                    end_col = min(start_col + batch_size, data.shape[1])
                    for col in range(start_col, end_col):
                        col_data, col_clipped = self._clip_array(data[:, col])
                        data_out[:, col] = col_data
                        total_clipped[:, col] = col_clipped
            
            return data_out, total_clipped

    def _numpy_impl(self, x, mask, info):
        info = info.copy() if isinstance(info, dict) else {}
        if len(x) == 0:
            return x, mask, info
        clipped_data, clipped_mask = self._clip_array(np.asarray(x))
        mask_out = clipped_mask if mask is None else (mask | clipped_mask)
        info["clipped_fraction"] = float(np.mean(clipped_mask))
        info["clipped_count"] = int(clipped_mask.sum())
        return clipped_data.astype(x.dtype), mask_out, info

    def _torch_impl(self, x, mask, info):
        arr = x.detach().cpu().numpy()
        clipped, clipped_mask = self._clip_array(arr)
        tensor = torch.as_tensor(clipped, device=x.device, dtype=x.dtype)
        if mask is not None:
            mask_np = mask.detach().cpu().numpy() if torch.is_tensor(mask) else mask
            mask_out = torch.as_tensor(mask_np | clipped_mask, device=x.device)
        else:
            mask_out = torch.as_tensor(clipped_mask, device=x.device)
        info = info.copy() if isinstance(info, dict) else {}
        info["clipped_fraction"] = float(np.mean(clipped_mask))
        info["clipped_count"] = int(clipped_mask.sum())
        return tensor, mask_out, info

    def __repr__(self):
        return (f"RollingSigmaClip(window={self.window}, sigma={self.sigma}, "
                f"robust={self.robust}, max_iter={self.max_iter})")


class SavGolDetrendAdaptive:
    """
    Savitzky-Golay detrending with an adaptive window that can depend on stellar radius.
    Falls back to a fixed window when metadata are missing.
    """

    def __init__(
        self,
        mode="fixed",
        polyorder=3,
        min_window=31,
        max_window=601,
        radius_key="radius_rsun",
        fallback_window=151,
    ):
        self.mode = mode
        self.polyorder = polyorder
        self.min_window = max(3, int(min_window) | 1)
        self.max_window = max(self.min_window, int(max_window) | 1)
        self.radius_key = radius_key
        self.fallback_window = int(fallback_window) | 1

    def __call__(self, x, mask=None, info=dict(), step=None):
        if torch.is_tensor(x):
            return self._torch_impl(x, mask, info)
        return self._numpy_impl(x, mask, info)

    def _choose_window(self, length, info):
        if length <= self.polyorder + 2:
            return max(self.polyorder + 2, 3)
        max_allowed = length if length % 2 else length - 1
        if max_allowed <= self.polyorder:
            max_allowed = self.polyorder + 3
        if self.mode != "adaptive" or info is None or self.radius_key not in info:
            window = min(self.fallback_window, max_allowed)
            return window if window % 2 else window - 1
        radius = float(info.get(self.radius_key, 0) or 0)
        nu_max = 0.92 + 23.03 * np.exp(-0.27 * radius)
        if nu_max <= 0:
            window = min(self.fallback_window, max_allowed)
            return window if window % 2 else window - 1
        period_samples = max(3.0, (1e6 / nu_max) / (30 * 60))
        window = int(max(self.min_window, min(self.max_window, 2 * int(period_samples) + 1)))
        window = min(window, max_allowed)
        return max(self.polyorder + 2, window)

    def _prep_signal(self, x):
        arr = np.asarray(x, dtype=np.float64)
        if not np.isfinite(arr).any():
            return arr
        if np.any(~np.isfinite(arr)):
            if arr.ndim == 1:
                valid = np.isfinite(arr)
                idx = np.arange(arr.size)
                arr[~valid] = np.interp(idx[~valid], idx[valid], arr[valid])
            else:
                # For 2D arrays, interpolate each column separately
                for col in range(arr.shape[1]):
                    col_arr = arr[:, col]
                    valid = np.isfinite(col_arr)
                    if np.any(~valid) and np.any(valid):
                        idx = np.arange(len(col_arr))
                        arr[~valid, col] = np.interp(idx[~valid], idx[valid], col_arr[valid])
        return arr

    def _numpy_impl(self, x, mask, info):
        info = info.copy() if isinstance(info, dict) else {}
        if len(x) < self.polyorder + 2:
            return x, mask, info
        arr = np.asarray(x, dtype=np.float64)
        filled = self._prep_signal(arr.copy())
        window = self._choose_window(len(arr), info)
        # Ensure window length is valid for savgol filter
        data_length = filled.shape[0] if filled.ndim == 2 else len(filled)
        
        # Ensure window is odd and fits within data constraints
        window = min(window, data_length)
        if window % 2 == 0:
            window = window - 1
        window = max(self.polyorder + 1, window)
        trend = savgol(filled, window_length=window, polyorder=self.polyorder, mode="mirror")
        detrended = arr - trend
        detrended[~np.isfinite(arr)] = np.nan
        info["savgol_window"] = int(window)
        info["savgol_polyorder"] = int(self.polyorder)
        return detrended.astype(x.dtype), mask, info

    def _torch_impl(self, x, mask, info):
        arr = x.detach().cpu().numpy()
        detrended, mask_out, info = self._numpy_impl(arr, mask, info)
        tensor = torch.as_tensor(detrended, device=x.device, dtype=x.dtype)
        if mask is None:
            return tensor, mask_out, info
        if torch.is_tensor(mask):
            return tensor, mask, info
        return tensor, torch.as_tensor(mask, device=x.device), info

    def __repr__(self):
        return (f"SavGolDetrendAdaptive(mode='{self.mode}', polyorder={self.polyorder}, "
                f"radius_key='{self.radius_key}')")


class LinearGapFill:
    """
    Fill NaN regions (or mask-indicated gaps) via linear interpolation.
    """

    def __init__(self, max_gap=None):
        self.max_gap = None if max_gap is None else int(max_gap)

    def __call__(self, x, mask=None, info=dict(), step=None):
        if torch.is_tensor(x):
            return self._torch_impl(x, mask, info)
        return self._numpy_impl(x, mask, info)

    def _numpy_impl(self, x, mask, info):
        series = np.asarray(x, dtype=np.float64)
        invalid = ~np.isfinite(series)
        if mask is not None:
            mask_arr = mask if isinstance(mask, np.ndarray) else np.asarray(mask)
            # Ensure mask has compatible shape with series
            if mask_arr.shape != series.shape:
                # Try to broadcast or reshape mask to match series
                try:
                    mask_arr = np.broadcast_to(mask_arr, series.shape)
                except ValueError:
                    # If broadcasting fails, flatten and match length
                    mask_arr = mask_arr.flatten()
                    if len(mask_arr) > len(series.flat):
                        mask_arr = mask_arr[:len(series.flat)]
                    elif len(mask_arr) < len(series.flat):
                        # Pad with False
                        pad_size = len(series.flat) - len(mask_arr)
                        mask_arr = np.concatenate([mask_arr, np.zeros(pad_size, dtype=bool)])
                    mask_arr = mask_arr.reshape(series.shape)
            invalid = invalid | mask_arr.astype(bool)
        if not invalid.any():
            info = info.copy() if isinstance(info, dict) else {}
            info["gapfill_applied"] = False
            return x, mask, info
        filled = series.copy()
        
        # Handle multi-dimensional case by processing each dimension separately
        if series.ndim > 1:
            for i in range(series.shape[1]):
                col_series = series[:, i]
                col_invalid = invalid[:, i]
                idx = np.arange(len(col_series))
                valid_idx = idx[~col_invalid]
                if valid_idx.size >= 2:
                    filled[col_invalid, i] = np.interp(idx[col_invalid], valid_idx, col_series[~col_invalid])
        else:
            # 1D case
            idx = np.arange(len(series))
            valid_idx = idx[~invalid]
            if valid_idx.size >= 2:
                filled[invalid] = np.interp(idx[invalid], valid_idx, series[~invalid])

        if self.max_gap is not None:
            if series.ndim > 1:
                # Handle multi-dimensional gap detection
                for i in range(series.shape[1]):
                    col_invalid = invalid[:, i].astype(int)
                    gap_starts = np.where(np.diff(np.concatenate(([0], col_invalid))) == 1)[0]
                    gap_ends = np.where(np.diff(np.concatenate((col_invalid, [0]))) == -1)[0]
                    for start, end in zip(gap_starts, gap_ends):
                        length = end - start
                        if length > self.max_gap:
                            filled[start:end, i] = np.nan
            else:
                # 1D gap detection
                invalid_int = invalid.astype(int)
                gap_starts = np.where(np.diff(np.concatenate(([0], invalid_int))) == 1)[0]
                gap_ends = np.where(np.diff(np.concatenate((invalid_int, [0]))) == -1)[0]
                for start, end in zip(gap_starts, gap_ends):
                    length = end - start
                    if length > self.max_gap:
                        filled[start:end] = np.nan

        remaining_invalid = ~np.isfinite(filled)
        info = info.copy() if isinstance(info, dict) else {}
        info["gapfill_applied"] = True
        info["gapfill_invalid"] = int(invalid.sum())
        return filled.astype(x.dtype), remaining_invalid, info

    def _torch_impl(self, x, mask, info):
        arr = x.detach().cpu().numpy()
        mask_np = None
        if mask is not None:
            mask_np = mask.detach().cpu().numpy() if torch.is_tensor(mask) else mask
        filled, mask_out, info = self._numpy_impl(arr, mask_np, info)
        tensor = torch.as_tensor(filled, device=x.device, dtype=x.dtype)
        mask_tensor = torch.as_tensor(mask_out, device=x.device)
        return tensor, mask_tensor, info

    def __repr__(self):
        return f"LinearGapFill(max_gap={self.max_gap})"


class LogScaledStdNormalization:
    """
    Normalization that scales by std and applies the Astroconformer log factor.
    """

    def __init__(self, maxstd=None, eps=1e-8):
        self.maxstd = maxstd
        self.eps = eps

    def set_maxstd(self, value):
        self.maxstd = float(value)

    def _apply(self, series):
        std = float(np.nanstd(series)) if series.size > 1 else 1.0
        if std < self.eps:
            return series, std
        maxstd = self.maxstd or std
        factor = (1.0 / std) * (1.0 / (np.log(maxstd / std + self.eps) + 1.0))
        return series * factor, std

    def __call__(self, x, mask=None, info=dict(), step=None):
        if torch.is_tensor(x):
            return self._torch_impl(x, mask, info)
        return self._numpy_impl(x, mask, info)

    def _numpy_impl(self, x, mask, info):
        arr = np.asarray(x, dtype=np.float64)
        scaled, std = self._apply(arr)
        info = info.copy() if isinstance(info, dict) else {}
        info["pre_std"] = float(std)
        info["normalization_maxstd"] = float(self.maxstd or std)
        return scaled.astype(x.dtype), mask, info

    def _torch_impl(self, x, mask, info):
        arr = x.detach().cpu().numpy()
        scaled, std = self._apply(arr)
        tensor = torch.as_tensor(scaled, device=x.device, dtype=x.dtype)
        info = info.copy() if isinstance(info, dict) else {}
        info["pre_std"] = float(std)
        info["normalization_maxstd"] = float(self.maxstd or std)
        return tensor, mask, info

    def __repr__(self):
        return f"LogScaledStdNormalization(maxstd={self.maxstd})"


class UniformResample:
    """
    Resample a time series to a uniform cadence using linear interpolation.
    """

    def __init__(self, target_dt_minutes=30, timestamp_key="time", time_unit="days"):
        self.target_dt_minutes = float(target_dt_minutes)
        self.timestamp_key = timestamp_key
        self.time_unit = time_unit

    def __call__(self, x, mask=None, info=dict(), step=None):
        if torch.is_tensor(x):
            return self._torch_impl(x, mask, info)
        return self._numpy_impl(x, mask, info)

    def _convert_to_minutes(self, timestamps):
        if self.time_unit == "days":
            return timestamps * 24.0 * 60.0
        if self.time_unit == "hours":
            return timestamps * 60.0
        if self.time_unit == "minutes":
            return timestamps
        if self.time_unit == "seconds":
            return timestamps / 60.0
        return timestamps

    def _convert_from_minutes(self, minutes):
        if self.time_unit == "days":
            return minutes / (24.0 * 60.0)
        if self.time_unit == "hours":
            return minutes / 60.0
        if self.time_unit == "minutes":
            return minutes
        if self.time_unit == "seconds":
            return minutes * 60.0
        return minutes

    def _numpy_impl(self, x, mask, info):
        info = info.copy() if isinstance(info, dict) else {}
        timestamps = info.get(self.timestamp_key)
        if timestamps is None:
            info["resample_skipped"] = True
            return x, mask, info
        ts = np.asarray(timestamps, dtype=np.float64)
        if ts.size != len(x):
            print(f"UniformResample Skip: ts={ts.size}, x={len(x)}")
            info["resample_skipped"] = True
            return x, mask, info
        minutes = self._convert_to_minutes(ts)
        start = minutes[0]
        stop = minutes[-1]
        if stop <= start:
            info["resample_skipped"] = True
            return x, mask, info
        grid = np.arange(start, stop + self.target_dt_minutes, self.target_dt_minutes)
        if grid.size == 0:
            info["resample_skipped"] = True
            return x, mask, info
        values = np.asarray(x, dtype=np.float64)
        resampled = np.interp(grid, minutes, values)
        if mask is not None:
            mask_arr = mask if isinstance(mask, np.ndarray) else np.asarray(mask)
            mask_resampled = np.interp(grid, minutes, mask_arr.astype(float)) > 0.5
        else:
            mask_resampled = None
        info[self.timestamp_key] = self._convert_from_minutes(grid)
        info["uniform_grid_size"] = int(grid.size)
        return resampled.astype(x.dtype), mask_resampled, info

    def _torch_impl(self, x, mask, info):
        arr = x.detach().cpu().numpy()
        mask_np = mask.detach().cpu().numpy() if torch.is_tensor(mask) else mask
        resampled, mask_out, info = self._numpy_impl(arr, mask_np, info)
        tensor = torch.as_tensor(resampled, device=x.device, dtype=x.dtype)
        mask_tensor = None
        if mask_out is not None:
            mask_tensor = torch.as_tensor(mask_out, device=x.device)
        return tensor, mask_tensor, info

    def __repr__(self):
        return (f"UniformResample(target_dt_minutes={self.target_dt_minutes}, "
                f"timestamp_key='{self.timestamp_key}', time_unit='{self.time_unit}')")


class RandomCropTime:
    """
    Random temporal crop that records crop metadata in ``info``.
    """

    def __init__(self, n_timestamps=4000):
        self.n_timestamps = int(n_timestamps)

    def __call__(self, x, mask=None, info=dict(), step=None):
        if torch.is_tensor(x):
            return self._torch_impl(x, mask, info)
        return self._numpy_impl(x, mask, info)

    def _slice_info(self, info, start, stop):
        out = info.copy() if isinstance(info, dict) else {}
        for key in ("time", "time_minutes", "quality"):
            arr = out.get(key)
            if isinstance(arr, np.ndarray) and arr.ndim >= 1 and len(arr) >= stop:
                out[key] = arr[start:stop]
            elif isinstance(arr, list) and len(arr) >= stop:
                out[key] = arr[start:stop]
        out["crop_start"] = int(start)
        out["crop_len"] = int(stop - start)
        return out

    def _numpy_impl(self, x, mask, info):
        length = len(x)
        size = min(self.n_timestamps, length)
        if size <= 0:
            return x, mask, info
        start = 0 if length == size else np.random.randint(0, length - size + 1)
        stop = start + size
        info = self._slice_info(info or {}, start, stop)
        x_out = np.asarray(x)[start:stop]
        mask_out = mask[start:stop] if mask is not None else None
        return x_out, mask_out, info

    def _torch_impl(self, x, mask, info):
        length = x.shape[0]
        size = min(self.n_timestamps, length)
        if size <= 0:
            return x, mask, info
        start = 0 if length == size else int(torch.randint(0, length - size + 1, (1,), device=x.device).item())
        stop = start + size
        info = self._slice_info(info or {}, start, stop)
        x_out = x[start:stop]
        mask_out = mask[start:stop] if mask is not None else None
        return x_out, mask_out, info

    def __repr__(self):
        return f"RandomCropTime(n_timestamps={self.n_timestamps})"


def build_astroconformer_preprocess(
    use_quality_flag=True,
    use_acf=False,
    quality_kwargs=None,
    sigma_kwargs=None,
    savgol_kwargs=None,
    gapfill_kwargs=None,
    acf_kwargs=None,
    normalization_kwargs=None,
    resample_kwargs=None,
):
    """
    Convenience helper that assembles the Astroconformer preprocessing pipeline.
    
    Parameters:
    -----------
    use_quality_flag : bool
        Whether to apply quality flag filtering
    use_acf : bool
        Whether to compute ACF (autocorrelation function) after gap filling but before normalization
    quality_kwargs : dict, optional
        Parameters for FilterByQualityFlag
    sigma_kwargs : dict, optional
        Parameters for RollingSigmaClip
    savgol_kwargs : dict, optional
        Parameters for SavGolDetrendAdaptive
    gapfill_kwargs : dict, optional
        Parameters for LinearGapFill
    acf_kwargs : dict, optional
        Parameters for ACF computation
    normalization_kwargs : dict, optional
        Parameters for LogScaledStdNormalization
    resample_kwargs : dict, optional
        Parameters for UniformResample
    """
    steps = []

    if use_quality_flag:
        steps.append(FilterByQualityFlag(**(quality_kwargs or {})))

    # steps.append(RollingSigmaClip(**(sigma_kwargs or {})))
    steps.append(SavGolDetrendAdaptive(**(savgol_kwargs or {})))
    steps.append(LinearGapFill(**(gapfill_kwargs or {})))
    
    # Add ACF computation here - after gap filling, before normalization
    if use_acf:
        steps.append(ACF(**(acf_kwargs or {})))
        
    steps.append(LogScaledStdNormalization(**(normalization_kwargs or {})))
    steps.append(UniformResample(**(resample_kwargs or {})))

    return Compose(steps)

class Crop:
    """
    Crop the input to a specified size.
    """
    def __init__(self, crop_size, start=0):
        self.crop_size = crop_size
        self.start = start

    def __call__(self, x, mask=None, info=dict()):
        if isinstance(x, np.ndarray):
            return self._crop_numpy(x, mask=mask, info=info)
        elif isinstance(x, torch.Tensor):
            return self._crop_torch(x, mask=mask, info=info)
        else:
            raise TypeError("Input must be either a numpy array or a PyTorch tensor")

    def _crop_numpy(self, x, mask=None, info=dict()):
        if x.shape[-1] <= self.crop_size:
            return x, mask, info
        x = x[self.start:self.start + self.crop_size,...]
        if mask is not None:
            mask = mask[self.start:self.start + self.crop_size, ...]
        return x, mask, info

    def _crop_torch(self, x, mask=None, info=dict()):
        if x.size(-1) <= self.crop_size:
            return x, mask, info
        start = x.size(-1) // 2 - self.crop_size // 2
        x = x[start:start + self.crop_size, ...]
        if mask is not None:
            mask = mask[start:start + self.crop_size, ...]
        return x, mask, info

    def __repr__(self):
        return f"Crop(crop_size={self.crop_size})"

class RandomCrop:
    """
    Randomly crop the input to a specified size.
    """
    def __init__(self, crop_size):
        self.crop_size = crop_size

    def __call__(self, x, mask=None, info=dict()):
        if isinstance(x, np.ndarray):
            return self._crop_numpy(x, mask=mask, info=info)
        elif isinstance(x, torch.Tensor):
            return self._crop_torch(x, mask=mask, info=info)
        else:
            raise TypeError("Input must be either a numpy array or a PyTorch tensor")

    def _crop_numpy(self, x, mask=None, info=dict()):
        if x.shape[0] <= self.crop_size:
            return x, mask, info
        start = np.random.randint(0, x.shape[0] - self.crop_size)
        info['crop_start'] = start
        x = x[start:start + self.crop_size,...]
        if mask is not None:
            mask = mask[start:start + self.crop_size,...]
        return x, mask, info

    def _crop_torch(self, x, mask=None, info=dict()):
        if x.size(0) <= self.crop_size:
            return x
        start = torch.randint(0, x.size(0) - self.crop_size, (1,))
        info['crop_start'] = start.item()
        x = x[start:start + self.crop_size,...]
        if mask is not None:
            mask = mask[start:start + self.crop_size,...]
        return x, mask, info

    def __repr__(self):
        return f"RandomCrop(crop_size={self.crop_size})"

class TrendRemover:
    """
    Remove long-term trends using moving average transformation.
    """
    def __init__(self, window_size=100*48):
        self.window_size = window_size

    def __call__(self, x, mask=None, info=dict()):
        if isinstance(x, np.ndarray):
            return self._remove_trend_numpy(x, mask=mask, info=info)
        elif isinstance(x, torch.Tensor):
            return self._remove_trend_torch(x, mask=mask, info=info)
        else:
            raise TypeError("Input must be either a numpy array or a PyTorch tensor")

    def _remove_trend_numpy(self, x, mask=None, info=dict()):
        # Compute moving average
        cumsum = np.cumsum(np.insert(x, 0, 0)) 
        moving_avg = (cumsum[self.window_size:] - cumsum[:-self.window_size]) / float(self.window_size)
        
        # Pad the moving average to match original length
        pad_left = np.mean(moving_avg[:self.window_size//2])
        pad_right = np.mean(moving_avg[-self.window_size//2:])
        moving_avg = np.pad(moving_avg, 
                             (self.window_size//2, self.window_size - self.window_size//2 - 1), 
                             mode='constant', 
                             constant_values=(pad_left, pad_right))
        
        # Remove trend
        detrended = x - moving_avg + 1
        print(np.isnan(detrended).sum(), moving_avg)
        return detrended, mask, info

    def _remove_trend_torch(self, x, mask=None, info=dict()):
        # Convert to numpy, process, then convert back to torch
        x_np = x.numpy() if torch.is_tensor(x) else x
        detrended_np, mask, info = self._remove_trend_numpy(x_np, mask, info)
        return torch.tensor(detrended_np), mask, info


class MovingAvg():
    """
    Moving average block to highlight the trend of time series
    """
    def __init__(self, kernel_size, stride=1):
        super(MovingAvg, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding_left = kernel_size // 2 if kernel_size is not None else 0
        self.padding_right = (kernel_size - 1) // 2 if kernel_size is not None else 0

    def __call__(self, x, mask=None, info=dict()):
        if isinstance(x, np.ndarray):
            if self.kernel_size is None:
                cadence_minute = info.get('cadence_min', 30) # default is 30 minutes cadence (Kepler)
                window_size = 0.5 * 60 * 24 / cadence_minute # create 0.5 day window
                if window_size % 2 == 0:
                    window_size += 1
                self.kernel_size = int(window_size)
            x = savgol(x, self.kernel_size, 1, mode='mirror', axis=0)
            return x,mask, info
            
        elif isinstance(x, torch.Tensor):
            # Check if x is 1D, if so add batch and channel dimensions
            if x.dim() == 1:
                x = x.unsqueeze(0).unsqueeze(0)
            elif x.dim() == 2:
                x = x.unsqueeze(1)
            # Apply moving average
            x = F.pad(x, (self.padding_left, self.padding_right))
            x = F.avg_pool1d(x, kernel_size=self.kernel_size, stride=self.stride)

            
            # Remove added dimensions if they were added
            if x.size(0) == 1 and x.size(1) == 1:
                x = x.squeeze(0).squeeze(0)
            elif x.size(1) == 1:
                x = x.squeeze(1)
            
            return x, mask, info
        
        else:
            raise TypeError("Input must be either a numpy array or a PyTorch tensor")

    def __repr__(self):
        return f"moving_avg(kernel_size={self.kernel_size}, stride={self.stride})"


def _strided_p95_p5(flux, window, stride):
    """
    Strided rolling (P95 - P5) over a 1D array.
    Returns (center_indices, values). Center index is the midpoint of each chunk
    in original-sample units, so downstream interp lands the value at the time
    the window is centered on.
    """
    n = len(flux)
    window = max(3, int(window))
    stride = max(1, int(stride))
    if n <= 1:
        return np.array([0], dtype=np.int64), np.array([0.0])
    half = window // 2
    centers = np.arange(half, n - half, stride, dtype=np.int64)
    if centers.size < 2:
        valid = flux[np.isfinite(flux)]
        if valid.size < 2:
            return np.array([0, n - 1], dtype=np.int64), np.array([0.0, 0.0])
        p95, p5 = np.nanpercentile(valid, [95, 5])
        v = float(p95 - p5)
        return np.array([0, n - 1], dtype=np.int64), np.array([v, v])
    vals = np.empty(centers.size, dtype=np.float64)
    for i, c in enumerate(centers):
        lo = max(0, c - half)
        hi = min(n, c + half)
        chunk = flux[lo:hi]
        chunk = chunk[np.isfinite(chunk)]
        if chunk.size < 2:
            vals[i] = 0.0
        else:
            p95, p5 = np.nanpercentile(chunk, [95, 5])
            vals[i] = float(p95 - p5)
    return centers, vals


def _centered_rolling_mean(vals, w):
    """Centered rolling mean over a 1D strided series with reflect padding."""
    if w is None or w <= 1 or len(vals) < 2:
        return np.zeros_like(vals)
    w = int(w)
    pad = w // 2
    padded = np.pad(vals, pad, mode='reflect')
    kernel = np.ones(w, dtype=padded.dtype) / w
    smoothed = np.convolve(padded, kernel, mode='same')
    return smoothed[pad:pad + len(vals)]


def _interp_to_length(centers, vals, n):
    """Linear interp a strided (centers, vals) series back to length n."""
    if len(centers) == 0:
        return np.zeros(n, dtype=np.float32)
    if len(centers) == 1:
        return np.full(n, vals[0], dtype=np.float32)
    return np.interp(np.arange(n), centers, vals).astype(np.float32)


class ActivityProxy:
    """
    Adds two activity-proxy channels and three Prot-source flag scalars to ``info``.

    Channels (computed on the post-MovingAvg flux ``x``):
      * proxy_long: rolling (P95-P5) over either ``long_n_prot * Prot_window``
        (when ``long_n_prot > 0``, default 6×Prot) or ``long_window_days`` (when
        ``long_n_prot`` is None/0, default 90d). Strided either by
        ``long_stride_in_prot * Prot_window`` or ``long_stride_days``. Divided
        by ``nanmedian(x)``, then ``log1p``. No detrend.
        Slow-rotator guard: the long window is capped at
        ``long_max_seq_fraction * len(x)`` samples (default 0.5) so it always
        fits at least ~2 disjoint windows in the crop.
      * proxy_mid: rolling (P95-P5) over ``mid_n_prot * Prot_window``,
        strided every ``mid_stride_in_prot * Prot_window``, divided by
        ``nanmedian(x)``, then ``log1p``, then high-passed by subtracting its
        centered ``mid_detrend_points``-point rolling mean (default 10).
        With ``mid_n_prot=1`` and ``mid_stride_in_prot=1`` the detrend kernel
        spans 10 rotation periods.

    Both channels are linearly interpolated back to len(x) and stamped in info as
    'proxy_long' (1, T) and 'proxy_mid' (1, T) float32 numpy arrays.

    Reads:
      info['cadence_min'] (defaults to 30 min - Kepler long cadence).
      info[prot_key] (defaults to ``default_prot_days``).
      info[has_prot_key], info[has_catalog_prot_key], info[has_consensus_prot_key]
        (default to 0.0).

    Pass x through unchanged; the stack of channels is assembled downstream
    (in ``LightCurveDataset.transform_data``), the same pattern as ACF/FFT.
    """

    def __init__(self,
                 long_n_prot: float | None = 6.0,
                 long_stride_in_prot: float = 1.0,
                 long_window_days: float = 90.0,
                 long_stride_days: float = 9.0,
                 long_max_seq_fraction: float = 0.5,
                 mid_n_prot: float = 1.0,
                 mid_stride_in_prot: float = 1.0,
                 mid_detrend_points: int = 10,
                 default_prot_days: float = 15.0,
                 force_const_prot: float | None = None,
                 prot_key: str = 'Prot_window',
                 cadence_min_key: str = 'cadence_min',
                 default_cadence_min: float = 30.0,
                 has_prot_key: str = 'has_prot',
                 has_catalog_prot_key: str = 'has_catalog_prot',
                 has_consensus_prot_key: str = 'has_consensus_prot'):
        # Long-scale: rotation-scaled if `long_n_prot > 0`, else days-mode fallback.
        self.long_n_prot = float(long_n_prot) if long_n_prot else 0.0
        self.long_stride_in_prot = float(long_stride_in_prot)
        self.long_window_days = float(long_window_days)
        self.long_stride_days = float(long_stride_days)
        self.long_max_seq_fraction = float(long_max_seq_fraction)
        self.mid_n_prot = float(mid_n_prot)
        self.mid_stride_in_prot = float(mid_stride_in_prot)
        self.mid_detrend_points = int(mid_detrend_points)
        self.default_prot_days = float(default_prot_days)
        # Constant-window control (Exp 1): when set, every star uses this fixed period
        # for BOTH proxy windows, ignoring the per-star scaffold `prot_key`. This makes
        # the proxy window geometry identical across stars, so the proxy channels carry
        # NO period-scale information from P_ref.
        self.force_const_prot = float(force_const_prot) if force_const_prot else None
        self.prot_key = prot_key
        self.cadence_min_key = cadence_min_key
        self.default_cadence_min = float(default_cadence_min)
        self.has_prot_key = has_prot_key
        self.has_catalog_prot_key = has_catalog_prot_key
        self.has_consensus_prot_key = has_consensus_prot_key

    def __call__(self, x, mask=None, info=None):
        info = info if info is not None else {}
        if not isinstance(x, np.ndarray):
            raise TypeError("ActivityProxy expects a numpy array; place it before ToTensor.")

        flux = np.asarray(x).squeeze().astype(np.float32, copy=False)
        n = int(flux.size)
        cadence_min = info.get(self.cadence_min_key)
        if cadence_min is None or not np.isfinite(cadence_min) or cadence_min <= 0:
            cadence_min = self.default_cadence_min
        cadence_day = float(cadence_min) / (60.0 * 24.0)

        median_flux = float(np.nanmedian(flux))
        if not np.isfinite(median_flux) or median_flux == 0.0:
            median_flux = 1.0

        if self.force_const_prot is not None:
            prot = self.force_const_prot
        else:
            prot = info.get(self.prot_key)
            if prot is None or not np.isfinite(prot) or prot <= 0:
                prot = self.default_prot_days

        if self.long_n_prot > 0:
            long_w_raw = self.long_n_prot * prot / cadence_day
            long_s_raw = self.long_stride_in_prot * prot / cadence_day
        else:
            long_w_raw = self.long_window_days / cadence_day
            long_s_raw = self.long_stride_days / cadence_day
        # Slow-rotator guard: cap the window at long_max_seq_fraction * crop length
        # so very slow rotators still get at least ~2 disjoint windows.
        max_long_w = max(3.0, self.long_max_seq_fraction * float(n))
        long_w = max(3, int(round(min(long_w_raw, max_long_w))))
        long_s = max(1, int(round(long_s_raw)))
        long_centers, long_vals = _strided_p95_p5(flux, long_w, long_s)
        long_vals = np.clip(long_vals / median_flux, 0.0, None)
        long_vals = np.log1p(long_vals)
        proxy_long = _interp_to_length(long_centers, long_vals, n)

        mid_w = max(3, int(round(self.mid_n_prot * prot / cadence_day)))
        mid_s = max(1, int(round(self.mid_stride_in_prot * prot / cadence_day)))
        mid_centers, mid_vals = _strided_p95_p5(flux, mid_w, mid_s)
        mid_vals = np.clip(mid_vals / median_flux, 0.0, None)
        mid_vals = np.log1p(mid_vals)
        mid_vals = mid_vals - _centered_rolling_mean(mid_vals, self.mid_detrend_points)
        proxy_mid = _interp_to_length(mid_centers, mid_vals, n)

        info['proxy_long'] = proxy_long[None, :].astype(np.float32, copy=False)
        info['proxy_mid'] = proxy_mid[None, :].astype(np.float32, copy=False)

        for key in (self.has_prot_key, self.has_catalog_prot_key, self.has_consensus_prot_key):
            val = info.get(key)
            if val is None or (isinstance(val, float) and not np.isfinite(val)):
                val = 0.0
            info[key] = float(val)

        return x, mask, info

    def __repr__(self):
        if self.long_n_prot > 0:
            long_desc = (f"{self.long_n_prot}xProt/stride{self.long_stride_in_prot}xProt"
                         f" (cap {self.long_max_seq_fraction}*seq)")
        else:
            long_desc = f"{self.long_window_days}d/stride{self.long_stride_days}d"
        prot_desc = (f", CONST_PROT={self.force_const_prot}d"
                     if self.force_const_prot is not None else "")
        return (f"ActivityProxy(long={long_desc}, "
                f"mid={self.mid_n_prot}xProt/stride{self.mid_stride_in_prot}xProt, "
                f"detrend={self.mid_detrend_points}pts{prot_desc})")


class RandomMasking:
    """
    Randomly mask elements in the input for self-supervised learning tasks.
    Some masked elements are replaced with a predefined value, others with random numbers.
    """
    def __init__(self, mask_prob=0.15, replace_prob=0.8, mask_value=0, 
                 random_low=0, random_high=None):
        """
        Initialize the RandomMasking transformation.

        :param mask_prob: Probability of masking an element
        :param replace_prob: Probability of replacing a masked element with mask_value
        :param random_prob: Probability of replacing a masked element with a random value
        :param mask_value: The value to use for masking
        :param random_low: Lower bound for random replacement (inclusive)
        :param random_high: Upper bound for random replacement (exclusive)
        """
        self.mask_prob = mask_prob
        self.replace_prob = replace_prob
        self.mask_value = mask_value
        self.random_low = random_low
        self.random_high = random_high

        assert 0 <= mask_prob <= 1, "mask_prob must be between 0 and 1"
        assert 0 <= replace_prob <= 1, "replace_prob must be between 0 and 1"

    def __call__(self, x, mask=None, info=dict()):
        if isinstance(x, np.ndarray):
            return self._mask_numpy(x, mask=mask, info=info)
        elif isinstance(x, torch.Tensor):
            return self._mask_torch(x, mask=mask, info=info)
        else:
            raise TypeError("Input must be either a numpy array or a PyTorch tensor")

    def _mask_numpy(self, x, mask=None, info=dict()):
        if len(x.shape) == 1:
            x = x[np.newaxis, :]
        if self.random_high is None:
            self.random_high = x.max()
        mask = np.random.rand(*x[0].shape) < self.mask_prob
        
        # Create a copy of x to modify
        masked_x = x.copy()
        
        # Replace with mask_value
        replace_mask = mask & (np.random.rand(*x[0].shape) < self.replace_prob)
        masked_x[:, replace_mask] = self.mask_value
        
        # Replace with random values
        random_mask = mask & ~replace_mask
        masked_x[:, random_mask] = np.random.uniform(self.random_low, self.random_high, size=random_mask.sum())
        
        return masked_x, mask, info

    def _mask_torch(self, x, mask=None, info=dict()):
        if self.random_high is None:
            self.random_high = x.max()
        if mask is None:
            mask = torch.rand_like(x) < self.mask_prob
        
        # Create a copy of x to modify
        masked_x = x.clone()
        
        # Replace with mask_value
        replace_mask = mask & (torch.rand_like(x) < self.replace_prob)
        masked_x[replace_mask] = self.mask_value
        
        # Replace with random values
        random_mask = mask & ~replace_mask
        masked_x[random_mask] = torch.rand_like(x[random_mask]) * (self.random_high - self.random_low) + self.random_low
        
        return masked_x, mask, info

    def __repr__(self):
        return (f"RandomMasking(mask_prob={self.mask_prob}, replace_prob={self.replace_prob}, "
                f"mask_value={self.mask_value}, "
                f"random_low={self.random_low}, random_high={self.random_high})")


class SigmaClip():
    """
    Iterative Sigma Clipping to remove outliers (Flares, Cosmic Rays).
    
    CRITICAL CHANGE:
    - This replaces outliers with the median value.
    - It DOES NOT mark them as 'False' (Bad) in the returned mask (unless replace_with='nan').
    - This ensures 'repaired' data is actually used by the network/normalization.
    
    Arguments:
        sigma_upper (float): Threshold for positive outliers (Flares).
        sigma_lower (float): Threshold for negative outliers (Planets). 
                             Keep as None to preserve planets.
        max_iters (int): Iterations for robust statistics convergence.
        replace_with (str): 'median' (Recommended) or 'nan'.
    """
    def __init__(self, sigma_upper=3.0, sigma_lower=None, max_iters=5, replace_with='median'):
        self.sigma_upper = sigma_upper
        self.sigma_lower = sigma_lower if sigma_lower is not None else float('inf')
        self.max_iters = max_iters
        self.replace_with = replace_with

    def __call__(self, x, mask=None, info=dict()):

        if len(x.shape) == 2 and x.shape[1] == 1:
            x = x.squeeze(1)
        
        # --- CASE 1: NUMPY INPUT ---
        if isinstance(x, np.ndarray):
            return self._numpy_impl(x, mask, info)

        # --- CASE 2: PYTORCH TENSOR ---
        elif isinstance(x, torch.Tensor):
            return self._torch_impl(x, mask, info)
        
        else:
            raise TypeError(f"Input must be numpy array or torch tensor, got {type(x)}")

    def _numpy_impl(self, x, mask, info):
        # Handle Dimensions: Ensure (C, L) or (L,)
        x_in = x
        if x.ndim == 2 and x.shape[0] == 1: x_in = x[0] # Work on 1D view if possible
        
        # Work on a copy to avoid side effects
        x_clean = x_in.copy()
        
        # Track valid points for CALCULATION
        # Start with all True, or intersect with input mask
        calc_mask = np.ones_like(x_clean, dtype=bool)
        if mask is not None:
            # Broadcast mask if necessary
            if mask.shape != calc_mask.shape:
                try: 
                    mask_bc = mask.reshape(calc_mask.shape)
                except: 
                    # If broadcasting fails (e.g. mask is scalar), assume all valid
                    mask_bc = np.ones_like(calc_mask, dtype=bool) 
            else:
                mask_bc = mask
            
            # Only calculate stats on data that came in as valid
            calc_mask = calc_mask & mask_bc.astype(bool)

        # Iterative Clipping Loop
        for _ in range(self.max_iters):
            valid_data = x_clean[calc_mask]
            
            # Safety check: need enough points to calc stats
            if len(valid_data) < 3: 
                break

            # Robust Stats
            median = np.median(valid_data)
            mad = np.median(np.abs(valid_data - median))
            sigma = 1.4826 * mad
            
            if sigma == 0: 
                break

            # Thresholds
            upper = median + (self.sigma_upper * sigma)
            lower = median - (self.sigma_lower * sigma)
            
            # Find NEW outliers in the currently valid set
            is_outlier = (x_clean > upper) | (x_clean < lower)
            
            # If no new outliers found inside the 'good' set, we are done
            if not np.any(is_outlier & calc_mask): 
                break
            
            # Remove outliers from the CALCULATION pool
            calc_mask[is_outlier] = False

        # --- REPLACEMENT LOGIC ---
        # Identify points that are outliers BUT were originally valid (if mask provided)
        # We want to fix these.
        final_outliers = ~calc_mask
        if mask is not None:
             final_outliers = final_outliers & mask_bc.astype(bool)

        if self.replace_with == 'median':
            # Fill with median of the remaining GOOD data
            if np.any(calc_mask):
                fill_val = np.median(x_clean[calc_mask])
            else:
                fill_val = np.median(x_clean) # Fallback
            
            x_clean[final_outliers] = fill_val
            
            # CRITICAL: We DO NOT update the output 'mask' to False.
            # The data is fixed, so it is now valid.
            mask_out = mask

        elif self.replace_with == 'nan':
            x_clean[final_outliers] = np.nan
            # If replacing with NaN, we MUST mark as invalid
            if mask is None:
                mask_out = ~final_outliers
            else:
                mask_out = mask.copy()
                if mask_out.ndim == final_outliers.ndim:
                    mask_out[final_outliers] = False # Mark bad

        # Restore dimensions if we squeezed
        if x.ndim == 2 and x.shape[0] == 1:
            x_clean = x_clean[np.newaxis, :]
            
        info = info.copy()
        info['sigma_clip_count'] = int(final_outliers.sum())
        
        return x_clean, mask_out, info

    def _torch_impl(self, x, mask, info):
        # Handle Dimensions: Support (Batch, Channel, Length) or (Channel, Length)
        original_dim = x.dim()
        if x.dim() == 1: x_in = x.view(1, 1, -1)
        elif x.dim() == 2: x_in = x.unsqueeze(1)
        else: x_in = x
        
        x_clean = x_in.clone()
        
        # Initialize Calculation Mask
        if mask is not None:
             if mask.dim() < x_in.dim():
                 mask_bc = mask.view_as(x_in)
             else:
                 mask_bc = mask
             calc_mask = mask_bc.bool().clone()
        else:
             calc_mask = torch.ones_like(x_clean, dtype=torch.bool)
             mask_bc = torch.ones_like(x_clean, dtype=torch.bool)

        for _ in range(self.max_iters):
            # Compute stats along last dim (Time)
            # Note: PyTorch doesn't have a simple "median of masked values" function.
            # We approximate by using the current values (where outliers are not yet replaced)
            # or by temporarily replacing invalid values with the mean/median.
            # A robust approximation for batch processing:
            
            # 1. Get Median
            # (We use current x_clean; assuming previous iters improved it)
            median = x_clean.median(dim=-1, keepdim=True).values
            
            # 2. Get MAD
            diff = (x_clean - median).abs()
            mad = diff.median(dim=-1, keepdim=True).values
            sigma = 1.4826 * mad
            sigma = torch.clamp(sigma, min=1e-8)
            
            # 3. Thresholds
            upper = median + (self.sigma_upper * sigma)
            lower = median - (self.sigma_lower * sigma)
            
            # 4. Find Outliers
            is_outlier = (x_clean > upper) | (x_clean < lower)
            
            # Stop if no outliers found (global check across batch for simplicity)
            if not is_outlier.any():
                break
            
            # 5. Update: In PyTorch loop, we effectively "replace" them temporarily 
            # for the next stat calculation by filling with the current median.
            # This mimics "removing from calculation pool" without ragged arrays.
            x_clean = torch.where(is_outlier, median, x_clean)
            
            # Update the tracking mask (these are known bad now)
            calc_mask = calc_mask & (~is_outlier)

        # --- FINAL REPLACEMENT ---
        # The loop above already updated x_clean with medians!
        # However, to be strict about "replace_with='median'" vs 'nan':
        
        final_outliers = ~calc_mask
        # Respect original mask (don't "fix" gaps that were gaps to begin with)
        if mask is not None:
             final_outliers = final_outliers & mask_bc

        if self.replace_with == 'median':
            # x_clean already has outliers replaced with median from the loop logic
            # Just ensure we didn't overwrite original gaps
            if mask is not None:
                # Restore original gaps if we accidentally filled them
                # (Assumes original gaps were represented by 0 or specific value, 
                # but 'mask' handles the logic, so values in x don't matter as much)
                pass 
            mask_out = mask # Keep original mask
            
        elif self.replace_with == 'nan':
            x_clean[final_outliers] = float('nan')
            if mask is None:
                mask_out = ~final_outliers
            else:
                mask_out = mask.clone()
                mask_out[final_outliers] = False

        # Restore Dims
        if original_dim == 1: 
            x_clean = x_clean.squeeze()
            if mask_out is not None: mask_out = mask_out.squeeze()
        elif original_dim == 2:
            x_clean = x_clean.squeeze(1)
            if mask_out is not None: mask_out = mask_out.squeeze(1)
            
        return x_clean, mask_out, info

    def __repr__(self):
        return f"SigmaClip(up={self.sigma_upper}, low={self.sigma_lower}, replace={self.replace_with})"

class SimpleStandardize:
    """
    Simple standardization (z-score) that maintains the original data structure.
    Unlike Normalize, this doesn't concatenate multiple channels.
    """
    def __init__(self):
        pass

    def __call__(self, x, mask=None, info=dict()):
        if isinstance(x, np.ndarray):
            return self._standardize_numpy(x, mask, info)
        elif isinstance(x, torch.Tensor):
            return self._standardize_torch(x, mask, info)
        else:
            raise TypeError("Input must be either a numpy array or a PyTorch tensor")

    def _standardize_numpy(self, x, mask=None, info=dict()):
        if len(x.shape) > 1:
            x = x.squeeze()
        
        if mask is not None and len(mask.shape) > 1:
            mask = mask.squeeze()
            x_masked = x[~mask]
        else:
            x_masked = x
            
        mean = np.mean(x_masked)
        std = np.std(x_masked)
        x_norm = (x - mean) / (std + 1e-8)
        
        new_info = info.copy()
        new_info['standardize_mean'] = mean
        new_info['standardize_std'] = std
        
        return x_norm, mask, new_info

    def _standardize_torch(self, x, mask=None, info=dict()):
        if x.dim() > 1:
            x = x.squeeze()
            
        if mask is not None and mask.dim() > 1:
            mask = mask.squeeze()
            x_masked = x[~mask]
        else:
            x_masked = x
            
        mean = torch.mean(x_masked)
        std = torch.std(x_masked)
        x_norm = (x - mean) / (std + 1e-8)
        
        new_info = info.copy()
        new_info['standardize_mean'] = mean.item()
        new_info['standardize_std'] = std.item()
        
        return x_norm, mask, new_info

    def __repr__(self):
        return "SimpleStandardize()"


class RandomFlip:
    """
    Randomly flip (reverse) the light curve along the time axis with probability p.
    This augmentation can help models learn time-invariant features.
    """
    def __init__(self, flip_prob=0.5):
        """
        Initialize the RandomFlip transformation.

        :param flip_prob: Probability of flipping the light curve (default: 0.5)
        """
        self.flip_prob = flip_prob
        assert 0 <= flip_prob <= 1, "flip_prob must be between 0 and 1"

    def __call__(self, x, mask=None, info=dict()):
        if isinstance(x, np.ndarray):
            return self._flip_numpy(x, mask=mask, info=info)
        elif isinstance(x, torch.Tensor):
            return self._flip_torch(x, mask=mask, info=info)
        else:
            raise TypeError("Input must be either a numpy array or a PyTorch tensor")

    def _flip_numpy(self, x, mask=None, info=dict()):
        # Decide whether to flip
        if np.random.rand() >= self.flip_prob:
            return x, mask, info
        
        # Flip along the time axis (first dimension) and make a copy to avoid negative strides
        flipped_x = np.flip(x, axis=0).copy()
        
        # Also flip the mask if it exists
        flipped_mask = mask
        if mask is not None:
            flipped_mask = np.flip(mask, axis=0).copy()
        
        # Update info to track the flip
        new_info = info.copy()
        new_info['random_flip_applied'] = True
        
        return flipped_x, flipped_mask, new_info

    def _flip_torch(self, x, mask=None, info=dict()):
        # Decide whether to flip
        if torch.rand(1).item() >= self.flip_prob:
            return x, mask, info
        
        # Flip along the time axis (first dimension)
        flipped_x = torch.flip(x, dims=[0])
        
        # Also flip the mask if it exists
        flipped_mask = mask
        if mask is not None:
            flipped_mask = torch.flip(mask, dims=[0])
        
        # Update info to track the flip
        new_info = info.copy()
        new_info['random_flip_applied'] = True
        
        return flipped_x, flipped_mask, new_info

    def __repr__(self):
        return f"RandomFlip(flip_prob={self.flip_prob})"


class Normalize:
    """
    Normalize the input data according to a specified scheme.
    Supported schemes: 'std', 'minmax', 'median', 'max_std'
    
    """
    def __init__(self, scheme=['median', 'std'], axis=0, max_std=203429, eps=1e-8):
        self.axis = axis
        self.scheme = scheme
        self.max_std = max_std
        self.eps = eps
        
    def __call__(self, x, mask=None, info=dict()):
        x_total = []
        
        # Ensure x is at least 1D
        if isinstance(x, np.ndarray) and x.ndim == 0: x = x[None]
        if isinstance(x, torch.Tensor) and x.dim() == 0: x = x.unsqueeze(0)

        for i, s in enumerate(self.scheme):
            info[f'normalize_{i}'] = s
            
            # Process Numpy
            if isinstance(x, np.ndarray):
                # Use a COPY of x to ensure channels are independent
                # Use x.squeeze() carefully: only squeeze if dims > 1
                x_in = x.squeeze() if x.ndim > 1 else x.copy()
                
                x_norm, mask, info = self._normalize_numpy(x_in, s, mask, info)
                x_total.append(np.expand_dims(x_norm, axis=self.axis))
            
            # Process PyTorch
            elif isinstance(x, torch.Tensor):
                x_in = x.squeeze() if x.dim() > 1 else x.clone()
                
                x_norm, mask, info = self._normalize_torch(x_in, s, mask, info)
                x_total.append(x_norm.unsqueeze(self.axis))
        
        # Concatenate Channels
        if isinstance(x, np.ndarray):
            x_total = np.concatenate(x_total, axis=self.axis)
        else:
            x_total = torch.cat(x_total, dim=self.axis)
                    
        return x_total, mask, info

    def _normalize_numpy(self, x, scheme, mask=None, info=dict()):
        # Handle Mask
        if mask is None:
            mask = np.zeros_like(x, dtype=bool)
        else:
            if mask.ndim > x.ndim: mask = mask.squeeze()
            if mask.shape != x.shape:
                # Attempt to broadcast or resize if shapes mismatch slightly
                try: mask = mask.reshape(x.shape)
                except: pass # Fallback
                
        # Calculate Stats on VALID data only
        x_masked = x[~mask] if mask.sum() < x.size else x 
        
        # --- SCHEMES ---
        if scheme == 'std':
            mean = np.nanmean(x_masked, axis=self.axis, keepdims=True)
            std = np.nanstd(x_masked, axis=self.axis, keepdims=True)
            
            # Safety: If std is 0 (flat line), set it to 1 to avoid Inf
            std = np.where(std < self.eps, 1.0, std)
            
            x = (x - mean) / std

        elif scheme == 'std_norm':
            cadence_minute = info.get('cadence_min', 30) # default is 30 minutes cadence (Kepler)
            window_size = 60 * 24 / cadence_minute # create 1 day window
            if window_size % 2 == 0:
                window_size += 1
            x_masked = savgol(x_masked, window_size, 1, mode='mirror', axis=0)
            mean = np.nanmean(x_masked, axis=self.axis, keepdims=True)
            std = np.nanstd(x_masked, axis=self.axis, keepdims=True)
            
            # Safety: If std is 0 (flat line), set it to 1 to avoid Inf
            std = np.where(std < self.eps, 1.0, std)
            
            x = (x - mean) / std

        elif scheme == 'median':
            median = np.nanmedian(x_masked, axis=self.axis, keepdims=True)
            
            # Safety: If median is 0, avoid division
            median = np.where(np.abs(median) < self.eps, 1.0, median)
            
            x = x / median

        elif scheme == 'median_centered':
            # Zero-centered fractional variation: x / median - 1
            median = np.nanmedian(x_masked, axis=self.axis, keepdims=True)
            median = np.where(np.abs(median) < self.eps, 1.0, median)
            x = x / median - 1.0


        elif scheme == 'max_std':
            std = np.nanstd(x_masked)
            factor = (1 / np.log(self.max_std / (std + self.eps) + 1))
            x = (x / (std + self.eps)) * factor

        elif scheme == 'minmax':
            min_val = np.nanmin(x_masked, axis=self.axis, keepdims=True)
            max_val = np.nanmax(x_masked, axis=self.axis, keepdims=True)
            denom = max_val - min_val
            denom = np.where(denom < self.eps, 1.0, denom)
            x = (x - min_val) / denom
        
        elif scheme == 'mag':
            k = info.get('KMAG') or info.get('kmag') or info.get('Tmag') or info.get('tmag')
            assert k is not None, "Magnitude (KMAG or Tmag) must be provided for 'mag' normalization"
            k_inv = 2**(-k)
            x = x / k_inv

        elif scheme == 'mag_median':
            k = info.get('KMAG') or info.get('kmag') or info.get('Tmag') or info.get('tmag')
            assert k is not None, "Magnitude (KMAG or Tmag) must be provided for 'mag_median' normalization"
            k_inv = 2**(-k)
            x = x / k_inv
            x = x / np.nanmedian(x + 1e-3)

        return x.squeeze(), mask, info

    def _normalize_torch(self, x, scheme, mask=None, info=dict()):
        if mask is None:
            mask = torch.zeros_like(x, dtype=torch.bool)
        
        x_masked = x[~mask] if mask.sum() < x.numel() else x
        
        if scheme == 'std':
            mean = torch.mean(x_masked)
            std = torch.std(x_masked)
            
            # Safety check
            if std < self.eps: std = torch.tensor(1.0, device=x.device)
                
            x = (x - mean) / std

        elif scheme == 'median':
            # Torch median returns (values, indices) tuple
            median = torch.median(x_masked).item() # scalar for 1D
            if abs(median) < self.eps: median = 1.0
            x = x / median

        elif scheme == 'median_centered':
            # Zero-centered fractional variation: x / median - 1
            median = torch.median(x_masked).item()
            if abs(median) < self.eps: median = 1.0
            x = x / median - 1.0

        elif scheme == 'minmax':
            min_val = torch.min(x_masked)
            max_val = torch.max(x_masked)
            denom = max_val - min_val
            if denom < self.eps: denom = torch.tensor(1.0, device=x.device)
            x = (x - min_val) / denom

        return x, mask, info

    def __repr__(self):
        return f"Normalize(scheme={self.scheme}, axis={self.axis})"


class Binning():
    """
    Downsamples the time series by averaging non-overlapping windows.
    Reduces the sequence length by a factor of 'bin_size'.
    
    Example: 
        Input:  [1, 2, 3, 4, 5, 6], bin_size=2
        Output: [1.5, 3.5, 5.5]
    """
    def __init__(self, bin_size, method='mean'):
        """
        Args:
            bin_size (int): Number of points to merge into one bin.
            method (str): 'mean' (standard) or 'median' (robust to outliers).
        """
        super(Binning, self).__init__()
        self.bin_size = bin_size
        self.method = method

    def __call__(self, x, mask=None, info=dict()):
        
        # --- CASE 1: NUMPY INPUT ---
        if isinstance(x, np.ndarray):
            # Truncate to make length divisible by bin_size
            n_bins = len(x) // self.bin_size
            limit = n_bins * self.bin_size
            x_trunc = x[:limit]

            # Reshape to (n_bins, bin_size)
            x_reshaped = x_trunc.reshape(-1, self.bin_size)

            # Aggregate
            if self.method == 'mean':
                x_binned = x_reshaped.mean(axis=1)
            elif self.method == 'median':
                x_binned = np.median(x_reshaped, axis=1)
            
            # Handle Mask if present
            if mask is not None:
                mask_trunc = mask[:limit]
                # If any point in bin is masked, is the bin masked? 
                # Usually we want the bin valid if >50% points are valid, 
                # but simplest logic is: if any good data, it's good.
                # Here we take the mode or just sample the center.
                mask_reshaped = mask_trunc.reshape(-1, self.bin_size)
                # Bin is valid (True) if all pixels were valid? Or majority?
                # Let's assume input mask: 1=Good, 0=Bad
                mask_binned = (mask_reshaped.mean(axis=1) > 0.5).astype(mask.dtype)
                return x_binned, mask_binned, info
            
            return x_binned, mask, info

        # --- CASE 2: PYTORCH TENSOR ---
        elif isinstance(x, torch.Tensor):
            # Input shape handling: (Batch, Channel, Length) or (L,)
            original_dim = x.dim()
            
            if x.dim() == 1:
                x = x.unsqueeze(0).unsqueeze(0) # (1, 1, L)
            elif x.dim() == 2:
                x = x.unsqueeze(1) # (B, 1, L)
            
            # Truncate right side to match bin_size
            L = x.size(-1)
            limit = (L // self.bin_size) * self.bin_size
            x = x[..., :limit]
            
            # Apply Pooling
            if self.method == 'mean':
                # avg_pool1d with stride=kernel_size performs binning
                x_binned = F.avg_pool1d(x, kernel_size=self.bin_size, stride=self.bin_size)
                
            elif self.method == 'median':
                # PyTorch has no median_pool, so we reshape and compute values
                # Shape -> (Batch, Channel, n_bins, bin_size)
                x_reshaped = x.view(x.size(0), x.size(1), -1, self.bin_size)
                x_binned = x_reshaped.median(dim=-1).values

            # Restore dimensions
            if original_dim == 1:
                x_binned = x_binned.squeeze()
            elif original_dim == 2:
                x_binned = x_binned.squeeze(1)

            # Handle Mask (Assuming standard PyTorch Byte/Bool Tensor)
            if mask is not None:
                if mask.dim() == 1:
                    mask = mask.unsqueeze(0).unsqueeze(0)
                
                mask = mask[..., :limit]
                # Float conversion for mean
                mask_float = mask.float()
                mask_pooled = F.avg_pool1d(mask_float, kernel_size=self.bin_size, stride=self.bin_size)
                # Threshold back to boolean/int (e.g., > 0.5 means mostly good data)
                mask_binned = (mask_pooled > 0.5).long() if mask.dtype == torch.long else (mask_pooled > 0.5)
                
                if original_dim == 1: mask_binned = mask_binned.squeeze()
                
                return x_binned, mask_binned, info
            
            return x_binned, mask, info
            
        else:
            raise TypeError("Input must be numpy array or torch tensor")

    def __repr__(self):
        return f"Binning(bin_size={self.bin_size}, method='{self.method}')"


class BiweightDetrend():
    """
    Robust Detrending using Moving Median (Fast) or Wotan Biweight (Slow).
    
    SPEED TIP: Use method='median'. It is orders of magnitude faster than 
    'biweight' and sufficient for Deep Learning.
    """
    def __init__(self, window_length_days=0.5, default_cadence_min=30, method='median'):
        """
        Args:
            window_length_days (float): Window size in days (default 0.5).
            default_cadence_min (int): Fallback cadence if 'cadence_min' not in info.
            method (str): 'median' (Recommended, Fast) or 'biweight' (Slow, Precise).
        """
        self.window_length_days = window_length_days
        self.default_cadence_min = default_cadence_min
        self.method = method

    def __call__(self, x, mask=None, info=dict()):
        # 1. DYNAMIC WINDOW CALCULATION
        # Get cadence from info, or use default
        cadence_min = info.get('cadence_min', self.default_cadence_min)
        cadence_min = cadence_min or self.default_cadence_min
        cadence_days = cadence_min / (1440)
        # Calculate points: (Days * 1440 mins/day) / Cadence
        window_points = int((self.window_length_days * 1440) / cadence_min)
        
        # Ensure window is odd (required for symmetric filters)
        if window_points % 2 == 0:
            window_points += 1
            
        # Ensure window isn't larger than the data
        # (Handle short sectors gracefully)
        data_len = x.shape[-1]
        if window_points > data_len:
            window_points = data_len if data_len % 2 != 0 else data_len - 1
            if window_points < 3: window_points = 3 # Minimum sanity check

        # --- CASE 1: NUMPY (CPU) ---
        if isinstance(x, np.ndarray):
            # Handle (C, L) or (L,)
            flux_in = x.astype(np.float32)

            if self.method == 'biweight' and HAS_WOTAN:
                # Wotan is 1D only, so we loop channels if needed
                if flux_in.ndim == 2:
                    trend = np.zeros_like(flux_in)
                    # Simple linear time array for Wotan
                    dummy_time = np.linspace(0, data_len * cadence_days, data_len)
                    for i in range(flux_in.shape[0]):
                        try:
                            # Note: Wotan flattens the array, so we return trend only
                            _, trend[i] = flatten(
                                dummy_time, flux_in[i], method='biweight', 
                                window_length=window_points, return_trend=True,
                                break_tolerance=0.5
                            )
                        except:
                            # Fallback if wotan fails on NaNs
                            trend[i] = median_filter(flux_in[i], size=window_points, mode='reflect')
                else:
                    # 1D Case
                    dummy_time = np.arange(len(flux_in))
                    _, trend = flatten(
                         dummy_time, flux_in, method='biweight', 
                         window_length=window_points, return_trend=True
                    )
            else:
                # FAST PATH: Scipy Median Filter
                # O(N) complexity vs Wotan's O(N*K)
                scipy_window = window_points
                if flux_in.ndim == 2 and flux_in.shape[0] == 1:
                    flux_in = flux_in[0]
                elif flux_in.ndim == 2 and flux_in.shape[1] == 1:
                    flux_in = flux_in[:, 0]

                trend = median_filter(flux_in, size=scipy_window, mode='reflect')

            # Apply Detrending (Flux / Trend)
            # Add epsilon to trend to avoid div-by-zero
            detrended_flux = flux_in / (trend + 1e-6)
            
            return detrended_flux, mask, info

        # --- CASE 2: PYTORCH (GPU/Tensor) ---
        elif isinstance(x, torch.Tensor):
            # Warning: Batch processing assumes uniform cadence in the batch!
            # If batch has mixed cadences, move this transform to the CPU (Dataset) stage.
            
            # Setup Padding
            pad = window_points // 2
            
            # Reshape for unfolding: Needs (Batch, Channel, Length)
            original_shape = x.shape
            if x.dim() == 1: x = x.view(1, 1, -1)
            elif x.dim() == 2: x = x.unsqueeze(1) # (Batch, 1, L)
            
            # Pad
            x_padded = F.pad(x, (pad, pad), mode='replicate')
            
            # Unfold: (Batch, Channel, L, Window_Size)
            windows = x_padded.unfold(dimension=-1, size=window_points, step=1)
            
            # Median Calculation
            trend = windows.median(dim=-1).values
            
            x_detrended = x / (trend + 1e-6)
            
            # Restore dims
            if len(original_shape) == 1: x_detrended = x_detrended.squeeze()
            elif len(original_shape) == 2: x_detrended = x_detrended.squeeze(1)
            
            return x_detrended, mask, info

    def __repr__(self):
        return f"BiweightDetrend(win={self.window_length_days}d, method={self.method})"

class AvgDetrend:
    """
    Detrend the input data using a moving average filter.
    """
    def __init__(self, kernel_size, polyorder=1):
        """
        Initialize the AvgDetrend transformation.

        :param kernel_size: Size of the moving average filter
        :param polyorder: Order of the polynomial to fit
        """
        self.kernel_size = kernel_size
        self.polyorder = polyorder

    def __call__(self, x, mask=None, info=dict()):
        if isinstance(x, np.ndarray):
            return self._detrend_numpy(x, mask, info)
        elif isinstance(x, torch.Tensor):
            return self._detrend_torch(x, mask, info)
        else:
            raise TypeError("Input must be either a numpy array or a PyTorch tensor")

    def _detrend_numpy(self, x, mask=None, info=dict()):
        if len(x.shape) > 1:
            x = x.squeeze()
        x = x.astype(np.float64)
        if self.kernel_size % 2 == 0:
            self.kernel_size += 1
    
        # Calculate the moving average
        weights = np.ones(self.kernel_size) / self.kernel_size
        ma = np.convolve(x, weights, mode='same')
        # Handle edge effects
        half_window = self.kernel_size // 2
        ma[:half_window] = ma[half_window]
        ma[-half_window:] = ma[-half_window-1]
        res = (x - ma) + 1
        # Subtract moving average from the original series
        return res, mask, info

    def _detrend_torch(self, x, mask=None, info=dict()):
        if mask is None:
            mask = torch.zeros_like(x, dtype=torch.bool)
        ma = torch.nn.functional.avg_pool1d(x.unsqueeze(0).unsqueeze(0), self.kernel_size,
         stride=1, padding=self.kernel_size//2)
        return x - ma.squeeze(), mask, info

    def __repr__(self):
        return f"AvgDetrend(kernel_size={self.kernel_size}, polyorder={self.polyorder})"

class RobustScaler():
    """
    Normalizes flux by subtracting the median and dividing by the interquartile range (IQR).
    This effectively centers the spectrum around zero and handles scaling,
    which is particularly useful for raw spectra that cannot be continuum normalized.
    """
    def __init__(self, eps=1e-8):
        self.eps = eps

    def __call__(self, x, mask=None, info=None, step=None):
        if isinstance(x, np.ndarray):
            q25, median, q75 = np.nanpercentile(x, [25, 50, 75])
            iqr = q75 - q25
            if iqr < self.eps:
                iqr = self.eps
            x = (x - median) / iqr
            
            # Since we scale x, we should also appropriately scale flux_error / ivar if present
            if info is not None:
                if 'flux_error' in info:
                    info['flux_error'] = info['flux_error'] / iqr
                elif 'ivar' in info:
                    info['ivar'] = info['ivar'] * (iqr ** 2)
        else:
            raise NotImplementedError("RobustScaler currently only supports numpy arrays.")
            
        return x, mask, info

    def __repr__(self):
        return f"RobustScaler(eps={self.eps})"

class ToTensor():
    def __init__(self):
        pass
    def __call__(self, x, mask=None, info=None, step=None):
        x = torch.from_numpy(np.array(x, copy=True))
        if mask is not None:
           mask = torch.tensor(mask)
        return x, mask, info
    def __repr__(self):
        return "ToTensor"

class Shuffle():
    def __init__(self, segment_len=48*90, seed=1234):
        self.segment_len = segment_len
        self.seed = seed
    def __call__(self, x, mask=None, info=None, step=None):
        if isinstance(x, np.ndarray):
            np.random.seed(self.seed)
            x = x / np.nanmedian(x)
            num_segments = int(np.ceil(len(x) / self.segment_len))
            x_segments = np.array_split(x, num_segments)
            np.random.shuffle(x_segments)
            x = np.concatenate(x_segments)
            if mask is not None:
                mask_segments = np.array_split(mask, num_segments)
                np.random.shuffle(mask_segments)
                mask = np.concatenate(mask_segments)
            t = 1000 * time.time()
            np.random.seed(int(t) % 2**32)
        else:
            raise NotImplementedError
        return x, mask, info
    def __repr__(self):
        return f"Shuffle(seg_len={self.segment_len})"

class Identity():
    def __init__(self):
        pass
    def __call__(self, x, mask=None, info=None, step=None):
        return x, mask, info
    def __repr__(self):
        return "Identity"

class AmplitudeJitter(object):
    """Randomly scale flux amplitude to simulate unknown spot contrast.

    Forces the model to learn inclination from light curve *shape* rather
    than absolute amplitude, which is the main feature that fails to
    transfer from sim to real data.
    """
    def __init__(self, scale_range=(0.3, 3.0), p=0.8):
        self.lo, self.hi = scale_range
        self.p = p

    def __call__(self, x, mask=None, info=None, step=None):
        if np.random.rand() > self.p:
            return x, mask, info
        scale = np.exp(np.random.uniform(np.log(self.lo), np.log(self.hi)))
        if isinstance(x, np.ndarray):
            mean = np.mean(x, axis=0, keepdims=True)
            out = mean + (x - mean) * scale
        else:
            mean = x.mean(dim=0, keepdim=True)
            out = mean + (x - mean) * scale
        return out, mask, info

    def __repr__(self):
        return f"AmplitudeJitter(scale_range=({self.lo}, {self.hi}), p={self.p})"


class AddCorrelatedNoise(object):
    """Add correlated (red) noise to simulate Kepler granulation and systematics.

    Generates 1/f^beta noise via spectral shaping. beta=2 is Brownian,
    beta=1 is pink noise (good approximation for stellar granulation).

    sigma_range is relative to the signal std, e.g. (0.05, 0.5) means
    noise std = 5-50% of the light curve variability.
    """
    def __init__(self, sigma_range=(0.05, 0.5), beta=1.0, p=0.7):
        self.sigma_range = sigma_range
        self.beta = beta
        self.p = p

    def __call__(self, x, mask=None, info=None, step=None):
        if np.random.rand() > self.p:
            return x, mask, info
        sigma_frac = np.random.uniform(*self.sigma_range)
        if isinstance(x, np.ndarray):
            out = self._add_corr_noise_np(x, sigma_frac)
        else:
            out = self._add_corr_noise_torch(x, sigma_frac)
        return out, mask, info

    def _add_corr_noise_np(self, x, sigma_frac):
        signal_std = np.std(x) + 1e-10
        sigma = sigma_frac * signal_std
        n = x.shape[0]
        white = np.random.randn(n)
        freqs = np.fft.rfftfreq(n)
        freqs[0] = 1.0  # avoid division by zero
        power = 1.0 / (freqs ** (self.beta / 2.0))
        colored = np.fft.irfft(np.fft.rfft(white) * power, n=n)
        colored = colored / (np.std(colored) + 1e-10) * sigma
        if x.ndim == 2:
            colored = colored[:, np.newaxis]
        return (x + colored).astype(x.dtype)

    def _add_corr_noise_torch(self, x, sigma_frac):
        return torch.from_numpy(
            self._add_corr_noise_np(x.numpy(), sigma_frac)
        ).to(x.dtype)

    def __repr__(self):
        return f"AddCorrelatedNoise(sigma_range={self.sigma_range}, beta={self.beta}, p={self.p})"


class AddGaussianNoise(object):
    def __init__(self, sigma=1.0, exclude_mask=False, mask_only=False, relative=False):
        self.sigma = sigma
        self.exclude_mask = exclude_mask
        self.mask_only = mask_only
        self.relative = relative
        assert not (exclude_mask and mask_only)

    def __call__(self, x, mask=None, info=None, step=None):
        exclude_mask = None
        if mask is not None:
            if self.exclude_mask:
                exclude_mask = mask
            elif self.mask_only:
                exclude_mask = ~mask
        sigma = self.sigma
        if self.relative:
            if isinstance(x, np.ndarray):
                sigma = self.sigma * (np.std(x) + 1e-10)
            else:
                sigma = self.sigma * (x.std().item() + 1e-10)
        if isinstance(x, np.ndarray):
            out = self.add_gaussian_noise_np(
                x, sigma, mask=exclude_mask)
        else:
            out = self.add_gaussian_noise_torch(
                x, sigma, mask=exclude_mask)
        return out, mask, info

    def add_gaussian_noise_np(self, x: np.ndarray, sigma: float, mask: np.ndarray = None):
        out = x.copy()
        if mask is None:
            out = np.random.normal(x, sigma).astype(out.dtype)
        else:
            out[~mask] = np.random.normal(
                out[~mask], sigma).astype(dtype=out.dtype)
        return out
    
    def add_gaussian_noise_torch(self, x: torch.Tensor, sigma: float, mask: torch.Tensor = None):
        out = x.clone()
        if mask is None:
            out += torch.randn_like(out) * sigma
        else:
            out[~mask] += torch.randn_like(out[~mask]) * sigma
        return out
    
class RandomTransform():
    def __init__(self, transforms, p=None):
        self.transforms = transforms
        self.p = p
    def __call__(self, x, mask=None, info=None):
        t = np.random.choice(self.transforms, p=self.p)
        if 'random_transform' in info:
            info['random_transform'].append(str(t))
        else:
            info['random_transform'] = [str(t)]
        x, mask, info = t(x, mask=mask, info=info)
        return x, mask, info
    def __repr__(self):
        return f"RandomTransform(p={self.p}"
    

class FillNans():
    """
    Fill NaN values in the input data.
    """
    def __init__(self, interpolate=False):
        self.interpolate = interpolate
    def __call__(self, x, mask=None, info=None, step=None):
        if isinstance(x, np.ndarray):
            x = self.fill_nan_np(x, interpolate=self.interpolate)
        else:
            raise NotImplementedError
        
        print("nans: ", np.sum(np.isnan(x)))
        return x, mask, info
    
    def fill_nan_np(self, x:np.ndarray, interpolate:bool=True):
        print("shape: ", x.shape)
        non_nan_indices = np.where(~np.isnan(x))[0]
        nan_indices = np.where(np.isnan(x))[0]
        if len(nan_indices) and len(non_nan_indices):
            if interpolate:
                # Interpolate NaN values using linear interpolation
                interpolated_values = np.interp(nan_indices, non_nan_indices, x[non_nan_indices])
                # Replace NaNs with interpolated values
                x[nan_indices] = interpolated_values
            else:
                x[nan_indices] = 0
        return x
    def __repr__(self):
        return f"FillNans(interpolate={self.interpolate})"
    

class SmoothSpectraGaussian():
    def __init__(self, sigma=35):
        self.sigma = sigma

    def __call__(self, x, mask=None, info=None):
        if isinstance(x, np.ndarray):
            gaussian_weight_matrix = np.exp(-0.5*(x[:,None]-x[None,:])**2/(self.sigma**2))
            smoothed_flux = np.sum(gaussian_weight_matrix*x, axis=1)/np.sum(gaussian_weight_matrix, axis=1)
            x = x / smoothed_flux
        else:
            raise NotImplementedError
        return x, mask, info



class GeneralSpectrumPreprocessor:
    """
    Generalized preprocessing class for spectra implementing wavelength correction, 
    resampling, denoising, continuum normalization, and secondary normalization
    across arbitrary wavelength sections.
    
    This class extends the LAMOST approach to handle any number of wavelength
    sections that are processed independently and then combined.
    """
    
    def __init__(self, 
                 wavelength_sections=[(3841, 5800), (5800, 8798)],
                 resample_step=0.0001,
                 median_filter_size=3,
                 polynomial_order=5,
                 rv_norm=True,
                 continuum_norm=True,
                 resample=True,
                 plot_steps=False,
                 pad_gaps=False,
                 full_wavelength_range=None,
                 fill_value=0.0,
                 section_names=None):
        """
        Initialize preprocessing parameters.
        
        Args:
            wavelength_sections (list of tuples): List of (start, end) wavelength ranges
                Example: [(2000, 3500), (4000, 5000), (6000, 8000)]. default is LAMOST sections.
            resample_step (float): Logarithmic resampling step size
            median_filter_size (int): Size of median filter window
            polynomial_order (int): Order of polynomial for continuum estimation
            rv_norm (bool): Whether to apply radial velocity correction
            continuum_norm (bool): Whether to apply continuum normalization
            plot_steps (bool): Whether to generate diagnostic plots
            pad_gaps (bool): Whether to embed valid sections in a uniform global grid, masking sections without data.
            full_wavelength_range (tuple): (start, end) defining global span of all sections when pad_gaps is True.
            fill_value (float): Background default applied to padded gaps.
            section_names (list): Optional names for each section for plotting
        """
        self.wavelength_sections = wavelength_sections
        self.resample_step = resample_step
        self.median_filter_size = median_filter_size
        self.polynomial_order = polynomial_order
        self.rv_norm = rv_norm
        self.resample = resample
        self.continuum_norm = continuum_norm
        self.plot_steps = plot_steps
        self.pad_gaps = pad_gaps
        self.full_wavelength_range = full_wavelength_range
        self.fill_value = fill_value
        
        if self.pad_gaps and self.full_wavelength_range is None:
            raise ValueError("full_wavelength_range must be provided when pad_gaps is True.")
        
        # Generate section names if not provided
        if section_names is None:
            self.section_names = [f"Section_{i+1}_({start}-{end})" 
                                for i, (start, end) in enumerate(wavelength_sections)]
        else:
            self.section_names = section_names
            
        self.n_sections = len(wavelength_sections)
        
        # Validate inputs
        if len(self.section_names) != self.n_sections:
            raise ValueError("Number of section names must match number of wavelength sections")

    def __call__(self, spectrum, mask=None, info=dict()):
        """
        Apply full preprocessing pipeline to input spectrum.
        
        Args:
            spectrum (np.ndarray or torch.Tensor): Input spectrum flux values
            mask (np.ndarray): Optional mask for bad pixels
            info (dict): Dictionary containing 'wavelength' and optionally 'RV', 'obsid'
        
        Returns:
            tuple: (preprocessed_spectrum, mask, updated_info)
        """
        if len(spectrum.shape) == 2 and spectrum.shape[0] == 1:
            spectrum = spectrum.squeeze(0)
        # Convert to numpy if torch tensor
        if torch.is_tensor(spectrum):
            spectrum = spectrum.numpy()
            
        wavelength = info['wavelength']
        if len(wavelength.shape) == 2 and wavelength.shape[0] == 1:
            wavelength = wavelength.squeeze(0)
        
        # Initialize plotting if requested
        if self.plot_steps:
            fig, axes = self._setup_plots()
            self._plot_original_spectrum(axes[0], wavelength, spectrum, info.get('obsid', 'Unknown'))
        
        # 1. Wavelength Correction
        if self.rv_norm and 'RV' in info:
            corrected_wavelength = self._wavelength_correction(wavelength, info['RV'])
        else:
            corrected_wavelength = wavelength.copy()
            
        # info['corrected_wavelength'] = corrected_wavelength
        
        global_log_wave = None
        global_wavelengths = None
        combined_spectrum = None
        gap_mask = None
        
        if self.pad_gaps:
            log_start = np.log10(self.full_wavelength_range[0])
            log_end = np.log10(self.full_wavelength_range[1])
            global_log_wave = np.arange(log_start, log_end, self.resample_step)
            global_wavelengths = 10 ** global_log_wave
            
            combined_spectrum = np.full(len(global_wavelengths), self.fill_value, dtype=spectrum.dtype)
            gap_mask = np.ones(len(global_wavelengths), dtype=bool) # True means missing
        
        # 2. Process each wavelength section independently
        processed_sections = []
        section_info = {}
        
        for i, (section_range, section_name) in enumerate(zip(self.wavelength_sections, self.section_names)):
            # Extract section
            section_mask = ((corrected_wavelength >= section_range[0]) & 
                          (corrected_wavelength <= section_range[1]))
            
            if not np.any(section_mask):
                continue
                
            section_wavelength = corrected_wavelength[section_mask]
            section_spectrum = spectrum[section_mask].squeeze()
            
            if self.plot_steps:
                self._plot_section_step(axes[1], i, section_wavelength, section_spectrum, 
                                      section_name, "After Wavelength Correction")
            
            if self.pad_gaps:
                # Find log indices matching current segment
                log_wave_start = np.log10(section_range[0])
                log_wave_end = np.log10(section_range[1])
                
                # Approximate indices (could use np.searchsorted as well)
                start_idx = max(0, int(np.floor((log_wave_start - log_start) / self.resample_step)))
                end_idx = min(len(global_log_wave), int(np.ceil((log_wave_end - log_start) / self.resample_step)))
                
                # Extract exact subset of wavelengths that will be processed
                target_wavelengths = global_wavelengths[start_idx:end_idx]
                
                # We overwrite the section_range to exactly match the global grid subset bounds
                adjusted_section_range = (target_wavelengths[0], target_wavelengths[-1])
                
                # Process this section through the pipeline (resampling it to target_wavelengths size implicitly)
                processed_section = self._process_section(
                    section_spectrum, section_wavelength, adjusted_section_range, 
                    section_name, i, axes if self.plot_steps else None
                )
                
                # Since lengths might slightly miss due to floating point precision in arange inside resample
                # Force resample size to match targeted global array subset precisely if necessary
                if len(processed_section) != len(target_wavelengths):
                     interpolator = interpolate.interp1d(
                        np.linspace(log_wave_start, log_wave_end, len(processed_section)),
                        processed_section,
                        kind='linear',
                        fill_value="extrapolate"
                     )
                     processed_section = interpolator(global_log_wave[start_idx:end_idx])
                     
                combined_spectrum[start_idx:end_idx] = processed_section
                gap_mask[start_idx:end_idx] = False # Mark as present
            else:
                # Process this section through the pipeline
                processed_section = self._process_section(
                    section_spectrum, section_wavelength, section_range, 
                    section_name, i, axes if self.plot_steps else None
                )
                processed_sections.append(processed_section)
        
        # 3. Combine all processed sections
        if self.pad_gaps:
            info.update(section_info)
            # Secondary normalization only over valid portions (where gap_mask is False)
            valid_idx = ~gap_mask
            if np.any(valid_idx):
                tmp_spectrum = combined_spectrum[valid_idx]
                tmp_spectrum = self._secondary_normalization(tmp_spectrum)
                combined_spectrum[valid_idx] = tmp_spectrum
                
            # If standard mask is present, combine gap_mask
            if mask is not None:
                # If padding changes shape, we ignore old mask. Gap mask dominates.
                mask = gap_mask
            else:
                mask = gap_mask
        else:
            if processed_sections:
                combined_spectrum = np.concatenate(processed_sections)
                info.update(section_info)

                # 4. Secondary Normalization
                combined_spectrum = self._secondary_normalization(combined_spectrum)
            else:
                raise ValueError("No valid wavelength sections found in the spectrum")
        
        if self.plot_steps:
            obsid = info['apogee_id'] if 'apogee_id' in info else info.get('obsid', 'Unknown')
            self._finalize_plots(fig, obsid)
        
        return combined_spectrum[None, :], mask, info

    def _process_section(self, section_spectrum, section_wavelength, section_range, 
                        section_name, section_idx, axes=None):
        """
        Process a single wavelength section through the full pipeline.
        """
        current_spectrum = section_spectrum.copy()
        # 1. Linear Interpolation Resampling
        if self.resample:
            current_spectrum = self._linear_interpolation_resample(
                current_spectrum, section_wavelength, section_range
            )
        
        if axes is not None:
            self._plot_section_step(axes[2], section_idx, np.arange(len(current_spectrum)), 
                                  current_spectrum, section_name, "After Resampling")
        
        # 2. Denoising (Median Filtering)
        current_spectrum = self._median_filter_denoise(current_spectrum)
        
        if axes is not None:
            self._plot_section_step(axes[3], section_idx, np.arange(len(current_spectrum)), 
                                  current_spectrum, section_name, "After Denoising")
        
        # 3. Continuum Normalization
        if self.continuum_norm:
            current_spectrum = self._continuum_normalization(current_spectrum)
            
            if axes is not None:
                self._plot_section_step(axes[4], section_idx, np.arange(len(current_spectrum)), 
                                      current_spectrum, section_name, "After Continuum Normalization")
        
        
        
        return current_spectrum

    def _wavelength_correction(self, wavelength, radial_velocity):
        """
        Correct wavelength based on radial velocity.
        λ′ = λ * (1 + RV/c)
        """
        c = 299792.458  # Speed of light in km/s
        return wavelength * (1 + radial_velocity / c)

    def _linear_interpolation_resample(self, spectrum, wavelength, wave_range):
        """
        Resample spectrum using linear interpolation in logarithmic space.
        """
        # Create logarithmic wavelength grid
        log_wave_start = np.log10(wave_range[0])
        log_wave_end = np.log10(wave_range[1])
        new_log_wavelengths = np.arange(
            log_wave_start, 
            log_wave_end, 
            self.resample_step
        )
        new_wavelengths = 10 ** new_log_wavelengths
        
        # Interpolate spectrum
        interpolator = interpolate.interp1d(
            wavelength, 
            spectrum, 
            kind='linear', 
            fill_value='extrapolate'
        )
        resampled_spectrum = interpolator(new_wavelengths)
        
        return resampled_spectrum

    def _median_filter_denoise(self, spectrum):
        """
        Apply median filtering for noise reduction.
        """
        return medfilt(spectrum, kernel_size=self.median_filter_size)

    def _continuum_normalization(self, spectrum):
        """
        Estimate and normalize continuum using polynomial fitting.
        """
        x = np.arange(len(spectrum))
        poly_coeffs = np.polyfit(x, spectrum, deg=self.polynomial_order)
        continuum = np.polyval(poly_coeffs, x)
        
        # Avoid division by zero
        continuum = np.where(continuum == 0, 1e-10, continuum)
        normalized_spectrum = spectrum / continuum
        
        return normalized_spectrum

    def _secondary_normalization(self, spectrum):
        """
        Secondary normalization with outlier replacement and z-score transformation.
        """
        mu = np.mean(spectrum)
        sigma = np.std(spectrum)
        
        # Handle case where sigma is zero
        if sigma == 0:
            return np.zeros_like(spectrum)
        
        # Replace outliers
        spectrum = np.where(
            (spectrum < mu - 3*sigma) | (spectrum > mu + 3*sigma), 
            mu, 
            spectrum
        )
        
        # Z-score transformation
        normalized_spectrum = (spectrum - mu) / sigma
        
        return normalized_spectrum

    def _setup_plots(self):
        """
        Setup the plotting grid for diagnostic plots.
        """
        n_rows = 6
        n_cols = max(2, self.n_sections)  # At least 2 columns, more if needed
        
        fig, axes = plt.subplots(n_rows, n_cols, 
                               figsize=(15 * n_cols, 4 * n_rows))
        
        # Ensure axes is always 2D
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        elif n_cols == 1:
            axes = axes.reshape(-1, 1)
            
        return fig, axes

    def _plot_original_spectrum(self, ax_row, wavelength, spectrum, obsid):
        """
        Plot the original spectrum across the full row.
        """
        # Use the first subplot of the row for the full spectrum
        ax_row[0].plot(wavelength.squeeze(), spectrum.squeeze())
        ax_row[0].set_title(f"Original Spectrum - {obsid}")
        ax_row[0].set_xlabel("Wavelength (Å)")
        ax_row[0].set_ylabel("Flux")
        
        # Hide other subplots in the first row if not needed
        for i in range(1, len(ax_row)):
            ax_row[i].set_visible(False)

    def _plot_section_step(self, ax_row, section_idx, x_data, y_data, section_name, step_name):
        """
        Plot a processing step for a specific section.
        """
        if section_idx < len(ax_row):
            ax_row[section_idx].plot(x_data, y_data, label=section_name)
            ax_row[section_idx].set_title(f"{step_name} - {section_name}")
            ax_row[section_idx].set_xlabel("Index" if step_name != "After Wavelength Correction" else "Wavelength (Å)")
            ax_row[section_idx].set_ylabel("Flux")

    def _finalize_plots(self, fig, obsid):
        """
        Finalize and save the diagnostic plots.
        """
        fig.suptitle(f"General Spectrum Preprocessing - {obsid}", fontsize=16)
        plt.tight_layout()
        
        # Try to save the plot, but don't fail if the directory doesn't exist
        try:
            plt.savefig(f'/data/lightSpec/images/general_spectrum_{obsid}_preprocessing.png', dpi=150, bbox_inches='tight')
        except:
            print(f"Could not save plot for {obsid}")
        
        plt.show()

    def get_section_bounds(self):
        """
        Get the wavelength bounds for each section after resampling.
        
        Returns:
            list: List of tuples with (start_idx, end_idx) for each section in combined spectrum
        """
        bounds = []
        current_idx = 0
        
        for section_range in self.wavelength_sections:
            # Calculate expected length after resampling
            log_wave_start = np.log10(section_range[0])
            log_wave_end = np.log10(section_range[1])
            n_points = int((log_wave_end - log_wave_start) / self.resample_step)
            
            bounds.append((current_idx, current_idx + n_points))
            current_idx += n_points
            
        return bounds

    def __repr__(self):
        return (f"GeneralSpectrumPreprocessor("
                f"wavelength_sections={self.wavelength_sections}, "
                f"n_sections={self.n_sections}, "
                f"resample_step={self.resample_step})")

class ACF():
    def __init__(self, max_lag_day=None, day_cadence=1/48,
                   max_len=None, normalize=True):
        self.max_lag_day = max_lag_day
        self.day_cadence = day_cadence
        self.max_len = max_len
        self.normalize = normalize

    def __call__(self, x, mask=None, info=None, step=None):
        if isinstance(x, np.ndarray):
            if self.normalize:
                # x = x / np.median(x) - 1
                cadence_minute = info.get('cadence_min', 30)
                cadence_minute = cadence_minute  or 30
                window_size = 60 * 24 / cadence_minute # create 1 day window
                if window_size % 2 == 0:
                    window_size += 1
                x_smooth = savgol(x, window_size, 1, mode='mirror', axis=0)
                x_norm = (x_smooth - np.mean(x_smooth)) / np.std(x_smooth)
            else:
                x_norm = x
            if len(x_norm.shape) > 1:
                x_norm = x_norm.squeeze()
            if self.max_lag_day is None:
                acf = A(x_norm, nlags=len(x_norm))

            else:
                acf = A(x_norm, nlags=self.max_lag_day/self.day_cadence - 1)
            # if mask is not None:
                # acf[mask] = np.nan
            if self.max_len is not None and (len(acf) < self.max_len):
                acf = np.pad(acf, ((0, self.max_len - len(acf))))
            acf = (acf - acf.mean()) / acf.std()
            info['acf'] = acf[None]

        else:
            raise NotImplementedError
        return x, mask, info
    def __repr__(self):
        return f"ACF(max_lag={self.max_lag_day})"

class FFT():
    def __init__(self, use_magnitude=True, log_scale=True, seq_len=None, normalize=True):
        self.use_magnitude = use_magnitude
        self.log_scale = log_scale
        self.seq_len = seq_len
        self.normalize = normalize
        
    def __call__(self, x, mask=None, info=None):
        if isinstance(x, np.ndarray):
            if self.normalize:
                cadence_minute = info.get('cadence_min', 30) # default is 30 minutes cadence (Kepler)
                cadence_minute = cadence_minute  or 30
                window_size = 60 * 24 / cadence_minute # create 1 day window
                if window_size % 2 == 0:
                    window_size += 1
                x = savgol(x, window_size, 1, mode='mirror', axis=0)
                x = (x - np.mean(x)) / np.std(x)
            # Compute FFT
            fft_result = np.fft.rfft(x.squeeze())
            
            # Use magnitude or power spectrum
            if self.use_magnitude:
                freq_features = np.abs(fft_result)
            else:
                freq_features = np.abs(fft_result)**2
                
            # Apply log scaling if enabled
            if self.log_scale:
                freq_features = np.log1p(freq_features)
            
            # Ensure output length matches input by using interpolation
            target_length = self.seq_len or len(x)
            current_length = len(freq_features)
            
            if current_length != target_length:
                # Interpolate to match original array length
                positions = np.linspace(0, current_length - 1, target_length)
                freq_features = np.interp(positions, np.arange(current_length), freq_features)
            
            # Store frequency information
            if info is not None:
                info['fft_freqs'] = np.fft.rfftfreq(len(x.squeeze()))
                info['fft'] = freq_features[None]
            
            # # Combine with original features
            # x_with_freq = np.hstack((freq_features[:, None], x))
            #
            return x, mask, info
        else:
            raise NotImplementedError


class LombScargle:
    """
    Compute Lomb-Scargle periodogram using Astropy.
    Designed to replace FFT for irregular sampling.
    """
    def __init__(self, seq_len=None, max_freq=None, n_freqs=None, method='fast', normalize=True, use_magnitude=True, samples_per_peak=1):
        self.seq_len = seq_len
        self.max_freq = max_freq
        self.n_freqs = n_freqs
        self.method = method
        self.normalize = normalize
        self.use_magnitude = use_magnitude
        self.samples_per_peak = samples_per_peak
        self.uniformity_rtol = 0.05

    def __call__(self, x, mask=None, info=None):
        from astropy.timeseries import LombScargle as AstropyLS
        
        info = info if info is not None else {}
        # print("DEBUG: Entered LombScargle.__call__")
        
        # Determine time
        t = None
        # print("DEBUG: Entered LombScargle.__call__")
        
        if 'time' in info and info['time'] is not None:
             t = info['time']
             if len(t) != len(x):
                 pass 
        elif 'time_minutes' in info and info['time_minutes'] is not None:
             t = info['time_minutes']
        
        if t is None:
            t = np.arange(len(x))

        y = x.flatten()
        L = min(len(y), len(t))
        if L < len(y): y = y[:L]
        if L < len(t): t = t[:L]

        valid = np.isfinite(y) & np.isfinite(t)
        if mask is not None:
             m_flat = mask.flatten()
             if len(m_flat) > L: m_flat = m_flat[:L]
             valid = valid & (~m_flat).astype(bool)

        t_clean = t[valid]
        y_clean = y[valid]
        
        if len(y_clean) < 3:
             power = np.zeros(self.seq_len or len(x))
        else:
            # [NEW] Apply SavGol smoothing and normalization to match FFT class
            if self.normalize:
                cadence_minute = info.get('cadence_min', 30) or 30
                window_size = 60 * 24 / cadence_minute # create 1 day window
                if window_size % 2 == 0:
                    window_size += 1
                
                # Check if we have enough points for the window
                if len(y_clean) > window_size:
                    try:
                        y_smooth = savgol(y_clean, int(window_size), 1, mode='mirror', axis=0)
                        y_clean = (y_smooth - np.mean(y_smooth)) / np.std(y_smooth)
                    except Exception as e:
                        # Fallback if savgol fails
                        y_clean = (y_clean - np.mean(y_clean)) / np.std(y_clean)
                else:
                     y_clean = (y_clean - np.mean(y_clean)) / np.std(y_clean)

            try:
                # Check for uniformity (tolerance 0.05)
                dt = np.diff(t_clean)
                is_uniform = False
                is_on_grid = False
                median_dt = 1.0
                
                if len(dt) > 0:
                    median_dt = np.median(dt)
                    if median_dt > 0:
                        is_uniform = np.allclose(dt, median_dt, rtol=self.uniformity_rtol)
                        
                        if not is_uniform:
                            # Check if on-grid (gapped but aligned)
                            # Align relative to the first timestamp
                            t_rel = t_clean - t_clean[0]
                            steps = t_rel / median_dt
                            rounded_steps = np.round(steps)
                            deviations = np.abs(steps - rounded_steps)
                            
                            if np.all(deviations < 0.05):
                                is_on_grid = True
                    else:
                        is_uniform = True

                if is_uniform:
                    # Case 1: Perfectly uniform - FASTEST
                    info['ls_method_used'] = 'fft_uniform'
                    fft_result = np.fft.rfft(y_clean)
                    if self.use_magnitude:
                        power = np.abs(fft_result)
                    else:
                        power = np.abs(fft_result)**2
                        
                elif is_on_grid:
                    # Case 2: Gapped but Grid-Aligned - FAST
                    # Construct uniform grid and fill gaps
                    n_steps = int(np.round((t_clean[-1] - t_clean[0]) / median_dt)) + 1
                    
                    if n_steps < 10 * len(y_clean) and n_steps < 1_000_000:
                        info['ls_method_used'] = 'fft_grid'
                        y_grid = np.zeros(n_steps, dtype=y_clean.dtype)
                        
                        indices = np.round((t_clean - t_clean[0]) / median_dt).astype(int)
                        indices = np.clip(indices, 0, n_steps - 1)
                        
                        y_grid[indices] = y_clean
                        
                        # Apply FFT
                        fft_result = np.fft.rfft(y_grid)
                        if self.use_magnitude:
                            power = np.abs(fft_result)
                        else:
                            power = np.abs(fft_result)**2
                    else:
                         ls = AstropyLS(t_clean, y_clean)
                         frequency, power = ls.autopower(method=self.method, 
                                                       maximum_frequency=self.max_freq,
                                                       samples_per_peak=self.samples_per_peak)
                else:
                    # Case 3: True Non-Uniformity - SLOW
                    info['ls_method_used'] = 'astropy_ls'
                    ls = AstropyLS(t_clean, y_clean)
                    frequency, power = ls.autopower(method=self.method, 
                                                  samples_per_peak=self.samples_per_peak,
                                                  maximum_frequency=self.max_freq)
                
                if self.use_magnitude and not is_uniform and not is_on_grid:
                     power = np.abs(power)
                     power = np.sqrt(power) 
                     
            except Exception as e:
                import traceback
                print(f"LS Error: {e}")
                traceback.print_exc()
                info['ls_method_used'] = 'error'
                power = np.zeros(self.seq_len or len(x))

        # Interpolate to seq_len
        target_len = self.seq_len or len(x)
        current_len = len(power)
        
        if current_len != target_len:
             positions = np.linspace(0, current_len - 1, target_len)
             power_interp = np.interp(positions, np.arange(current_len), power)
        else:
             power_interp = power
        
        # Update info with both names for compatibility
        info['ls_power'] = power_interp[None] 
        info['fft'] = power_interp[None] 
        
        return x, mask, info

    def __repr__(self):
        return f"LombScargle(seq_len={self.seq_len}, method='{self.method}')"

class RandomSector:
    """
    Randomly select a sector from TESS data based on sector information in metadata.
    For multi-sector data, this selects data points corresponding to a single random sector.
    """
    def __init__(self, min_sector_length=100, max_sector=None):
        """
        Initialize RandomSector transform.
        
        Args:
            min_sector_length (int): Minimum number of data points required for a sector to be valid
            max_sector (int, optional): Maximum allowed sector number. Sectors above this will be filtered out
        """
        self.min_sector_length = min_sector_length
        self.max_sector = max_sector

    def __call__(self, x, mask=None, info=None):
        if info is None:
            info = {}
        if isinstance(x, np.ndarray):
            return self._select_sector_numpy(x, mask=mask, info=info)
        elif isinstance(x, torch.Tensor):
            return self._select_sector_torch(x, mask=mask, info=info)
        else:
            raise TypeError("Input must be either a numpy array or a PyTorch tensor")

    def _select_sector_numpy(self, x, mask=None, info=None):
        if info is None:
            info = {}
            
        # Check if we have sector information
        if 'SECTOR' not in info or info['SECTOR'] is None:
            # No sector info available, return original data
            info['sector_transform_applied'] = False
            info['selected_sector'] = None
            return x, mask, info
        
        # Parse sector information
        sectors_info = info['SECTOR']
        if isinstance(sectors_info, str):
            # Parse string like "1,2,3" or "1-3"
            sectors_info = self._parse_sector_string(sectors_info)
        elif isinstance(sectors_info, (list, np.ndarray)):
            sectors_info = np.asarray(sectors_info)
        else:
            # Single sector
            sectors_info = [sectors_info]
        
        # Filter sectors based on max_sector if specified
        if self.max_sector is not None:
            sectors_info = [s for s in sectors_info if s <= self.max_sector]
            info['filtered_sectors'] = sectors_info
            
            # If no valid sectors remain after filtering
            if len(sectors_info) == 0:
                info['sector_transform_applied'] = False
                info['selected_sector'] = None
                info['filter_reason'] = f'All sectors exceed max_sector={self.max_sector}'
                return x, mask, info
        
        # If only one sector, return original data
        if len(sectors_info) <= 1:
            info['sector_transform_applied'] = False
            info['selected_sector'] = sectors_info[0] if len(sectors_info) == 1 else None
            return x, mask, info
        
        # For multi-sector data, we need to identify sector boundaries
        # This is a simplified approach - in practice, you might need more sophisticated sector boundary detection

        time_array = info.get('time', None)
        if time_array is not None:
            time_array = np.asarray(time_array)
            
            # Simple approach: divide time array into roughly equal segments based on number of sectors
            n_sectors = len(sectors_info)
            sector_length = len(time_array) // n_sectors
            
            # Find sectors with sufficient data
            valid_sectors = []
            for i, sector in enumerate(sectors_info):
                start_idx = i * sector_length
                end_idx = (i + 1) * sector_length if i < n_sectors - 1 else len(time_array)
                
                if end_idx - start_idx >= self.min_sector_length:
                    valid_sectors.append((sector, start_idx, end_idx))
            
            if len(valid_sectors) == 0:
                # No valid sectors, return original
                info['sector_transform_applied'] = False
                info['selected_sector'] = None
                return x, mask, info
            
            # Randomly select a valid sector
            selected_sector, start_idx, end_idx = valid_sectors[np.random.randint(len(valid_sectors))]
            
            # Extract data for the selected sector
            x_sector = x[start_idx:end_idx]
            info['time'] = time_array[start_idx:end_idx]
            info['time'] = info['time'] - info['time'][0] #relative time
            
            if mask is not None:
                mask = mask[start_idx:end_idx]
            
            info['sector_transform_applied'] = True
            info['selected_sector'] = selected_sector
            info['sector_start_idx'] = start_idx
            info['sector_end_idx'] = end_idx
            info['original_length'] = len(x)
            
            return x_sector, mask, info
        else:
            # No time information available, cannot determine sector boundaries
            info['sector_transform_applied'] = False
            info['selected_sector'] = None
            return x, mask, info

    def _select_sector_torch(self, x, mask=None, info=None):
        if info is None:
            info = {}
            
        # Convert to numpy for processing, then back to torch
        x_np = x.cpu().numpy() if isinstance(x, torch.Tensor) else x
        mask_np = mask.cpu().numpy() if mask is not None and isinstance(mask, torch.Tensor) else mask
        
        x_sector, mask_sector, info = self._select_sector_numpy(x_np, mask=mask_np, info=info)
        
        # Convert back to torch tensors
        x_sector = torch.from_numpy(x_sector).to(x.device) if isinstance(x_sector, np.ndarray) else x_sector
        if mask_sector is not None and isinstance(mask_sector, np.ndarray):
            mask_sector = torch.from_numpy(mask_sector).to(mask.device)
        
        return x_sector, mask_sector, info

    def _parse_sector_string(self, sectors_str):
        """Parse sector string like '1,2,3' or '1-3' into list of integers."""
        sectors_str = str(sectors_str).strip()
        
        if '-' in sectors_str and ',' not in sectors_str:
            # Range format like "1-3"
            start, end = map(int, sectors_str.split('-'))
            return list(range(start, end + 1))
        elif ',' in sectors_str:
            # Comma-separated format like "1,2,3"
            return [int(s.strip()) for s in sectors_str.split(',')]
        else:
            # Single sector
            return [int(sectors_str)]

    def __repr__(self):
        return f"RandomSector(min_sector_length={self.min_sector_length}, max_sector={self.max_sector})"


class SectorNormalizer():
    """
    Normalizes each sector independently and creates validity mask for gaps
    """
    def __init__(self, gap_threshold=0.5, min_sector_size=10, method='median'):
        super(SectorNormalizer, self).__init__()
        self.gap_threshold = gap_threshold  # days for TESS
        self.min_sector_size = min_sector_size
        self.method = method  # 'median' or 'mean'
    
    def _find_sectors(self, time_array):
        """Identify sector boundaries based on time gaps"""
        if len(time_array) < 2:
            return [(0, len(time_array))]
        
        time_diffs = np.diff(time_array)
        gap_indices = np.where(time_diffs > self.gap_threshold)[0]
        
        sectors = []
        start = 0
        for gap_idx in gap_indices:
            end = gap_idx + 1
            if end - start >= self.min_sector_size:
                sectors.append((start, end))
            start = end
        
        # Add final sector
        if len(time_array) - start >= self.min_sector_size:
            sectors.append((start, len(time_array)))
        
        return sectors
    
    def __call__(self, x, mask=None, info=dict()):

        flux = x
        time = info['time']
         
        # Convert to numpy if needed
        if isinstance(flux, torch.Tensor):
            flux_np = flux.detach().cpu().numpy()
            time_np = time.detach().cpu().numpy() if isinstance(time, torch.Tensor) else time
            is_torch = True
        else:
            flux_np = flux.copy()
            time_np = time.copy()
            is_torch = False
        
        # Initialize mask if not provided
        if mask is None:
            mask = np.ones(len(flux_np), dtype=bool)
        elif isinstance(mask, torch.Tensor):
            mask = mask.detach().cpu().numpy()
        
        # Find sectors
        sectors = self._find_sectors(time_np)
        
        # Normalize each sector
        normalized_flux = np.full_like(flux_np, np.nan)
        
        for start, end in sectors:
            sector_flux = flux_np[start:end]
            
            if self.method == 'median':
                center = np.nanmedian(sector_flux)
                scale = np.nanstd(sector_flux)
            else:  # mean
                center = np.nanmean(sector_flux)
                scale = np.nanstd(sector_flux)
            
            if scale > 0:
                normalized_flux[start:end] = (sector_flux - center) / scale
            else:
                normalized_flux[start:end] = sector_flux - center
        
        # Update mask to mark gaps
        valid_mask = ~np.isnan(normalized_flux)
        mask = mask & valid_mask
        
        # Replace NaNs with 0 for compatibility
        normalized_flux = np.nan_to_num(normalized_flux, 0)
        
        # Store sector info
        info['sectors'] = sectors
        info['n_sectors'] = len(sectors)
        
        # Convert back to original type
        if is_torch:
            normalized_flux = torch.from_numpy(normalized_flux).float()
            mask = torch.from_numpy(mask).bool()
        
        return normalized_flux, mask, info
    
    def __repr__(self):
        return f"SectorNormalizer(gap_threshold={self.gap_threshold}, method={self.method})"


class ValidDataCropper():
    """
    Intelligent cropping that avoids gaps and ensures minimum valid data fraction
    """
    def __init__(self, crop_size, min_valid_fraction=0.8, strategy='weighted'):
        super(ValidDataCropper, self).__init__()
        self.crop_size = crop_size
        self.min_valid_fraction = min_valid_fraction
        self.strategy = strategy  # 'weighted', 'sector_aware', or 'random'
    
    def _compute_valid_density(self, mask, window_size):
        """Compute rolling window of valid data density"""
        if isinstance(mask, torch.Tensor):
            mask_np = mask.detach().cpu().numpy().astype(float)
        else:
            mask_np = mask.astype(float)
        
        # Use convolution for efficient rolling mean
        kernel = np.ones(window_size) / window_size
        density = np.convolve(mask_np, kernel, mode='valid')
        return density
    
    def _get_valid_crop_positions(self, mask, sectors=None):
        """Get all valid positions where crop would have enough valid data"""
        valid_positions = []
        densities = []
        
        max_start = len(mask) - self.crop_size
        if max_start < 0:
            return [], []
        
        if self.strategy == 'sector_aware' and sectors is not None:
            # Only crop within sectors
            for start, end in sectors:
                sector_len = end - start
                if sector_len >= self.crop_size:
                    for pos in range(start, min(end - self.crop_size + 1, max_start + 1)):
                        crop_mask = mask[pos:pos + self.crop_size]
                        valid_frac = np.mean(crop_mask)
                        if valid_frac >= self.min_valid_fraction:
                            valid_positions.append(pos)
                            densities.append(valid_frac)
        else:
            # Check all positions
            density = self._compute_valid_density(mask, self.crop_size)
            for i, d in enumerate(density):
                if d >= self.min_valid_fraction:
                    valid_positions.append(i)
                    densities.append(d)
        
        return valid_positions, densities
    
    def __call__(self, x, mask=None, info=dict()):
        if mask is None:
            mask = np.ones(len(x), dtype=bool) if isinstance(x, np.ndarray) else torch.ones(len(x), dtype=torch.bool)
        
        # Get valid crop positions
        sectors = info.get('SECTORS', None)
        print('Cropper: ', x.shape, sectors)
        valid_positions, densities = self._get_valid_crop_positions(mask, sectors)
        
        if len(valid_positions) == 0:
            # No valid position found, return empty or raise warning
            info['crop_warning'] = 'No valid crop position found'
            if isinstance(x, torch.Tensor):
                return torch.zeros(self.crop_size), torch.zeros(self.crop_size, dtype=torch.bool), info
            else:
                return np.zeros(self.crop_size), np.zeros(self.crop_size, dtype=bool), info
        
        # Select crop position based on strategy
        if self.strategy == 'weighted':
            # Sample weighted by density
            densities = np.array(densities)
            weights = densities / densities.sum()
            crop_start = np.random.choice(valid_positions, p=weights)
        else:
            # Random selection from valid positions
            crop_start = np.random.choice(valid_positions)
        
        # Perform crop
        crop_end = crop_start + self.crop_size
        
        if isinstance(x, torch.Tensor):
            x_cropped = x[crop_start:crop_end]
            mask_cropped = mask[crop_start:crop_end]
        else:
            x_cropped = x[crop_start:crop_end]
            mask_cropped = mask[crop_start:crop_end]
        
        # Update info
        info['crop_start'] = crop_start
        info['crop_valid_fraction'] = np.mean(mask_cropped.detach().cpu().numpy() if isinstance(mask_cropped, torch.Tensor) else mask_cropped)
        
        return x_cropped, mask_cropped, info
    
    def __repr__(self):
        return f"ValidDataCropper(crop_size={self.crop_size}, min_valid_fraction={self.min_valid_fraction}, strategy={self.strategy})"


# Example usage for composition
class TESSPreprocessor():
    """
    Complete preprocessing pipeline for TESS data
    """
    def __init__(self, gap_threshold=0.5, crop_size=1000, min_valid_fraction=0.8):
        self.normalizer = SectorNormalizer(gap_threshold=gap_threshold)
        self.cropper = ValidDataCropper(crop_size=crop_size, min_valid_fraction=min_valid_fraction)
    
    def __call__(self, x, mask=None, info=dict()):
        # First normalize sectors and create mask
        flux_norm, mask, info = self.normalizer(x, None, info)
        
        # Then crop with valid data awareness
        # flux_cropped, mask_cropped, info = self.cropper(flux_norm, mask, info)
        
        return flux_norm, mask, info

# Helper transform to bin spectrum and wavelength
class BinSpectrum:
    def __init__(self, bin_factor=2.0):
        self.bin_factor = float(bin_factor)
        
    def __call__(self, x, mask=None, info=None):
        if self.bin_factor <= 1.0001:
            return x, mask, info
            
        flux = x
        if isinstance(flux, torch.Tensor):
            flux = flux.numpy()
        
        flux = flux.squeeze()
        original_ndim = x.ndim
        
        n = len(flux)
        new_n = int(n / self.bin_factor)
        
        # New Indices
        old_indices = np.arange(n)
        new_indices = np.linspace(0, n-1, new_n)
        
        # Linear Interpolate Flux -> Float32
        flux_binned = np.interp(new_indices, old_indices, flux).astype(np.float32)
        
        # Wavelength
        if info is not None and 'wavelength' in info:
            wave = info['wavelength']
            if isinstance(wave, torch.Tensor): wave = wave.numpy()
            if wave.ndim > 1: wave = wave.squeeze()
            if len(wave) == n:
                wave_binned = np.interp(new_indices, old_indices, wave).astype(np.float32)
                info['wavelength'] = wave_binned
            
        if original_ndim == 2:
            flux_binned = flux_binned[None, :]
            
        return flux_binned, mask, info

# Helper transform for fixed length (required for ViT)
class PadOrCrop:
    def __init__(self, target_len=2048):
        self.target_len = target_len
        
    def __call__(self, x, mask=None, info=None):
        if isinstance(x, np.ndarray):
            l = x.shape[-1]
            pad_width = 0
            if l < self.target_len:
                pad_width = self.target_len - l
                if x.ndim == 1:
                    x = np.pad(x, (0, pad_width), 'constant')
                else:
                    padding = [(0,0)] * (x.ndim - 1) + [(0, pad_width)]
                    x = np.pad(x, padding, 'constant')
            elif l > self.target_len:
                x = x[..., :self.target_len]
            
            if info is not None and 'wavelength' in info:
                wave = info['wavelength']
                if isinstance(wave, np.ndarray):
                    wl = len(wave)
                    if wl < self.target_len:
                        w_pad = self.target_len - wl
                        # Pad wavelength with NaN to indicate no data (avoid plotting 0)
                        if not np.issubdtype(wave.dtype, np.floating):
                            wave = wave.astype(float)
                        info['wavelength'] = np.pad(wave, (0, w_pad), 'constant', constant_values=np.nan)
                    elif wl > self.target_len:
                        info['wavelength'] = wave[:self.target_len]

        return x, mask, info
