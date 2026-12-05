"""Local slide-build illumination module; repository files remain unchanged.

Input: a 2-D grayscale float image in [0,1], normally long edge 2000.
Output: (same-shape float32 image in [0,1], actual parameters, failure).
Three variants: Otsu, Sauvola, background normalization + Sauvola.
Fixed scaling from the earlier 1200 px pilot; not selected using TEST scores.
"""
from __future__ import annotations
import numpy as np
import cv2
from skimage.filters import threshold_sauvola

DEFAULTS = {
    'method': 'normalized_sauvola',
    'reference_long_edge_px': 2000,
    'window_size': 85,
    'k': 0.2,
    'r': 0.5,
    'closing_size': 103,
    'gaussian_sigma': 25.0,
    'division_floor': 0.01,
    'scale_to_image_long_edge': False,
}

def _odd(n: float, low: int = 3) -> int:
    n=max(low,int(round(n)))
    return n if n%2 else n+1

def apply(image: np.ndarray, params: dict | None = None) -> tuple[np.ndarray, dict, bool]:
    used=dict(DEFAULTS)
    if params: used.update(params)
    arr=np.asarray(image)
    try:
        if arr.ndim!=2 or arr.size==0 or not np.isfinite(arr).all():
            raise ValueError('Expected a finite nonempty 2-D grayscale image')
        if arr.min() < 0.0 or arr.max() > 1.0:
            raise ValueError('Expected grayscale values in [0,1]')
        gray=arr.astype(np.float32,copy=False)
        method=str(used['method']).lower().replace('+','_').replace('-','_').replace(' ','_')
        aliases={'l1':'otsu','l2':'sauvola','adapted':'normalized_sauvola',
                 'background_sauvola':'normalized_sauvola','normalization_sauvola':'normalized_sauvola',
                 'background_normalization_sauvola':'normalized_sauvola'}
        method=aliases.get(method,method)
        used['method']=method;used['input_shape_hw']=list(gray.shape)
        scale=max(gray.shape)/float(used['reference_long_edge_px']) if used.get('scale_to_image_long_edge') else 1.0
        window=_odd(float(used['window_size'])*scale)
        closing=_odd(float(used['closing_size'])*scale)
        sigma=float(used['gaussian_sigma'])*scale
        used.update(window_size_actual=window,closing_size_actual=closing,gaussian_sigma_actual=sigma)
        if method=='otsu':
            # Same float-to-uint8 rule as the repository OCR harness.
            u8=np.round(gray*255).astype(np.uint8)
            threshold,out=cv2.threshold(u8,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
            used['otsu_threshold_uint8']=float(threshold)
            return out.astype(np.float32)/255.,used,False
        if method not in ('sauvola','normalized_sauvola'):
            raise ValueError('Unknown illumination method: '+method)
        work=gray.astype(np.float64)
        if method=='normalized_sauvola':
            bg=cv2.morphologyEx(work,cv2.MORPH_CLOSE,np.ones((closing,closing),np.uint8))
            bg=cv2.GaussianBlur(bg,(0,0),sigma)
            work=np.clip(work/np.maximum(bg,float(used['division_floor'])),0,1)
        thresholds=threshold_sauvola(work,window_size=window,k=float(used['k']),r=float(used['r']))
        out=(work>thresholds).astype(np.float32)
        return out,used,False
    except Exception as exc:
        used['error']=str(exc)
        return image,used,True
