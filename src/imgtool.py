"""inpainting + 标线绘制工具（纯 numpy，无 cv2/scipy）"""
import numpy as np
from PIL import Image, ImageFilter


def box_sum(a, r):
    ii = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.float64)
    ii[1:, 1:] = a.cumsum(0).cumsum(1)
    H, W = a.shape
    y0 = np.clip(np.arange(H) - r, 0, H); y1 = np.clip(np.arange(H) + r + 1, 0, H)
    x0 = np.clip(np.arange(W) - r, 0, W); x1 = np.clip(np.arange(W) + r + 1, 0, W)
    A = ii[np.ix_(y0, x0)]; B = ii[np.ix_(y0, x1)]
    C = ii[np.ix_(y1, x0)]; D = ii[np.ix_(y1, x1)]
    return D - B - C + A


def inpaint(img, mask, r=8, rounds=400):
    """boundary-growth inpainting: each pass fills mask pixels that have enough
    valid neighbours, then treats them as valid. Converts grey/black holes into
    smooth continuation of the surrounding texture."""
    arr = np.asarray(img, np.float64).copy()
    mask = mask.astype(bool)
    valid = (~mask).astype(np.float64)
    need = (2 * r + 1) ** 2 * 0.20
    filled = 0
    for _ in range(rounds):
        if valid.all():
            break
        num = np.stack([box_sum(arr[:, :, k] * valid, r) for k in range(3)], 2)
        den = box_sum(valid, r)
        ok = mask & (den > need)
        if not ok.any():
            r = max(2, r // 2); need = (2 * r + 1) ** 2 * 0.20
            if r == 2 and not (mask & (box_sum(valid, r) > 1)).any():
                break
            continue
        arr[ok] = num[ok] / den[ok][:, None]
        valid[ok] = 1.0
        mask = mask & (~ok)
        filled += ok.sum()
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
