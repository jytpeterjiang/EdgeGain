"""Features use predictions only. Evaluation excludes windows touching void labels."""
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter


def band(a, radius):
    """Find pixels whose local window contains two or more classes."""
    size = 2 * radius + 1
    a = np.asarray(a)
    if 0 <= a.min() and a.max() < 255:
        import cv2
        k = np.ones((size, size), np.uint8)
        au = a.astype(np.uint8, copy=False)
        mx = cv2.dilate(au, k, borderType=cv2.BORDER_REPLICATE)
        mn = cv2.erode(au, k, borderType=cv2.BORDER_REPLICATE)
        return mx != mn
    return maximum_filter(a, size, mode="nearest") != minimum_filter(a, size, mode="nearest")


def features(a, u, b, idx):
    """Measure uncertainty, D probability, contour distance and 5x5 disagreement."""
    if not len(idx):
        return np.empty((0, 4), dtype=np.float32)
    thin = band(a, 1)
    import cv2
    # Use the exact Euclidean distance to the predicted contour.
    distance = cv2.distanceTransform((~thin).astype(np.uint8), cv2.DIST_L2, 0).ravel()[idx]
    other = np.zeros(len(idx), np.float32)
    row, col = np.unravel_index(idx, a.shape)
    here = a[row, col]
    padded = np.pad(a, 2, mode='edge')
    for k in range(5):
        for l in range(5):
            if (k,l) != (2,2):
                other += (padded[row+k, col+l] != here)
    return np.column_stack([u.ravel()[idx], b.ravel()[idx], distance,
                            other / 24.0]).astype(np.float32)


def hist(x, c):
    return np.bincount(x.astype(np.int64, copy=False), minlength=c)


def stats(a, high, gt, selected, classes, width, fixed):
    """Accumulate class intersections and unions for separate predicted and target bands."""
    valid, safe, ground, gt_full, gt_band = fixed
    out = np.where(selected, high, a)
    pred_band = band(out, width) & safe
    good = valid & (out == gt)
    base_good = valid & (a == gt)
    head = [selected.sum(), (selected & valid).sum(), (valid & (out != a)).sum(),
            (good & ~base_good).sum(), (base_good & ~good).sum()]
    parts = [np.array(head, dtype=np.int64)]
    for pm, gm, target in ((valid, valid, gt_full), (pred_band, ground, gt_band)):
        inter = hist(out[pm & gm & good], classes)
        union = hist(out[pm], classes) + target - inter
        parts.extend((inter, union))
    return np.concatenate(parts)


def fixed_masks(gt, width, c):
    valid = gt != 255
    import cv2
    k = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    safe = cv2.dilate((~valid).astype(np.uint8), k, borderType=cv2.BORDER_REPLICATE) == 0
    ground = band(gt, width) & safe
    return valid, safe, ground, hist(gt[valid], c), hist(gt[ground], c)


def fraction(x, y):
    return float(x/y) if y else float("nan")


def metrics(arr):
    n, v, change, fixes, harms = arr[:5]
    i, z, bi, bz = np.split(arr[5:], 4)
    def mean(i, z):
        ok = z > 0
        return float(np.mean(i[ok]/z[ok])) if ok.any() else float("nan")
    return dict(selected=int(n), selected_valid=int(v), changed_valid=int(change),
                fixed=int(fixes), damaged=int(harms), net_per_100=fraction(100*(fixes-harms), v),
                mIoU=mean(i, z), boundary_mIoU=mean(bi, bz))
