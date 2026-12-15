import numpy as np
import cv2
from skimage.feature import hog, local_binary_pattern

IMG_SIZE = (128, 128)
CROP = 0.8


def base_features(bgr):
    bgr = cv2.resize(bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    g8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = g8.astype(np.float32) / 255.0
    f = [hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
             block_norm="L2-Hys", transform_sqrt=True),
         hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
             block_norm="L2-Hys", transform_sqrt=True)]
    h, w = hsv.shape[:2]
    ys = np.linspace(0, h, 5, dtype=int); xs = np.linspace(0, w, 5, dtype=int)
    for r in range(4):
        for c in range(4):
            hi = cv2.calcHist([hsv[ys[r]:ys[r+1], xs[c]:xs[c+1]]], [0, 1, 2], None,
                              [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
            f.append(hi / (hi.sum() + 1e-8))
    for ch, bins, rg in [(0, 36, 180), (1, 16, 256), (2, 16, 256)]:
        hi = cv2.calcHist([hsv], [ch], None, [bins], [0, rg]).flatten()
        f.append(hi / (hi.sum() + 1e-8))
    f.append(hsv.reshape(-1, 3).mean(0) / 255.0)
    f.append(hsv.reshape(-1, 3).std(0) / 255.0)
    lbp = local_binary_pattern(g8, 8, 1, "uniform")
    hi, _ = np.histogram(lbp, bins=10, range=(0, 10))
    f.append(hi / (hi.sum() + 1e-8))
    return np.concatenate(f)


def features_from_bgr(bgr):
    h, w = bgr.shape[:2]
    dh, dw = int(h * (1 - CROP) / 2), int(w * (1 - CROP) / 2)
    bgr = bgr[dh:h-dh, dw:w-dw]
    base = base_features(bgr)
    b = cv2.resize(bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)
    _, m = cv2.threshold(hsv[..., 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    extra = [np.array([m.mean() / 255.0])]
    for ch, bins, rg in [(0, 36, 180), (1, 16, 256), (2, 16, 256)]:
        hi = cv2.calcHist([hsv], [ch], m, [bins], [0, rg]).flatten()
        extra.append(hi / (hi.sum() + 1e-8))
    mm = m > 0
    extra.append(hsv[mm].mean(0) / 255.0 if mm.any() else np.zeros(3))
    return np.concatenate([base] + extra).astype(np.float32)


def rotate(bgr, angle):
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT)


AUG_TRAIN = ["orig", "flip", 12, -12]
AUG_NONE = ["orig"]


def apply_aug(bgr, a):
    if a == "orig":
        return bgr
    if a == "flip":
        return cv2.flip(bgr, 1)
    return rotate(bgr, a)


def make_xy(frame, augs):
    X, y = [], []
    for p, lab in zip(frame.path, frame.label):
        bgr = cv2.imread(str(p))
        if bgr is None:
            raise ValueError(f"Cannot read image: {p}")
        for a in augs:
            X.append(features_from_bgr(apply_aug(bgr, a)))
            y.append(lab)
    return np.array(X), np.array(y)


def extract_features(image_path):
    return features_from_bgr(cv2.imread(str(image_path)))
