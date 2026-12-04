import numpy as np
from PIL import Image

def homography(src, dst):
    """src, dst: list of 4 (x,y). Returns 3x3 mapping src -> dst."""
    A, b = [], []
    for (u, v), (x, y) in zip(src, dst):
        A.append([u, v, 1, 0, 0, 0, -x * u, -x * v]); b.append(x)
        A.append([0, 0, 0, u, v, 1, -y * u, -y * v]); b.append(y)
    p, *_ = np.linalg.lstsq(np.array(A, float), np.array(b, float), rcond=None)
    return np.append(p, 1.0).reshape(3, 3)

def homography_n(src, dst):
    """Least-squares homography from N>=4 correspondences."""
    A, b = [], []
    for (u, v), (x, y) in zip(src, dst):
        A.append([u, v, 1, 0, 0, 0, -x * u, -x * v]); b.append(x)
        A.append([0, 0, 0, u, v, 1, -y * u, -y * v]); b.append(y)
    p, *_ = np.linalg.lstsq(np.array(A, float), np.array(b, float), rcond=None)
    return np.append(p, 1.0).reshape(3, 3)

def apply_h(H, pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    u, v = pts[:, 0], pts[:, 1]
    d = H[2, 0] * u + H[2, 1] * v + H[2, 2]
    return np.stack([(H[0, 0] * u + H[0, 1] * v + H[0, 2]) / d,
                     (H[1, 0] * u + H[1, 1] * v + H[1, 2]) / d], 1)

def warp_to_court(img, H_world2img, W, Hpx, fill=(255, 255, 255)):
    """Render the photo as if seen orthographically: output pixel (px,py) corresponds
    to court coords (px/scale, py/scale). H_world2img maps court->photo."""
    sx = W / 28.0
    sy = Hpx / 15.0
    M = H_world2img @ np.diag([1.0 / sx, 1.0 / sy, 1.0])   # outpx -> court -> photo
    M = M / M[2, 2]
    # PIL: x_in = (a*x + b*y + c)/(g*x + h*y + 1)
    c = (M[0, 0], M[0, 1], M[0, 2], M[1, 0], M[1, 1], M[1, 2], M[2, 0], M[2, 1])
    return img.transform((W, Hpx), Image.PERSPECTIVE, c, Image.BICUBIC)
