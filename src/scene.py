import os, numpy as np
from geo import homography, apply_h, warp_to_court
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHOTO = os.path.join(ROOT, 'assets', 'ref-mockup.jpg')
# 图1地面四角(墙脚): 远端左, 远端右, 近端右, 近端左
CORNERS = np.array([[302., 92.], [983., 92.], [1277., 1792.], [-19., 1792.]], float)
# 世界坐标: u 沿 28m(远端->近端), v 沿 15m(左->右)
COURT = np.array([[0., 0.], [0., 15.], [28., 15.], [28., 0.]], float)

H = homography(COURT, CORNERS)          # world -> photo
SX = SY = 100.0                          # px per metre in ortho
OW, OH = int(28 * SX), int(15 * SY)


def load():
    return Image.open(PHOTO).convert('RGB')


def ortho_of(img):
    """flatten the floor to a 28x15 m top-down image"""
    return warp_to_court(img, H, OW, OH)


MASK_CORNERS = CORNERS.copy()
# follow the real wall base line (it slopes up to the right)
MASK_CORNERS[0][1] = 62.0
MASK_CORNERS[1][1] = 25.0

PADX, PADY = 340, 170


def pad_ortho(ortho):
    """extend the ortho image with clean floor colour (sampled away from the
    painted lines) so the perspective warp never samples out of bounds"""
    a = np.asarray(ortho).astype(np.float32)
    top = a[18:48].mean(0)          # (W,3) clean floor colour per column
    bot = a[-48:-18].mean(0)
    top3 = np.repeat(top[None, :, :], PADY, 0)
    bot3 = np.repeat(bot[None, :, :], PADY, 0)
    body = np.concatenate([top3, a, bot3], 0)
    lcol = body[:, 0:180, :].mean(1, keepdims=True)      # clean colour per row
    rcol = body[:, -180:, :].mean(1, keepdims=True)
    left = np.repeat(lcol, PADX, 1)
    right = np.repeat(rcol, PADX, 1)
    out = np.concatenate([left, body, right], 1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def warp_back(ortho, size):
    """paste the ortho image back onto the photo plane: photo px -> world -> ortho px"""
    S = np.array([[SX, 0, float(PADX)], [0, SY, float(PADY)], [0, 0, 1.0]])
    M = S @ np.linalg.inv(H)
    M = M / M[2, 2]
    c = (M[0, 0], M[0, 1], M[0, 2], M[1, 0], M[1, 1], M[1, 2], M[2, 0], M[2, 1])
    return pad_ortho(ortho).transform(size, Image.PERSPECTIVE, c, Image.BICUBIC)


def quad_mask(size, quad, ss=4):
    W, Hh = size
    big = Image.new('L', (W * ss, Hh * ss), 0)
    ImageDraw.Draw(big).polygon([(p[0] * ss, p[1] * ss) for p in quad], fill=255)
    m = big.resize((W, Hh), Image.LANCZOS)
    return m.filter(ImageFilter.GaussianBlur(1.2))


def match_wall_base(comp, photo, mask, y_max=110):
    """画面顶部墙脚还留着一窄条旧深绿地胶，按列把它平移到新场地的颜色"""
    comp = np.asarray(comp, np.float32).copy()
    a = np.asarray(photo, np.float32)
    R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    oldg = (G - R > 30) & (G > 55) & (B > 45)              # 原深绿地胶
    mm = np.asarray(mask, np.float32) / 255.0
    band = np.arange(comp.shape[0])[:, None] < y_max
    region = oldg & (mm < 0.35) & band
    ref = comp[y_max - 6:y_max + 14].mean(0)               # 新场地逐列参考色
    for x in range(comp.shape[1]):
        col = region[:, x]
        if col.sum() < 4:
            continue
        comp[col, x] = np.clip(comp[col, x] + (ref[x] - comp[col, x].mean(0)), 0, 255)
    return Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8))


if __name__ == '__main__':
    img = load()
    o = ortho_of(img)
    o.save(os.path.join(ROOT, 'out', 'ortho-flat.png'))
    print(o.size)
