"""在图1的平面坐标里重绘地面：篮球场 + 真实尺寸羽毛球地胶"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import imgtool

S = 100.0            # px per metre in ortho space
OW, OH = int(28 * S), int(15 * S)          # 2800 x 1500

# ---- layout (metres) ----
MAT_U0, MAT_V0 = 5.30, 2.45                # mat corner
MAT_L, MAT_W = 17.40, 10.10                # 13.4+2*2  , 6.1+2*2
CT_U0, CT_V0 = 7.30, 4.45                  # badminton court lines
CT_L, CT_W = 13.40, 6.10
NET_U = CT_U0 + CT_L / 2                   # 14.0

# ---- colours ----
BB_FLOOR = np.array([74, 148, 116], np.float32)      # original basketball green
MAT_FLOOR = np.array([22, 99, 90], np.float32)       # PVC mat, deeper teal
WHITE = (238, 241, 237)

rng = np.random.default_rng(11)


def px(u, v):
    return (u * S, v * S)


def smooth_noise(h, w, cells, seed):
    r = np.random.default_rng(seed)
    small = r.normal(0, 1, (cells, int(cells * w / h))).astype(np.float32)
    small = (small - small.min()) / (np.ptp(small) + 1e-6)
    im = Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    a = np.asarray(im, np.float32) / 255.0
    return (a - a.mean()) / (a.std() + 1e-6)


def light_field(ortho):
    """clean manual lighting: darker near the left wall and the far wall,
    brighter towards the right - matches the photo's cast."""
    U2 = np.broadcast_to(np.linspace(0, 1, OW)[None, :], (OH, OW))   # far -> near
    V2 = np.broadcast_to(np.linspace(0, 1, OH)[:, None], (OH, OW))   # left -> right
    shade = 0.94 + 0.10 * V2 ** 0.9 - 0.045 * (1 - U2) ** 2
    edge = np.minimum(np.minimum(np.clip(U2 / 0.05, 0, 1), np.clip((1 - U2) / 0.045, 0, 1)),
                      np.minimum(np.clip(V2 / 0.06, 0, 1), np.clip((1 - V2) / 0.05, 0, 1)))
    shade = shade * (0.91 + 0.09 * edge)
    return shade.astype(np.float32)


def texture_field(ortho, r=55):
    """high-frequency detail of the real floor (grain, streaks, sheen),
    low frequencies removed so no old markings leak through."""
    a = np.asarray(ortho, np.float32)
    lum = a @ np.array([0.299, 0.587, 0.114], np.float32)
    num = imgtool.box_sum(lum, r)
    den = imgtool.box_sum(np.ones_like(lum), r)
    low = num / np.maximum(den, 1e-6)
    tex = lum / np.maximum(low, 1e-3)
    return np.clip(tex, 0.945, 1.055).astype(np.float32)


def base_floor(shade, tex):
    h, w = shade.shape
    img = np.ones((h, w, 3), np.float32) * BB_FLOOR
    img = img * (shade * tex)[:, :, None]
    return np.clip(img, 0, 255)


def mat_texture_old(shade):
    h, w = shade.shape
    img = np.ones((h, w, 3), np.float32) * BB_FLOOR
    # broad mottling of a used sports floor
    mott = smooth_noise(h, w, 14, 3) * 0.026
    grain = rng.normal(0, 1, (h, w)).astype(np.float32) * 0.020
    # reflected window bands running across the hall (v direction)
    band = rng.normal(0, 1, (1, 26)).astype(np.float32)
    band = np.asarray(Image.fromarray(((band - band.min()) / (np.ptp(band) + 1e-6) * 255)
                     .astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32)
    band = (band - band.mean()) / (band.std() + 1e-6)
    streak = smooth_noise(h, w, 5, 7)
    mm = 1.0 + mott + grain + 0.010 * streak + 0.030 * band
    img = img * mm[:, :, None] * shade[:, :, None]
    return np.clip(img, 0, 255)


def draw_court_lines(d, lw=9):
    """FIBA basketball markings"""
    W = WHITE
    YEL = (198, 168, 66)
    # boundary (inset by half a line so nothing is clipped)
    h2 = lw / 2.0
    d.rectangle([(h2, h2), (OW - h2, OH - h2)], outline=W, width=lw)
    # centre line + circle
    d.line([px(14, 0), px(14, 15)], fill=W, width=lw)
    for cu in (14,):
        d.ellipse([px(cu - 1.8, 7.5 - 1.8), px(cu + 1.8, 7.5 + 1.8)], outline=W, width=lw)
    for u0, sgn in ((0, 1), (28, -1)):
        # key 4.9 wide, 5.8 long
        d.rectangle([px(min(u0, u0 + sgn * 5.8), 7.5 - 2.45),
                     px(max(u0, u0 + sgn * 5.8), 7.5 + 2.45)], outline=YEL, width=lw)
        # free-throw circle
        cu = u0 + sgn * 5.8
        d.ellipse([px(cu - 1.8, 7.5 - 1.8), px(cu + 1.8, 7.5 + 1.8)], outline=YEL, width=lw)
        # three point: arc r=6.75 around basket, straight parts 0.9 off sideline
        bu = u0 + sgn * 1.575
        a0, a1 = (-np.pi / 2, np.pi / 2) if sgn > 0 else (np.pi / 2, 3 * np.pi / 2)
        th = np.linspace(a0, a1, 260)
        d.line([px(bu + 6.75 * np.cos(t), 7.5 + 6.75 * np.sin(t)) for t in th], fill=YEL, width=lw)
        d.line([px(u0, 0.9), px(u0 + sgn * 2.99, 0.9)], fill=YEL, width=lw)
        d.line([px(u0, 14.1), px(u0 + sgn * 2.99, 14.1)], fill=YEL, width=lw)
        # no-charge arc
        th = np.linspace(a0, a1, 80)
        d.line([px(bu + 1.25 * np.cos(t), 7.5 + 1.25 * np.sin(t)) for t in th],
               fill=YEL, width=max(3, lw - 3))


def mat_texture(shade, tex):
    """PVC badminton mat: colour, grain, roll seams, then BWF lines"""
    u0, v0, L, Wd = MAT_U0, MAT_V0, MAT_L, MAT_W
    x0, y0 = int(u0 * S), int(v0 * S)
    w, h = int(L * S), int(Wd * S)
    img = np.ones((h, w, 3), np.float32) * MAT_FLOOR

    mott = smooth_noise(h, w, 10, 21) * 0.024
    grain = rng.normal(0, 1, (h, w)).astype(np.float32) * 0.024
    # calendered streaks along the roll direction (u axis -> horizontal)
    st = rng.normal(0, 1, (h, 30)).astype(np.float32)
    st = np.asarray(Image.fromarray(((st - st.min()) / (np.ptp(st) + 1e-6) * 255).astype(np.uint8))
                    .resize((w, h), Image.BICUBIC), np.float32)
    st = (st - st.mean()) / (st.std() + 1e-6)
    band = rng.normal(0, 1, (1, 26)).astype(np.float32)
    band = np.asarray(Image.fromarray(((band - band.min()) / (np.ptp(band) + 1e-6) * 255)
                     .astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32)
    band = (band - band.mean()) / (band.std() + 1e-6)
    mm = 1.0 + mott + grain + 0.016 * st + 0.034 * band

    # roll seams every 1.8 m across the mat width (horizontal lines in ortho)
    seam = np.zeros((h, w), np.float32)
    for k in range(1, 6):
        yy = int(k * 1.8 * S)
        if yy < h - 2:
            seam[max(0, yy - 1):yy + 2, :] = -0.075
    mm = mm + seam

    img = img * mm[:, :, None] * (shade[y0:y0 + h, x0:x0 + w] * tex[y0:y0 + h, x0:x0 + w])[:, :, None]
    img = np.clip(img, 0, 255)
    out = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(out)

    def P(u, v):     # world metres -> mat-local px
        return ((u - u0) * S, (v - v0) * S)

    lw = 8
    cu0, cv0, cl, cw = CT_U0, CT_V0, CT_L, CT_W
    # doubles outer rectangle
    d.rectangle([P(cu0, cv0), P(cu0 + cl, cv0 + cw)], outline=WHITE, width=lw)
    # singles sidelines (0.46 in from doubles)
    d.line([P(cu0, cv0 + 0.46), P(cu0 + cl, cv0 + 0.46)], fill=WHITE, width=lw)
    d.line([P(cu0, cv0 + cw - 0.46), P(cu0 + cl, cv0 + cw - 0.46)], fill=WHITE, width=lw)
    # short service lines: 1.98 from net
    for uu in (NET_U - 1.98, NET_U + 1.98):
        d.line([P(uu, cv0), P(uu, cv0 + cw)], fill=WHITE, width=lw)
    # long service lines for doubles: 0.76 from each back boundary
    for uu in (cu0 + 0.76, cu0 + cl - 0.76):
        d.line([P(uu, cv0), P(uu, cv0 + cw)], fill=WHITE, width=lw)
    # centre line between net and short service lines
    d.line([P(NET_U - 1.98, cv0 + cw / 2), P(NET_U + 1.98, cv0 + cw / 2)], fill=WHITE, width=lw)
    return out.filter(ImageFilter.GaussianBlur(0.8))


def render(ortho):
    shade = light_field(ortho)
    tex = texture_field(ortho)
    base = base_floor(shade, tex)
    out = Image.fromarray(base.astype(np.uint8))
    draw_court_lines(ImageDraw.Draw(out))

    mat = mat_texture(shade, tex)
    # soft contact shadow around the mat, then the mat itself
    m = Image.new('L', (OW, OH), 0)
    ImageDraw.Draw(m).rectangle([px(MAT_U0, MAT_V0),
                                 px(MAT_U0 + MAT_L, MAT_V0 + MAT_W)], fill=255)
    arr = np.asarray(out, np.float32)
    shadow = np.asarray(m.filter(ImageFilter.GaussianBlur(10)), np.float32) / 255.0
    inside = np.asarray(m, np.float32) / 255.0
    outer = np.clip(shadow - inside, 0, 1)
    arr = arr * (1 - 0.34 * outer[:, :, None])
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    mm2 = Image.new('L', mat.size, 255).filter(ImageFilter.GaussianBlur(0.9))
    out.paste(mat, (int(MAT_U0 * S), int(MAT_V0 * S)), mm2)

    # mat edge: a thin bright lip + a dark seam right at the boundary
    d = ImageDraw.Draw(out)
    d.rectangle([px(MAT_U0, MAT_V0), px(MAT_U0 + MAT_L, MAT_V0 + MAT_W)],
                outline=(12, 66, 60), width=4)
    return out


if __name__ == '__main__':
    import os
    from geo import homography  # noqa: F401  (保证同目录可独立运行)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    o = Image.open(os.path.join(root, 'assets', 'floor-clean.png')).convert('RGB')
    r = render(o)
    r.save(os.path.join(root, 'out', 'court-ortho.png'))
    print(r.size)
