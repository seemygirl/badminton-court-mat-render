"""在原图视角下绘制篮球架与羽毛球网"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from geo import apply_h
import paint
import scene

# vertical foreshortening: a 1 m tall object projects as VT * s_u pixels
VT = 0.50


def scales(H, u, v, e=0.25):
    p = apply_h(H, [[u, v]])[0]
    pu = apply_h(H, [[u + e, v]])[0]
    pv = apply_h(H, [[u, v + e]])[0]
    su = np.linalg.norm(pu - p) / e
    sv2 = np.linalg.norm(pv - p) / e
    return p, su, sv2


def P3(H, u, v, h, vt=VT):
    p, su, sh = scales(H, u, v)
    return p + np.array([0.0, -h * su * vt])


def draw_hoop(img, H, u0, sgn):
    """u0 = baseline u, sgn = +1 for the far end, -1 for the near end"""
    d = ImageDraw.Draw(img, 'RGBA')
    u_base = u0 + sgn * 1.2
    u_rim = u0 + sgn * 1.575
    u_col = u_base - sgn * 0.65
    v0, v1 = 6.6, 8.4
    z_bot, z_top = 2.90, 3.95

    p_c, su, sh = scales(H, u_base, 7.5)

    def PP(u, v, h):
        p = apply_h(H, [[u, v]])[0]
        return p + np.array([0.0, -h * su * VT])

    # ---- column + base ----
    pcb = apply_h(H, [[u_col, 7.5]])[0]
    ctop = PP(u_col, 7.5, 2.85)
    cw = max(4, int(0.105 * su))
    d.line([tuple(pcb), tuple(ctop)], fill=(78, 82, 86, 255), width=cw)
    d.line([tuple(pcb + np.array([cw * 0.30, 0])), tuple(ctop + np.array([cw * 0.30, 0]))],
           fill=(112, 118, 122, 255), width=max(2, cw // 3))
    arm = PP(u_base, 7.5, 3.42)
    d.line([tuple(ctop), tuple(arm)], fill=(58, 62, 66, 255), width=max(4, int(cw * 0.62)))
    bl = 0.42 * sh
    d.ellipse([pcb[0] - bl, pcb[1] - bl * 0.40, pcb[0] + bl, pcb[1] + bl * 0.40],
              fill=(74, 78, 82, 235), outline=(46, 50, 54, 255), width=2)

    # ---- backboard ----
    a = PP(u_base, v0, z_bot); b = PP(u_base, v1, z_bot)
    c = PP(u_base, v1, z_top); e = PP(u_base, v0, z_top)
    d.polygon([tuple(a), tuple(b), tuple(c), tuple(e)], fill=(236, 241, 242, 232))
    for p1, p2 in ((a, b), (b, c), (c, e), (e, a)):
        d.line([tuple(p1), tuple(p2)], fill=(196, 204, 206, 255), width=3)
    ia = PP(u_base, 7.5 - 0.295, z_bot + 0.05); ib = PP(u_base, 7.5 + 0.295, z_bot + 0.05)
    ic = PP(u_base, 7.5 + 0.295, z_bot + 0.45); ie = PP(u_base, 7.5 - 0.295, z_bot + 0.45)
    d.polygon([tuple(ia), tuple(ib), tuple(ic), tuple(ie)], outline=(184, 40, 40, 255), width=3)

    # ---- rim: horizontal circle seen from above -> flat ellipse ----
    pr = apply_h(H, [[u_rim, 7.5]])[0]
    rim_y = pr[1] - 3.05 * su * VT
    rx = 0.225 * sh
    ry = 0.225 * su * 0.55
    d.ellipse([pr[0] - rx, rim_y - ry, pr[0] + rx, rim_y + ry],
              outline=(212, 98, 50, 255), width=5)
    for t in np.linspace(0, 2 * np.pi, 15)[:-1]:
        x0 = pr[0] + rx * np.cos(t); y0 = rim_y + ry * np.sin(t)
        d.line([(x0, y0), (x0 + (pr[0] - x0) * 0.26, y0 + 0.38 * su * VT)],
               fill=(244, 246, 242, 165), width=2)
    return img


def draw_net(img, H, u, v0, v1, n=110):
    W, Hh = img.size
    vs = np.linspace(v0, v1, n)
    pts = [P3(H, u, v, 0.0) for v in vs]
    vt = []
    for v in vs:
        t = abs((v - (v0 + v1) / 2)) / ((v1 - v0) / 2)
        vt.append(0.76 + 0.26 * t ** 2)          # sag: 0.76 centre -> 1.02 at posts
    tops = [P3(H, u, v, h) for v, h in zip(vs, vt)]
    bots = pts

    SS = 3
    ov = Image.new('RGBA', (W * SS, Hh * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    def Q(p):
        return (p[0] * SS, p[1] * SS)

    # mesh
    for i in range(n):
        d.line([Q(tops[i]), Q(bots[i])], fill=(247, 249, 246, 42), width=SS)
    for k in range(7):
        t = k / 6.0
        d.line([Q(tops[i] * (1 - t) + bots[i] * t) for i in range(n)],
               fill=(247, 249, 246, 34), width=SS)
    # top tape as a filled band
    hgt = 4.5
    d.polygon([Q(p) for p in tops] + [Q(p + np.array([0, hgt])) for p in tops[::-1]],
              fill=(252, 253, 251, 242))
    # posts
    for v in (v0, v1):
        p = P3(H, u, v, 0.0)
        t = P3(H, u, v, 1.70)
        d.line([Q(p), Q(t)], fill=(58, 62, 66, 255), width=9 * SS)
        d.line([Q(p + np.array([-2, 0])), Q(t + np.array([-2, 0]))],
               fill=(132, 138, 142, 255), width=3 * SS)

    ov = ov.resize((W, Hh), Image.LANCZOS)
    return Image.alpha_composite(img.convert('RGBA'), ov).convert('RGB')


EXT = 46           # small margin so the far hoop is not clipped


def extend(img):
    W, H = img.size
    if EXT <= 0:
        return img
    canvas = Image.new('RGB', (W, H + EXT))
    canvas.paste(img, (0, EXT))
    strip = img.crop((0, 0, W, 1)).resize((W, EXT), Image.BILINEAR)
    canvas.paste(strip, (0, 0))
    return canvas


def shifted(H):
    T = np.array([[1., 0., 0.], [0., 1., float(EXT)], [0., 0., 1.]])
    return T @ H


def compose(img):
    """在原图视角上叠加两端篮架与球网，返回最终效果图"""
    Hs = shifted(scene.H)
    img = extend(img)
    img = draw_hoop(img, Hs, 0.0, +1)
    img = draw_hoop(img, Hs, 28.0, -1)
    img = draw_net(img, Hs, paint.NET_U, paint.CT_V0 + 0.0, paint.CT_V0 + paint.CT_W)
    return img


if __name__ == '__main__':
    import scene, os
    src = os.path.join(scene.ROOT, 'assets', 'floor-clean.png')
    out = os.path.join(scene.ROOT, 'out', 'render.png')
    base = scene.load()
    new = paint.render(Image.open(src).convert('RGB'))
    comp = Image.composite(scene.warp_back(new, base.size), base,
                           scene.quad_mask(base.size, scene.CORNERS, ss=4))
    compose(comp).save(out)
    print('saved', out)
