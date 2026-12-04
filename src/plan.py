"""训练馆羽毛球地胶 平面布置图"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

S = 42.0
OX, OY = 250, 190
CW, CH = 1620, 1080

BG = (16, 26, 24)
COURT = (52, 118, 96)
COURT_LINE = (236, 240, 236)
YEL = (198, 168, 66)
MAT = (20, 88, 80)
MAT_EDGE = (120, 200, 180)
MAT_LINE = (240, 244, 240)
DIM = (150, 210, 196)
TXT = (228, 236, 232)
SUB = (140, 160, 154)

FONTS = ['C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/simhei.ttf',
         '/System/Library/Fonts/PingFang.ttc',
         '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc']
FONTS_B = ['C:/Windows/Fonts/msyhbd.ttc'] + FONTS


def font(sz, bold=False):
    for p in (FONTS_B if bold else FONTS):
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            continue
    return ImageFont.load_default()


img = Image.new('RGB', (CW, CH), BG)
d = ImageDraw.Draw(img)


def X(u):
    return OX + u * S


def Y(v):
    return OY + v * S


def line(pts, col, w=2):
    d.line([tuple(p) for p in pts], fill=col, width=w)


# ---------------- 篮球场 ----------------
d.rectangle([X(0), Y(0), X(28), Y(15)], fill=COURT)
d.rectangle([X(0), Y(0), X(28), Y(15)], outline=COURT_LINE, width=3)
line([(X(14), Y(0)), (X(14), Y(15))], COURT_LINE, 3)


def circle(cu, cv, r, col, w=3, a0=0, a1=2 * np.pi, n=160):
    t = np.linspace(a0, a1, n)
    line([(X(cu + r * np.cos(x)), Y(cv + r * np.sin(x))) for x in t], col, w)


circle(14, 7.5, 1.8, COURT_LINE, 3)

for u0, sgn in ((0, 1), (28, -1)):
    d.rectangle([X(min(u0, u0 + sgn * 5.8)), Y(7.5 - 2.45),
                 X(max(u0, u0 + sgn * 5.8)), Y(7.5 + 2.45)], outline=YEL, width=3)
    cu = u0 + sgn * 5.8
    circle(cu, 7.5, 1.8, YEL, 3)
    bu = u0 + sgn * 1.575
    a0, a1 = (-np.pi / 2, np.pi / 2) if sgn > 0 else (np.pi / 2, 3 * np.pi / 2)
    circle(bu, 7.5, 6.75, YEL, 3, a0, a1, 220)
    line([(X(u0), Y(0.9)), (X(u0 + sgn * 2.99), Y(0.9))], YEL, 3)
    line([(X(u0), Y(14.1)), (X(u0 + sgn * 2.99), Y(14.1))], YEL, 3)

# 篮架符号
for u0, sgn in ((0, 1), (28, -1)):
    uu = u0 + sgn * 1.2
    line([(X(uu), Y(6.6)), (X(uu), Y(8.4))], (222, 228, 226), 6)
    d.ellipse([X(uu) - 9, Y(7.5) - 9, X(uu) + 9, Y(7.5) + 9], outline=(208, 110, 60), width=3)

# ---------------- 地胶 ----------------
MU0, MV0, ML, MW = 5.3, 2.45, 17.4, 10.1
d.rectangle([X(MU0), Y(MV0), X(MU0 + ML), Y(MV0 + MW)], fill=MAT)
d.rectangle([X(MU0), Y(MV0), X(MU0 + ML), Y(MV0 + MW)], outline=MAT_EDGE, width=4)

CU0, CV0, CL, CWW = 7.3, 4.45, 13.4, 6.1
d.rectangle([X(CU0), Y(CV0), X(CU0 + CL), Y(CV0 + CWW)], outline=MAT_LINE, width=3)
line([(X(CU0), Y(CV0 + 0.46)), (X(CU0 + CL), Y(CV0 + 0.46))], MAT_LINE, 2)
line([(X(CU0), Y(CV0 + CWW - 0.46)), (X(CU0 + CL), Y(CV0 + CWW - 0.46))], MAT_LINE, 2)
for uu in (CU0 + 1.98, CU0 + CL - 1.98):
    line([(X(uu), Y(CV0)), (X(uu), Y(CV0 + CWW))], MAT_LINE, 3)
for uu in (CU0 + 0.76, CU0 + CL - 0.76):
    line([(X(uu), Y(CV0)), (X(uu), Y(CV0 + CWW))], MAT_LINE, 2)
line([(X(CU0 + 1.98), Y(CV0 + CWW / 2)), (X(CU0 + CL - 1.98), Y(CV0 + CWW / 2))], MAT_LINE, 2)

# 球网
NU = 14.0
line([(X(NU), Y(CV0)), (X(NU), Y(CV0 + CWW))], (250, 252, 248), 4)
for vv in (CV0, CV0 + CWW):
    d.ellipse([X(NU) - 6, Y(vv) - 6, X(NU) + 6, Y(vv) + 6], fill=(90, 96, 100),
              outline=(180, 186, 190), width=2)

# ---------------- 尺寸标注 ----------------
def hdim(u1, u2, y, label, col=DIM, fs=19, above=True, tick=True):
    line([(X(u1), y), (X(u2), y)], col, 1)
    for u in (u1, u2):
        line([(X(u), y - 6), (X(u), y + 6)], col, 1)
        if tick:
            line([(X(u), y), (X(u), y + (-14 if above else 14))], col, 1)
    d.text(((X(u1) + X(u2)) / 2, y - 8 if above else y + 8), label,
           font=font(fs), fill=col, anchor='mb' if above else 'mt')


def vdim(v1, v2, x, label, col=DIM, fs=19, left=True):
    line([(x, Y(v1)), (x, Y(v2))], col, 1)
    for v in (v1, v2):
        line([(x - 6, Y(v)), (x + 6, Y(v))], col, 1)
        line([(x, Y(v)), (x + (-14 if left else 14), Y(v))], col, 1)
    cx = x - 10 if left else x + 10
    d.text((cx, (Y(v1) + Y(v2)) / 2), label, font=font(fs), fill=col,
           anchor='rm' if left else 'lm')


# 篮球场总尺寸
hdim(0, 28, Y(0) - 40, '28.00  m')
vdim(0, 15, X(0) - 76, '15.00  m')

# 地胶尺寸
hdim(MU0, MU0 + ML, Y(15) + 126, '17.40  m', (128, 208, 186), 20, above=False)
vdim(MV0, MV0 + MW, X(28) + 84, '10.10  m', (128, 208, 186), 20, left=False)

# 场地线尺寸（画在地胶内下方空白处）
d.text(((X(CU0) + X(CU0 + CL)) / 2, Y(CV0 + CWW) + 34), '13.40 m', font=font(18),
       fill=(206, 232, 224), anchor='mt')

# 端部 / 侧边 露出距离
for u1, u2 in ((0, MU0), (MU0 + ML, 28)):
    y = Y(15) + 62
    line([(X(u1), y), (X(u2), y)], (150, 210, 196), 1)
    for u in (u1, u2):
        line([(X(u), y - 5), (X(u), y + 5)], (150, 210, 196), 1)
    d.text(((X(u1) + X(u2)) / 2, y - 7), '5.30', font=font(17), fill=(150, 210, 196), anchor='mb')

for v1, v2 in ((0, MV0), (MV0 + MW, 15)):
    x = X(0) - 34
    line([(x, Y(v1)), (x, Y(v2))], (150, 210, 196), 1)
    for v in (v1, v2):
        line([(x - 5, Y(v)), (x + 5, Y(v))], (150, 210, 196), 1)
    d.text((x - 8, (Y(v1) + Y(v2)) / 2), '2.45', font=font(16), fill=(150, 210, 196), anchor='rm')

# 缓冲 2.00 标注
d.text((X(MU0 + ML) - 16, Y(MV0 + MW) - 20), '缓冲 2.00 m', font=font(15),
       fill=(150, 196, 186), anchor='rs')

# ---------------- 标题 / 图例 ----------------
d.text((60, 48), '羽毛球地胶 平面布置图', font=font(34, True), fill=TXT)
d.text((62, 90), '标准篮球场 28.00 × 15.00 m，中央铺设一片羽毛球场地胶',
       font=font(18), fill=SUB)

lx, ly = 60, CH - 150
d.text((lx, ly), '图例', font=font(20, True), fill=TXT)
items = [((52, 118, 96), '原有篮球场地面 28.00 × 15.00 m'),
         ((20, 88, 80), '羽毛球地胶 17.40 × 10.10 m（含四周 2.00 m 缓冲）'),
         ((240, 244, 240), '羽毛球场地线 13.40 × 6.10 m（BWF 标准）'),
         ((198, 168, 66), '篮球场标线（三分线、限制区）')]
for i, (col, txt) in enumerate(items):
    yy = ly + 36 + i * 30
    d.rectangle([lx, yy, lx + 26, yy + 16], fill=col, outline=(120, 140, 134))
    d.text((lx + 38, yy - 2), txt, font=font(17), fill=(206, 216, 212))

# 关键数据
kx = CW - 430
d.text((kx, CH - 150), '面积', font=font(20, True), fill=TXT)
rows = [('篮球场', '420.0 m²'), ('羽毛球地胶', '175.7 m²'), ('地胶占场地', '41.8 %'),
        ('地胶外露出', '244.3 m²')]
for i, (k, v) in enumerate(rows):
    yy = CH - 114 + i * 30
    d.text((kx, yy), k, font=font(17), fill=SUB)
    d.text((kx + 150, yy), v, font=font(17, True), fill=(206, 232, 224))

import os
img.save(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'out', 'plan.png'))
print(img.size)
