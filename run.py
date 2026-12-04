"""一键生成：效果图 + 平面布置图

用法:
    python run.py            # 两张图都出
    python run.py render     # 只出效果图
    python run.py plan       # 只出平面图
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from PIL import Image
import numpy as np


def film_look(img):
    """细颗粒 + 极轻微暖调 + 暗角：让合成图更接近实拍照片的质感"""
    a = np.asarray(img, np.float32)
    h, w, _ = a.shape
    rng = np.random.default_rng(5)
    a += rng.normal(0, 1.6, (h, w, 1))
    a *= np.array([1.012, 1.000, 0.988], np.float32)
    yy = np.linspace(-1, 1, h)[:, None]
    xx = np.linspace(-1, 1, w)[None, :]
    a *= (1 - 0.10 * ((xx ** 2 + yy ** 2) * 0.55))[:, :, None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def build_render():
    """实拍参考图 -> 地面拉平 -> 绘制真实尺寸地胶 -> 贴回原视角 -> 加篮架球网"""
    import scene, paint, stand

    photo = scene.load()                                  # 原始参考效果图
    flat = Image.open(os.path.join(ROOT, 'assets', 'floor-clean.png')).convert('RGB')
    court = paint.render(flat)                            # 正交视角下重绘地面
    back = scene.warp_back(court, photo.size)             # 贴回原图透视
    mask = scene.quad_mask(photo.size, scene.MASK_CORNERS, ss=4)
    comp = Image.composite(back, photo, mask)
    comp = scene.match_wall_base(comp, photo, mask)        # 修掉墙脚残留旧地胶
    out = film_look(stand.compose(comp))

    dst = os.path.join(ROOT, 'out', 'render.png')
    out.save(dst)
    print('render ->', dst, out.size)


def build_plan():
    import subprocess
    subprocess.run([sys.executable, os.path.join(ROOT, 'src', 'plan.py')], check=True)


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('all', 'render'):
        build_render()
    if what in ('all', 'plan'):
        build_plan()
