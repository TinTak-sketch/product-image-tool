# -*- coding: utf-8 -*-
"""
可视化窗口的图像处理引擎。

窗口（可视化.py）只管界面，所有抠图/合成都在这个脚本里跑。
拆成 cut / render 两步：抠图结果缓存下来，调背景和留白时只重渲染，不重复抠图。

    python engine.py cut    --src 原图 --cache 缓存目录 --result 结果.json
    python engine.py render --cutout 缓存.png --bg 高级灰 --fill 0.66 \
                            --out 成品.jpg --result 结果.json

结果写进 --result 指定的 json 文件；stdout 也会打印一份，方便排查。
"""
import os, sys, json, argparse, traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import retouch
from PIL import Image


def dump(path, data):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def cmd_cut(a):
    src = os.path.abspath(a.src)
    os.makedirs(a.cache, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src))[0]
    out = os.path.join(a.cache, stem + '.png')
    # 最终主体只保留 2200px，输入超过 2400px 的部分对成品没有贡献，
    # 先缩再抠可把 4K 图的蒙版/后处理耗时降一半以上。
    MAX_INPUT_SIDE = 2400

    # 纯本地模式完全不读 token、不联网；只有显式 cloud 才用云端凭据
    token = (a.token or retouch.load_token()) if a.matting == 'cloud' else ''
    cutout, how = retouch.get_cutout(src, token, matting=a.matting,
                                     model=a.model, fine=a.fine,
                                     max_side=MAX_INPUT_SIDE)
    bb = cutout.split()[3].getbbox()
    if not bb:
        raise RuntimeError('没抠出任何东西，换一张主体清晰的照片')
    cover = ((bb[2] - bb[0]) * (bb[3] - bb[1])) / float(cutout.width * cutout.height)
    if cover > 0.90 and how in (retouch.HOW_WHITE, retouch.HOW_LOCAL_AI):
        raise RuntimeError('背景没抠掉，换一张主体和背景区分明显的照片重拍')

    # 大图瘦身：精修链（去白边/贴边回吃）会建原尺寸 float32 数组，
    # 4000×3000 一刀就是 144MB×3，加上 BiRefNet 常驻会 OOM。
    # 成品只有 1200px，2200 的输入绰绰有余；先裁到主体再等比缩到上限，
    # 下游全部受益，边缘用 LANCZOS 缩，视觉无损。
    cutout = cutout.crop(bb)
    MAX_SIDE = 2200
    long_side = max(cutout.width, cutout.height)
    if long_side > MAX_SIDE:
        scale = float(MAX_SIDE) / long_side
        cutout = cutout.resize((max(1, int(cutout.width * scale)),
                                max(1, int(cutout.height * scale))), Image.LANCZOS)

    if a.fine:
        prod = retouch.polish_fine(cutout)
    else:
        prod = retouch.polish(cutout, trim=5 if how == retouch.HOW_WHITE else 3)
    prod = retouch.keep_main_component(prod)
    # 垂在产品外面的包装膜/袋会鼓出一圈圆弧，自动剪掉（只裁很薄的悬出部分）
    # BiRefNet 自带干净边：它的蒙版不抠膜，而剪膜会把鼓形杯身误判成膜削出一圈灰边
    import local_matting
    if local_matting.LAST_MODEL[0] in ('birefnet', 'birefnet_fast'):
        trimmed, film_warn = 0, False
    else:
        prod, trimmed, film_warn = retouch.trim_film_overhang(prod)
    # 水平校平：按产品自身的水平长边把图中产品摆正
    level_deg = 0.0
    if getattr(a, 'level', True):
        prod, level_deg = retouch.deskew(prod)
    if prod.width < 10 or prod.height < 10:
        raise RuntimeError('抠图结果几乎为空，换一张主体清晰的照片')
    prod.save(out)
    # 重新抠图后，旧的擦除备份作废，避免「撤销擦除」把新抠图覆盖回旧版
    undo = os.path.splitext(out)[0] + '.undo.png'
    if os.path.exists(undo):
        try:
            os.remove(undo)
        except OSError:
            pass
    return {
        'ok': True, 'cutout': out, 'how': how, 'model': a.model,
        'trimmed': trimmed, 'film_warn': film_warn, 'level': level_deg,
        'lum': round(retouch.mean_lum(prod), 1),
        'size': [prod.width, prod.height],
    }


def cmd_status(a):
    import local_matting
    text, good = local_matting.status()
    return {'ok': True, 'text': text, 'ready': good,
            'models': local_matting.model_files(),
            'default': local_matting.pick_model()}


def cmd_render(a):
    prod = Image.open(a.cutout).convert('RGBA')
    repair_info = None
    if getattr(a, 'repair', False):
        prod, repair_info = retouch.repair_missing_symmetry(prod)
    upright_deg = 0.0
    if getattr(a, 'upright', False):
        prod, upright_deg = retouch.upright_product(prod)
    if a.enhance:
        prod = retouch.enhance_product(prod)
    im, info = retouch.compose_uniform(
        prod, a.bg, fill=a.fill, baseline=a.baseline,
        reflect=bool(a.reflect), return_info=True,
        dims=retouch.parse_dims(a.dims), shadow=a.shadow,
        fit=getattr(a, 'fit', 'h'))
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    im = im.resize((a.size, a.size), Image.LANCZOS)
    if a.bg == '纯白':
        # 白底提纯：JPEG 存盘会在图底留 250~253 的淡灰边（页面卡片上显成一条缝），
        # 亮度≥250 的像素全部拉到 255。产品像素远低于此阈值，不受影响。
        import numpy as _np
        _a = _np.array(im.convert('RGB'))
        _a[_a.mean(axis=2) >= 250] = 255
        im = Image.fromarray(_a)
    im.save(out, 'JPEG', quality=int(getattr(a, 'quality', 93)), subsampling=1)
    info.update({
        'ok': True, 'out': out, 'size': a.size,
        'lum': round(retouch.mean_lum(prod), 1),
        'repair': repair_info,
        'upright': upright_deg,
    })
    return info


def main():
    ap = argparse.ArgumentParser(description='产品图工具 · 处理引擎')
    sub = ap.add_subparsers(dest='cmd', required=True)

    c = sub.add_parser('cut')
    c.add_argument('--src', required=True)
    c.add_argument('--cache', required=True)
    c.add_argument('--token', default='')
    c.add_argument('--matting', default='local', choices=['local', 'cloud'])
    c.add_argument('--model', default='',
                   help='本地模型名，留空自动选高速高质量档')
    c.add_argument('--fine', action='store_true', help='精细边缘档：去灰雾白边、提清晰度')
    c.add_argument('--no-level', dest='level', action='store_false',
                   help='不做水平校平（默认会按产品水平边自动摆正）')
    c.add_argument('--result', required=True)

    sub.add_parser('status').add_argument('--result', required=True)

    r = sub.add_parser('render')
    r.add_argument('--cutout', required=True)
    r.add_argument('--bg', default=retouch.DEFAULT_BG)
    r.add_argument('--fill', type=float, default=retouch.DEFAULT_FILL)
    r.add_argument('--baseline', type=float, default=retouch.DEFAULT_BASELINE)
    r.add_argument('--reflect', type=int, default=0)
    r.add_argument('--shadow', default='default', choices=['default', 'soft'],
                   help='阴影风格：default 原有双椭圆；soft 影棚软影')
    r.add_argument('--enhance', type=int, default=0,
                   help='1=合成前对产品做质感增强（不影响背景色）；0=不增强')
    r.add_argument('--repair', type=int, default=0,
                   help='1=按左右对称补掉被手/遮挡物挡住的一块；补的是镜像纹理，非原始像素')
    r.add_argument('--upright', type=int, default=0,
                   help='1=按产品主轴把成品扶正（高脚杯/瓶/花瓶适用）')
    r.add_argument('--dims', default='', help='尺寸标注 长x宽x高x直径，单位cm，如 30x20x15x12；空=不标')
    # 兼容旧命令：参数保留但已忽略，现在固定为底部一行文字标注
    r.add_argument('--dim-style', default='text', choices=['arrow', 'text', 'both'],
                   help=argparse.SUPPRESS)
    r.add_argument('--quality', type=int, default=93,
                   help='JPEG 质量（默认93；批量上站可用85换体积）')
    r.add_argument('--fit', default='h', choices=['h', 'max'],
                   help='h=按高度缩放(默认)；max=按最长边缩放(卡片视觉大小一致)')
    r.add_argument('--out', required=True)
    r.add_argument('--size', type=int, default=retouch.FINAL)
    r.add_argument('--result', required=True)

    a = ap.parse_args()
    try:
        if a.cmd == 'cut':
            data = cmd_cut(a)
        elif a.cmd == 'render':
            data = cmd_render(a)
        else:
            data = cmd_status(a)
    except retouch.TokenExpired:
        data = {'ok': False, 'error': 'TOKEN_EXPIRED',
                'message': 'AI 抠图授权已过期。换新的 token.txt 再点「生成」'}
    except Exception as e:
        traceback.print_exc()
        data = {'ok': False, 'error': str(e)[:300]}
    dump(a.result, data)
    print(json.dumps(data, ensure_ascii=False))


if __name__ == '__main__':
    main()
