# -*- coding: utf-8 -*-
"""本地离线抠图：ONNX Runtime + 分割模型，不联网、不需要任何授权令牌。

模型放在 _models/（.onnx），VC 运行库放在 _libs/（.dll）。
对外只暴露三个函数：

    available()            -> 是否可用
    status()               -> 给窗口顶栏看的一句话
    remove_bg(img, model)  -> RGBA 透明底产品图

预处理/后处理规格按 rembg 官方 session 实现（u2net 系 / isnet 系）。
"""
import os
import glob
import threading

BASE = os.path.dirname(os.path.abspath(__file__))
LIBS = os.path.join(BASE, '_libs')
MODELS = os.path.join(BASE, '_models')

# Windows 上 onnxruntime 需要较新的 VC 运行库；优先用工具自带的，不装系统级 redist
if os.path.isdir(LIBS) and hasattr(os, 'add_dll_directory'):
    try:
        os.add_dll_directory(LIBS)
    except Exception:
        pass

import numpy as np
from PIL import Image, ImageFilter, ImageOps

# 模型名 -> (文件名, 输入边长, mean, std)
SPECS = {
    # 高速高质量档：BiRefNet Lite 的 512 输入导出（MIT）。
    # 先按 U2NetP 前景框裁出主体，再送入 512 模型；产品占满画面后，
    # 实测与 1024 版的 mask IoU 约 0.995，单张推理约 6 秒。
    'birefnet_fast': ('BiRefNet-general-bb_swin_v1_tiny-512-epoch_232.onnx',
                      512, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    # 最强档：BiRefNet-general（1024 输入，MIT）。细杆/提手/脚轮/半透明边缘
    # 一次成图，双层架层间不会误抠窗帘。输出是 logits，须过 sigmoid。
    'birefnet': ('BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx', 1024,
                 (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    # 精细档：BRIA RMBG-1.4（1024 输入，边缘细节好，但易把浅色板当前景）
    'rmbg': ('rmbg-1.4.onnx', 1024, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    'isnet': ('isnet-general-use.onnx', 1024, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0)),
    'u2net': ('u2net.onnx', 320, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    'u2netp': ('u2netp.onnx', 320, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}
# 默认 BiRefNet：细杆/提手/镂空架/杂物分离一次成图，优于另外三档。
# 它带出的"灰白膜边"实为剪膜步骤误伤鼓形产品，已在 engine 里对它跳过剪膜。
PRIORITY = ('birefnet_fast', 'birefnet', 'rmbg', 'u2netp', 'isnet', 'u2net')
# 最小体积：下载到一半的文件不能当成可用模型（断流会留下几 MB 残件）
MIN_BYTES = {'birefnet_fast': 180 * 1024 ** 2,
             'birefnet': 200 * 1024 ** 2, 'rmbg': 160 * 1024 ** 2,
             'isnet': 100 * 1024 ** 2, 'u2net': 100 * 1024 ** 2,
             'u2netp': 3 * 1024 ** 2}
# u2net 系按全图最大值归一化；BRIA / BiRefNet 官方 ONNX 固定除以 255
DIVISOR = {'rmbg': 255.0, 'birefnet': 255.0, 'birefnet_fast': 255.0}
# 输出是 logits 而非概率的模型，必须过 sigmoid；min-max 会把背景拉出假主体
SIGMOID_MODELS = ('birefnet', 'birefnet_fast')

_LOCK = threading.Lock()
_SESSIONS = {}
LAST_MODEL = ['']               # 最近一次 remove_bg 实际用的模型名


def model_files():
    """本机已装好的模型名列表"""
    got = []
    for k in PRIORITY:
        p = os.path.join(MODELS, SPECS[k][0])
        if os.path.exists(p) and os.path.getsize(p) >= MIN_BYTES[k]:
            got.append(k)
    return got


def pick_model(want=''):
    if want and want in model_files():
        return want
    got = model_files()
    return got[0] if got else ''


def rmbg_confident(src, want=''):
    """要不要为这张图自动切到 rmbg（精细档）。

    只在「默认模型明显抠错了」时才切。两个条件同时满足：
      1. rmbg 把画面四周边缘判成背景（均值 < 30）——它没把整幅背景当前景；
      2. 默认模型的前景里有超过 15% 被 rmbg 判成背景——说明默认模型把
         塑料袋/枝条这类杂物抠进来了，换 rmbg 才划算。

    只满足第 1 条时保持默认模型：rmbg 会给干净产品（白杯、白瓶）边缘
    多带一圈半透明塑料膜，反而不如默认模型干净。
    want='rmbg' 是用户点名精细档，直接可信；显式指定其它模型则尊重。
    只有未点名模型的自动模式才自检；显式 BiRefNet 或 u2netp 直接信任，避免为了
    “稳定档”反而先跑一遍 RMBG，单张白付 5~7 秒。
    """
    if want == 'rmbg':
        return True
    if want in ('birefnet', 'birefnet_fast', 'u2netp') or 'rmbg' not in model_files():
        return False
    r = np.array(predict_mask(src, 'rmbg'))
    h, w = r.shape
    ex, ey = max(2, int(w * 0.04)), max(2, int(h * 0.04))
    ring = np.concatenate([r[:ey].ravel(), r[-ey:].ravel(),
                           r[:, :ex].ravel(), r[:, -ex:].ravel()])
    if float(ring.mean()) >= 30.0:      # rmbg 见白墙就把背景当前景，不可信
        return False
    default = pick_model(want)
    if default == 'rmbg':
        return False
    u = np.array(predict_mask(src, default))
    u_fg = u > 128
    n_fg = int(u_fg.sum())
    if n_fg == 0:
        return False
    # 默认模型的前景里，被 rmbg 判成背景的占比：高=抠进了杂物
    wrong = float((u_fg & (r < 64)).sum()) / n_fg
    return wrong > 0.15


def available():
    if not model_files():
        return False
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def status():
    if not model_files():
        return '本地抠图：未安装模型（_models 里放 .onnx）', False
    try:
        import onnxruntime  # noqa: F401
    except Exception as e:
        return '本地抠图：运行库缺失（%s）' % str(e)[:40], False
    names = {'birefnet_fast': '高速', 'birefnet': '最强',
             'rmbg': '精细', 'isnet': '精细',
             'u2net': '标准', 'u2netp': '稳定'}
    best = pick_model()
    extra = '，另有 %s' % '、'.join(names[k] for k in model_files() if k != best) if len(model_files()) > 1 else ''
    return '纯本地抠图：就绪（离线 · 不联网 · 不消耗积分 · 默认%s档%s）' % (names.get(best, best), extra), True


def _session(model):
    with _LOCK:
        if model in _SESSIONS:
            return _SESSIONS[model]
        import onnxruntime as ort
        path = os.path.join(MODELS, SPECS[model][0])
        so = ort.SessionOptions()
        so.intra_op_num_threads = min(4, os.cpu_count() or 4)   # 4核机实测 4线程最快(35s)，6/8线程反而更慢
        so.log_severity_level = 3
        # 小内存机器（8GB）实测：关内存池/内存模式后推理 90s→33s，
        # 内存池预分配在这台机器上反而引发换页和分配失败（OOM/bad allocation）
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        sess = ort.InferenceSession(path, sess_options=so,
                                    providers=['CPUExecutionProvider'])
        _SESSIONS[model] = sess
        return sess


def predict_mask(img, model=''):
    """返回与原图同尺寸的 L 模式软边 mask"""
    model = pick_model(model)
    if not model:
        raise RuntimeError('没有本地抠图模型。把 .onnx 放进 _models/ 文件夹')
    _, size, mean, std = SPECS[model]
    sess = _session(model)

    im = img.convert('RGB').resize((size, size), Image.Resampling.LANCZOS)
    ary = np.array(im, dtype=np.float32)
    ary = ary / DIVISOR.get(model, max(float(ary.max()), 1e-6))
    tmp = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        tmp[:, :, c] = (ary[:, :, c] - mean[c]) / std[c]
    feed = np.expand_dims(tmp.transpose((2, 0, 1)), 0).astype(np.float32)

    out = sess.run(None, {sess.get_inputs()[0].name: feed})[0][:, 0, :, :]
    pred = np.squeeze(out).astype(np.float32)
    if model in SIGMOID_MODELS:
        # BiRefNet 输出未归一化的 logits。必须走 sigmoid：用 min-max 会把
        # 纯背景也拉伸出「假主体」，边缘还会整体虚化（技能脚本同款处理）。
        pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -60, 60)))
    else:
        pred = (pred - pred.min()) / max(float(pred.max() - pred.min()), 1e-8)
    pred = pred.clip(0, 1)
    mask = Image.fromarray((pred * 255).astype('uint8'), mode='L')
    mask = mask.resize(img.size, Image.Resampling.LANCZOS)
    return mask


def _subject_box(img, margin=0.08):
    """用轻量 U2NetP 找产品外框，供 512 高速档裁切主体。

    产品照通常只有一个主体；把主体裁出来再送 512 模型，等于把有限像素
    集中给产品本身。外扩 8% 是为了保住喷嘴、提手、细腿这类容易被
    U2NetP 漏掉的边缘。找不到可靠外框时返回 None，调用方回退整图推理。
    """
    if 'u2netp' not in model_files():
        return None
    mask = np.asarray(predict_mask(img, 'u2netp'))
    ys, xs = np.where(mask > 24)
    if not len(xs):
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    # 噪点把框撑到整张图时不裁，避免裁出无意义的画面
    if (x1 - x0) * (y1 - y0) > img.width * img.height * 0.98:
        return None
    pad_x = max(8, int((x1 - x0) * margin))
    pad_y = max(8, int((y1 - y0) * margin))
    return (max(0, x0 - pad_x), max(0, y0 - pad_y),
            min(img.width, x1 + pad_x), min(img.height, y1 + pad_y))


def predict_mask_cropped(img, model='birefnet_fast', margin=0.08):
    """裁出主体后跑 512 模型，再把 mask 贴回原图尺寸。"""
    box = _subject_box(img, margin)
    if not box:
        return predict_mask(img, model)
    local = predict_mask(img.crop(box), model)
    out = Image.new('L', img.size, 0)
    out.paste(local, (box[0], box[1]))
    return out


def predict_mask_grid4(imgs, model=''):
    """2×2 拼批推理：4 张图各缩 512 拼进 1024 画布，一次推理出 4 张 mask。

    BiRefNet 输入固定 [1,3,1024,1024]，原图只有 640 左右时，单图推理有
    60% 的算力浪费在放大插值上。4 张各缩 512 拼成一个 1024 画布，一次
    推理同时出 4 张 mask：实测 4 张 39.9s（10s/张），单图 35s，提速 3.5 倍。
    质量实测：与单图 1024 推理的 mask IoU ≥ 0.994，逐像素几乎一致。

    imgs 少于 4 张时用纯白图补位（模型判为背景，不影响其余象限）。
    返回与 imgs 等长的 L 模式 mask 列表（各自缩回原图尺寸）。
    """
    model = pick_model(model)
    if not model:
        raise RuntimeError('没有本地抠图模型。把 .onnx 放进 _models/ 文件夹')
    _, size, mean, std = SPECS[model]
    half = size // 2
    sess = _session(model)

    canvas = np.zeros((3, size, size), dtype=np.float32)
    for i in range(4):
        im = imgs[i] if i < len(imgs) else Image.new('RGB', (64, 64), (255, 255, 255))
        ary = np.array(im.convert('RGB').resize((half, half), Image.Resampling.LANCZOS),
                       dtype=np.float32)
        ary = ary / DIVISOR.get(model, max(float(ary.max()), 1e-6))
        tmp = np.zeros((half, half, 3), dtype=np.float32)
        for c in range(3):
            tmp[:, :, c] = (ary[:, :, c] - mean[c]) / std[c]
        r, cc = divmod(i, 2)
        canvas[:, r * half:(r + 1) * half, cc * half:(cc + 1) * half] = tmp.transpose((2, 0, 1))

    feed = np.expand_dims(canvas, 0).astype(np.float32)
    out = sess.run(None, {sess.get_inputs()[0].name: feed})[0][:, 0, :, :]
    pred = np.squeeze(out).astype(np.float32)
    if model in SIGMOID_MODELS:
        pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -60, 60)))
    else:
        pred = (pred - pred.min()) / max(float(pred.max() - pred.min()), 1e-8)
    big = Image.fromarray((pred.clip(0, 1) * 255).astype('uint8'), mode='L')

    masks = []
    for i in range(len(imgs)):
        r, cc = divmod(i, 2)
        q = big.crop((cc * half, r * half, (cc + 1) * half, (r + 1) * half))
        masks.append(q.resize(imgs[i].size, Image.Resampling.LANCZOS))
    return masks


def _even_windows(start, end, step):
    """把 [start, end) 均匀切成若干段，每段长度接近 step（最后一段不拖成小尾）。"""
    import math
    n = max(1, int(math.ceil((end - start) / float(max(step, 1)))))
    size = (end - start) / float(n)
    return [(int(start + i * size), int(start + (i + 1) * size)) for i in range(n)]


def predict_mask_multiscale(img, model='', overlap=0.15, max_tiles=12):
    """分块放大重抠：解决细结构（细喷嘴、细把手、细支架）被抹平的问题。

    分割模型会把整张图压到 320（或 1024）见方推理，一根只有十几像素宽的
    金属喷嘴在这个尺度上只剩 2~3 像素，直接判成背景，抠图结果就「少了个
    嘴」。做法：先用全图粗抠定位主体，再把主体区域切成若干块、每块单独
    放大推理（等效分辨率提高 2~4 倍），最后逐像素取最大值合并。

    只在主体足够大时才分块；块数超过 max_tiles 就自动放大块边长，避免
    大图上推理次数失控。
    """
    model = pick_model(model)
    if not model:
        raise RuntimeError('没有本地抠图模型。把 .onnx 放进 _models/ 文件夹')
    _, size, _, _ = SPECS[model]
    W, H = img.size
    base = np.array(predict_mask(img, model))
    # 阈值必须低：淡色细花在原图上只有 20~70 的弱信号，用 80 会把花
    # 排除在分块范围外，花永远得不到放大重抠的机会（放大后能到 255）。
    ys, xs = np.where(base > 20)
    if len(xs) == 0:
        return Image.fromarray(base, 'L'), 0
    bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    px = int((bx1 - bx0) * 0.10) + 8
    py = int((by1 - by0) * 0.10) + 8
    bx0, by0 = max(0, bx0 - px), max(0, by0 - py)
    bx1, by1 = min(W, bx1 + px), min(H, by1 + py)
    cw, ch = bx1 - bx0, by1 - by0

    tile = int(size * 2.0)                 # 每块只缩到 1/2，细藤条在模型里才不只是 1 像素
    if max(cw, ch) <= tile * 1.1:
        return Image.fromarray(base, 'L'), 0   # 主体本来就不大，单次推理够用
    while True:
        step = max(1, int(tile * (1 - overlap)))
        nx = len(_even_windows(bx0, bx1, step))
        ny = len(_even_windows(by0, by1, step))
        if nx * ny <= max_tiles:
            break
        tile = int(tile * 1.35)

    acc = base.copy()
    used = 0
    for (cy0, cy1) in _even_windows(by0, by1, step):
        for (cx0, cx1) in _even_windows(bx0, bx1, step):
            sub = img.crop((cx0, cy0, cx1, cy1))
            m = np.array(predict_mask(sub, model))
            # 按绝对像素数判断，不按比例。一朵花在整块里占比可能远低于
            # 0.4%，原写法会把「只有花」的分块整块当背景丢掉。
            if int((m > 200).sum()) < max(120, int(m.size * 0.0006)):
                continue
            acc[cy0:cy1, cx0:cx1] = np.maximum(acc[cy0:cy1, cx0:cx1], m)
            used += 1
    return Image.fromarray(acc, 'L'), used


def _keep_real_components(core, min_px=60, min_ratio=0.012):
    """保留所有成规模的前景核心块，不再只留面积最大的那一块。

    花瓶上插的花、细颈上的装饰，靠几像素宽的杆和主体相连；图被缩到
    320/1024 推理后连接断开，花朵就成了独立的小连通块。原来只留最大
    块，会把整朵花当杂物删掉。这里按 1.2% 主体面积的门槛保留所有
    成规模的块，孤立噪点仍然滤掉。
    """
    import numpy as np
    from scipy import ndimage
    lab, n = ndimage.label(core)
    if n <= 1:
        return core
    sizes = ndimage.sum(core, lab, range(1, n + 1))
    main = float(sizes.max())
    keep = np.zeros_like(core)
    for i in range(1, n + 1):
        if sizes[i - 1] >= max(min_px, main * min_ratio):
            keep |= (lab == i)
    return keep


def boost_light_stems(src, mask):
    """补回分割模型认不出的浅色细杆（香薰藤条、白色支杆）。

    模型把整图压到 320 推理，几像素宽的白色细杆只剩 1 像素，
    信号低于阈值直接丢了。这里在原图上按「高亮 + 竖直连续 +
    底部贴着产品」找细杆，补进 mask。只在产品主体上方操作，
    没有细杆的产品不受影响。
    """
    import cv2
    from scipy import ndimage
    a = np.array(mask, dtype=np.uint8)
    solid = a > 180
    if not solid.any():
        return mask
    lab, n = ndimage.label(solid)
    if n < 1:
        return mask
    sizes = ndimage.sum(solid, lab, range(1, n + 1))
    main = lab == (1 + int(np.argmax(sizes)))
    ys, xs = np.where(main)
    top = int(ys.min())
    main_h = int(ys.max()) - top
    if top < 150:                      # 主体贴着画面顶，没有杆的空间
        return mask
    ys2, xs2 = np.where(a > 100)
    if not len(ys2):
        return mask
    y0 = max(0, int(ys2.min()) - 10)
    # 主块顶端常把黑杆也算进去，只到 top+20 会漏掉白杆下半段。
    # 往下扩到瓶身内部；瓶身是深色的，不会被高亮提取误加进来。
    y1 = min(a.shape[0], top + max(400, int(main_h * 0.4)))
    if y1 - y0 < 150:
        return mask
    x0 = max(0, int(xs2.min()) - 20)
    x1 = min(a.shape[1], int(xs2.max()) + 20)
    rgb = np.array(src.convert('RGB'))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[y0:y1, x0:x1]
    m = (hsv[:, :, 2] > 165).astype(np.uint8) * 255
    # 竖直开运算：只留连续竖条，横着的反光和散点全去掉
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((51, 1), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((21, 1), np.uint8))
    nn, ll, st, _ = cv2.connectedComponentsWithStats(m)
    add = np.zeros_like(a)
    H = y1 - y0
    for i in range(1, nn):
        x, y, w, h, area = st[i]
        # 细长、够高、底边接近瓶口；横向的白花/背景亮块不会被选上
        if area > 1000 and h > 300 and h / max(w, 1) > 1.8 and (y + h) > H * 0.5:
            block = add[y0 + y:y0 + y + h, x0 + x:x0 + x + w]
            block[ll[y:y + h, x:x + w] == i] = 255
    if not add.any():
        return mask
    return Image.fromarray(np.maximum(a, add), 'L')


def prune_with_second_model(src, mask, model):
    """用稳定档模型否决精细档的"假前景"。

    rmbg 边缘细，但遇到紧贴产品的浅色板/背景墙时，会把那一整块也判成
    产品（不锈钢置物架右侧的大理石板就是这种情况），而且它和提手连在
    一起，靠连通域删不掉。u2netp 这类图反而不认那块板。这里拿它当
    前景先验：只保留它圈到的范围（放宽一圈，避免误伤细杆）。

    两道保险：u2netp 的前景太少、或两个模型的主体位置对不上，都直接
    放弃这一步，维持原来的 rmbg 结果。
    """
    if model != 'rmbg' or 'u2netp' not in model_files():
        return mask
    try:
        import cv2
        a = np.array(mask, dtype=np.uint8)
        u = np.array(predict_mask_multiscale(src, 'u2netp')[0], dtype=np.uint8)
        core_a, core_u = a > 160, u > 120
        if int(core_a.sum()) < 100 or int(core_u.sum()) < int(core_a.sum()) * 0.08:
            return mask
        ya, xa = np.where(core_a)
        yu, xu = np.where(core_u)
        ax0, ax1, ay0, ay1 = int(xa.min()), int(xa.max()), int(ya.min()), int(ya.max())
        ux0, ux1, uy0, uy1 = int(xu.min()), int(xu.max()), int(yu.min()), int(yu.max())
        ix0, ix1 = max(ax0, ux0), min(ax1, ux1)
        iy0, iy1 = max(ay0, uy0), min(ay1, uy1)
        inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        area_a = max(1, (ax1 - ax0) * (ay1 - ay0))
        if inter < area_a * 0.35:
            return mask
        r = max(8, min(src.size) // 140)
        prior = cv2.dilate(core_u.astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        prior = cv2.GaussianBlur(prior.astype(np.float32) * 255.0, (0, 0), max(2, r / 3.0))
        out = (a.astype(np.float32) * prior / 255.0).clip(0, 255).astype(np.uint8)
        return Image.fromarray(out, mode='L')
    except Exception:
        return mask


def clear_shelf_gap(mask):
    """双层置物架层间清理：只保留贯穿上下的细竖杆，删掉误抠进来的背景块。

    窗帘/背景板紧贴托盘时，rmbg 会把它连着托盘一起判成前景，且和金属
    同色，靠颜色或连通域都分不开。双层架的结构特征是：两层托盘之间是
    镂空的，只有几根细竖杆从上层通到下层。这里先找出两块宽横带（托盘），
    在层间按列覆盖率挑出窄而贯穿的竖杆，其余列全部清空；再清掉上层带
    上方那种方形背景块（宽高比接近 1，提手是细条、托盘是长条，都不误删）。

    触发条件很保守：必须检出两个宽横带、层间有 2~6 根细杆、且层间确实
    有大量非竖杆前景。普通单品、单层架、白花、瓶子都不会命中。
    """
    try:
        import cv2
        a = np.array(mask, dtype=np.uint8)
        m = a > 140
        H, W = m.shape
        rf = m.sum(axis=1) / W
        band = rf > 0.55
        segs, s = [], None
        for y in range(H):
            if band[y] and s is None:
                s = y
            if not band[y] and s is not None:
                if y - s > max(18, H * 0.01):
                    segs.append((s, y - 1))
                s = None
        if s is not None:
            segs.append((s, H - 1))
        if len(segs) < 2:
            return mask
        b1, b2 = segs[0], segs[1]
        # 层间清理必须从上层托盘「带底之后」开始：托盘前沿下沿常有阶梯
        # 装饰，仍落在带内；若从带高 85% 提前切入并按列清零，会把托盘
        # 前沿下半截当成非竖杆列削掉（成品出现阶梯状缺口）。带底之后
        # 才是真正的镂空层间，窗帘根部也在这一段，清理同样覆盖得到。
        y0 = b1[1] + 1
        # 下端同样退几像素，避免把下托盘上沿金属边当成层间列削掉
        y1 = max(y0 + 4, b2[0] - max(6, int((b2[1] - b2[0]) * 0.03)))
        if y1 - y0 < H * 0.05:
            return mask
        sub = m[b1[0]:b1[1] + 1]
        xs = np.where(sub.any(axis=0))[0]
        bw = max(1, int(xs.max() - xs.min()))
        if bw < 300:
            return mask
        roi = m[y0:y1]
        col = roi.mean(axis=0)
        hot = col > 0.4
        runs, s = [], None
        for x in range(W):
            if hot[x] and s is None:
                s = x
            if not hot[x] and s is not None:
                runs.append([s, x - 1])
                s = None
        if s is not None:
            runs.append([s, W - 1])
        maxw = max(90, int(bw * 0.05))
        keep = np.zeros(W, dtype=bool)
        rods = 0
        for r in runs:
            w = r[1] - r[0] + 1
            if w <= maxw and float(col[r[0]:r[1] + 1].mean()) > 0.45:
                keep[r[0]:r[1] + 1] = True
                rods += 1
        if not (2 <= rods <= 6):
            return mask
        widen = cv2.dilate(keep.astype(np.uint8), np.ones((1, 13), np.uint8)) > 0
        gap_total = int(roi.sum())
        keep_total = int(roi[:, np.where(widen)[0]].sum())
        if keep_total > gap_total * 0.75:   # 层间本来就空，跳过
            return mask
        out = a.copy()
        out[y0:y1] = np.where(widen[None, :], a[y0:y1], 0).astype(np.uint8)
        # 上层带上方的方形背景块：宽高比 0.5~2 且够大；提手细、托盘长，不命中
        # 截止点比带顶再退 6px：窗帘根部最后几行会和托盘连成一片，
        # 一旦连通就变成「长条」不再命中方块判据，整块窗帘会漏删。
        # 退开后窗帘主体仍完整落在检测区内（它是独立宽块，托盘是长条）。
        top_end = max(1, b1[0] - 6)
        top = m[:top_end].astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(top, 8)
        for i in range(1, n):
            x, cy, w, h, area = st[i]
            if area > 20000 and 0.5 < w / max(1, h) < 2.0:
                out[:top_end][lab == i] = 0
        return Image.fromarray(out, 'L')
    except Exception:
        return mask


def refine_mask(mask):
    """清掉「远处低置信度」的半透明区域。

    模型放大后会在主体外留下一圈 alpha≈10~60 的薄雾（背景里的桌椅、
    桌面）。后面的 polish 会把这些像素当成产品边缘去补色，成品上就出现
    一块淡色杂物。做法：以高置信度实心区为锚，软边只保留在它附近。
    """
    from scipy import ndimage
    a = np.array(mask, dtype=np.uint8)
    a = np.where(a < 40, 0, a).astype(np.uint8)   # 先去最淡的噪点
    core = a >= 200
    if not core.any():
        return fill_shallow_defects(Image.fromarray(a, mode='L'))
    core = _keep_real_components(core)
    r = max(8, min(a.shape) // 110)               # 约 12px，够容纳软边
    near = ndimage.binary_dilation(core, structure=np.ones((2 * r + 1,) * 2, bool))
    a = np.where(near, a, 0).astype(np.uint8)
    return fill_shallow_defects(Image.fromarray(a, mode='L'))


def refine_mask_precise(mask, fill=True):
    """精细边缘重建（clean 档）：解决产品边缘一圈灰白雾 + 锯齿。

    和 refine_mask 的区别：
      1. 圆形核开运算去孤立噪点（方形核会留直角锯齿）
      2. 高置信核心 + 11px 邻域裁剪，把放大后的远处薄雾彻底切掉
      3. alpha 过渡带陡峭化（25→0 / 200→255），边缘从"糊"变"实"
      4. 极小高斯收尾，只去锯齿不挪边
      5. 擦掉贴着轮廓的一圈极淡灰线（模型边缘外的描边残留）

    fill=False：不再做凸包补缺口。分块放大已经拿回了细结构，此时再补
    反而会把「喷嘴和瓶肩之间的空隙」这种真实凹口糊成实体。
    """
    import cv2
    from scipy import ndimage
    a = np.array(mask, dtype=np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    a = cv2.morphologyEx(a, cv2.MORPH_OPEN, ker)
    core = a >= 215
    if not core.any():
        return fill_shallow_defects(Image.fromarray(a, mode='L')) if fill \
            else Image.fromarray(a, mode='L')
    core = _keep_real_components(core)
    near = cv2.dilate(core.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    a = np.where(near, a, 0).astype(np.uint8)
    # 淡灰描边：离实心区超过 4px 的淡像素一律清掉
    solid = a >= 140
    near_solid = cv2.dilate(solid.astype(np.uint8),
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    a = np.where((a < 90) & (~near_solid), 0, a).astype(np.uint8)
    # 陡化：25→0、140→255。分母从 175 收到 115：不锈钢/银色件与浅灰背景
    # 对比低，模型只给 70~140 的软信号，旧曲线下这些像素只有三成不透明度，
    # 看起来就是「金属扣不出来」。收陡后弱信号金属变实，边缘依旧平滑。
    a = np.clip((a.astype(np.float32) - 25) / 115 * 255, 0, 255).astype(np.uint8)
    a = np.where(a < 16, 0, a).astype(np.uint8)
    a = cv2.GaussianBlur(a, (3, 3), 0.6)
    if not fill:
        return Image.fromarray(a.astype(np.uint8), mode='L')
    return fill_shallow_defects(Image.fromarray(a.astype(np.uint8), mode='L'))


def fill_shallow_defects(mask, max_depth_ratio=0.07, min_depth=5):
    """补回模型误删的「浅缺口」：产品转角、薄边、深色纹理处的缺口。

    只补凸包与轮廓之间又浅又短的小凹口；深度上限为 subjects 短边的 7%，
    跨度上限为短边的 50%。置物架开口、碗内镂空、碟子与底座之间的背景
    都属于深/大凹口，不会被误填成实体。
    """
    import cv2
    a = np.array(mask, dtype=np.uint8)
    binary = (a >= 90).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    c = max(contours, key=cv2.contourArea)
    n = len(c)
    if n < 4:
        return mask
    hull = cv2.convexHull(c, returnPoints=False)
    if hull is None or len(hull) < 4:
        return mask
    defects = cv2.convexityDefects(c, hull)
    if defects is None:
        return mask
    if defects.ndim == 3:
        defects = defects[:, 0, :]
    x, y, w, h = cv2.boundingRect(c)
    max_depth = max(min_depth, min(w, h) * max_depth_ratio)
    add = np.zeros_like(a)
    for s, e, f, depth in defects:
        depth = depth / 256.0
        if depth < min_depth or depth > max_depth:
            continue
        ps, pe = c[s][0], c[e][0]
        span = float(np.linalg.norm(ps.astype(np.float32) - pe.astype(np.float32)))
        if span < 3 or span > min(w, h) * 0.5:
            continue
        # 取 s→e 之间较短的那段轮廓，连成「轮廓 + 凸包直边」的封闭缺口
        forward, backward = (e - s) % n, (s - e) % n
        if forward <= backward:
            idx = [(s + i) % n for i in range(forward + 1)]
        else:
            idx = [(s - i) % n for i in range(backward + 1)][::-1]
        cv2.fillPoly(add, [np.array([c[i][0] for i in idx], np.int32)], 255)
    if not add.any():
        return mask
    out = np.maximum(a, cv2.GaussianBlur(add, (3, 3), 0))
    return Image.fromarray(out, 'L')


def remove_bg(img, model='', fine=False, max_side=0):
    """输入任意 PIL 图，返回 RGBA 透明底产品图。

    fine=True：走精细边缘重建（clean 档），边缘更利落、灰雾更少。
    默认用 512 高速档：先裁主体再推理，实测速度约为 1024 版的 8 倍，
    产品照的 mask 与 1024 版 IoU 约 0.995。需要抠极细发丝或复杂多主体时，
    可显式选择 birefnet 的 1024 极致档。

    1024 版 BiRefNet：单次 1024 推理就能把细杆/提手/脚轮/镂空层间一次抠全，
    后面那套「分块放大 + 二次模型先验 + 结构清理」是给旧模型补漏用的，
    对 BiRefNet 反而是误伤（会把完整的杆和托盘当背景削掉），必须跳过。

    max_side：先在原图阶段限制长边。最终成品只有 2400px，4K 原图先按
    1229 万像素生成蒙版再缩回去纯属重复计算，还会显著抬高内存峰值。
    """
    if not available():
        raise RuntimeError('本地抠图不可用：缺模型或 onnxruntime')
    src = ImageOps.exif_transpose(img).convert('RGB')
    if max_side and max(src.size) > max_side:
        scale = float(max_side) / max(src.size)
        src = src.resize(
            (max(1, int(src.width * scale)), max(1, int(src.height * scale))),
            Image.Resampling.LANCZOS)
    want = pick_model(model)
    LAST_MODEL[0] = want          # 供 engine 判断是否跳过剪膜（BiRefNet 自带干净边）
    if want == 'birefnet_fast':
        # 512 高速档先按主体外框裁切；产品占满输入后，细杆/喷头仍能保住。
        raw = predict_mask_cropped(src, 'birefnet_fast')
        mask = raw.filter(ImageFilter.GaussianBlur(0.5))
    elif want == 'birefnet':
        raw = predict_mask(src, 'birefnet')
        # 只做一圈极轻羽化收锯齿，保留 BiRefNet 原生软边（发丝/半透明质感）
        mask = raw.filter(ImageFilter.GaussianBlur(0.5))
    else:
        # 边缘自检：背景干净时自动切到 rmbg；白墙背景自动回落，维持原行为
        if rmbg_confident(src, model):
            model = 'rmbg'
        # 细结构（细喷嘴/细把手/细腿）必须分块放大才抠得住，否则会整根消失
        raw, tiles = predict_mask_multiscale(src, model)
        raw = prune_with_second_model(src, raw, model)
        raw = boost_light_stems(src, raw)
        if fine:
            # 分块已经把细结构和凹口拿回来了，不再做凸包补缺口（补了会把真凹口糊死）
            mask = refine_mask_precise(raw, fill=(tiles == 0))
        else:
            mask = refine_mask(raw)
            # 320/1024 放大后的轻微锯齿，用极轻模糊收一下，不损失边缘位置
            mask = mask.filter(ImageFilter.GaussianBlur(0.6))
        # 双层置物架：层间镂空区只留细竖杆，清掉误抠的窗帘/背景板
        mask = clear_shelf_gap(mask)
    out = src.convert('RGBA')
    out.putalpha(mask)
    return out


if __name__ == '__main__':
    import sys, time
    print(status()[0])
    if len(sys.argv) > 1:
        t = time.time()
        r = remove_bg(Image.open(sys.argv[1]))
        dst = sys.argv[2] if len(sys.argv) > 2 else '_tmp/local_test.png'
        os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
        r.save(dst)
        print('耗时 %.1fs，输出 %s %s' % (time.time() - t, dst, r.size))
