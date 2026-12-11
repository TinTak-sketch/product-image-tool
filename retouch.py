# -*- coding: utf-8 -*-
"""
产品图精修工具（器事 · 石材摆件）
================================
把原图丢进 input/ 文件夹，双击 run.bat，成品自动出现在 output/，再双击
上传到图库.bat 就能把成品写回云端产品库。

默认每张原图只出 1 张 1200x1200 成品（<文件名>.jpg）：
背景默认「纯白」，产品水平居中、统一出血率（主体占高 58%，底边固定在 79%）。
需要别的背景用 --bg 纯白 / 深色 / 自动深浅；其他版式用 --styles。

新增可视化窗口：双击「产品图工具.bat」，在界面里选图、调背景和留白、看预览、出成品。

跑完原图自动归档到 input/_已处理/，input 只留新图；
授权中途过期会把没做完的写进 待办.txt，换新授权后双击自动续做。

抠图方式：默认「纯本地」——本机 ONNX 模型推理，不联网、不需要令牌、不消耗积分。
  1. 图片本身带透明通道 → 直接用
  2. 本地 ONNX 模型（_models/*.onnx）→ 离线 AI 抠图
  3. 本地模型不可用时明确报错，绝不偷偷调用云端接口

只有显式指定 --matting cloud 才会走云端 AI 抠图（需要 token.txt）。
"""
import os, sys, io, glob, time, re, subprocess, argparse, shutil
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))


class _Tee:
    """输出同时进控制台和 run.log——窗口空白时靠日志排查"""
    def __init__(self, stream, logpath):
        self.stream = stream
        self.log = open(logpath, 'w', encoding='utf-8')

    def write(self, s):
        try:
            if self.stream:
                self.stream.write(s)
        except Exception:
            pass
        try:
            self.log.write(s)
        except Exception:
            pass

    def flush(self):
        try:
            if self.stream:
                self.stream.flush()
        except Exception:
            pass
        try:
            self.log.flush()
        except Exception:
            pass


from PIL import Image, ImageDraw, ImageFilter, ImageEnhance, ImageChops, ImageFont

# ---------------- 基本参数 ----------------
import datetime
IN_DIR  = os.path.join(BASE, 'input')
OUT_DIR = os.path.join(BASE, 'output')
TMP_DIR = os.path.join(BASE, '_tmp')


def setup_log():
    """只在命令行直接运行时把 stdout 接到 run.log。

    engine.py / web_server.py 会 import 本模块，导入时不能再改全局 stdout：
    网页服务有自己的请求日志，桌面版也要从子进程 stdout 拿错误信息。
    """
    try:
        if hasattr(sys.stdout, 'buffer'):
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8',
                                          errors='replace', line_buffering=True)
    except Exception:
        pass
    try:
        sys.stdout = _Tee(sys.stdout, os.path.join(BASE, 'run.log'))
    except Exception:
        pass
    print('运行时间：%s' % datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

CAN   = 2400   # 内部渲染画布（大画布渲染再缩小，边缘干净）
FINAL = 1200   # 输出尺寸

# 统一构图：所有产品用同一组数字，不随照片宽高比漂移
DEFAULT_BG       = '纯白'     # 默认背景：白底主图 C
DEFAULT_FILL     = 0.58       # 主体占画布高度（白底主图 C）
DEFAULT_BASELINE = 0.79       # 产品底边所在高度（上下留白各约 21%）
DEFAULT_MAX_W    = 0.84       # 主体最宽占比，超了按宽度缩放，保证左右各留 ≥8% 且不被裁切
BG_CHOICES       = ('高级灰', '纯白', '深色', '浅冰蓝')

# 可选的外部 AI 抠图脚本；默认纯本地运行，不依赖任何外部路径。
MATTING_SCRIPTS = [
    os.environ.get('PRODUCT_MATTING_SCRIPT', ''),
]

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')


# ============================================================
# 一、抠图
# ============================================================
def has_alpha(im):
    return im.mode in ('RGBA', 'LA') and im.split()[-1].getextrema()[0] < 255


def load_token():
    """优先级：命令行 > token.txt > 环境变量"""
    tok = os.environ.get('WB_TOKEN', '').strip()
    p = os.path.join(BASE, 'token.txt')
    if os.path.exists(p):
        tok = open(p, encoding='utf-8-sig').read().strip() or tok
    return tok


TODO_FILE = lambda: os.path.join(BASE, '待办.txt')
DONE_DIR = lambda: os.path.join(BASE, 'input', '_已处理')


def token_ttl_min():
    """授权剩余分钟数。负数=已过期。
    优先读 token_expires.txt（ISO 时间）；没有就按 token.txt 文件年龄估算（寿命按 15 分钟）。
    """
    p = os.path.join(BASE, 'token_expires.txt')
    if os.path.exists(p):
        try:
            exp = datetime.fromisoformat(open(p, encoding='utf-8').read().strip())
            now = datetime.now(exp.tzinfo) if exp.tzinfo else datetime.now()
            return (exp - now).total_seconds() / 60
        except Exception:
            pass
    tp = os.path.join(BASE, 'token.txt')
    if os.path.exists(tp):
        return 15 - (time.time() - os.path.getmtime(tp)) / 60
    return None


def read_todo():
    p = TODO_FILE()
    if not os.path.exists(p):
        return []
    return [x.strip() for x in open(p, encoding='utf-8').read().splitlines()
            if x.strip() and not x.startswith('#')]


def write_todo(names):
    p = TODO_FILE()
    if not names:
        if os.path.exists(p):
            os.remove(p)
        return
    with open(p, 'w', encoding='utf-8') as f:
        f.write('# 这些图上次没做完（换新授权后双击 run.bat 会自动只补这几张）\n')
        f.write('\n'.join(names) + '\n')


def archive_inputs(in_dir, names):
    """把已处理的原图挪进 input/_已处理/，让 input 只留新图"""
    if not names:
        return 0
    dest = os.path.join(in_dir, '_已处理')
    os.makedirs(dest, exist_ok=True)
    moved = 0
    for n in names:
        src = os.path.join(in_dir, n)
        if not os.path.isfile(src):
            continue
        dst = os.path.join(dest, n)
        if os.path.exists(dst):
            stem, ext = os.path.splitext(n)
            dst = os.path.join(dest, '%s_%d%s' % (stem, int(time.time()), ext))
        try:
            shutil.move(src, dst)
            moved += 1
        except OSError:
            pass
    return moved


class TokenExpired(RuntimeError):
    """AI 抠图令牌失效：必须停下来换 token，不能退回本地抠图（会出废图）"""
    pass


def matting_api(src_path, token):
    """调 WorkBuddy 图像技能做 AI 抠图，返回 RGBA 图"""
    script = next((s for s in MATTING_SCRIPTS if os.path.exists(s)), None)
    if not script:
        raise RuntimeError('未找到 AI 抠图脚本')
    src_path = os.path.abspath(src_path)   # 子进程在 _tmp 里跑，必须用绝对路径
    os.makedirs(TMP_DIR, exist_ok=True)
    # 清掉上一轮残留，避免取到旧结果（曾导致整批图变成同一张）
    for old in glob.glob(os.path.join(TMP_DIR, 'processed_image_*.png')):
        try: os.remove(old)
        except OSError: pass
    t0 = time.time()
    r = subprocess.run(
        [sys.executable, script, 'image-edit', '--operation', 'matting',
         '--image-file', src_path,
         '--prompt', '精确抠出画面中央的产品主体（完整轮廓，边缘干净，不要背景和阴影）',
         '--token', token],
        cwd=TMP_DIR, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300)
    out = (r.stdout or '') + (r.stderr or '')

    # 令牌失效：立刻停下（继续用本地抠图只会出废图，让用户以为工具坏了）
    if 'AUTHENTICATION_EXPIRED' in out or 'AUTH_EXPIRED' in out or 'TOKEN_EXPIRED' in out:
        raise TokenExpired('AI 抠图令牌已过期')

    # 1) 优先从返回 JSON 的 "path" 字段解析（最可靠）
    cands = []
    for m in re.finditer(r'"path"\s*:\s*"([^"]+)"', out):
        p = m.group(1).replace('\\\\', '\\')
        if os.path.exists(p):
            cands.append(p)
    # 2) 退而求其次：本轮新生成的临时文件
    if not cands:
        cands = [p for p in glob.glob(os.path.join(TMP_DIR, 'processed_image_*.png'))
                 if os.path.getmtime(p) >= t0 - 2]
    if not cands:
        raise RuntimeError('AI 抠图没有返回结果：%s' % out[-300:])
    cands.sort(key=os.path.getmtime)
    return Image.open(cands[-1]).convert('RGBA')


def matting_local_white(im):
    """本地白墙抠图：从四边泛洪，把与边界相连的近背景色当背景。
    加了两道护栏，避免白产品被"啃边"：
      1) 轮廓护栏——遇到明显边缘（产品轮廓线）不穿越
      2) 收缩补偿——泛洪后先膨胀 1~2px 再回缩，补回被吃掉的一圈
    仅适合浅色/纯色背景，复杂背景请用 AI 抠图。
    """
    from collections import deque
    rgb = im.convert('RGB')
    w, h = rgb.size
    px = rgb.load()

    # 背景色估计：四角 + 四边中点的中位数（比单点稳）
    probes = [(2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3),
              (w // 2, 2), (w // 2, h - 3), (2, h // 2), (w - 3, h // 2)]
    cols = sorted((px[x, y] for x, y in probes), key=lambda c: sum(c))
    base = cols[len(cols) // 2]
    tol = 26

    # 轮廓护栏：Sobel 边缘图，边缘强的地方不许泛洪通过
    edge = rgb.convert('L').filter(ImageFilter.FIND_EDGES)
    ep = edge.load()

    mask = Image.new('L', (w, h), 255)     # 255=保留，0=背景
    mp = mask.load()

    def near(c):
        return all(abs(c[i] - base[i]) <= tol for i in range(3))

    dq = deque()
    for x in range(w):
        for y in (0, h - 1):
            if near(px[x, y]): dq.append((x, y))
    for y in range(h):
        for x in (0, w - 1):
            if near(px[x, y]): dq.append((x, y))

    while dq:
        x, y = dq.popleft()
        if mp[x, y] == 0:
            continue
        mp[x, y] = 0
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < w and 0 <= ny < h and mp[nx, ny] and ep[nx, ny] < 40 \
                    and near(px[nx, ny]):
                dq.append((nx, ny))

    # 孔洞回填：被前景完全包住的背景块（杯口亮部常被误判）重新算作产品
    bgmask = mask.point(lambda v: 255 if v == 0 else 0)          # 背景=255
    reach = Image.new('L', (w, h), 0)
    rp = reach.load()
    dq2 = deque()
    for x in range(w):
        for y in (0, h - 1):
            if bgmask.getpixel((x, y)): dq2.append((x, y))
    for y in range(h):
        for x in (0, w - 1):
            if bgmask.getpixel((x, y)): dq2.append((x, y))
    while dq2:
        x, y = dq2.popleft()
        if rp[x, y]: continue
        rp[x, y] = 255
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < w and 0 <= ny < h and not rp[nx, ny] and bgmask.getpixel((nx, ny)):
                dq2.append((nx, ny))
    holes = ImageChops.subtract(bgmask, reach)                    # 封闭的背景块
    mask = ImageChops.lighter(mask, holes)

    # 先膨胀补边 → 再回缩收紧 → 羽化
    mask = mask.filter(ImageFilter.MaxFilter(5))
    mask = mask.filter(ImageFilter.MinFilter(5))
    mask = mask.filter(ImageFilter.GaussianBlur(1.0))
    out = rgb.convert('RGBA')
    out.putalpha(mask)
    return out


def keep_main_component(prod):
    """AI 抠图偶尔会把照片里的杂物（旁边的物件、背景一角）一起抠进来，
    合成后画面里出现第二个物体，看起来像"形变/重影"。
    处理：只保留面积最大的连通块（产品主体），贴着画面边缘的「很小」块才丢弃。
    不贴边的次要块、贴边但面积超过主体 12% 的块（可能是盖子、底座、侧板）
    一律保留，避免把产品自身部件当杂物删掉。
    """
    try:
        from scipy import ndimage
        import numpy as _np
    except ImportError:
        return prod
    a = _np.array(prod.split()[3])
    solid = a > 40
    if solid.sum() < 50:
        return prod
    lab, n = ndimage.label(solid)
    if n <= 1:
        return prod
    sizes = ndimage.sum(solid, lab, range(1, n + 1))
    main = int(_np.argmax(sizes)) + 1
    h, w = solid.shape
    dropped = 0
    keep_mask = (lab == main)
    for i in range(1, n + 1):
        if i == main or sizes[i - 1] < 50:
            continue
        ys, xs = _np.where(lab == i)
        touch = xs.min() <= 1 or ys.min() <= 1 or xs.max() >= w - 2 or ys.max() >= h - 2
        small = sizes[i - 1] < sizes[main - 1] * 0.12
        if touch and small:
            dropped += 1
            print('    丢弃杂物块 %dx%d（贴边，占主体 %.0f%%）'
                  % (xs.max() - xs.min() + 1, ys.max() - ys.min() + 1,
                     sizes[i - 1] / sizes[main - 1] * 100))
        else:
            keep_mask = keep_mask | (lab == i)
    if dropped == 0:
        return prod
    a2 = _np.where(keep_mask, a, 0).astype(_np.uint8)
    out = prod.copy()
    out.putalpha(Image.fromarray(a2, 'L'))
    bb = out.split()[3].getbbox()
    return out.crop(bb) if bb else out


def _side_tilt(solid, max_deg=15.0):
    """用产品左右两条侧边估计倾斜角（正=需要逆时针转回来）。

    返回 (角度或 None, 可用窗口数, 因左右不平行而作废的窗口数)。
    第三个值 >0 说明画面有透视（3/4 侧拍），这时任何旋转都不对，调用方
    应该直接放弃对齐，别再退回去用内部纹理线。
    """
    import numpy as np
    from scipy import ndimage
    h, w = solid.shape
    ys = np.where(solid.any(axis=1))[0]
    if len(ys) < 40:
        return None, 0, 0
    y0, y1 = int(ys.min()), int(ys.max())
    L, R, Y = [], [], []
    for y in range(int(y0 + 0.22 * (y1 - y0)), int(y0 + 0.78 * (y1 - y0))):
        xs = np.where(solid[y])[0]
        if len(xs) < 5:
            continue
        L.append(float(xs.min()))
        R.append(float(xs.max()))
        Y.append(float(y))
    if len(Y) < 30:
        return None, 0, 0
    span = float(np.percentile(np.array(R) - np.array(L), 90))
    if span < 20:
        return None, 0, 0
    L = np.array(L)
    R = np.array(R)
    Y = np.array(Y)
    keep = (R - L) > 0.60 * span          # 去掉泵头/瓶肩/底座这些收窄段
    L, R, Y = L[keep], R[keep], Y[keep]
    if len(Y) < 40:
        return None, 0, 0
    L = ndimage.median_filter(L, size=11, mode='nearest')
    R = ndimage.median_filter(R, size=11, mode='nearest')
    # 分窗取局部斜率再取中位数：瓶身有锥度/鼓度，整段拟合会被带偏
    win, step = 60, 30
    out, bad = [], 0
    for i in range(0, max(1, len(Y) - win), step):
        yy = Y[i:i + win]
        if len(yy) < 20:
            continue
        kl = float(np.polyfit(yy, L[i:i + win], 1)[0])
        kr = float(np.polyfit(yy, R[i:i + win], 1)[0])
        al = -np.degrees(np.arctan(kl))
        ar = -np.degrees(np.arctan(kr))
        if abs(al) > max_deg or abs(ar) > max_deg:
            bad += 1
            continue
        if abs(al - ar) > 2.5:            # 这一段左右不平行（透视），跳过
            bad += 1
            continue
        out.append((al + ar) / 2.0)
    if len(out) < 5:
        return None, len(out), bad
    return float(np.median(out)), len(out), bad


def level_angle(prod, max_deg=15.0):
    """估计产品摆正需要的旋转角（度），测不准就返回 None。

    两路取角：
      1. 左右侧边的倾斜（首选，最稳）
      2. 产品内部近水平长线的长度加权中位数（备用）
    两路都在、但结论差得多时，说明画面有透视或纹理干扰，直接放弃对齐，
    宁可不动也不要转歪。
    """
    try:
        import numpy as _np
        import cv2
        from scipy import ndimage
    except ImportError:
        return None
    a = _np.array(prod.convert('RGBA'))
    solid = a[:, :, 3] > 100
    if solid.sum() < 500:
        return None
    lab, n = ndimage.label(solid)
    if n > 1:
        sizes = ndimage.sum(solid, lab, range(1, n + 1))
        solid = lab == (1 + int(_np.argmax(sizes)))
    h, w = solid.shape
    side, ok_win, bad_win = _side_tilt(solid, max_deg)
    if side is None and bad_win >= 5 and bad_win > ok_win:
        # 侧边左右明显不平行 = 3/4 侧拍的透视照，转任何角度都会更歪
        return None

    inner = ndimage.binary_erosion(solid, structure=_np.ones((max(5, min(h, w) // 160) | 1,) * 2, bool))
    g = cv2.cvtColor(a[:, :, :3], cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    edges = cv2.Canny(g, 30, 90)
    edges[~inner] = 0
    lines = cv2.HoughLinesP(edges, 1, _np.pi / 360, threshold=40,
                            minLineLength=max(60, min(h, w) // 16), maxLineGap=10)
    tex = None
    if lines is not None:
        cand = []
        for x1, y1, x2, y2 in _np.asarray(lines).reshape(-1, 4):
            ang = _np.degrees(_np.arctan2(float(y2 - y1), float(x2 - x1)))
            if abs(ang) > max_deg:          # 只看接近水平的长边
                continue
            cand.append((float(ang), float(_np.hypot(x2 - x1, y2 - y1))))
        if len(cand) >= 3:
            # 按长度加权取中位数（有些线段方向相反，先排序）
            cand.sort(key=lambda t: t[0])
            tot = sum(l for _, l in cand)
            acc = 0.0
            for ang, ln in cand:
                acc += ln
                if acc >= tot / 2:
                    tex = ang
                    break
            devs = [abs(x - tex) for x, _ in cand]
            if _np.median(devs) > 1.2:      # 线本身对不齐，纹理法不可信
                tex = None

    if side is None:
        return tex
    if tex is not None and abs(side - tex) > 2.5:
        # 侧边和内部横线打架：多半是 3/4 视角的透视，别转
        return None
    return side


def deskew(prod, min_deg=0.35, max_deg=15.0):
    """把产品摆正：按水平边旋转，负角度=需要顺时针转。
    返回 (处理后的图, 实际旋转角度)；测不出或本来就很正时角度为 0。
    """
    ang = level_angle(prod, max_deg)
    if ang is None or abs(ang) < min_deg:
        return prod, 0.0
    # ang 是「边相对水平线」的角度（画面坐标 y 向下）；PIL 正角度=逆时针，
    # 直接把图按 ang 旋转即可把这条边转回水平
    out = prod.rotate(ang, resample=Image.BICUBIC, expand=True,
                      fillcolor=(0, 0, 0, 0))
    bb = out.split()[3].getbbox()
    if bb:
        out = out.crop(bb)
    return out, round(ang, 2)


def _side_limits(solid):
    """求产品轮廓在四个方向上的稳健边缘线（各行/各列边缘的中位数）。
    产品本体是方的，边缘基本落在中位数上；包装膜垂在外面时会整体外扩。
    """
    import numpy as _np
    ys, xs = _np.where(solid)
    if len(xs) < 50:
        return None
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    right, left, top, bot = [], [], [], []
    for y in range(y0, y1 + 1):
        r = _np.where(solid[y])[0]
        if len(r):
            right.append(r.max())
            left.append(r.min())
    for x in range(x0, x1 + 1):
        c = _np.where(solid[:, x])[0]
        if len(c):
            top.append(c.min())
            bot.append(c.max())
    return dict(right=float(_np.median(right)), left=float(_np.median(left)),
                top=float(_np.median(top)), bot=float(_np.median(bot)))


def _looks_washed(prod, over, solid):
    """凸出部分是否「明显比产品更淡/更灰」——透明膜压过的典型特征。
    石质产品本身有纹理和饱和度，透明膜会把颜色冲淡，饱和度明显偏低。
    """
    try:
        import numpy as _np
        import cv2
    except ImportError:
        return False
    rgb = _np.array(prod.convert('RGB'))
    s = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    ps = float(_np.median(s[solid]))
    os_ = float(_np.median(s[over]))
    return os_ < ps * 0.82


def trim_film_overhang(prod, tol_ratio=0.012, max_area_ratio=0.03):
    """剪掉垂在产品外面的包装膜 / 塑料袋边。

    这类膜会跟着产品一起被抠进来，在轮廓上鼓出一圈圆弧，合成后
    看起来像产品多了个半透明的裙边。

    两条硬约束（都是踩过坑加上的）：
      1. 只看左右和下方，产品上方一律不动——泵头喷嘴、壶嘴、把手、
         提梁都长在上方，按「中位数边缘线」去裁会把它们整根切掉。
      2. 凸出部分必须比本体明显发灰发白（透明膜的特征）才裁。金属细
         杆虽然也又细又突出，但发亮有对比，不能当膜。

    返回 (处理后的图, 裁掉的像素数, 是否疑似仍有包装膜)。
    """
    try:
        import numpy as _np
        from scipy import ndimage
    except ImportError:
        return prod, 0, False
    a = _np.array(prod.split()[3])
    solid = a > 100
    if solid.sum() < 200:
        return prod, 0, False
    lab, n = ndimage.label(solid)
    if n > 1:
        sizes = ndimage.sum(solid, lab, range(1, n + 1))
        solid = lab == (1 + int(_np.argmax(sizes)))
    L = _side_limits(solid)
    if L is None:
        return prod, 0, False
    h, w = solid.shape
    tol = max(4.0, tol_ratio * min(w, h))
    Y, X = _np.mgrid[0:h, 0:w]
    over = solid & ((X > L['right'] + tol) | (X < L['left'] - tol) |
                    (Y > L['bot'] + tol))
    px = int(over.sum())
    total = int(solid.sum())
    if px < 40:
        return prod, 0, False
    ratio = px / float(total)
    if ratio > max_area_ratio:
        # 凸出太大，可能是产品本身的造型（底座外沿、把手），不裁；
        # 只有凸出部分明显比产品更"发白发灰"（像透明膜）才提示重拍
        return prod, 0, _looks_washed(prod, over, solid)
    # 必须「比本体发灰发白」才裁：金属喷嘴、深色把手这类真结构一律放过
    if not _looks_washed(prod, over, solid):
        return prod, 0, False
    # 只裁「薄片」：凸出部分离产品主体近、且自身很薄，才像膜
    thin = over & ~ndimage.binary_erosion(over, structure=_np.ones((7, 7), bool))
    if thin.sum() / float(max(px, 1)) > 0.9:
        # 几乎全是很碎的细边，可能只是抠图毛刺，保守不动
        return prod, 0, False
    a2 = a.copy()
    a2[over] = 0
    out = prod.copy()
    out.putalpha(Image.fromarray(a2, 'L'))
    bb = out.split()[3].getbbox()
    if bb:
        out = out.crop(bb)
    return out, px, False


HOW_LOCAL_AI = '本地AI抠图(离线)'
HOW_WHITE = '本地白墙抠图'


def get_cutout(src_path, token, matting='local', model='', fine=False,
               max_side=0):
    """返回抠好的 RGBA 产品图；附带说明用了哪种方式。
    fine=True：本地抠图走精细边缘重建（clean 档）。
    max_side：本地抠图前先限制原图长边，避免 4K 图按原尺寸做无用后处理。

    matting='local'（默认）：纯本地推理，绝不联网、绝不消耗积分。
                            本地模型不能用时直接报错，不静默降级出废图。
    matting='cloud'       ：显式要求才走云端 AI 抠图（需要 token）。
    """
    im = Image.open(src_path)
    if max_side and max(im.size) > max_side:
        scale = float(max_side) / max(im.size)
        im = im.resize(
            (max(1, int(im.width * scale)), max(1, int(im.height * scale))),
            Image.LANCZOS)
    if has_alpha(im):
        return im.convert('RGBA'), '自带透明底'

    if matting == 'local':
        import local_matting
        if not local_matting.available():
            raise RuntimeError('本地抠图不可用：%s（不会自动联网）'
                               % local_matting.status()[0])
        try:
            return local_matting.remove_bg(
                im, model, fine=fine, max_side=max_side), HOW_LOCAL_AI
        except Exception as e:
            raise RuntimeError('本地抠图失败：%s（不会自动联网、不消耗积分）'
                               % str(e)[:120])

    if token:
        try:
            return matting_api(src_path, token), 'AI抠图'
        except TokenExpired:
            raise
        except Exception as e:
            print('    ! 云端 AI 抠图失败（%s），改用本地白墙抠图' % str(e)[:80])
    return matting_local_white(im), HOW_WHITE


# ============================================================
# 二、产品预处理
# ============================================================
def decontaminate(prod, band=3):
    """边缘去污染：半透明边缘像素常带着背景色（白边），用内侧实心像素的颜色替换"""
    a = prod.split()[3]
    core = prod.copy()
    core.putalpha(a.point(lambda v: 255 if v > 245 else 0))
    # 把实心区域的颜色向外"扩散"，用来覆盖边缘带
    spread = core.split()[3].filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(band))
    inner = core.convert('RGB').filter(ImageFilter.GaussianBlur(band))
    filled = Image.composite(inner, prod.convert('RGB'), spread)
    edge_band = a.point(lambda v: 255 if 10 < v < 252 else 0)
    out = Image.composite(filled.convert('RGBA'), prod, edge_band)
    out.putalpha(a)
    return out


def decontaminate_full(prod, band=3):
    """精细去白边：所有 alpha<250 的边缘像素，用内侧实心色替换。
    比 decontaminate 多覆盖了"看着实心其实带背景色"的那层，边缘不再泛白。"""
    import cv2
    import numpy as np
    arr = np.array(prod).astype(np.uint8)
    a = arr[:, :, 3]
    core = a >= 240
    if not core.any():
        return prod
    core_u = core.astype(np.uint8) * 255
    spread = cv2.GaussianBlur(
        cv2.dilate(core_u, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))),
        (0, 0), band)
    band_mask = (a >= 16) & (a < 252)
    rgb_core = arr[:, :, :3].copy()
    for c in range(3):
        ch = rgb_core[:, :, c].copy()
        ch[~core] = 0
        rgb_core[:, :, c] = ch
    inner = np.stack([
        cv2.GaussianBlur(cv2.dilate(rgb_core[:, :, c],
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))),
                         (0, 0), band) for c in range(3)], axis=2)
    w = np.clip(spread.astype(np.float32) / 255.0, 0, 1)[:, :, None]
    # 半透的那一圈（alpha<240）一律按内侧色重刷：深色背景在这里最容易留一圈黑边
    w = np.where(a[:, :, None] < 240, 1.0, w)
    # 分块混合：整图 float32 副本在 4000×3000 上要 144MB×2，叠加模型常驻会 OOM。
    # 只处理 band_mask 命中的行带，逐块算完即写回 uint8，峰值内存降到 1/N。
    rows = np.where(band_mask.any(axis=1))[0]
    if len(rows):
        CH = 256
        for r0 in range(rows.min(), rows.max() + 1, CH):
            r1 = min(arr.shape[0], r0 + CH)
            sl = (slice(r0, r1), slice(None))
            src = arr[:, :, :3][sl].astype(np.float32)
            ins = inner[sl].astype(np.float32)
            ww = w[sl]
            blend = (src * (1 - ww) + ins * ww).astype(np.uint8)
            bm = band_mask[sl]
            dst = arr[:, :, :3][sl]
            dst[bm] = blend[bm]
    return Image.fromarray(arr, 'RGBA')


def snap_edge_to_bg(prod, passes=4, tol=30):
    """把轮廓边缘「吃」回真正的产品边：去掉贴着轮廓、颜色跟外面背景一样的
    那几圈像素。

    分块放大后的蒙版分辨率仍受模型输入限制，边缘常向外鼓 3~5px，把深色
    背景一起圈进来，成品上就是一道黑边。这里逐圈比较「边缘像素的颜色」和
    「紧贴外侧的背景色」，像背景就设成全透明，最多吃 passes 圈。
    """
    try:
        import numpy as _np
        import cv2
    except ImportError:
        return prod
    arr = _np.array(prod).astype(_np.uint8)
    a = arr[:, :, 3].copy()
    rgb = arr[:, :, :3].copy()
    for _ in range(passes):
        solid = a >= 128
        if solid.sum() < 100:
            break
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        ring = (cv2.dilate(solid.astype(_np.uint8), k3) > 0) & ~solid
        if ring.sum() < 20:
            break
        # 外侧背景色（用矩形均值核估计局部背景，比全局中位数更贴边）
        # rgb 只转一次 float32 复用；逐通道 blur 避免 w[:,:,None] 广播出的整图副本，
        # 峰值从原来的 ~4 份 144MB 降到 2 份，配合 engine 入口瘦身彻底不 OOM。
        rgb_f = rgb.astype(_np.float32)
        w = ring.astype(_np.float32)
        num = _np.empty_like(rgb_f)
        for c in range(3):
            num[:, :, c] = cv2.blur(rgb_f[:, :, c] * w, (15, 15))
        den = cv2.blur(w, (15, 15))[:, :, None] + 1e-6
        bg = num / den
        outer = solid & ~(cv2.erode(solid.astype(_np.uint8), k3) > 0)  # 最外一圈
        diff = _np.abs(rgb_f - bg).mean(axis=2)
        kill = outer & (diff < tol)
        if kill.sum() < 10:
            break
        before = int(solid.sum())
        a[kill] = 0
        if kill.sum() < 0.0015 * before:          # 已经贴实了，别继续往里啃
            break
    out = Image.fromarray(_np.dstack([rgb, a]), 'RGBA')
    bb = out.split()[3].getbbox()
    return out.crop(bb) if bb else out


def polish_fine(prod, sharp=True):
    """精细版预处理：全边缘去白边 + 贴外背景回吃一圈 + 轻度锐化 + 质感调色。
    配合 local_matting.remove_bg(fine=True) 使用；老流程不受影响。"""
    prod = decontaminate_full(prod, band=3)
    prod = snap_edge_to_bg(prod)
    rgb = prod.convert('RGB')
    if sharp:
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.0, percent=130, threshold=2))
    # 与原 polish 同样的质感调色，保证两档风格一致
    rgb = ImageEnhance.Brightness(rgb).enhance(1.02)
    rgb = ImageEnhance.Contrast(rgb).enhance(1.06)
    rgb = ImageEnhance.Color(rgb).enhance(1.08)
    r_, g_, b_ = rgb.split()
    r_ = r_.point(lambda v: min(255, int(v * 1.055)))
    b_ = b_.point(lambda v: int(v * 0.93))
    rgb = Image.merge('RGB', (r_, g_, b_))
    prod = Image.merge('RGBA', (*rgb.split(), prod.split()[3]))
    bbox = prod.split()[3].getbbox()
    return prod.crop(bbox) if bbox else prod


def polish(prod, trim=3):
    """去白边 → 提质感 → 边缘去污染 → 裁掉透明外框
    trim：轮廓内收像素数。本地抠图边缘带背景色，用 5 收得干净些。"""
    a = prod.split()[3].filter(ImageFilter.MinFilter(trim))
    prod.putalpha(a)
    prod = decontaminate(prod)
    a = prod.split()[3].filter(ImageFilter.MinFilter(3))
    prod.putalpha(a)
    rgb = prod.convert('RGB')
    rgb = ImageEnhance.Brightness(rgb).enhance(1.02)
    rgb = ImageEnhance.Contrast(rgb).enhance(1.06)
    rgb = ImageEnhance.Color(rgb).enhance(1.08)
    rgb = rgb.filter(ImageFilter.UnsharpMask(radius=2.2, percent=115, threshold=2))
    r_, g_, b_ = rgb.split()
    r_ = r_.point(lambda v: min(255, int(v * 1.055)))   # 微暖，防白石材发青
    b_ = b_.point(lambda v: int(v * 0.93))
    rgb = Image.merge('RGB', (r_, g_, b_))
    prod = Image.merge('RGBA', (*rgb.split(), prod.split()[3]))
    bbox = prod.split()[3].getbbox()
    return prod.crop(bbox) if bbox else prod


def repair_missing_symmetry(prod, feather=0.8, max_alpha=245,
                            min_gap_ratio=0.012, max_gap_ratio=0.22,
                            min_area_ratio=0.0015,
                            max_component_height=0.30,
                            max_component_width=0.35,
                            max_component_area=0.08,
                            max_aspect=2.0):
    """补掉产品内部的缺口（手/价签挡住的那一块）。

    关键点：很多缺口不是外轮廓少了一块，而是杯沿下面、产品内部被挡住了。
    这时拿整张图的中心去镜像，镜像点会落到产品外面，怎么补都补不上。
    这里逐行找“实心-空洞-实心”的内部缺口，按这一行的中心镜像，
    找不到实心镜像点时再向行内搜索最近的实心纹理。

    补的是另一侧的镜像纹理，不是原图真实像素；正常产品没有这种内部缺口时
    不会改动，必须由用户显式开启。
    """
    import numpy as np
    from scipy import ndimage

    if prod.mode != 'RGBA':
        prod = prod.convert('RGBA')
    arr = np.asarray(prod, dtype=np.float32).copy()
    a = arr[:, :, 3]
    h, w = a.shape
    empty = {'applied': False, 'filled': 0, 'side': '', 'axis': 0.0,
             'start': 0, 'jump': 0.0}
    if h < 40 or w < 40:
        return prod, empty

    fill = np.zeros((h, w), dtype=bool)
    mirror = np.zeros_like(arr)
    sides = []
    min_gap = max(5, int(round(w * min_gap_ratio)))

    # 只看产品中段：顶部开口/把手孔、底部阴影都不是“被手挡住的缺口”，
    # 在这些地方补会把正常产品填坏。
    y0, y1 = int(h * 0.08), int(h * 0.92)
    for y in range(y0, y1):
        solid = a[y] > 90
        if solid.sum() < 6:
            continue
        runs, start = [], None
        for x, on in enumerate(solid):
            if on and start is None:
                start = x
            elif not on and start is not None:
                runs.append((start, x - 1))
                start = None
        if start is not None:
            runs.append((start, w - 1))
        if len(runs) < 2:
            continue

        center = (runs[0][0] + runs[-1][1]) / 2.0
        for i in range(len(runs) - 1):
            g0, g1 = runs[i][1] + 1, runs[i + 1][0] - 1
            if g1 - g0 + 1 < min_gap:
                continue
            if g1 - g0 + 1 > w * max_gap_ratio:
                continue
            lw = runs[i][1] - runs[i][0] + 1
            rw = runs[i + 1][1] - runs[i + 1][0] + 1
            for x in range(g0, g1 + 1):
                if a[y, x] >= max_alpha:
                    continue
                # 优先从缺口旁边更宽的那段杯身往里取样，而不是跨到
                # 另一侧杯沿。这样补出来的是同一块石纹，不会突然变白。
                if rw >= lw:
                    sx = runs[i + 1][0] + (x - g0)
                else:
                    sx = runs[i][1] - (g1 - x)
                sx = int(max(0, min(w - 1, sx)))
                if not (0 <= sx < w) or a[y, sx] <= 30:
                    # 镜像点落在产品外面：向行内找最近的实心像素，优先找主杯身
                    best = None
                    for d in range(1, max(8, w)):
                        for cand in (sx - d, sx + d):
                            if 0 <= cand < w and a[y, cand] > 90:
                                best = cand
                                break
                        if best is not None:
                            break
                    sx = best
                if sx is None or not (0 <= sx < w):
                    continue
                fill[y, x] = True
                mirror[y, x] = arr[y, sx]
                sides.append('left' if x < center else 'right')

    # 只保留“小块”缺口：货架/推车中间那种大通透空间不能被当成手挡缺口。
    lab, n = ndimage.label(fill)
    if n:
        keep = np.zeros_like(fill)
        for i in range(1, n + 1):
            m = lab == i
            ys, xs = np.where(m)
            if not len(xs):
                continue
            ch = ys.max() - ys.min() + 1
            cw = xs.max() - xs.min() + 1
            if (m.sum() >= max(40, w * h * 0.0002) and
                    ch <= h * max_component_height and
                    cw <= w * max_component_width and
                    ch <= cw * max_aspect and
                    m.sum() <= w * h * max_component_area):
                keep |= m
        fill = keep

    min_area = max(40, w * h * min_area_ratio)
    internal_filled = int(fill.sum())
    if internal_filled < min_area:
        # 内部小噪点不补，避免把正常纹理当成缺口。
        fill[:] = False
        mirror[:] = 0

    # 手挡住的往往不只是内部，还会把产品一侧的外轮廓压出一个凹口。
    # 先用产品上方未被挡的左右轮廓作为基准，再向下用幂函数平滑收拢到
    # 茎部/底部，把凹口补成连续曲线。没有明显凹口时不动。
    L = np.full(h, np.nan, dtype=np.float32)
    R = np.full(h, np.nan, dtype=np.float32)
    for y in range(h):
        xs = np.where(a[y] > 90)[0]
        if len(xs) >= 4:
            L[y], R[y] = xs.min(), xs.max()

    def _band_median(v, y0, y1):
        vals = [float(v[y]) for y in range(int(h * y0), int(h * y1))
                if not np.isnan(v[y])]
        return float(np.median(vals)) if vals else None

    outer_fill = np.zeros((h, w), dtype=bool)
    outer_mirror = np.zeros_like(arr)
    outer_start = 0
    outer_side = ''
    pre_l = _band_median(L, 0.10, 0.22)
    pre_r = _band_median(R, 0.10, 0.22)
    center0 = ((pre_l + pre_r) / 2.0
               if pre_l is not None and pre_r is not None else None)

    def _fill_side(left=True):
        """补一侧被手压出来的外轮廓凹口，返回实际补的起点。"""
        pre = pre_l if left else pre_r
        if pre is None or center0 is None:
            return 0
        gap0 = max(5, int(round(w * 0.018)))
        # 手挡出来的缺口通常很深；正常的收腰、鼓腹只有几像素的对称差，
        # 用 5% 画布宽度做门槛，避免把花瓶/灯的颈部补出一只“翅膀”。
        depth_req = max(gap0 + 2, int(round(w * 0.05)))
        start = None
        for y in range(int(h * 0.22), int(h * 0.60)):
            if np.isnan(L[y]) or np.isnan(R[y]):
                continue
            mirror_edge = 2.0 * center0 - (R[y] if left else L[y])
            missing = (L[y] - mirror_edge) if left else (mirror_edge - R[y])
            if missing >= depth_req and (R[y] - L[y]) > w * 0.55:
                start = y
                break
        if start is None:
            return 0
        end = None
        for y in range(start + int(h * 0.18), int(h * 0.74)):
            if y + 10 >= h or np.isnan(L[y]) or np.isnan(L[y + 10]):
                continue
            cur = L[y] if left else R[y]
            inward = cur - pre if left else pre - cur
            stable = abs((L[y + 10] if left else R[y + 10]) - cur) < 4
            if (R[y] - L[y]) < w * 0.42 and inward > w * 0.18 and stable:
                end = y
                break
        if end is None or end - start > h * 0.38:
            return 0
        # 如果缺口在进入茎部前已经连续闭合，说明这是正常收腰，不是手挡；
        # 把终点收回到闭合处，后面再用最小高度把它排除掉。
        run, close_start = 0, None
        for y in range(start + 3, end + 1):
            mirror_edge = 2.0 * center0 - (R[y] if left else L[y])
            missing = (L[y] - mirror_edge) if left else (mirror_edge - R[y])
            if missing < gap0:
                run += 1
                if run >= 12 and close_start is None:
                    close_start = y - 11
            else:
                run = 0
        if close_start is not None:
            end = close_start
        if end - start < max(8, int(h * 0.05)):
            return 0
        max_missing = 0.0
        for y in range(start, end + 1):
            mirror_edge = 2.0 * center0 - (R[y] if left else L[y])
            missing = (L[y] - mirror_edge) if left else (mirror_edge - R[y])
            max_missing = max(max_missing, missing)
        if max_missing < depth_req:
            return 0

        side_fill = np.zeros((h, w), dtype=bool)
        side_mirror = np.zeros_like(arr)
        span = float(max(1, end - start))
        post = float(L[end] if left else R[end])
        for y in range(start, end + 1):
            if np.isnan(L[y]) or np.isnan(R[y]):
                continue
            t = ((y - start) / span) ** 3.5
            curve = pre + (post - pre) * t
            want = max(0.0, min(w - 1.0, curve))
            cur = float(L[y] if left else R[y])
            if left:
                if cur - want < 2 or cur - want > w * 0.24:
                    continue
            elif want - cur < 2 or want - cur > w * 0.24:
                continue
            xs = (range(max(0, int(np.ceil(want))), int(cur)) if left
                  else range(int(cur) + 1, min(w, int(np.floor(want)) + 1)))
            for x in xs:
                if not (0 <= x < w) or a[y, x] >= max_alpha:
                    continue
                if left:
                    sx = int(round(2 * L[y] - x))
                    sx = max(int(L[y]) + 1, min(int(R[y]), sx))
                else:
                    sx = int(round(2 * R[y] - x))
                    sx = max(int(L[y]), min(int(R[y]) - 1, sx))
                if not (0 <= sx < w) or a[y, sx] <= 30:
                    sx = None
                    cands = (range(min(w - 1, int(R[y])),
                                   max(-1, int(R[y]) - 90), -1) if left
                             else range(max(0, int(L[y])),
                                        min(w, int(L[y]) + 90)))
                    for cand in cands:
                        if a[y, cand] > 90:
                            sx = cand
                            break
                if sx is not None and 0 <= sx < w:
                    side_fill[y, x] = True
                    side_mirror[y, x] = arr[y, sx]
        area = int(side_fill.sum())
        if area < 20 or area > w * h * 0.035:
            return 0
        # 把镜像纹理的整体色偏拉回缺口周围的产品色，避免把另一侧杯沿的
        # 白色整块抄过来，补丁看起来像贴了一张白纸。
        ring = (ndimage.binary_dilation(side_fill, iterations=4) &
                ~side_fill & (a > 90))
        if ring.any():
            tgt = arr[ring][:, :3].mean(axis=0)
            src = side_mirror[side_fill][:, :3].mean(axis=0)
            gain = np.clip(tgt / np.maximum(src, 1.0), 0.72, 1.28)
            side_mirror[side_fill, :3] = np.clip(
                side_mirror[side_fill, :3] * gain, 0, 255)
        outer_fill[side_fill] = True
        outer_mirror[side_fill] = side_mirror[side_fill]
        return start

    s = _fill_side(True)
    if s:
        outer_start = s
        outer_side = 'left'
    s2 = _fill_side(False)
    if s2:
        outer_start = outer_start or s2
        outer_side = 'right' if not outer_side else 'both'

    # 外轮廓补丁先用周边产品做可信度检查：颜色偏离明显、纹理又过于平滑时，
    # 宁可继续留缺口，也不把白底/肤色 inpainting 成一块假补丁。
    if outer_fill.any():
        outer_area = int(outer_fill.sum())
        # 大面积遮挡没有足够真实纹理可参考，强行补只会出现圆形假块；
        # 超过画面 1.8% 的外轮廓缺口直接放弃，内部小洞仍继续补。
        if outer_area > w * h * 0.018:
            outer_fill[:] = False
            outer_mirror[:] = 0
            outer_start = 0
            outer_side = ''
    if outer_fill.any():
        ring = (ndimage.binary_dilation(outer_fill, iterations=8) &
                ~outer_fill & (a > 90))
        if ring.any():
            patch_rgb = outer_mirror[outer_fill][:, :3]
            ring_rgb = arr[ring][:, :3]
            color_dist = float(np.linalg.norm(
                patch_rgb.mean(axis=0) - ring_rgb.mean(axis=0)))
            patch_std = float(patch_rgb.mean(axis=1).std())
            ring_std = float(ring_rgb.mean(axis=1).std())
            if (color_dist > 50.0 and ring_std > 8.0 and
                    patch_std < ring_std * 0.90):
                outer_fill[:] = False
                outer_mirror[:] = 0
                outer_start = 0
                outer_side = ''

    if outer_fill.any():
        fill |= outer_fill
        mirror[outer_fill] = outer_mirror[outer_fill]
        if outer_side == 'left':
            sides.append('left')
        elif outer_side == 'right':
            sides.append('right')

    filled = int(fill.sum())
    if filled < min_area:
        return prod, {'applied': False, 'filled': filled,
                      'side': '', 'axis': 0.0, 'start': 0, 'jump': 0.0,
                      'outer': 0}

    # 先准备两路纹理：
    # 1) 竖向平移：把缺口正上方 18% 高度的产品纹理整体往下挪，石纹走向
    #    最连续，不会把另一侧杯沿的白边抄过来；
    # 2) OpenCV Telea：竖向取不到时，用周围产品色平滑补底。
    base_rgb = np.clip(arr[:, :, :3], 0, 255).astype(np.uint8)
    try:
        import cv2
        mask_u8 = (fill * 255).astype(np.uint8)
        mask_u8 = cv2.dilate(mask_u8, np.ones((5, 5), np.uint8), iterations=1)
        bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
        radius = max(5, int(round(w * 0.03)))
        inp = cv2.inpaint(bgr, mask_u8, radius, cv2.INPAINT_TELEA)
        inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32)
        # 有可用镜像纹理时优先使用，保留石纹起伏；只有取不到纹理才走 inpaint。
        mok = fill & (mirror[:, :, 3] > 0)
        base_rgb = np.where(mok[:, :, None], mirror[:, :, :3], inp).astype(np.uint8)
    except Exception:
        base_rgb = np.clip(mirror[:, :, :3], 0, 255).astype(np.uint8)

    # 补丁边缘轻羽化，避免一条硬缝；alpha 补成实心，不把内部缺口留成半透明。
    # 外轮廓补的面积大，羽化稍微给足一点，接缝更自然。
    fw = max(feather, 6.0) if outer_fill.any() else feather
    fm = Image.fromarray((fill * 255).astype(np.uint8))
    fm = fm.filter(ImageFilter.GaussianBlur(fw))
    m = np.asarray(fm, dtype=np.float32)[:, :, None] / 255.0
    out = arr.copy()
    out[:, :, :3] = arr[:, :, :3] * (1.0 - m) + base_rgb * m
    out[:, :, 3] = np.maximum(a, 255.0 * m[:, :, 0])
    out = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), 'RGBA')
    side = max(set(sides), key=sides.count) if sides else ''
    return out, {'applied': True, 'filled': filled, 'side': side,
                 'axis': 0.0, 'start': outer_start, 'jump': 0.0,
                 'outer': int(outer_fill.sum())}


def upright_angle(prod, max_deg=15.0):
    """综合杯体左右对称轴和底部椭圆，返回扶正角度。

    只按底面会把杯脚摆平，但杯身/杯口仍然歪；只按整张蒙版主轴又会被
    杯口斜纹带偏。先找碗体左右对称最好的旋转角，再和底面角度按 65/35
    加权：杯身摆正为主，杯脚不转得太离谱。对称性不够（带把手等异形件）
    时退回底面角度。
    """
    import numpy as np
    import math
    from scipy import ndimage

    a = np.asarray(prod.convert('RGBA'))[:, :, 3]
    solid = a > 90
    if solid.sum() < 200:
        return None
    lab, n = ndimage.label(solid)
    if n > 1:
        sizes = ndimage.sum(solid, lab, range(1, n + 1))
        solid = lab == (1 + int(np.argmax(sizes)))
    ys, xs = np.where(solid)
    if len(xs) < 200:
        return None
    h, w = solid.shape
    total_w = xs.max() - xs.min() + 1
    angles = []
    # 取底部三段互相重叠的横带，分别估长轴，取中位数抗噪
    for lo, hi in ((0.86, 0.95), (0.89, 0.97), (0.92, 0.995)):
        y0, y1 = int(h * lo), int(h * hi)
        m = solid.copy()
        m[:y0] = False
        m[y1:] = False
        yy, xx = np.where(m)
        if len(xx) < max(30, int(w * 0.05)):
            continue
        bw = xx.max() - xx.min() + 1
        bh = yy.max() - yy.min() + 1
        # 底带必须够宽、明显扁于高，才可能是“底面椭圆”
        if bw < total_w * 0.22 or bw < bh * 1.15:
            continue
        pts = np.stack([xx, yy], axis=1).astype(np.float32)
        pts -= pts.mean(axis=0)
        vals, vecs = np.linalg.eigh(np.cov(pts, rowvar=False))
        i = int(np.argmax(vals))
        j = 1 - i
        if vals[i] < vals[j] * 1.25:
            continue
        v = vecs[:, i]
        ang = math.degrees(math.atan2(v[1], v[0]))
        if ang > 90:
            ang -= 180
        if ang < -90:
            ang += 180
        if abs(ang) <= 45:
            angles.append(ang)

    def _symmetry_angle(mask):
        """找让碗体左右最对称的旋转角，返回 (角度, 分数)。"""
        yy, xx = np.where(mask)
        if len(xx) < 100:
            return None, 0.0
        m = mask[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
        m = m[:max(10, int(m.shape[0] * 0.66))]
        im = Image.fromarray((m * 255).astype(np.uint8))
        scale = 120.0 / max(im.size)
        if scale < 1.0:
            im = im.resize((max(1, int(im.width * scale)),
                            max(1, int(im.height * scale))), Image.BILINEAR)
        base = np.asarray(im) > 100

        def score(deg):
            rot = Image.fromarray((base * 255).astype(np.uint8)).rotate(
                deg, resample=Image.BILINEAR, expand=True)
            mm = np.asarray(rot) > 100
            y2, x2 = np.where(mm)
            if len(x2) < 50:
                return 0.0
            mm = mm[y2.min():y2.max() + 1, x2.min():x2.max() + 1]
            h2, w2 = mm.shape
            side = max(h2, w2)
            can = np.zeros((side, side), dtype=bool)
            y0 = (side - h2) // 2
            x0 = (side - w2) // 2
            can[y0:y0 + h2, x0:x0 + w2] = mm
            union = (can | np.fliplr(can)).sum()
            return (float((can & np.fliplr(can)).sum()) / float(union)
                    if union else 0.0)

        best = (-1.0, 0.0)
        for deg in np.arange(-max_deg, max_deg + 0.01, 1.0):
            s = score(deg)
            if s > best[0]:
                best = (s, float(deg))
        for deg in np.arange(best[1] - 1.0, best[1] + 1.001, 0.25):
            s = score(deg)
            if s > best[0]:
                best = (s, float(deg))
        return best[1], best[0]

    base_ang = None
    if angles:
        base_ang = -float(np.median(angles))
        if abs(base_ang) > max_deg:
            base_ang = None
    sym_ang, sym_score = _symmetry_angle(solid)
    if sym_ang is not None and sym_score >= 0.80:
        ang = (0.65 * sym_ang + 0.35 * base_ang
               if base_ang is not None else sym_ang * 0.8)
    elif base_ang is not None:
        ang = base_ang
    elif sym_ang is not None and sym_score >= 0.70:
        ang = sym_ang * 0.6
    else:
        return 0.0
    if abs(ang) < 0.6:
        return 0.0
    if abs(ang) > max_deg:
        ang = math.copysign(max_deg, ang)
    return round(ang, 2)


def upright_product(prod, max_deg=15.0):
    """按产品底面把成品扶正，返回 (处理后的图, 实际旋转角度)。"""
    ang = upright_angle(prod, max_deg)
    if ang is None or abs(ang) < 0.35:
        return prod, 0.0
    out = prod.rotate(ang, resample=Image.BICUBIC, expand=True,
                      fillcolor=(0, 0, 0, 0))
    bb = out.split()[3].getbbox()
    if bb:
        out = out.crop(bb)
    return out, round(ang, 2)


# ============================================================
# 三、四个版式的合成
# ============================================================
def _place(prod, prod_h_ratio=0.655, base_y_ratio=0.855):
    """把产品缩放到画布上的标准位置，返回 (产品, x, y, base_y)"""
    ph = int(CAN * prod_h_ratio)
    pw = max(1, int(prod.width * ph / prod.height))
    p = prod.resize((pw, ph), Image.LANCZOS)
    x = (CAN - pw) // 2
    base_y = int(CAN * base_y_ratio)
    return p, x, base_y - ph, base_y


def _ellipse_shadow(cx, base_y, w, h, blur, alpha, color=(70, 66, 60)):
    pad = blur * 3
    lay = Image.new('L', (w + pad * 2, h + pad * 2), 0)
    ImageDraw.Draw(lay).ellipse([pad, pad, pad + w, pad + h], fill=alpha)
    lay = lay.filter(ImageFilter.GaussianBlur(blur))
    sh = Image.new('RGBA', lay.size, (*color, 255))
    sh.putalpha(lay)
    return sh, (cx - lay.size[0] // 2, base_y - lay.size[1] // 2)


def _reflection(p, x, base_y, strength=0.22, squash=1.0):
    """淡倒影（高级灰/深色用）"""
    ref = p.transpose(Image.FLIP_TOP_BOTTOM)
    if squash != 1.0:
        ref = ref.resize((ref.width, int(ref.height * squash)), Image.LANCZOS)
    ra = ref.split()[3].point(lambda v: int(v * strength))
    fade = Image.new('L', ref.size)
    for yy in range(ref.size[1]):
        fade.paste(int(255 * (1 - yy / ref.size[1]) ** 2.2), (0, yy, ref.size[0], yy + 1))
    ref.putalpha(ImageChops.multiply(ra, fade))
    out = Image.new('RGBA', (CAN, CAN), (0, 0, 0, 0))
    out.alpha_composite(ref, (x, base_y))
    return out


def bg_white():
    g = Image.new('RGB', (CAN, CAN), (255, 255, 255))
    d = ImageDraw.Draw(g)
    for i in range(200):
        v = 255 - int(4 * (i / 200))
        d.rectangle([0, CAN - 200 + i, CAN, CAN - 200 + i + 1], fill=(v, v, v))
    return g


def _vignette(strength):
    """径向暗角模板，CAN×CAN"""
    k = 13 / 6                          # 与原版几何一致：2600/1200
    size = int(CAN * k)
    off = size // 2 - CAN // 2
    vig = Image.radial_gradient('L').resize((size, size), Image.LANCZOS).crop(
        (off, off, off + CAN, off + CAN))
    return vig.point(lambda v: int(v * strength))


def bg_studio_gray():
    top, bot = (250, 250, 252), (214, 219, 228)
    g = Image.new('RGB', (CAN, CAN))
    d = ImageDraw.Draw(g)
    for yy in range(CAN):
        t = yy / (CAN - 1)
        c = tuple(int(top[i] + (bot[i] - top[i]) * (t ** 1.25)) for i in range(3))
        d.rectangle([0, yy, CAN, yy + 1], fill=c)
    dark = Image.new('RGB', (CAN, CAN), (176, 183, 195))
    return Image.composite(g, dark, _vignette(0.30).point(lambda v: 255 - v))


def bg_dark():
    top, bot = (52, 55, 61), (28, 30, 34)
    g = Image.new('RGB', (CAN, CAN))
    d = ImageDraw.Draw(g)
    for yy in range(CAN):
        t = yy / (CAN - 1)
        c = tuple(int(top[i] + (bot[i] - top[i]) * t) for i in range(3))
        d.rectangle([0, yy, CAN, yy + 1], fill=c)
    glow = Image.new('RGB', (CAN, CAN), (76, 80, 88))
    return Image.composite(glow, g, _vignette(0.55))


def bg_iceblue():
    """浅冰蓝微渐变：#f4f7fc（顶部）→ #e9eef7（底部）。"""
    top, bot = (244, 247, 252), (233, 238, 247)
    g = Image.new('RGB', (CAN, CAN))
    d = ImageDraw.Draw(g)
    for yy in range(CAN):
        t = yy / (CAN - 1)
        c = tuple(int(top[i] + (bot[i] - top[i]) * t) for i in range(3))
        d.rectangle([0, yy, CAN, yy + 1], fill=c)
    return g


def compose_simple(bg, prod, reflect=False):
    """纯白/高级灰/深色：柔和双层阴影（+可选淡倒影）"""
    cv = bg.copy().convert('RGBA')
    p, x, y, base_y = _place(prod, prod_h_ratio=0.66, base_y_ratio=0.855)
    pw = p.width
    sh1, pos1 = _ellipse_shadow(CAN // 2, base_y + int(pw * 0.01),
                                int(pw * 1.08), int(pw * 0.085), max(8, pw // 22), 52)
    cv.alpha_composite(sh1, pos1)
    sh2, pos2 = _ellipse_shadow(CAN // 2, base_y,
                                int(pw * 0.86), int(pw * 0.05), max(4, pw // 55), 78)
    cv.alpha_composite(sh2, pos2)
    if reflect:
        cv.alpha_composite(_reflection(p, x, base_y - int(p.height * 0.02), strength=0.22))
    cv.alpha_composite(p, (x, y))
    return cv.convert('RGB')


def solid_bbox(prod, thr=90):
    """按实心像素取主体边界。抠图边缘有一圈半透明羽化，用 alpha>0 的 bbox
    会让"看起来有内容"的范围忽大忽小，出血率就统一不了。"""
    a = prod.split()[3]
    m = a.point(lambda v: 255 if v > thr else 0)
    return m.getbbox() or a.getbbox() or (0, 0, prod.width, prod.height)


def make_bg(name):
    if name == '纯白':
        return bg_white()
    if name == '深色':
        return bg_dark()
    if name == '浅冰蓝':
        return bg_iceblue()
    return bg_studio_gray()


def enhance_product(prod):
    """质感增强（只动产品像素）：S 曲线 + 提饱和 + 锐化，alpha 原样保留。
    在合成到背景之前调用，背景渐变色值不会被洗白（浅冰蓝/浅灰都能保住）。"""
    import numpy as np
    if prod.mode != 'RGBA':
        prod = prod.convert('RGBA')
    a = prod.split()[3]
    rgb = prod.convert('RGB')
    arr = np.asarray(rgb).astype(np.float32) / 255.0
    # 高亮保护：亮度 >0.85 衰减提亮量，白色/浅色产品不被吹成死白
    prot = np.clip((1.0 - arr) / 0.15, 0.0, 1.0)
    arr = np.clip(arr + 2.2 * (arr - 0.5) * arr * (1.0 - arr) * prot, 0.0, 1.0)
    lum = (arr[:, :, 0] * 0.299 + arr[:, :, 1] * 0.587 + arr[:, :, 2] * 0.114)[:, :, None]
    arr = np.clip(lum + (arr - lum) * 1.05, 0.0, 1.0)
    out = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), 'RGB')
    out = out.filter(ImageFilter.UnsharpMask(radius=1.5, percent=55, threshold=3))
    out.putalpha(a)
    return out


def _dim_font(size):
    """中文标注字体：Windows 用雅黑/黑体，macOS 用苹方/黑体，找不到退回默认。"""
    for path in ('C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/simhei.ttf',
                 '/System/Library/Fonts/PingFang.ttc',
                 '/System/Library/Fonts/STHeiti Medium.ttc',
                 '/System/Library/Fonts/Hiragino Sans GB.ttc',
                 '/Library/Fonts/Arial Unicode.ttf'):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def parse_dims(text):
    """'长x宽x高x直径' → {'l','w','h','dia'}；空值忽略。单位 cm。"""
    out = {}
    if not text:
        return out
    parts = str(text).replace('×', 'x').replace('X', 'x').split('x')
    for key, val in zip(('l', 'w', 'h', 'dia'), parts):
        val = val.strip()
        if val:
            out[key] = val
    return out


def draw_dim_text(im, box, dims):
    """成品图底部留白区居中写一行：尺寸：长15*宽10*高12*直径10。"""
    if not dims:
        return im
    x, y, pw, ph = box
    W, H = im.size
    base_y = y + ph
    d = ImageDraw.Draw(im)
    font = _dim_font(max(22, W // 32))
    corner = im.getpixel((10, 10))
    dark = sum(corner[:3]) / 3 < 110
    color = (235, 235, 235) if dark else (70, 70, 70)
    shadow = (0, 0, 0) if dark else (255, 255, 255)
    names = {'l': '长', 'w': '宽', 'h': '高', 'dia': '直径'}
    parts = [names[k] + dims[k] for k in ('l', 'w', 'h', 'dia') if k in dims]
    if not parts:
        return im
    s = '尺寸：' + '*'.join(parts)
    ty = base_y + (H - base_y) * 0.58
    d.text((W // 2, ty), s, font=font, fill=color, anchor='mm',
           stroke_width=2, stroke_fill=shadow)
    return im


def compose_uniform(prod, bg_name=DEFAULT_BG, fill=DEFAULT_FILL,
                    baseline=DEFAULT_BASELINE, max_w=DEFAULT_MAX_W,
                    reflect=False, return_info=False, dims=None,
                    shadow='default', fit='h'):
    """统一构图：主体实心边界 → 固定占高 → 宽度不超上限（防止宽产品被裁切）
    → 水平居中 → 底边对齐同一基线。所有产品共用这一组数字。

    fill：主体占画布高度；baseline：产品底边所在高度。
    fit='h'（默认）：按高度缩放（宽产品会被宽度上限放大，视觉大小不一）。
    fit='max'：按最长边缩放——高杯占高 fill、宽盘占宽 fill，卡片上所有
               产品视觉大小一致。
    return_info=True 时附带实际构图数据，供校验/界面显示。
    """
    cv = make_bg(bg_name).convert('RGBA')
    p = prod.crop(solid_bbox(prod))

    ph = int(round(CAN * fill))
    if fit == 'max' and p.width > p.height:
        pw = int(round(CAN * fill))
        ph = max(1, int(round(p.height * pw / p.width)))
    else:
        pw = max(1, int(round(p.width * ph / p.height)))
    limited = False
    if pw > int(CAN * max_w):
        pw = int(CAN * max_w)
        ph = max(1, int(round(p.height * pw / p.width)))
        limited = True
    p = p.resize((pw, ph), Image.LANCZOS)

    x = (CAN - pw) // 2
    base_y = int(round(CAN * baseline))
    y = base_y - ph

    if shadow == 'soft':
        if bg_name == '深色':
            # 深色底上看不见黑影：用一层很淡的白色柔光托住产品，再加接触影
            glow, gpos = _ellipse_shadow(CAN // 2, base_y - int(pw * 0.03),
                                         int(pw * 1.10), int(pw * 0.26),
                                         max(20, pw // 10), 16, color=(255, 255, 255))
            cv.alpha_composite(glow, gpos)
            sh1, pos1 = _ellipse_shadow(CAN // 2, base_y,
                                        int(pw * 0.80), int(pw * 0.045),
                                        max(8, pw // 40), 150, color=(0, 0, 0))
            cv.alpha_composite(sh1, pos1)
        else:
            # 浅色/中灰底：影棚软影，更窄、更糊、更淡，贴住底部接触点
            sh1, pos1 = _ellipse_shadow(CAN // 2, base_y + int(pw * 0.004),
                                        int(pw * 0.92), int(pw * 0.068),
                                        max(14, pw // 18), 72)
            cv.alpha_composite(sh1, pos1)
            sh2, pos2 = _ellipse_shadow(CAN // 2, base_y,
                                        int(pw * 0.72), int(pw * 0.040),
                                        max(8, pw // 34), 96)
            cv.alpha_composite(sh2, pos2)
    else:
        sh1, pos1 = _ellipse_shadow(CAN // 2, base_y + int(pw * 0.01),
                                    int(pw * 1.08), int(pw * 0.085), max(8, pw // 22), 52)
        cv.alpha_composite(sh1, pos1)
        sh2, pos2 = _ellipse_shadow(CAN // 2, base_y,
                                    int(pw * 0.86), int(pw * 0.05), max(4, pw // 55), 78)
        cv.alpha_composite(sh2, pos2)
    if reflect:
        cv.alpha_composite(_reflection(p, x, base_y - int(ph * 0.02), strength=0.22))
    # 白色/浅色产品放在白底上时，杯沿、杯脚会和背景融成一片。给轮廓
    # 加一层很淡的接触影，把白色边缘的边界托出来；深色底用极淡的
    # 白色柔光，避免深色产品也糊在背景里。
    if bg_name in ('纯白', '浅冰蓝', '高级灰'):
        halo = p.split()[3].filter(
            ImageFilter.GaussianBlur(max(2, CAN // 1100)))
        sh = Image.new('RGBA', p.size, (0, 0, 0, 0))
        sh.putalpha(halo.point(lambda v: int(v * 0.20)))
        cv.alpha_composite(sh, (x + max(1, CAN // 1200),
                                y + max(1, CAN // 1100)))
    elif bg_name == '深色':
        halo = p.split()[3].filter(
            ImageFilter.GaussianBlur(max(2, CAN // 1100)))
        sh = Image.new('RGBA', p.size, (255, 255, 255, 0))
        sh.putalpha(halo.point(lambda v: int(v * 0.10)))
        cv.alpha_composite(sh, (x - max(1, CAN // 1200),
                                y - max(1, CAN // 1100)))
    cv.alpha_composite(p, (x, y))

    im = cv.convert('RGB')
    if dims:
        draw_dim_text(im, (x, y, pw, ph), dims)
    info = {
        'bg': bg_name, 'subject_w': pw, 'subject_h': ph,
        'fill_h': round(ph / CAN, 4), 'fill_w': round(pw / CAN, 4),
        'center_offset_px': round(x + pw / 2 - CAN / 2, 2),
        'top_margin': round(y / CAN, 4), 'bottom_margin': round((CAN - base_y) / CAN, 4),
        'width_limited': limited, 'reflect': bool(reflect),
    }
    return (im, info) if return_info else im


def compose_studio(prod):
    """影棚级渲染：聚光 + 亮面地板 + 镜面倒影 + 三层接地阴影 + 轮廓光 + 颗粒"""
    cx = CAN // 2
    p, px_, py, base_y = _place(prod, prod_h_ratio=0.655, base_y_ratio=0.855)
    pw, ph = p.size

    # 背景：深炭灰渐变 + 顶部聚光 + 暗角
    im = Image.new('RGB', (CAN, CAN))
    d = ImageDraw.Draw(im)
    top, bot = (46, 49, 56), (20, 22, 26)
    for yy in range(CAN):
        t = yy / (CAN - 1)
        c = tuple(int(top[i] + (bot[i] - top[i]) * (t ** 1.15)) for i in range(3))
        d.rectangle([0, yy, CAN, yy + 1], fill=c)
    glow = Image.new('L', (CAN, CAN), 0)
    ImageDraw.Draw(glow).ellipse([cx - CAN * 0.34, CAN * 0.18, cx + CAN * 0.34, CAN * 0.92], fill=255)
    glow = glow.filter(ImageFilter.GaussianBlur(300)).point(lambda v: int(v * 0.55))
    im = Image.composite(Image.new('RGB', (CAN, CAN), (168, 172, 184)), im, glow)
    vig = Image.radial_gradient('L').resize((3000, 3000), Image.LANCZOS).crop((300, 300, 2700, 2700))
    vig = vig.point(lambda v: int(v * 0.42))
    im = Image.composite(Image.new('RGB', (CAN, CAN), (8, 9, 12)), im, vig)
    bg = im.convert('RGBA')

    # 亮面地板
    floor = Image.new('L', (CAN, CAN), 0)
    fd = ImageDraw.Draw(floor)
    f0 = base_y + int(CAN * 0.005)
    for yy in range(f0, CAN):
        t = (yy - f0) / (CAN - f0)
        fd.rectangle([0, yy, CAN, yy + 1], fill=int(235 * (t ** 0.7) * (1 - 0.25 * max(0, t - 0.55))))
    floor = floor.filter(ImageFilter.GaussianBlur(110)).point(lambda v: int(v * 0.42))
    bg = Image.composite(Image.new('RGB', (CAN, CAN), (54, 58, 66)), bg.convert('RGB'), floor).convert('RGBA')

    # 镜面倒影（透视压缩 + 渐隐）
    refl = p.transpose(Image.FLIP_TOP_BOTTOM)
    refl = refl.resize((pw, int(ph * 0.58)), Image.LANCZOS).filter(ImageFilter.GaussianBlur(10))
    rmask = Image.new('L', (pw, refl.size[1]), 0)
    md = ImageDraw.Draw(rmask)
    rh = refl.size[1]
    for yy in range(rh):
        t = yy / max(rh - 1, 1)
        md.rectangle([0, yy, pw, yy + 1], fill=int(95 * (1 - t) ** 2.0))
    r, g, b, al = refl.split()
    bg.alpha_composite(Image.merge('RGBA', (r, g, b, ImageChops.multiply(al, rmask))), (px_, base_y))

    # 三层接地阴影 + 遮挡阴影
    for (sw, sh_a, blur, alpha) in ((0.68, 34, 55, 190), (0.42, 14, 20, 165)):
        pass  # 下面逐层画
    def contact(cx, base_y, pw, w_r, h_px, blur, alpha, y_off_top, y_off_bot):
        lay = Image.new('RGBA', (CAN, CAN), (0, 0, 0, 0))
        ImageDraw.Draw(lay).ellipse(
            [cx - pw * w_r, base_y - y_off_top, cx + pw * w_r, base_y + y_off_bot],
            fill=(0, 0, 0, alpha))
        return lay.filter(ImageFilter.GaussianBlur(blur))
    bg = Image.alpha_composite(bg, contact(cx, base_y, pw, 0.68, 0, 55, 190, 34, 46))
    bg = Image.alpha_composite(bg, contact(cx, base_y, pw, 0.42, 0, 20, 165, 14, 22))
    bg = Image.alpha_composite(bg, contact(cx, base_y, pw, 0.30, 0, 4, 235, 6, 7))
    bg = Image.alpha_composite(bg, contact(cx, base_y, pw, 0.58, 0, 42, 110, 26, 34))

    # 落产品
    cv = bg.copy()
    cv.alpha_composite(p, (px_, py))
    out = cv.convert('RGB')

    # 边缘轮廓光
    rim = Image.new('L', (CAN, CAN), 0)
    ImageDraw.Draw(rim).ellipse([cx + pw * 0.10, py - 40, cx + pw * 0.85, py + ph * 0.55], fill=90)
    rim = rim.filter(ImageFilter.GaussianBlur(150))
    out = Image.composite(ImageChops.lighter(out, Image.new('RGB', (CAN, CAN), (104, 118, 140))), out, rim)

    # 胶片颗粒
    noise = Image.effect_noise((CAN, CAN), 14).convert('L')
    out = Image.blend(out, ImageChops.overlay(out, Image.merge('RGB', (noise, noise, noise))), 0.10)
    return ImageEnhance.Contrast(out).enhance(1.03)


# ============================================================
# 四、主流程
# ============================================================
def mean_lum(prod):
    """产品主体平均亮度，用来判断浅色/深色系"""
    import numpy as _np
    a = _np.array(prod.split()[3])
    rgb = _np.array(prod.convert('RGB')).astype(_np.float32)
    lum = rgb.mean(axis=2)
    vis = a > 90
    return float(lum[vis].mean()) if vis.any() else 128.0


def pick_bg(l):
    """配色规则：浅色系 → 深色背景；偏深色系 → 白/灰背景"""
    if l >= 150:
        return '深色'
    if l >= 118:
        return '高级灰'
    return '纯白'


def _expect_files(name, styles, out_dir):
    """该图应产出的文件清单（用于判断是否已处理）"""
    outs = []
    for s in styles:
        if s in ('auto', 'single'):
            outs.append(os.path.join(out_dir, '%s.jpg' % name))
        elif s == '透明底':
            outs.append(os.path.join(out_dir, '%s_透明底.png' % name))
        else:
            outs.append(os.path.join(out_dir, '%s_%s.jpg' % (name, s)))
    return outs


def process_file(path, token, styles, out_dir, force=False, opts=None):
    name = os.path.splitext(os.path.basename(path))[0]
    print('  ▶ %s' % os.path.basename(path))
    # 跳过已处理：全部成品已存在时不重做（--force 强制重做）
    expect = _expect_files(name, styles, out_dir)
    if not force and all(os.path.exists(o) for o in expect):
        # 同名换了新照片：原图比成品新 → 重做，别把新图当旧图跳过
        newest_out = min(os.path.getmtime(o) for o in expect)
        if os.path.getmtime(path) > newest_out + 1:
            print('    原图比成品新（换过图）→ 重做')
        else:
            print('    跳过（成品已存在；删除 output 里对应文件或加 --force 可重做）')
            return 'skip'
    o = opts or {}
    cutout, how = get_cutout(path, token,
                             matting=o.get('matting', 'local'),
                             model=o.get('model', ''),
                             max_side=2400)
    print('    抠图方式：%s%s' % (how, '（不联网 / 不消耗积分）' if how == HOW_LOCAL_AI else ''))
    # 失败保护：抠完几乎还是整张图 → 说明背景没去掉
    bb = cutout.split()[3].getbbox()
    if not bb:
        print('    ✗ 没抠出任何东西，跳过')
        return False
    cover = ((bb[2] - bb[0]) * (bb[3] - bb[1])) / float(cutout.width * cutout.height)
    if cover > 0.90 and how in (HOW_WHITE, HOW_LOCAL_AI):
        print('    ✗ 背景没抠掉（抠图结果几乎还是整张照片）')
        print('      → 换一张主体清晰、和背景区分明显的照片重拍')
        return False
    # 本地白墙抠图边缘带背景色，多收 2px 去掉白边光晕
    prod = polish(cutout, trim=5 if how == HOW_WHITE else 3)
    # 丢弃混进来的背景杂物（旁边的物件等），防"形变/重影"
    prod = keep_main_component(prod)
    # 垂在产品外面的包装膜会被抠进轮廓，剪掉这圈多余的悬出部分。
    # BiRefNet 自带干净边，剪膜反而会误伤鼓形杯身/瓶身，和 engine 保持一致跳过。
    import local_matting
    if local_matting.LAST_MODEL[0] in ('birefnet', 'birefnet_fast'):
        trimmed, film_warn = 0, False
    else:
        prod, trimmed, film_warn = trim_film_overhang(prod)
    if trimmed:
        print('    已剪掉悬在产品外的包装膜边 %d 像素' % trimmed)
    if film_warn:
        print('    ⚠ 轮廓外还有较大凸起：这张照片产品身上可能还包着膜/袋，'
              '膜压住的石面是修不回来的，建议撕掉膜重拍')
    if o.get('level', True):
        prod, deg = deskew(prod)
        if deg:
            print('    水平校平：产品倾斜 %.1f°，已摆正' % -deg)
    if o.get('repair'):
        prod, rep = repair_missing_symmetry(prod)
        if rep.get('applied'):
            print('    缺口补全：按%s侧对称纹理补了 %d 像素（非原始像素）'
                  % ('左' if rep.get('side') == 'left' else '右', rep.get('filled', 0)))
        else:
            print('    缺口补全：没有检测到明显缺口，保持原样')
    if o.get('upright'):
        prod, up_deg = upright_product(prod)
        if up_deg:
            print('    成品扶正：按产品主轴旋转 %.2f°' % up_deg)
        else:
            print('    成品扶正：产品已经基本竖直，保持原样')
    if prod.width < 10 or prod.height < 10:
        print('    ✗ 抠图结果几乎为空，跳过（换一张主体清晰的照片重拍）')
        return False

    results = []
    if 'single' in styles or 'auto' in styles:
        # 默认：只出一张，统一构图，背景默认高级灰
        o = opts or {}
        bg_name = o.get('bg', DEFAULT_BG)
        if bg_name == '自动深浅':
            bg_name = pick_bg(mean_lum(prod))
        im, info = compose_uniform(
            prod, bg_name,
            fill=o.get('fill', DEFAULT_FILL),
            baseline=o.get('baseline', DEFAULT_BASELINE),
            reflect=o.get('reflect', False),
            return_info=True)
        results.append(('%s.jpg' % name, im))
        print('    背景 %s | 主体占高 %.0f%% | 水平中心偏差 %.1fpx | 上留白 %.1f%% 下留白 %.1f%%%s'
              % (bg_name, info['fill_h'] * 100, info['center_offset_px'],
                 info['top_margin'] * 100, info['bottom_margin'] * 100,
                 ' | 宽产品按宽度限缩' if info['width_limited'] else ''))
    if '纯白' in styles:
        results.append(('%s_纯白.jpg' % name, compose_simple(bg_white(), prod)))
    if '高级灰' in styles:
        results.append(('%s_高级灰.jpg' % name, compose_simple(bg_studio_gray(), prod, reflect=True)))
    if '深色' in styles:
        results.append(('%s_深色.jpg' % name, compose_simple(bg_dark(), prod, reflect=True)))
    if '影棚' in styles:
        results.append(('%s_影棚.jpg' % name, compose_studio(prod)))
    # 透明底素材（只在明确要求时输出）
    if '透明底' in styles:
        cutout_small = cutout.copy()
        cutout_small.thumbnail((1400, 1400), Image.LANCZOS)
        cutout_small.save(os.path.join(out_dir, '%s_透明底.png' % name))

    for fn, im in results:
        im.resize((FINAL, FINAL), Image.LANCZOS).save(
            os.path.join(out_dir, fn), 'JPEG', quality=93, subsampling=1)
        print('    ✓ %s' % fn)
    return True


def main():
    setup_log()
    ap = argparse.ArgumentParser(description='产品图精修工具')
    ap.add_argument('--in', dest='indir', default=IN_DIR)
    ap.add_argument('--out', dest='outdir', default=OUT_DIR)
    ap.add_argument('--token', default=None, help='云端 AI 抠图令牌；只有 --matting cloud 才用')
    ap.add_argument('--matting', default='local', choices=['local', 'cloud'],
                    help='local=纯本地离线抠图（默认，不联网、不消耗积分）；cloud=云端 AI（需 token）')
    ap.add_argument('--model', default='',
                    help='本地模型：留空自动选最高精度；可选 birefnet / rmbg / u2netp / u2net / isnet')
    ap.add_argument('--styles', default='single',
                    help='默认 single = 统一构图只出一张；也可指定 纯白,高级灰,深色,影棚,透明底（逗号分隔，可多选）')
    ap.add_argument('--bg', default=DEFAULT_BG,
                    help='single 模式的背景：纯白（默认，白底大留白）/高级灰/深色/自动深浅')
    ap.add_argument('--fill', type=float, default=DEFAULT_FILL,
                    help='主体占画布高度，默认 0.58（白底主图 C）')
    ap.add_argument('--baseline', type=float, default=DEFAULT_BASELINE,
                    help='产品底边所在高度，默认 0.79')
    ap.add_argument('--reflect', action='store_true', help='加淡倒影（默认关闭，倒影会破坏统一构图）')
    ap.add_argument('--repair', action='store_true',
                    help='按左右对称补掉被手/遮挡物挡住的一块（补的是镜像纹理，非原始像素）')
    ap.add_argument('--upright', action='store_true',
                    help='按产品主轴把成品扶正（高脚杯/瓶/花瓶适用）')
    ap.add_argument('--force', action='store_true', help='已有成品的图片也重新生成')
    ap.add_argument('--only', default='', help='只处理文件名包含这些关键字的图（逗号分隔）')
    ap.add_argument('--keep-input', action='store_true', help='跑完不把 input 里的原图归档')
    args = ap.parse_args()

    # 纯本地模式下完全不碰 token，也不读取它的有效期
    token = (args.token or load_token()) if args.matting == 'cloud' else ''
    if args.matting == 'cloud':
        ttl = token_ttl_min()
        if ttl is not None:
            if ttl <= 0:
                print('⚠ 云端授权已过期（约 %.0f 分钟前），换新的 token.txt 再跑' % (-ttl))
            elif ttl < 5:
                print('⚠ 云端授权只剩约 %.0f 分钟，图多的话建议先换新的' % ttl)
            else:
                print('云端授权还能用约 %.0f 分钟' % ttl)
    styles = [s.strip() for s in args.styles.split(',') if s.strip()]
    opts = {'bg': args.bg, 'fill': args.fill,
            'baseline': args.baseline, 'reflect': args.reflect,
            'matting': args.matting, 'model': args.model,
            'repair': args.repair, 'upright': args.upright}
    in_dir, out_dir = args.indir, args.outdir
    os.makedirs(out_dir, exist_ok=True)

    files = [f for f in sorted(os.listdir(in_dir))
             if f.lower().endswith(IMG_EXTS) and not f.startswith('.')]
    only = [x.strip() for x in args.only.split(',') if x.strip()]
    todo = read_todo()
    resume = False
    if todo and not only:
        files = [f for f in files if f in todo]
        resume = bool(files)
        if resume:
            print('发现上次没做完的 %d 张，本次只补这几张' % len(files))
        else:
            print('上次待办里的图都已不在 input，清掉待办清单')
            write_todo([])
    if only:
        files = [f for f in files if any(k in f for k in only)]
    if not files:
        print('input 文件夹里没有需要处理的图片。把要精修的照片放进去，再运行一次。')
        print('文件夹：%s' % in_dir)
        return

    print('=' * 46)
    label = ('统一构图 · 背景 %s · 只出一张' % opts['bg']) if styles == ['single'] else '、'.join(styles)
    print('产品图精修工具  |  待处理 %d 张  |  版式：%s' % (len(files), label))
    if args.matting == 'local':
        import local_matting
        print('抠图模式：%s' % local_matting.status()[0])
    elif token:
        print('抠图模式：云端 AI 抠图（会联网、消耗授权）')
    else:
        print('抠图模式：云端未配置令牌 → 本地白墙（只适合纯色浅背景）')
    print('=' * 46)
    ok = skip = fail = 0
    unfinished = []
    aborted = False
    for idx, f in enumerate(files):
        try:
            r = process_file(os.path.join(in_dir, f), token, styles, out_dir,
                             force=args.force, opts=opts)
            if r == 'skip':
                skip += 1
            elif r:
                ok += 1
            else:
                fail += 1
                unfinished.append(f)
        except TokenExpired:
            fail += 1
            unfinished = list(dict.fromkeys(unfinished + files[idx:]))
            aborted = True
            print('-' * 46)
            print('✗ 云端抠图授权过期，已停止（剩下的图没处理）')
            print('  → 去掉 --matting cloud 用默认的纯本地抠图，不联网也不消耗积分')
            print('  → 重跑会自动只补没做完的 %d 张' % len(unfinished))
            print('  → 清单已写进 待办.txt；已做好的成品不会丢')
            break
        except Exception as e:
            fail += 1
            unfinished.append(f)
            print('    ✗ 出错：%s' % str(e)[:120])

    if aborted or resume:
        write_todo(unfinished)
    moved = 0
    if not args.keep_input:
        done_names = [f for f in files if f not in unfinished]
        moved = archive_inputs(in_dir, done_names)
    print('-' * 46)
    print('完成：新做 %d 张，跳过 %d 张（已处理），失败 %d 张。成品在：%s'
          % (ok, skip, fail, out_dir))
    if moved:
        print('已把 %d 张原图归档到 input\\_已处理\\，input 现在只留新图' % moved)
    if unfinished:
        print('还有 %d 张没做完，清单在 待办.txt（下次运行会自动续做）' % len(unfinished))
    elif resume:
        print('上次没做完的都补完了，待办清单已清空')
    if skip and not args.force:
        print('提示：重做某张图，删掉 output 里对应文件再跑；或用 --force 全部重做。')
    if args.matting == 'cloud' and not token:
        print('提示：云端模式没配令牌，已退回本地白墙抠图；建议直接用默认的纯本地模式。')


if __name__ == '__main__':
    main()
