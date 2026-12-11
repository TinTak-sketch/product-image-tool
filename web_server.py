# -*- coding: utf-8 -*-
"""
产品图精修 · 本地网页版服务

只监听 127.0.0.1，纯本地运行：
- 不联网、不调用云端、不需要令牌、不消耗积分
- 抠图/合成全部复用 engine.py + retouch.py + local_matting.py
- 模型在本机 _models 目录，推理走 CPU/ONNX

用法：双击「启动网页版.bat」，或
    py\\python.exe web_server.py [--port 8790] [--no-browser]
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

import retouch

BASE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(BASE, 'engine.py')
WEB_DIR = os.path.join(BASE, 'web')
WORK_DIR = os.path.join(BASE, '_web')
UP_DIR = os.path.join(WORK_DIR, 'upload')
CUT_DIR = os.path.join(WORK_DIR, 'cut')
OUT_DIR = os.path.join(BASE, 'output')
TMP_DIR = os.path.join(WORK_DIR, 'tmp')
BATCH_DIR = os.path.join(WORK_DIR, 'batch')
for d in (WEB_DIR, WORK_DIR, UP_DIR, CUT_DIR, OUT_DIR, TMP_DIR, BATCH_DIR):
    os.makedirs(d, exist_ok=True)

NO_WINDOW = 0x08000000 if os.name == 'nt' else 0
MAX_UPLOAD = 40 * 1024 * 1024
ALLOWED_MODELS = ('birefnet_fast', 'birefnet', 'rmbg', 'u2netp')
ALLOWED_BG = ('高级灰', '纯白', '深色', '浅冰蓝', '自动深浅')
DEFAULT_BG = '纯白'       # 白底主图 C（默认）
DEFAULT_FILL = 0.58       # 白底主图 C
DEFAULT_BASELINE = 0.79

LOCK = threading.Lock()
JOBS = {}     # job_id -> {state, started, result, error, log}
CUTS = {}     # cut_id -> {path, src_name, mtime}
REPAIR_CACHE = {}  # cut_id -> {mtime, result}，避免反复切开关时重复算
BATCHES = {}  # batch_id -> {state, total, done, items, zip, started}
STATUS_CACHE = {'time': 0.0, 'data': None}
MAX_BATCH = 30


# ---------------------------------------------------------------- 工具函数
def run_engine(args, timeout=900):
    """调用 engine.py，结果走临时 json 文件（与窗口版一致的做法）。"""
    rp = os.path.join(TMP_DIR, 'res_%s.json' % uuid.uuid4().hex[:8])
    cmd = [sys.executable, ENGINE] + args + ['--result', rp]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           encoding='utf-8', errors='replace',
                           timeout=timeout, creationflags=NO_WINDOW)
    except subprocess.TimeoutExpired:
        raise RuntimeError('处理超时（%d 秒），可以换小一点的图再试' % timeout)
    data = None
    if os.path.exists(rp):
        try:
            with open(rp, 'r', encoding='utf-8') as f:
                data = json.load(f)
        finally:
            try:
                os.remove(rp)
            except OSError:
                pass
    if data is None:
        tail = ((p.stdout or '') + (p.stderr or '')).strip().splitlines()[-6:]
        raise RuntimeError('引擎没有返回结果：' + ' / '.join(tail)[:300])
    if not data.get('ok'):
        raise RuntimeError(str(data.get('error') or data.get('message') or '处理失败')[:300])
    return data


def engine_status():
    now = time.time()
    if STATUS_CACHE['data'] and now - STATUS_CACHE['time'] < 60:
        return STATUS_CACHE['data']
    data = run_engine(['status'], timeout=120)
    STATUS_CACHE.update(time=now, data=data)
    return data


def mean_lum(path):
    im = Image.open(path).convert('RGBA')
    a = np.array(im.split()[3])
    rgb = np.array(im.convert('RGB')).astype(np.float32)
    lum = rgb.mean(axis=2)
    vis = a > 90
    return float(lum[vis].mean()) if vis.any() else 128.0


def auto_bg(path):
    """与 retouch.pick_bg 同一套规则：浅色配深底，深色配白/灰。"""
    l = mean_lum(path)
    if l >= 150:
        return '深色'
    if l >= 118:
        return '高级灰'
    return '纯白'


def enhance_image(path):
    """质感增强：轻 S 曲线 + 少量提饱和 + 锐化，让白底图更通透。
    只动中间调，纯白/纯黑保持原值，不会把背景弄脏。"""
    im = Image.open(path).convert('RGB')
    arr = np.asarray(im).astype(np.float32) / 255.0
    # 高亮保护：亮度 >0.85 时衰减提亮量，避免浅冰蓝/浅灰这类近白淡色
    # 被 S 曲线削成纯白（纯白 arr=1.0 提亮量仍为 0，不受影响）
    prot = np.clip((1.0 - arr) / 0.15, 0.0, 1.0)
    arr = np.clip(arr + 2.2 * (arr - 0.5) * arr * (1.0 - arr) * prot, 0.0, 1.0)
    lum = (arr[:, :, 0] * 0.299 + arr[:, :, 1] * 0.587 + arr[:, :, 2] * 0.114)[:, :, None]
    arr = np.clip(lum + (arr - lum) * 1.05, 0.0, 1.0)
    im = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), 'RGB')
    im = im.filter(ImageFilter.UnsharpMask(radius=1.5, percent=55, threshold=3))
    im.save(path, 'JPEG', quality=95, subsampling=0)


def safe_name(name):
    return os.path.basename(str(name or '')).strip()


def serve_file_type(path):
    ext = os.path.splitext(path)[1].lower()
    return {
        '.html': 'text/html; charset=utf-8',
        '.css': 'text/css; charset=utf-8',
        '.js': 'application/javascript; charset=utf-8',
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.webp': 'image/webp',
        '.json': 'application/json; charset=utf-8',
        '.ico': 'image/x-icon',
    }.get(ext, 'application/octet-stream')


# ---------------------------------------------------------------- 任务
def clean_edges(path):
    """去掉抠图边缘的灰边/描边：
    1) 边缘半透明像素的 RGB 换成最近的产品实心色（去除带进来的背景色）
    2) alpha 收 1px，清掉极淡的雾边，再轻微羽化，避免贴纸感
    """
    im = Image.open(path).convert('RGBA')
    arr = np.array(im)
    a = arr[:, :, 3]

    solid = a > 200
    inner = ndimage.binary_erosion(solid, iterations=6)
    if inner.any():
        # 用轮廓内 6px 的实心色做参考，替换掉边缘和紧贴轮廓的深色背景线
        idx = ndimage.distance_transform_edt(~inner, return_distances=False,
                                             return_indices=True)
        ref = arr[:, :, :3][tuple(idx)]
        ref_lum = ref.mean(axis=2)
        lum = arr[:, :, :3].mean(axis=2)
        near = (a > 0) & (lum + 30 < ref_lum)
        if near.any():
            arr[:, :, :3][near] = ref[near]

    alpha = Image.fromarray(a).filter(ImageFilter.MinFilter(3))
    a2 = np.array(alpha)
    a2 = np.where(a2 < 40, 0, a2)
    a2 = np.where(a2 > 235, 255, a2)
    a2 = np.array(Image.fromarray(a2).filter(ImageFilter.GaussianBlur(0.7)))
    arr[:, :, 3] = a2
    Image.fromarray(arr, 'RGBA').save(path)


def start_cut_job(src, model, fine, level):
    job_id = uuid.uuid4().hex[:12]
    with LOCK:
        JOBS[job_id] = {'state': 'running', 'started': time.time(),
                        'result': None, 'error': '', 'log': '本地模型推理中'}
    t = threading.Thread(target=_cut_job, args=(job_id, src, model, fine, level), daemon=True)
    t.start()
    return job_id


def _cut_job(job_id, src, model, fine, level):
    try:
        args = ['cut', '--src', src, '--cache', CUT_DIR,
                '--matting', 'local', '--model', model]
        if fine:
            args.append('--fine')
        if not level:
            args.append('--no-level')
        data = run_engine(args, timeout=900)
        cut_path = data['cutout']
        clean_edges(cut_path)
        cut_id = os.path.splitext(os.path.basename(cut_path))[0]
        with LOCK:
            CUTS[cut_id] = {'path': cut_path, 'src_name': safe_name(src),
                            'mtime': time.time()}
        elapsed = round(time.time() - JOBS[job_id]['started'], 1)
        with LOCK:
            JOBS[job_id].update(
                state='done', result={
                    'cutId': cut_id,
                    'url': '/files/cut/%s?v=%d' % (os.path.basename(cut_path), int(time.time() * 1000)),
                    'how': data.get('how', ''),
                    'model': data.get('model', model),
                    'size': data.get('size'),
                    'level': data.get('level', 0),
                    'trimmed': data.get('trimmed', 0),
                    'lum': data.get('lum', 0),
                    'elapsed': elapsed,
                }, log='抠图完成')
    except Exception as e:
        with LOCK:
            JOBS[job_id].update(state='error', error=str(e)[:300], log='抠图失败')


def do_render(cut_id, bg, fill, reflect, dims, baseline=DEFAULT_BASELINE,
              size=2400, enhance=True, shadow_soft=True, repair=False,
              upright=False):
    with LOCK:
        cut = CUTS.get(cut_id)
    if not cut or not os.path.exists(cut['path']):
        raise RuntimeError('找不到抠图结果，请先重新抠图')
    bg_name = bg if bg in ALLOWED_BG else DEFAULT_BG
    if bg_name == '自动深浅':
        bg_name = auto_bg(cut['path'])
    fill = max(0.30, min(0.78, float(fill or DEFAULT_FILL)))
    baseline = max(0.55, min(0.92, float(baseline or DEFAULT_BASELINE)))
    size = int(size) if int(size or 0) in (1200, 2400) else 2400
    stem = os.path.splitext(cut_id)[0]
    out_name = '%s_%s.jpg' % (stem, time.strftime('%H%M%S'))
    out_path = os.path.join(OUT_DIR, out_name)
    args = ['render', '--cutout', cut['path'], '--bg', bg_name,
            '--fill', str(round(fill, 4)),
            '--baseline', str(round(baseline, 4)),
            '--reflect', '1' if reflect else '0',
            '--shadow', 'soft' if shadow_soft else 'default',
            '--enhance', '1' if enhance else '0',
            '--repair', '1' if repair else '0',
            '--upright', '1' if upright else '0',
            '--dims', dims or '',
            '--out', out_path, '--size', str(size)]
    data = run_engine(args, timeout=180)
    return {
        'name': out_name,
        'url': '/files/out/%s?v=%d' % (out_name, int(time.time() * 1000)),
        'bg': bg_name,
        'size': size,
        'info': data,
    }


def repair_cut_preview(cut_id):
    """给“抠图结果”面板生成一份补缺后的预览，不改原始缓存。

    这样用户勾选「缺口补全」后，② 抠图结果和 ③ 成品都能看到补齐后的样子；
    真正生成成品时仍由 engine.py 用同一套算法重算，保证两边一致。
    """
    with LOCK:
        cut = CUTS.get(cut_id)
    if not cut or not os.path.exists(cut['path']):
        raise RuntimeError('还没有抠图结果，请先重新抠图')
    with LOCK:
        hit = REPAIR_CACHE.get(cut_id)
        if hit and abs(hit['mtime'] - cut['mtime']) < 1e-6:
            return hit['result']
    im = Image.open(cut['path']).convert('RGBA')
    out, info = retouch.repair_missing_symmetry(im)
    if not info.get('applied'):
        result = {
            'url': '/files/cut/%s?v=%d' % (
                os.path.basename(cut['path']), int(time.time() * 1000)),
            'applied': False,
            'info': info,
            'name': os.path.basename(cut['path']),
        }
        with LOCK:
            REPAIR_CACHE[cut_id] = {'mtime': cut['mtime'], 'result': result}
        return result
    name = os.path.splitext(os.path.basename(cut['path']))[0] + '_repair.png'
    path = os.path.join(CUT_DIR, safe_name(name))
    out.save(path)
    result = {
        'url': '/files/cut/%s?v=%d' % (os.path.basename(path),
                                       int(time.time() * 1000)),
        'applied': True,
        'info': info,
        'name': os.path.basename(path),
    }
    with LOCK:
        REPAIR_CACHE[cut_id] = {'mtime': cut['mtime'], 'result': result}
    return result


def erase_cut(cut_id, points, radius):
    with LOCK:
        cut = CUTS.get(cut_id)
    if not cut or not os.path.exists(cut['path']):
        raise RuntimeError('还没有抠图结果')
    pts = []
    for p in points or []:
        try:
            pts.append((float(p[0]), float(p[1])))
        except (TypeError, IndexError, ValueError):
            continue
    if not pts:
        raise RuntimeError('没有收到擦除轨迹')
    r = max(2, min(120, int(radius or 12)))

    path = cut['path']
    undo = os.path.splitext(path)[0] + '.undo.png'
    if not os.path.exists(undo):
        shutil.copy2(path, undo)          # 第一次擦之前留底，供撤销
    im = Image.open(path).convert('RGBA')
    arr = np.array(im)
    mask = Image.new('L', im.size, 0)
    d = ImageDraw.Draw(mask)
    for x, y in pts:
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    hit = np.array(mask) > 0
    arr[:, :, 3] = np.where(hit, 0, arr[:, :, 3])
    Image.fromarray(arr, 'RGBA').save(path)
    with LOCK:
        cut['mtime'] = time.time()
    return {'url': '/files/cut/%s?v=%d' % (os.path.basename(path), int(time.time() * 1000))}


def undo_erase(cut_id):
    with LOCK:
        cut = CUTS.get(cut_id)
    if not cut:
        raise RuntimeError('还没有抠图结果')
    undo = os.path.splitext(cut['path'])[0] + '.undo.png'
    if not os.path.exists(undo):
        return {'restored': False,
                'url': '/files/cut/%s?v=%d' % (os.path.basename(cut['path']), int(time.time() * 1000))}
    os.replace(undo, cut['path'])
    with LOCK:
        cut['mtime'] = time.time()
    return {'restored': True,
            'url': '/files/cut/%s?v=%d' % (os.path.basename(cut['path']), int(time.time() * 1000))}


def batch_snapshot(bid):
    with LOCK:
        b = BATCHES.get(bid)
        if not b:
            return None
        return {
            'state': b['state'], 'total': b['total'], 'done': b['done'],
            'zip': b['zip'], 'error': b['error'],
            'items': [dict(i) for i in b['items']],
            'elapsed': round(time.time() - b['started'], 1),
        }


def start_batch(items, opts):
    with LOCK:
        for b in BATCHES.values():
            if b['state'] == 'running':
                raise RuntimeError('已有一个批量任务在跑，等它结束再开新的')
    items = [i for i in (items or []) if i.get('fileId')][:MAX_BATCH]
    if not items:
        raise RuntimeError('没有收到图片')
    bid = uuid.uuid4().hex[:12]
    with LOCK:
        BATCHES[bid] = {
            'state': 'running', 'started': time.time(),
            'total': len(items), 'done': 0, 'zip': '', 'error': '',
            'items': [{'name': (it.get('name') or 'photo').strip() or 'photo',
                       'state': 'pending', 'url': '', 'error': ''}
                      for it in items],
        }
    t = threading.Thread(target=_batch_job, args=(bid, items, opts), daemon=True)
    t.start()
    return bid


def _batch_job(bid, items, o):
    """顺序处理：抠图 → 边缘净化 → 合成 → 质感增强 → 进 ZIP。
    串行跑，避免多张同时推理把 CPU 抢爆。"""
    outdir = os.path.join(BATCH_DIR, bid)
    os.makedirs(outdir, exist_ok=True)
    used = set()
    for idx, it in enumerate(items):
        with LOCK:
            item = BATCHES[bid]['items'][idx]
            item['state'] = 'running'
        try:
            src = os.path.join(UP_DIR, safe_name(it.get('fileId')))
            if not os.path.isfile(src):
                raise RuntimeError('源文件不存在')
            base = os.path.splitext(safe_name(it.get('name') or ''))[0].strip(' ._-')
            base = base or ('item%02d' % (idx + 1))
            args = ['cut', '--src', src, '--cache', CUT_DIR,
                    '--matting', 'local', '--model', o['model']]
            if o['fine']:
                args.append('--fine')
            if not o['level']:
                args.append('--no-level')
            data = run_engine(args, timeout=900)
            cut_path = data['cutout']
            clean_edges(cut_path)
            bg = o['bg']
            if bg == '自动深浅':
                bg = auto_bg(cut_path)
            fn = base + '_主图.jpg'
            n = 2
            while fn in used:
                fn = '%s_%d_主图.jpg' % (base, n)
                n += 1
            used.add(fn)
            out_path = os.path.join(outdir, fn)
            run_engine(['render', '--cutout', cut_path, '--bg', bg,
                        '--fill', str(o['fill']), '--baseline', str(o['baseline']),
                        '--reflect', '1' if o['reflect'] else '0',
                        '--shadow', 'soft' if o['shadow_soft'] else 'default',
                        '--enhance', '1' if o['enhance'] else '0',
                        '--repair', '1' if o.get('repair') else '0',
                        '--upright', '1' if o.get('upright') else '0',
                        '--dims', '', '--out', out_path, '--size', str(o['size'])],
                       timeout=300)
            with LOCK:
                item.update(state='done',
                            url='/files/batch/%s/%s' % (bid, quote(fn)))
        except Exception as e:
            with LOCK:
                item.update(state='error', error=str(e)[:200])
        with LOCK:
            BATCHES[bid]['done'] = idx + 1

    try:
        zname = '批量主图.zip'
        with zipfile.ZipFile(os.path.join(outdir, zname), 'w',
                             zipfile.ZIP_DEFLATED) as z:
            for f in sorted(os.listdir(outdir)):
                if f.lower().endswith('.jpg'):
                    z.write(os.path.join(outdir, f), f)
        with LOCK:
            BATCHES[bid]['zip'] = '/api/batchzip?id=' + bid
    except Exception:
        pass
    with LOCK:
        BATCHES[bid]['state'] = 'done'


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = 'ProductPhotoLocal/1.0'

    def log_message(self, fmt, *args):
        sys.stdout.write('[%s] %s\n' % (time.strftime('%H:%M:%S'), fmt % args))

    # ---------- 响应helper ----------
    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, data, ctype, code=200, download_name=None, no_store=False):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        if download_name:
            from urllib.parse import quote
            self.send_header('Content-Disposition',
                             "attachment; filename*=UTF-8''%s" % quote(download_name))
        if no_store:
            self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def read_json_body(self):
        length = int(self.headers.get('Content-Length') or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode('utf-8'))
        except Exception:
            raise RuntimeError('请求数据格式不对')

    # ---------- GET ----------
    def do_GET(self):
        u = urlparse(self.path)
        path = unquote(u.path)
        q = parse_qs(u.query)
        try:
            if path in ('/', '/index.html'):
                return self.send_static(os.path.join(WEB_DIR, 'index.html'), no_store=True)
            if path.startswith('/web/'):
                return self.send_static(os.path.join(BASE, path.lstrip('/')), no_store=True)
            if path == '/api/status':
                data = engine_status()
                return self.send_json({
                    'ok': True,
                    'ready': bool(data.get('ready')),
                    'text': data.get('text', ''),
                    'models': data.get('models', []),
                    'default': data.get('default', 'birefnet_fast'),
                })
            if path == '/api/job':
                jid = (q.get('id') or [''])[0]
                with LOCK:
                    job = JOBS.get(jid)
                    if not job:
                        return self.send_json({'ok': False, 'error': '任务不存在'}, 404)
                    snap = dict(job)
                snap['ok'] = snap['state'] != 'error'
                snap['elapsed'] = round(time.time() - snap['started'], 1)
                return self.send_json(snap)
            if path == '/api/batch':
                bid = (q.get('id') or [''])[0]
                snap = batch_snapshot(bid)
                if not snap:
                    return self.send_json({'ok': False, 'error': '任务不存在'}, 404)
                snap['ok'] = snap['state'] != 'error'
                return self.send_json(snap)
            if path == '/api/batchzip':
                bid = safe_name((q.get('id') or [''])[0])
                zpath = os.path.join(BATCH_DIR, bid, '批量主图.zip')
                if not os.path.isfile(zpath):
                    return self.send_json({'ok': False, 'error': '还没有打包结果'}, 404)
                with open(zpath, 'rb') as f:
                    data = f.read()
                return self.send_bytes(data, 'application/zip',
                                       download_name='批量主图_%s.zip' % time.strftime('%Y%m%d_%H%M'))
            if path.startswith('/files/'):
                return self.serve_work_file(path, q)
            return self.send_json({'ok': False, 'error': 'not found'}, 404)
        except Exception as e:
            return self.send_json({'ok': False, 'error': str(e)[:300]}, 500)

    # ---------- POST ----------
    def do_POST(self):
        u = urlparse(self.path)
        path = unquote(u.path)
        q = parse_qs(u.query)
        try:
            if path == '/api/upload':
                return self.handle_upload(q)
            if path == '/api/cut':
                body = self.read_json_body()
                src = (body.get('fileId') or '').strip()
                src_path = os.path.join(UP_DIR, safe_name(src))
                if not src or not os.path.exists(src_path):
                    return self.send_json({'ok': False, 'error': '请先上传照片'}, 400)
                model = body.get('model') or 'birefnet_fast'
                if model not in ALLOWED_MODELS:
                    model = 'birefnet_fast'
                job_id = start_cut_job(src_path, model,
                                       bool(body.get('fine', True)),
                                       bool(body.get('level', True)))
                return self.send_json({'ok': True, 'jobId': job_id})
            if path == '/api/render':
                body = self.read_json_body()
                return self.send_json({'ok': True, 'result': do_render(
                    body.get('cutId'), body.get('bg'),
                    body.get('fill', DEFAULT_FILL),
                    bool(body.get('reflect')), body.get('dims', ''),
                    baseline=body.get('baseline', DEFAULT_BASELINE),
                    size=body.get('size', 2400),
                    enhance=bool(body.get('enhance', True)),
                    shadow_soft=bool(body.get('shadowSoft', True)),
                    repair=bool(body.get('repair', False)),
                    upright=bool(body.get('upright', False)))})
            if path == '/api/repairpreview':
                body = self.read_json_body()
                return self.send_json({'ok': True, 'result': repair_cut_preview(
                    body.get('cutId'))})
            if path == '/api/batch':
                body = self.read_json_body()
                bg = body.get('bg') or DEFAULT_BG
                if bg not in ALLOWED_BG:
                    bg = DEFAULT_BG
                model = body.get('model') or 'birefnet_fast'
                if model not in ALLOWED_MODELS:
                    model = 'birefnet_fast'
                opts = {
                    'model': model,
                    'fine': bool(body.get('fine', True)),
                    'level': bool(body.get('level', True)),
                    'bg': bg,
                    'fill': max(0.30, min(0.78,
                                          float(body.get('fill') or DEFAULT_FILL))),
                    'baseline': max(0.55, min(0.92,
                                              float(body.get('baseline') or DEFAULT_BASELINE))),
                    'reflect': bool(body.get('reflect')),
                    'size': 2400 if int(body.get('size') or 2400) == 2400 else 1200,
                    'enhance': bool(body.get('enhance', True)),
                    'shadow_soft': bool(body.get('shadowSoft', True)),
                    'repair': bool(body.get('repair', False)),
                    'upright': bool(body.get('upright', False)),
                }
                bid = start_batch(body.get('items'), opts)
                return self.send_json({'ok': True, 'batchId': bid})
            if path == '/api/erase':
                body = self.read_json_body()
                return self.send_json({'ok': True, 'result': erase_cut(
                    body.get('cutId'), body.get('points'), body.get('radius'))})
            if path == '/api/undoerase':
                body = self.read_json_body()
                return self.send_json({'ok': True, 'result': undo_erase(body.get('cutId'))})
            return self.send_json({'ok': False, 'error': 'not found'}, 404)
        except RuntimeError as e:
            return self.send_json({'ok': False, 'error': str(e)[:300]}, 400)
        except Exception as e:
            return self.send_json({'ok': False, 'error': '服务出错：' + str(e)[:300]}, 500)

    # ---------- 上传 ----------
    def handle_upload(self, q):
        raw_name = safe_name((q.get('name') or ['photo.jpg'])[0])
        ext = os.path.splitext(raw_name)[1].lower()
        if ext not in ('.jpg', '.jpeg', '.png', '.webp', '.bmp'):
            ext = '.jpg'
        length = int(self.headers.get('Content-Length') or 0)
        if length <= 0:
            return self.send_json({'ok': False, 'error': '没有收到文件'}, 400)
        if length > MAX_UPLOAD:
            return self.send_json({'ok': False, 'error': '图片超过 40MB'}, 400)
        blob = self.rfile.read(length)
        fid = uuid.uuid4().hex[:12]
        fname = fid + ext
        fpath = os.path.join(UP_DIR, fname)
        with open(fpath, 'wb') as f:
            f.write(blob)
        try:
            with Image.open(fpath) as im:
                im.load()
                w, h = im.size
        except Exception:
            try:
                os.remove(fpath)
            except OSError:
                pass
            return self.send_json({'ok': False, 'error': '这个文件不是有效图片'}, 400)
        return self.send_json({
            'ok': True,
            'fileId': fname,
            'url': '/files/upload/%s' % fname,
            'name': raw_name,
            'width': w,
            'height': h,
            'size': len(blob),
        })

    # ---------- 静态文件 ----------
    def send_static(self, path, no_store=False):
        path = os.path.abspath(path)
        if not path.startswith(os.path.abspath(WEB_DIR)) or not os.path.isfile(path):
            return self.send_json({'ok': False, 'error': 'not found'}, 404)
        with open(path, 'rb') as f:
            data = f.read()
        self.send_bytes(data, serve_file_type(path), no_store=no_store)

    def serve_work_file(self, path, q):
        parts = [p for p in path.split('/') if p]
        # /files/<kind>/<name>
        if len(parts) < 3:
            return self.send_json({'ok': False, 'error': 'not found'}, 404)
        kind = parts[1]
        if kind == 'batch':
            if len(parts) < 4:
                return self.send_json({'ok': False, 'error': 'not found'}, 404)
            fpath = os.path.join(BATCH_DIR, safe_name(parts[2]), safe_name(parts[3]))
            if not os.path.isfile(fpath):
                return self.send_json({'ok': False, 'error': '文件不存在'}, 404)
            with open(fpath, 'rb') as f:
                data = f.read()
            return self.send_bytes(data, serve_file_type(fpath), no_store=True)
        name = safe_name(parts[2])
        roots = {'upload': UP_DIR, 'cut': CUT_DIR, 'out': OUT_DIR}
        root = roots.get(kind)
        if not root:
            return self.send_json({'ok': False, 'error': 'not found'}, 404)
        fpath = os.path.join(root, name)
        if not os.path.isfile(fpath):
            return self.send_json({'ok': False, 'error': '文件不存在'}, 404)
        with open(fpath, 'rb') as f:
            data = f.read()
        dl = (q.get('dl') or ['0'])[0] == '1'
        self.send_bytes(data, serve_file_type(fpath),
                        download_name=name if dl else None,
                        no_store=True)


def main():
    port = 8790
    opener = True
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == '--port' and i + 1 < len(argv):
            port = int(argv[i + 1])
        elif a == '--no-browser':
            opener = False

    # Windows 下 allow_reuse_address 会让两个服务同时占用同一端口，
    # 关掉它，端口被占用时能正常报错并自动顺延
    ThreadingHTTPServer.allow_reuse_address = False
    httpd = None
    for p in range(port, port + 12):
        try:
            httpd = ThreadingHTTPServer(('127.0.0.1', p), Handler)
            port = p
            break
        except OSError:
            continue
    if httpd is None:
        print('端口被占用，换个端口：py\\python.exe web_server.py --port 8890')
        return

    url = 'http://127.0.0.1:%d/' % port
    print('=' * 56)
    print(' 产品图精修 · 本地网页版')
    print(' 地址：%s' % url)
    print(' 纯本地运行：不联网 · 不调用云端 · 不消耗积分')
    print(' 关闭这个窗口即停止服务')
    print('=' * 56)
    if opener:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('\n已停止')


if __name__ == '__main__':
    main()
