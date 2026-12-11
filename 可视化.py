# -*- coding: utf-8 -*-
"""
产品图工具 · 可视化操作窗口

双击「产品图工具.bat」打开。选图 → 点生成 → 看预览 → 调背景/留白 → 再生成。
抠图结果会缓存，调参数只重新合成，不重复抠图。
默认：纯白背景、只出一张、水平居中、主体占高 58%（C 方案）。
抠图用本机 ONNX 模型推理：纯本地、不联网、不需要授权、不消耗积分。

界面只做交互，图像处理交给 engine.py（独立进程，依赖齐全）。
"""
import os, sys, io, json, time, uuid, queue, threading, subprocess, shutil
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageDraw, ImageTk

if sys.stdout is None:
    sys.stdout = io.StringIO()
if sys.stderr is None:
    sys.stderr = io.StringIO()

BASE = os.path.dirname(os.path.abspath(__file__))
IN_DIR = os.path.join(BASE, 'input')
OUT_DIR = os.path.join(BASE, 'output')
CACHE_DIR = os.path.join(BASE, '_cache')
TMP_DIR = os.path.join(BASE, '_tmp')
PREVIEW = os.path.join(TMP_DIR, 'preview.jpg')
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
CREATE_NO_WINDOW = 0x08000000 if os.name == 'nt' else 0

BG_LIST = ['纯白', '高级灰', '深色', '自动深浅']
MODEL_LIST = ['高速高质量（推荐）', '极致细节（较慢）',
              '精细（背景干净时用）', '稳定']
MODEL_CODES = {'高速高质量（推荐）': 'birefnet_fast',
               '极致细节（较慢）': 'birefnet',
               '精细（背景干净时用）': 'rmbg', '稳定': 'u2netp'}
DEFAULT_FILL = 0.58
DEFAULT_BASELINE = 0.79


def detect_engine():
    """找一个装齐图像依赖的 Python（tkinter 这边不一定有 scipy/cv2）"""
    cands = [
        os.path.join(BASE, 'py', 'python.exe'),
        shutil.which('python'),
        shutil.which('python3'),
        sys.executable,
    ]
    for p in cands:
        if not p or not os.path.exists(p):
            continue
        try:
            r = subprocess.run([p, '-c', 'import PIL,numpy,scipy,cv2'],
                               capture_output=True, timeout=25,
                               creationflags=CREATE_NO_WINDOW)
            if r.returncode == 0:
                return p
        except Exception:
            pass
    return next((p for p in cands if p and os.path.exists(p)), sys.executable)


def ttl_text():
    """纯本地引擎，没有授权也没有倒计时。准确状态启动后由 engine status 刷新。"""
    return 'ok', '纯本地抠图 · 离线 · 不消耗积分'


class App:
    def __init__(self, root):
        self.root = root
        self.root.title('产品图工具 · 可视化操作')
        self.root.geometry('1280x820')
        self.root.minsize(1100, 720)
        self.q = queue.Queue()
        self.files = []
        self.src = None
        self.cutout = None
        self.busy = False
        self.stop_flag = False
        self.last_info = None
        self._debounce = None
        self.job_tag = ''          # 当前占用 busy 锁的任务；别的任务消息到达时不许解锁
        self.engine_py = None
        # 擦杂物（橡皮擦）状态
        self.erasing = False
        self.erase_pts = []
        self.cut_view = None

        for d in (IN_DIR, OUT_DIR, CACHE_DIR, TMP_DIR):
            os.makedirs(d, exist_ok=True)

        self._build_ui()
        self.refresh_list()
        self._tick()
        self.root.after(80, self._poll)
        self.root.after(100, self._init_engine)
        self._enable_drop()

    # ---------------- 拖图片进窗口 ----------------
    def _enable_drop(self):
        """把照片直接拖进窗口 = 复制进 input 待处理列表（Windows）。"""
        try:
            import _dragdrop
            _dragdrop.hook_dropfiles(self.root, self._on_drop_files)
            self.log('提示：图片可以直接拖进窗口，自动加入待处理列表')
        except Exception as e:
            self.log('拖放支持没开启（不影响其他功能）：%s' % str(e)[:80])

    def _on_drop_files(self, paths):
        # wndproc 里不要做重活，丢给主循环下一拍处理
        self.root.after(1, lambda: self._import_dropped(paths))

    def _import_dropped(self, paths):
        if self.busy:
            self.log('正在处理，稍等本张完成后再拖')
            return
        imgs = [p for p in paths if p.lower().endswith(IMG_EXTS)]
        others = [p for p in paths if not p.lower().endswith(IMG_EXTS)]
        if others:
            self.log('忽略 %d 个非图片文件（只收 %s）'
                     % (len(others), ' '.join(IMG_EXTS)))
        if not imgs:
            return
        added = []
        for p in imgs:
            try:
                dst = os.path.join(IN_DIR, os.path.basename(p))
                if os.path.abspath(p) != os.path.abspath(dst):
                    shutil.copy2(p, dst)
                if dst not in self.files:
                    self.files.append(dst)
                    self.lst.insert('end', os.path.basename(dst))
                added.append(dst)
            except OSError as e:
                self.log('拖入失败 %s：%s' % (os.path.basename(p), str(e)[:80]))
        if not added:
            return
        self.log('已拖入 %d 张，加入待处理列表' % len(added))
        if added[-1] in self.files:
            self.lst.selection_clear(0, 'end')
            self.lst.selection_set(self.files.index(added[-1]))
            self.lst.see(self.files.index(added[-1]))
            self.on_select(None)

    # ---------------- 界面 ----------------
    def _build_ui(self):
        top = ttk.Frame(self.root, padding=(14, 10))
        top.pack(fill='x')
        ttk.Label(top, text='产品图精修工具', font=('Microsoft YaHei UI', 15, 'bold')).pack(side='left')

        body = ttk.Frame(self.root, padding=(14, 4))
        body.pack(fill='both', expand=True)

        left = ttk.LabelFrame(body, text='待处理图片', padding=8)
        left.pack(side='left', fill='y', padx=(0, 12))
        self.lst = tk.Listbox(left, width=30, height=26, activestyle='dotbox',
                              font=('Consolas', 9))
        self.lst.pack(fill='y', expand=True)
        self.lst.bind('<<ListboxSelect>>', self.on_select)
        ttk.Button(left, text='添加图片…', command=self.add_files).pack(fill='x', pady=(8, 3))
        ttk.Button(left, text='刷新 input', command=self.refresh_list).pack(fill='x')

        right = ttk.Frame(body)
        right.pack(side='left', fill='both', expand=True)

        prev = ttk.Frame(right)
        prev.pack(fill='both', expand=True)
        self.canvases = {}
        for key, title in (('orig', '① 原图'), ('cut', '② 抠图结果'), ('out', '③ 成品预览')):
            box = ttk.LabelFrame(prev, text=title, padding=6)
            box.pack(side='left', fill='both', expand=True, padx=5)
            c = tk.Canvas(box, width=320, height=320, bg='#f2f2f4', highlightthickness=0)
            c.pack(fill='both', expand=True)
            c.create_text(160, 160, text='未选择', fill='#aaa', font=('Microsoft YaHei UI', 11))
            self.canvases[key] = c

        # ② 抠图结果 上的橡皮擦：刷掉塑料袋、价签等非产品杂物
        cc = self.canvases['cut']
        cc.bind('<Button-1>', self._erase_down)
        cc.bind('<B1-Motion>', self._erase_move)
        cc.bind('<ButtonRelease-1>', self._erase_up)

        opt = ttk.LabelFrame(right, text='出图参数', padding=(12, 8))
        opt.pack(fill='x', pady=(10, 0))

        row1 = ttk.Frame(opt)
        row1.pack(fill='x')
        ttk.Label(row1, text='背景').pack(side='left')
        self.bg = ttk.Combobox(row1, values=BG_LIST, state='readonly', width=12)
        self.bg.set('纯白')
        self.bg.pack(side='left', padx=(6, 20))
        self.bg.bind('<<ComboboxSelected>>', lambda e: self.schedule_preview())

        ttk.Label(row1, text='抠图档位').pack(side='left')
        self.model = ttk.Combobox(row1, values=MODEL_LIST, state='readonly', width=19)
        self.model.set(MODEL_LIST[0])
        self.model.pack(side='left', padx=(6, 20))
        self.model.bind('<<ComboboxSelected>>', self.on_model_change)

        ttk.Label(row1, text='出血率（主体占高）').pack(side='left')
        self.fill = tk.DoubleVar(value=DEFAULT_FILL)
        self.fill_lb = ttk.Label(row1, text='58%', width=5)
        self.fill_lb.pack(side='right')
        sc = ttk.Scale(row1, from_=0.30, to=0.78, variable=self.fill,
                       command=self.on_fill_change)
        sc.pack(side='left', fill='x', expand=True, padx=8)

        row2 = ttk.Frame(opt)
        row2.pack(fill='x', pady=(8, 0))
        self.reflect = tk.BooleanVar(value=False)
        ttk.Checkbutton(row2, text='淡倒影（默认关，开启后底部延伸会打破统一构图）',
                        variable=self.reflect, command=self.schedule_preview).pack(side='left')
        self.guides = tk.BooleanVar(value=True)
        ttk.Checkbutton(row2, text='显示中线/留白参考线',
                        variable=self.guides, command=self.draw_preview).pack(side='left', padx=18)
        self.archive = tk.BooleanVar(value=True)
        ttk.Checkbutton(row2, text='生成后归档原图',
                        variable=self.archive).pack(side='left')
        self.fine = tk.BooleanVar(value=True)
        ttk.Checkbutton(row2, text='精细边缘（去灰雾白边、提清晰度，默认开）',
                        variable=self.fine, command=self.on_fine_change).pack(side='left', padx=18)

        row3 = ttk.Frame(opt)
        row3.pack(fill='x', pady=(6, 0))
        self.level = tk.BooleanVar(value=True)
        ttk.Checkbutton(row3, text='自动校平（按产品水平边把图摆正，默认开）',
                        variable=self.level,
                        command=self.on_level_change).pack(side='left')
        ttk.Label(row3, text='拍歪了会自动转正；产品本身设计成斜的请取消勾选',
                  foreground='#888').pack(side='left', padx=10)

        row3b = ttk.Frame(opt)
        row3b.pack(fill='x', pady=(6, 0))
        self.repair = tk.BooleanVar(value=True)
        ttk.Checkbutton(row3b, text='缺口补全（按左右对称补手挡住的缺口，默认开）',
                        variable=self.repair,
                        command=self.on_repair_change).pack(side='left')
        ttk.Label(row3b, text='补的是另一侧镜像纹理，不是原始像素；非对称产品请勿开启',
                  foreground='#888').pack(side='left', padx=10)

        row3c = ttk.Frame(opt)
        row3c.pack(fill='x', pady=(6, 0))
        self.upright = tk.BooleanVar(value=True)
        ttk.Checkbutton(row3c, text='成品扶正（按产品底面自动摆正，默认开）',
                        variable=self.upright,
                        command=self.schedule_preview).pack(side='left')
        ttk.Label(row3c, text='高脚杯/瓶/花瓶适用；故意斜放的产品请取消勾选',
                  foreground='#888').pack(side='left', padx=10)

        # 尺寸标注：长/宽/高/直径，单位 cm
        row4 = ttk.Frame(opt)
        row4.pack(fill='x', pady=(6, 0))
        self.mark = tk.BooleanVar(value=False)
        ttk.Checkbutton(row4, text='标尺寸', variable=self.mark,
                        command=self.schedule_preview).pack(side='left')
        ttk.Label(row4, text='底部一行显示', foreground='#888').pack(side='left', padx=8)
        self.dim_l = tk.StringVar()
        self.dim_w = tk.StringVar()
        self.dim_h = tk.StringVar()
        self.dim_dia = tk.StringVar()
        for lab, var in (('长', self.dim_l), ('宽', self.dim_w),
                         ('高', self.dim_h), ('直径', self.dim_dia)):
            ttk.Label(row4, text=lab).pack(side='left', padx=(8, 2))
            e = ttk.Entry(row4, textvariable=var, width=5)
            e.pack(side='left')
            e.bind('<KeyRelease>', lambda ev: self.schedule_preview())
        ttk.Label(row4, text='cm　留空不标', foreground='#888').pack(side='left', padx=8)

        # 杂物擦除：模型把塑料袋/价签/手当产品时，手动刷掉
        er = ttk.LabelFrame(right, text='杂物擦除（塑料袋 · 价签 · 手）', padding=(12, 6))
        er.pack(fill='x', pady=(8, 0))
        self.erase_btn = ttk.Button(er, text='擦杂物：关', command=self.toggle_erase)
        self.erase_btn.pack(side='left')
        ttk.Label(er, text='笔刷').pack(side='left', padx=(14, 2))
        self.brush = tk.DoubleVar(value=16)
        ttk.Scale(er, from_=8, to=40, variable=self.brush, length=90).pack(side='left')
        ttk.Button(er, text='撤销擦除', command=self.undo_erase).pack(side='left', padx=12)
        ttk.Label(er, text='点开后在 ② 抠图结果 上按住拖动，刷掉的区域变透明',
                  foreground='#888').pack(side='left', padx=8)

        btns = ttk.Frame(right, padding=(0, 10))
        btns.pack(fill='x')
        self.gen_btn = ttk.Button(btns, text='生成成品', command=self.generate)
        self.gen_btn.pack(side='left')
        self.batch_btn = ttk.Button(btns, text='一键处理全部', command=self.batch)
        self.batch_btn.pack(side='left', padx=8)
        self.stop_btn = ttk.Button(btns, text='停止', command=self.stop_batch, state='disabled')
        self.stop_btn.pack(side='left')
        ttk.Button(btns, text='重新抠图', command=self.recut).pack(side='left', padx=8)
        ttk.Button(btns, text='清空抠图缓存', command=self.clear_cache).pack(side='left', padx=8)
        ttk.Button(btns, text='打开成品文件夹', command=self.open_out).pack(side='left')
        self.prog = ttk.Progressbar(btns, length=130, mode='determinate')
        self.prog.pack(side='right', padx=(8, 0))
        self.status = ttk.Label(btns, text='就绪', foreground='#333')
        self.status.pack(side='right')

        logbox = ttk.LabelFrame(self.root, text='运行日志', padding=6)
        logbox.pack(fill='both', padx=14, pady=(0, 12), ipady=2)
        self.log_tx = tk.Text(logbox, height=8, font=('Consolas', 9),
                              bg='#fafafa', relief='flat')
        self.log_tx.pack(side='left', fill='both', expand=True)
        sb = ttk.Scrollbar(logbox, command=self.log_tx.yview)
        sb.pack(side='right', fill='y')
        self.log_tx.configure(yscrollcommand=sb.set)

    # ---------------- 工具方法 ----------------
    def log(self, s):
        s = str(s).rstrip()
        if not s:
            return
        self.log_tx.insert('end', s + '\n')
        self.log_tx.see('end')

    def _init_engine(self):
        self.engine_py = detect_engine()
        self.log('处理引擎：%s' % self.engine_py)
        try:
            st = self.call_engine(['status'])
            if st.get('ok'):
                self.log('抠图引擎：%s' % st['text'])
                self.log('本地模型：%s' % '、'.join(st.get('models', [])))
            else:
                self.log('抠图引擎状态读取失败：%s' % st.get('error', '')[:120])
        except Exception as e:
            self.log('抠图引擎状态读取失败：%s' % str(e)[:120])
        self.log('用法：左侧选图 → 生成成品；改背景/留白会自动重渲染预览。')
        self.schedule_preview()

    def _tick(self):
        # 顶部状态栏已去掉；引擎状态改到运行日志里一次性显示
        pass

    def refresh_list(self):
        self.files = [os.path.join(IN_DIR, f) for f in sorted(os.listdir(IN_DIR))
                      if f.lower().endswith(IMG_EXTS) and not f.startswith('.')
                      and os.path.isfile(os.path.join(IN_DIR, f))]
        self.lst.delete(0, 'end')
        for p in self.files:
            self.lst.insert('end', os.path.basename(p))
        self.log('input 里 %d 张待处理图片' % len(self.files))
        if self.files:
            self.lst.selection_set(0)
            self.on_select(None)

    def add_files(self):
        ps = filedialog.askopenfilenames(
            title='选择产品照片', filetypes=[('图片', '*.jpg *.jpeg *.png *.webp *.bmp')])
        for p in ps:
            if p not in self.files:
                self.files.append(p)
                self.lst.insert('end', os.path.basename(p))
        if ps:
            self.lst.selection_clear(0, 'end')
            self.lst.selection_set(len(self.files) - 1)
            self.on_select(None)

    def on_select(self, _):
        if self.busy:
            # 批量/抠图进行中禁止切图：否则 self.src/self.cutout 被改，
            # 后台任务会把 A 图的成品写到 B 图的预览位，造成"乱套"
            return
        sel = self.lst.curselection()
        if not sel or sel[0] >= len(self.files):
            return
        self.src = self.files[sel[0]]
        stem = os.path.splitext(os.path.basename(self.src))[0]
        self.cutout = os.path.join(CACHE_DIR, stem + '.png')
        self.last_info = None
        self.put_image('orig', self.src)
        if os.path.exists(self.cutout):
            self.put_image('cut', self.cutout)
        else:
            self.blank('cut', '还没抠图')
        out = os.path.join(OUT_DIR, stem + '.jpg')
        if os.path.exists(out):
            self.put_image('out', out, guides=False)
        else:
            self.blank('out', '点「生成成品」')
        self.status.configure(text='已选：%s' % os.path.basename(self.src))
        self.schedule_preview()

    def blank(self, key, text):
        c = self.canvases[key]
        c.delete('all')
        c.create_text(160, 160, text=text, fill='#aaa', font=('Microsoft YaHei UI', 11))

    def put_image(self, key, path, guides=False):
        try:
            im = Image.open(path)
            if im.mode == 'RGBA':
                bg = Image.new('RGBA', im.size, (238, 238, 240, 255))
                bg.alpha_composite(im.convert('RGBA'))
                im = bg.convert('RGB')
            else:
                im = im.convert('RGB')
            if guides and self.guides.get():
                d = ImageDraw.Draw(im, 'RGBA')
                w, h = im.size
                by = int(h * DEFAULT_BASELINE)
                ty = int(h * (DEFAULT_BASELINE - self.fill.get()))
                d.line([(w // 2, 0), (w // 2, h)], fill=(230, 70, 70, 110), width=2)
                d.line([(0, by), (w, by)], fill=(60, 130, 240, 150), width=2)
                d.line([(0, ty), (w, ty)], fill=(60, 130, 240, 90), width=2)
            im.thumbnail((310, 310), Image.LANCZOS)
            ph = ImageTk.PhotoImage(im)
            c = self.canvases[key]
            c.delete('all')
            c.create_image(160, 160, image=ph)
            c._photo = ph
            # 记录 ② 抠图结果 的显示映射，橡皮擦要把画布坐标换算回原图坐标
            if key == 'cut':
                iw, ih = Image.open(path).size
                self.cut_view = {'scale': im.width / float(iw),
                                 'x0': 160 - im.width / 2.0,
                                 'y0': 160 - im.height / 2.0}
        except Exception as e:
            self.blank(key, str(e)[:24])

    def draw_preview(self):
        if os.path.exists(PREVIEW):
            self.put_image('out', PREVIEW, guides=True)

    # ---------------- 擦杂物（橡皮擦） ----------------
    def toggle_erase(self):
        """塑料袋、价签、手这类非产品杂物，模型分不清时手动刷掉。"""
        self.erasing = not self.erasing
        self.erase_btn.configure(text='擦杂物：开' if self.erasing else '擦杂物：关')
        c = self.canvases['cut']
        if self.erasing:
            c.configure(cursor='pencil')
            self.log('擦杂物已开：在 ② 抠图结果 上按住拖动，刷掉的区域变透明。'
                     '手一松开就保存；刷错了点「撤销擦除」；再点本按钮关闭擦除')
        else:
            c.configure(cursor='')
            c.delete('erase_ov')

    def _erase_ok(self):
        return (self.erasing and not self.busy and self.cutout
                and os.path.exists(self.cutout) and self.cut_view)

    def _erase_down(self, e):
        if not self._erase_ok():
            return
        self.erase_pts = [self._cut_xy(e)]
        self._erase_dot(e)

    def _erase_move(self, e):
        if not self._erase_ok() or not self.erase_pts:
            return
        self.erase_pts.append(self._cut_xy(e))
        self._erase_dot(e)

    def _erase_up(self, e):
        c = self.canvases['cut']
        c.delete('erase_ov')
        if not self._erase_ok() or not self.erase_pts:
            self.erase_pts = []
            return
        try:
            self._apply_eraser()
        except Exception as ex:
            self.log('擦除失败：%s' % str(ex)[:120])
        self.erase_pts = []

    def _erase_dot(self, e):
        c = self.canvases['cut']
        r = self.brush.get()
        c.create_oval(e.x - r, e.y - r, e.x + r, e.y + r,
                      fill='#ffd2ea', stipple='gray25',
                      outline='#ff3ca6', width=1, tags='erase_ov')

    def _cut_xy(self, e):
        v = self.cut_view
        return ((e.x - v['x0']) / v['scale'], (e.y - v['y0']) / v['scale'])

    def _apply_eraser(self):
        from PIL import Image as PILImage
        import numpy as np
        undo = os.path.splitext(self.cutout)[0] + '.undo.png'
        if not os.path.exists(undo):
            shutil.copy2(self.cutout, undo)      # 第一次擦之前存底，供「撤销擦除」恢复
        im = PILImage.open(self.cutout).convert('RGBA')
        arr = np.array(im)
        r = max(2, int(round(self.brush.get() / self.cut_view['scale'])))
        m = PILImage.new('L', im.size, 0)
        d = ImageDraw.Draw(m)
        for x, y in self.erase_pts:
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
        hit = np.array(m) > 0
        arr[:, :, 3] = np.where(hit, 0, arr[:, :, 3])
        PILImage.fromarray(arr, 'RGBA').save(self.cutout)
        self.put_image('cut', self.cutout)
        self.schedule_preview()
        self.log('已把刷过的区域擦成透明（杂物不再进成品）；想恢复点「撤销擦除」')

    def undo_erase(self):
        if not self.cutout:
            self.log('还没有抠图，无擦除可撤销')
            return
        undo = os.path.splitext(self.cutout)[0] + '.undo.png'
        if os.path.exists(undo):
            os.replace(undo, self.cutout)
            self.log('已撤销全部擦除，抠图恢复原样')
        else:
            self.log('这张图还没有擦过，无需撤销')
        if os.path.exists(self.cutout):
            self.put_image('cut', self.cutout)
            self.schedule_preview()

    def on_fill_change(self, _):
        self.fill_lb.configure(text='%d%%' % round(self.fill.get() * 100))
        self.schedule_preview()

    def schedule_preview(self):
        if self._debounce:
            try:
                self.root.after_cancel(self._debounce)
            except Exception:
                pass
        self._debounce = self.root.after(450, self.preview)

    def set_busy(self, on, text='', batch=False):
        self.busy = on
        self.gen_btn.configure(state=('disabled' if on else 'normal'))
        self.batch_btn.configure(state=('disabled' if on else 'normal'))
        self.stop_btn.configure(state=('normal' if (on and batch) else 'disabled'))
        if not on:
            self.stop_flag = False
        if text:
            self.status.configure(text=text)

    # ---------------- 引擎调用 ----------------
    def call_engine(self, args):
        rp = os.path.join(TMP_DIR, 'res_%s.json' % uuid.uuid4().hex[:8])
        cmd = [self.engine_py, os.path.join(BASE, 'engine.py')] + args + ['--result', rp]
        p = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                           errors='replace', timeout=300,
                           creationflags=CREATE_NO_WINDOW)
        data = None
        if os.path.exists(rp):
            try:
                data = json.load(open(rp, encoding='utf-8'))
            except Exception:
                pass
            try:
                os.remove(rp)
            except OSError:
                pass
        if data is None:
            data = {'ok': False,
                    'error': ((p.stderr or '') + (p.stdout or '')).strip()[-300:]
                    or '引擎没有返回结果'}
        data['_log'] = (p.stdout or '').strip()[-800:]
        if p.stderr and p.stderr.strip():
            data['_log'] += '\n' + p.stderr.strip()[-500:]
        return data

    def run_jobs(self, jobs, tag):
        if self.busy or not self.engine_py:
            return
        self.job_tag = tag
        self.set_busy(True, '处理中…')
        def work():
            res = []
            for j in jobs:
                try:
                    r = self.call_engine(j)
                except Exception as e:
                    r = {'ok': False, 'error': str(e)[:300], '_log': ''}
                res.append(r)
                if not r.get('ok'):
                    break
            # 消息带任务标记，_poll 只认当前任务，防止旧预览迟到误解锁
            self.q.put((tag, {'res': res, 'tag': tag}))
        threading.Thread(target=work, daemon=True).start()

    def dims_text(self):
        """四个输入框拼成 长x宽x高x直径；没勾标尺寸或全空则返回空串。"""
        if not self.mark.get():
            return ''
        vals = [self.dim_l.get().strip(), self.dim_w.get().strip(),
                self.dim_h.get().strip(), self.dim_dia.get().strip()]
        return 'x'.join(vals) if any(vals) else ''

    def render_args(self, out):
        return ['render', '--cutout', self.cutout,
                '--bg', self.bg.get(), '--fill', '%.4f' % self.fill.get(),
                '--baseline', '%.4f' % DEFAULT_BASELINE,
                '--reflect', str(int(self.reflect.get())),
                '--repair', '1' if self.repair.get() else '0',
                '--upright', '1' if self.upright.get() else '0',
                '--dims', self.dims_text(), '--out', out]

    def model_code(self):
        return MODEL_CODES.get(self.model.get(), '')

    def cut_args(self, src, model=None):
        # 显式写 local：窗口永远不会偷偷调用云端接口
        args = ['cut', '--src', src, '--cache', CACHE_DIR,
                '--matting', 'local',
                '--model', model if model is not None else self.model_code()]
        if self.fine.get():
            args.append('--fine')
        if not self.level.get():
            args.append('--no-level')
        return args

    def clear_cache(self):
        """一键清掉旧算法留下的抠图缓存；原图和成品都不动。"""
        caches = [f for f in os.listdir(CACHE_DIR) if f.lower().endswith('.png')]
        if not caches:
            self.log('抠图缓存已经是空的')
            return
        if not messagebox.askyesno(
                '清空抠图缓存',
                '共 %d 张抠图缓存。\n\n清空后「一键处理全部」会按最新算法重新抠图。\n'
                '原图和成品都不会删，不消耗积分。确定清空吗？' % len(caches)):
            return
        n = 0
        for f in caches:
            try:
                os.remove(os.path.join(CACHE_DIR, f))
                n += 1
            except OSError:
                pass
        self.log('已清空 %d 张抠图缓存（按最新算法重新抠图即可）' % n)
        self.on_select(None)

    def on_fine_change(self):
        caches = [f for f in os.listdir(CACHE_DIR) if f.lower().endswith('.png')]
        if caches and messagebox.askyesno(
                '切换精细边缘',
                '切换后需要重新抠图。\n\n清空已有的 %d 张抠图缓存吗？\n'
                '原图和成品都不会删，只是本地重新抠一次，不消耗积分。' % len(caches)):
            n = 0
            for f in caches:
                try:
                    os.remove(os.path.join(CACHE_DIR, f))
                    n += 1
                except OSError:
                    pass
            self.log('已清空 %d 张抠图缓存' % n)
        self.log('精细边缘：%s' % ('开' if self.fine.get() else '关'))
        self.schedule_preview()

    def on_model_change(self, e=None):
        caches = [f for f in os.listdir(CACHE_DIR) if f.lower().endswith('.png')]
        if caches and messagebox.askyesno(
                '切换抠图档位',
                '切换后需要重新抠图。\n\n清空已有的 %d 张抠图缓存吗？\n'
                '原图和成品都不会删，只是本地重新抠一次，不消耗积分。' % len(caches)):
            n = 0
            for f in caches:
                try:
                    os.remove(os.path.join(CACHE_DIR, f))
                    n += 1
                except OSError:
                    pass
            self.log('已清空 %d 张抠图缓存' % n)
        elif caches:
            self.log('保留已有抠图缓存；想用新档位重做某张，点「重新抠图」')
        self.log('抠图档位：%s（%s）' % (self.model.get(), self.model_code()))
        if self.model_code() == 'birefnet_fast':
            self.log('提示：高速档单张约 10~20 秒（含模型加载），'
                     '之后调背景/留白直接复用缓存，不用重抠')
        elif self.model_code() == 'birefnet':
            self.log('提示：极致档单张约 1 分钟，只在第一次抠图时等待；'
                     '之后调背景/留白直接复用缓存，不用重抠')
        self.schedule_preview()

    def need_cut(self):
        return not os.path.exists(self.cutout)

    def preview(self):
        if not self.src or self.busy:
            return
        jobs = []
        if self.need_cut():
            jobs.append(self.cut_args(self.src))
        jobs.append(self.render_args(PREVIEW))
        self.run_jobs(jobs, 'preview')

    def on_level_change(self):
        """校平开关：抠图时执行，切换后需要重抠才生效。"""
        on = self.level.get()
        self.log('自动校平：%s' % ('开' if on else '关'))
        if self.src and os.path.exists(self.cutout) and not self.busy:
            if messagebox.askyesno(
                    '自动校平',
                    '校平在抠图时完成。\n\n现在重新抠一次这张图让设置生效吗？'
                    '（本地重算，不消耗积分）'):
                self.recut()
        else:
            self.schedule_preview()

    def on_repair_change(self):
        """缺口补全只在合成阶段执行，切换后直接重渲染，不用重新抠图。"""
        on = self.repair.get()
        self.log('缺口补全：%s' % ('开' if on else '关'))
        if on:
            self.log('提示：补的是另一侧镜像纹理，不是原始像素；'
                     '只建议左右基本对称、缺口明显的产品使用')
        self.schedule_preview()

    def recut(self):
        if not self.src or self.busy:
            return
        try:
            if os.path.exists(self.cutout):
                os.remove(self.cutout)
            undo = os.path.splitext(self.cutout)[0] + '.undo.png'
            if os.path.exists(undo):
                os.remove(undo)          # 重新抠图后旧的擦除备份作废
        except OSError:
            pass
        self.log('重新抠图：%s' % os.path.basename(self.src))
        self.run_jobs([self.cut_args(self.src),
                       self.render_args(PREVIEW)], 'preview')

    def generate(self):
        if not self.src:
            messagebox.showinfo('提示', '先在左边选一张图')
            return
        stem = os.path.splitext(os.path.basename(self.src))[0]
        out = os.path.join(OUT_DIR, stem + '.jpg')
        jobs = []
        if self.need_cut():
            jobs.append(self.cut_args(self.src))
        jobs.append(self.render_args(out))
        self.log('生成成品：%s | 背景 %s | 占高 %d%%'
                 % (stem[:20], self.bg.get(), round(self.fill.get() * 100)))
        self.run_jobs(jobs, 'generate')

    def stop_batch(self):
        self.stop_flag = True
        self.status.configure(text='正在停止，做完当前这张就停…')

    def batch(self):
        """一键处理列表里所有图。已有抠图缓存的只重新合成，不重复抠图。"""
        if self.busy or not self.engine_py:
            return
        if not self.files:
            messagebox.showinfo('提示', '列表里没有图片。先放进 input，或点「添加图片…」')
            return
        # 参数在线程外取好，避免跨线程读 Tk 变量
        bg = self.bg.get()
        fill = '%.4f' % self.fill.get()
        baseline = '%.4f' % DEFAULT_BASELINE
        reflect = str(int(self.reflect.get()))
        repair = '1' if self.repair.get() else '0'
        upright = '1' if self.upright.get() else '0'
        dims = self.dims_text()
        model = self.model_code()
        archive = self.archive.get()
        files = list(self.files)
        self.stop_flag = False
        self.job_tag = 'batch'
        self.prog.configure(maximum=len(files), value=0)
        self.set_busy(True, '批量处理 0/%d' % len(files), batch=True)
        self.log('一键处理全部：%d 张 | 背景 %s | 占高 %s' % (len(files), bg, fill))

        def work():
            ok, fail, expired = [], [], False
            for idx, src in enumerate(files):
                if self.stop_flag:
                    break
                stem = os.path.splitext(os.path.basename(src))[0]
                cutout = os.path.join(CACHE_DIR, stem + '.png')
                out = os.path.join(OUT_DIR, stem + '.jpg')
                need = not os.path.exists(cutout)
                self.q.put(('batch_progress', {
                    'i': idx, 'n': len(files), 'name': stem,
                    'stage': '抠图+合成' if need else '合成（复用抠图）'}))
                jobs = []
                if need:
                    jobs.append(self.cut_args(src, model))
                jobs.append(['render', '--cutout', cutout, '--bg', bg,
                             '--fill', fill, '--baseline', baseline,
                             '--reflect', reflect, '--dims', dims,
                             '--repair', repair,
                             '--upright', upright,
                             '--out', out])
                last, logs = {'ok': False, 'error': '未执行'}, []
                for j in jobs:
                    try:
                        last = self.call_engine(j)
                    except Exception as e:
                        last = {'ok': False, 'error': str(e)[:300]}
                    if last.get('_log'):
                        logs.append(last['_log'])
                    if not last.get('ok'):
                        break
                if last.get('ok'):
                    ok.append((src, out))
                    if archive and os.path.dirname(src) == IN_DIR:
                        dest = os.path.join(IN_DIR, '_已处理')
                        os.makedirs(dest, exist_ok=True)
                        try:
                            shutil.move(src, os.path.join(dest, os.path.basename(src)))
                        except OSError:
                            pass
                else:
                    fail.append((stem, last.get('message') or last.get('error') or '未知错误'))
                    expired = last.get('error') == 'TOKEN_EXPIRED'
                self.q.put(('batch_progress', {
                    'i': idx + 1, 'n': len(files), 'name': stem,
                    'stage': '完成' if last.get('ok') else '失败',
                    'log': '\n'.join(logs), 'ok': last.get('ok', False)}))
                if expired:
                    break
            self.q.put(('batch_done', {'ok': ok, 'fail': fail, 'expired': expired,
                                       'stopped': self.stop_flag, 'n': len(files)}))
        threading.Thread(target=work, daemon=True).start()

    def _on_batch_progress(self, d):
        self.prog.configure(value=d['i'])
        self.status.configure(text='%d/%d  %s  %s'
                              % (d['i'], d['n'], d['name'][:16], d['stage']))
        if d.get('log'):
            self.log(d['log'])
        if d.get('stage') == '完成' and self.src and \
                os.path.splitext(os.path.basename(self.src))[0] == d['name']:
            self.cutout = os.path.join(CACHE_DIR, d['name'] + '.png')
            self.put_image('cut', self.cutout)
            self.put_image('out', os.path.join(OUT_DIR, d['name'] + '.jpg'), guides=True)

    def _on_batch_done(self, d):
        self.set_busy(False)
        self.job_tag = ''
        self.prog.configure(value=d['n'])
        self.log('批量完成：成功 %d 张，失败 %d 张%s'
                 % (len(d['ok']), len(d['fail']), '（已停止）' if d['stopped'] else ''))
        for name, err in d['fail']:
            self.log('  ✗ %s：%s' % (name[:20], err[:80]))
        if d['expired']:
            msg = '处理已中断，做好的都保留'
            messagebox.showwarning('处理中断',
                '批量处理中断了。\n\n已做好的成品都在，重新点「一键处理全部」，\n'
                '做过的会靠缓存自动跳过，只补剩下的。')
        elif d['stopped']:
            msg = '已停止'
        else:
            msg = '批量完成：%d 张' % len(d['ok'])
            messagebox.showinfo('完成', '处理完 %d 张，成品在 output。' % len(d['ok']))
        self.refresh_list()
        # 批量中 _on_batch_progress 会把预览切到"刚完成的那张"。
        # 结束后必须把 self.cutout/预览恢复成当前真正选中的图，
        # 否则接着点「生成成品」会把选中图的背景套到别的抠图上。
        if self.src:
            stem = os.path.splitext(os.path.basename(self.src))[0]
            self.cutout = os.path.join(CACHE_DIR, stem + '.png')
            if os.path.exists(self.cutout):
                self.put_image('cut', self.cutout)
            out = os.path.join(OUT_DIR, stem + '.jpg')
            if os.path.exists(out):
                self.put_image('out', out, guides=True)
        self.status.configure(text=msg)

    def open_out(self):
        try:
            os.startfile(OUT_DIR)
        except Exception as e:
            self.log('打不开：%s' % e)

    # ---------------- 结果处理 ----------------
    def _poll(self):
        """只消费当前任务的结果；旧任务的迟到消息一律丢弃。

        批量处理时最容易乱套：选图触发的自动预览若晚到，旧逻辑会
        set_busy(False) 解除忙碌锁、还把预览图覆盖到成品区，于是用户
        能在批量中途再点按钮/切图，两个线程同时写 self.cutout 和缓存，
        成品就张冠李戴。这里用 job_tag 判定归属，从根上杜绝插队。
        """
        try:
            while True:
                tag, payload = self.q.get_nowait()
                if tag == 'batch_progress':
                    self._on_batch_progress(payload)
                elif tag == 'batch_done':
                    self._on_batch_done(payload)
                elif isinstance(payload, dict) and payload.get('tag') != self.job_tag:
                    # 不是当前任务的完成消息（过期预览等），丢弃
                    continue
                else:
                    res = payload['res'] if isinstance(payload, dict) and 'res' in payload else payload
                    self.set_busy(False)
                    self.job_tag = ''
                    self._on_done(tag, res)
        except queue.Empty:
            pass
        self.root.after(120, self._poll)

    def _on_done(self, tag, res):
        for r in res:
            if r.get('_log'):
                self.log(r['_log'])
        last = res[-1] if res else {}
        if not last.get('ok'):
            err = last.get('message') or last.get('error') or '未知错误'
            self.status.configure(text='失败：%s' % err[:40])
            self.log('✗ %s' % err)
            if last.get('error') == 'TOKEN_EXPIRED':
                messagebox.showwarning('处理失败',
                    '这一步没成功。\n\n看下面日志里的原因，修好后重新点「生成成品」。')
            return

        if tag == 'generate':
            cut = next((r for r in res if r.get('cutout')), None)
            if cut:
                self.put_image('cut', cut['cutout'])
                self.log('抠图：%s | 产品亮度 %.0f' % (cut['how'], cut['lum']))
                if cut.get('trimmed'):
                    self.log('已自动剪掉悬在产品外的包装膜边 %d 像素' % cut['trimmed'])
                if cut.get('level'):
                    self.log('已自动校平：产品原来歪 %.1f°，已转正' % abs(cut['level']))
                if cut.get('film_warn'):
                    self.log('⚠ 这张照片产品身上还包着膜/袋：膜压住的地方石纹被挡住了，'
                             '工具补不回来，成品那里会有点雾。建议撕掉膜重拍一张')
            self.put_image('out', last['out'], guides=True)
            self.last_info = last
            self.log('✓ %s | 背景 %s | 占高 %.0f%% | 水平中心偏差 %.1fpx | 倒影 %s'
                     % (os.path.basename(last['out']), last['bg'],
                        last['fill_h'] * 100, last['center_offset_px'],
                        '开' if last['reflect'] else '关'))
            rep = last.get('repair') or {}
            if rep.get('applied'):
                self.log('缺口补全：按%s侧对称纹理补了 %d 像素（非原始像素）'
                         % ('左' if rep.get('side') == 'left' else '右',
                            rep.get('filled', 0)))
            if last.get('upright'):
                self.log('成品扶正：按产品底面旋转 %.2f°' % last['upright'])
            self.status.configure(text='成品已生成：%s' % os.path.basename(last['out']))
            if self.archive.get() and self.src and os.path.dirname(self.src) == IN_DIR:
                dest = os.path.join(IN_DIR, '_已处理')
                os.makedirs(dest, exist_ok=True)
                try:
                    shutil.move(self.src, os.path.join(dest, os.path.basename(self.src)))
                    self.log('原图已归档到 input\\_已处理\\')
                    self.refresh_list()
                except OSError as e:
                    self.log('归档失败：%s' % e)
        else:  # preview
            cut = next((r for r in res if r.get('cutout')), None)
            if cut:
                self.put_image('cut', cut['cutout'])
                if cut.get('film_warn'):
                    self.log('⚠ 产品身上疑似还包着膜/袋，那块石纹修不回来，建议撕膜重拍')
            self.put_image('out', PREVIEW, guides=True)
            self.last_info = last
            self.status.configure(text='预览：%s · 占高 %.0f%% · 中心偏差 %.1fpx'
                                  % (last['bg'], last['fill_h'] * 100,
                                     last['center_offset_px']))


def main():
    root = tk.Tk()
    try:
        root.iconbitmap(default='')
    except Exception:
        pass
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
