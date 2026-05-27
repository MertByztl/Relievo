import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os

from PIL import Image, ImageTk, ImageDraw
import numpy as np

import image_processor as ip
import stl_generator as sg
import stl_loader as sl
import stl_to_3mf as s3mf


# ── Constants ─────────────────────────────────────────────────────────────────

PREVIEW_SIZE = 380
BG      = '#1e1e2e'
FG      = '#cdd6f4'
ACCENT  = '#89b4fa'
PANEL   = '#313244'
ENTRY_BG= '#45475a'
BTN_BG  = '#585b70'
GREEN   = '#a6e3a1'
YELLOW  = '#f9e2af'
RED     = '#f38ba8'
PURPLE  = '#cba6f7'
TEAL    = '#94e2d5'
CANVAS_BG = '#11111b'

TAB_NAMES = [' Height ', ' Renkler ', ' Stencil ', ' Yüzey ', ' İnlay ']
TAB_MODES = ['Heightmap', 'Renk Katmanları', 'Stencil B&W', 'STL Yüzey', 'İnlay (Gömme)']

PRESET_COLORS = {
    'B&W (2)': 2,
    '4 Renk (AMS)': 4,
    '8 Renk': 8,
    '16 Renk': 16,
    '32 Renk': 32,
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_palette_image(layers, size=(PREVIEW_SIZE, 40)):
    w, h = size
    img = Image.new('RGB', (w, h), (30, 30, 46))
    n = len(layers)
    if n == 0:
        return img
    sw = w // n
    draw = ImageDraw.Draw(img)
    for i, (color, _) in enumerate(layers):
        x0 = i * sw
        x1 = x0 + sw
        draw.rectangle([x0, 4, x1 - 2, h - 4], fill=color)
    return img


def pil_to_tk(img: Image.Image) -> ImageTk.PhotoImage:
    return ImageTk.PhotoImage(img)


def heightmap_preview(heightmap: np.ndarray) -> Image.Image:
    arr = (heightmap * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, 'L').convert('RGB')


# ── Main App ──────────────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Image → 3D STL Maker')
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(900, 700)

        self.orig_img: Image.Image | None = None
        self.stl_img: Image.Image | None = None
        self._tk_orig = None
        self._tk_proc = None
        self._tk_palette = None
        self._layers_cache = None
        self._layers_img_key = None
        self._after_id = None
        # STL face embed
        self._target_stl_path: str | None = None
        self._target_stl_bounds: dict | None = None
        self._target_stl_verts: np.ndarray | None = None
        # Rotated/display copies (updated by _update_stl_display_verts)
        self._target_stl_verts_display: np.ndarray | None = None
        self._target_stl_bounds_display: dict | None = None
        self._sf_coverage_cache: dict = {}   # key→np.ndarray
        self._sf_coverage_computing: bool = False
        self._sf_face_labels_with_dims: list = []
        # Color overrides: original_rgb → override_rgb
        self._color_overrides: dict = {}
        self._current_layers: list | None = None   # raw (color, mask) from last preview
        # İnlay tab — independent target STL state
        self._il_target_stl_path: str | None = None
        self._il_target_stl_bounds: dict | None = None
        self._il_target_stl_verts: np.ndarray | None = None
        self._il_target_stl_verts_display: np.ndarray | None = None
        self._il_target_stl_bounds_display: dict | None = None
        self._il_coverage_cache: dict = {}
        self._il_coverage_computing: bool = False
        self._il_face_labels_with_dims: list = []

        self._build_styles()
        self._build_ui()

    # ── Style ─────────────────────────────────────────────────────────────────

    def _build_styles(self):
        s = ttk.Style(self)
        s.theme_use('clam')
        s.configure('.', background=BG, foreground=FG, font=('Segoe UI', 10))
        s.configure('TFrame', background=BG)
        s.configure('Panel.TFrame', background=PANEL)
        s.configure('TLabel', background=BG, foreground=FG)
        s.configure('Panel.TLabel', background=PANEL, foreground=FG)
        s.configure('Dim.TLabel', background=PANEL, foreground=BTN_BG,
                    font=('Segoe UI', 9))

        # ── Notebook tabs ─────────────────────────────────────────────────
        s.configure('TNotebook', background=BG, borderwidth=0)
        s.configure('TNotebook.Tab', background=ENTRY_BG, foreground=FG,
                    padding=[10, 5], font=('Segoe UI', 9, 'bold'))
        s.map('TNotebook.Tab',
              background=[('selected', ACCENT), ('active', BTN_BG)],
              foreground=[('selected', BG)])

        # ── Controls ──────────────────────────────────────────────────────
        s.configure('TScale', background=PANEL, troughcolor=ENTRY_BG,
                    sliderrelief='flat')
        s.configure('TCheckbutton', background=PANEL, foreground=FG)
        s.configure('TCombobox', fieldbackground=ENTRY_BG, foreground=FG,
                    background=ENTRY_BG, selectbackground=ACCENT)
        s.configure('TRadiobutton', background=PANEL, foreground=FG)

        # ── Buttons ───────────────────────────────────────────────────────
        s.configure('Accent.TButton', background=ACCENT, foreground=BG,
                    font=('Segoe UI', 11, 'bold'), padding=[18, 9],
                    relief='flat')
        s.map('Accent.TButton',
              background=[('active', TEAL), ('disabled', ENTRY_BG)],
              foreground=[('disabled', BTN_BG)])
        s.configure('TButton', background=BTN_BG, foreground=FG,
                    font=('Segoe UI', 10), padding=[10, 6], relief='flat')
        s.map('TButton', background=[('active', ACCENT)], foreground=[('active', BG)])
        s.configure('Green.TButton', background='#40694a', foreground=GREEN,
                    font=('Segoe UI', 10, 'bold'), padding=[10, 6], relief='flat')
        s.map('Green.TButton', background=[('active', GREEN)], foreground=[('active', BG)])

        # ── Progress bar ──────────────────────────────────────────────────
        s.configure('TProgressbar', troughcolor=ENTRY_BG,
                    background=ACCENT, thickness=8)

        # ── Section headers ───────────────────────────────────────────────
        s.configure('H2.TLabel', font=('Segoe UI', 10, 'bold'),
                    background=PANEL, foreground=ACCENT)
        s.configure('H2Green.TLabel', font=('Segoe UI', 10, 'bold'),
                    background=PANEL, foreground=GREEN)
        s.configure('Sep.TFrame', background=ACCENT)

    # ── UI Build ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        # Top bar
        top = ttk.Frame(self, style='Panel.TFrame', padding=(10, 7))
        top.pack(fill='x', side='top')
        ttk.Button(top, text='  Görsel Aç  ', command=self._open_image).pack(side='left', padx=(0, 8))
        ttk.Frame(top, style='Panel.TFrame', width=1).pack(side='left')  # spacer
        self._file_lbl = ttk.Label(top, text='Henüz görsel seçilmedi',
                                   style='Panel.TLabel', foreground=YELLOW)
        self._file_lbl.pack(side='left', padx=4)
        self._size_lbl = ttk.Label(top, text='', style='Panel.TLabel',
                                   foreground=BTN_BG)
        self._size_lbl.pack(side='right', padx=4)
        self._mode_lbl = ttk.Label(top, text='', style='Panel.TLabel',
                                   foreground=PURPLE, font=('Segoe UI', 9, 'bold'))
        self._mode_lbl.pack(side='right', padx=16)

        # Main content
        content = ttk.Frame(self)
        content.pack(fill='both', expand=True, padx=8, pady=6)

        # Left: previews
        left = ttk.Frame(content)
        left.pack(side='left', fill='both', expand=True, padx=(0, 6))
        self._build_previews(left)

        # Right: settings
        right = ttk.Frame(content, style='Panel.TFrame', width=430)
        right.pack(side='right', fill='y')
        right.pack_propagate(False)
        self._build_settings(right)

        # Bottom: generate + progress
        bot = ttk.Frame(self, style='Panel.TFrame', padding=(10, 8))
        bot.pack(fill='x', side='bottom')
        self._build_bottom(bot)

    def _build_previews(self, parent):
        canvas_row = ttk.Frame(parent)
        canvas_row.pack(fill='both', expand=True)

        # Left canvas — original
        left_wrap = tk.Frame(canvas_row, bg=ACCENT, padx=1, pady=1)
        left_wrap.pack(side='left', fill='both', expand=True, padx=(0, 3))
        self._cv_orig = tk.Canvas(left_wrap, bg=CANVAS_BG, highlightthickness=0,
                                  width=PREVIEW_SIZE, height=PREVIEW_SIZE)
        self._cv_orig.pack(fill='both', expand=True)

        # Right canvas — processed
        right_wrap = tk.Frame(canvas_row, bg=PURPLE, padx=1, pady=1)
        right_wrap.pack(side='right', fill='both', expand=True, padx=(3, 0))
        self._cv_proc = tk.Canvas(right_wrap, bg=CANVAS_BG, highlightthickness=0,
                                  width=PREVIEW_SIZE, height=PREVIEW_SIZE)
        self._cv_proc.pack(fill='both', expand=True)

        # Re-render previews when canvases are resized (e.g. fullscreen)
        self._cv_orig.bind('<Configure>', lambda e: self._schedule_preview())
        self._cv_proc.bind('<Configure>', lambda e: self._schedule_preview())

        # Palette strip
        palette_row = tk.Frame(parent, bg=CANVAS_BG, pady=2)
        palette_row.pack(fill='x', pady=(4, 0))
        tk.Label(palette_row, text=' Renk Paleti  (sol tık = değiştir  |  sağ tık = sıfırla) ',
                 bg=CANVAS_BG, fg=BTN_BG, font=('Segoe UI', 8)).pack(side='left')
        self._cv_palette = tk.Canvas(palette_row, bg=CANVAS_BG, height=32,
                                     highlightthickness=0)
        self._cv_palette.pack(side='right', fill='x', expand=True, padx=(4, 0))
        self._cv_palette.bind('<Button-1>', self._on_palette_click)
        self._cv_palette.bind('<Button-3>', self._on_palette_right_click)

    def _build_settings(self, parent):
        scroll = tk.Frame(parent, bg=PANEL)
        scroll.pack(fill='both', expand=True, padx=8, pady=8)

        self._notebook = ttk.Notebook(scroll)
        self._notebook.pack(fill='both', expand=True)
        self._notebook.bind('<<NotebookTabChanged>>', self._on_tab_changed)

        self._build_heightmap_tab()
        self._build_color_tab()
        self._build_stencil_tab()
        self._build_stlface_tab()
        self._build_inlay_tab()

    def _on_tab_changed(self, _=None):
        tab = self._notebook.index('current')
        self._mode_lbl.config(text=TAB_MODES[tab])
        self._gen_btn.config(
            text='  ▶  İnlay Üret (3MF)  ' if tab == 4 else '  ▶  STL Üret  ')
        self._schedule_preview()

    def _scrollable_tab(self, parent) -> ttk.Frame:
        """Wraps parent with a canvas + scrollbar for vertical scrolling.
        Returns the inner padded frame that tab builders add widgets to."""
        cv = tk.Canvas(parent, bg=PANEL, highlightthickness=0)
        sb = ttk.Scrollbar(parent, orient='vertical', command=cv.yview)
        inner = ttk.Frame(cv, style='Panel.TFrame', padding=8)
        win_id = cv.create_window((0, 0), window=inner, anchor='nw')
        cv.configure(yscrollcommand=sb.set)

        cv.bind('<Configure>',
                lambda e: cv.itemconfig(win_id, width=e.width))
        inner.bind('<Configure>',
                   lambda _: cv.configure(scrollregion=cv.bbox('all')))

        def _wheel(e):
            cv.yview_scroll(int(-1 * (e.delta / 120)), 'units')

        cv.bind('<Enter>', lambda _: cv.bind_all('<MouseWheel>', _wheel))
        cv.bind('<Leave>', lambda _: cv.unbind_all('<MouseWheel>'))

        cv.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')
        return inner

    def _slider_row(self, parent, label, var, from_, to,
                    resolution=0.1, is_int=False):
        """Two-row control: label + entry box on top, full-width slider below."""
        outer = ttk.Frame(parent, style='Panel.TFrame')
        outer.pack(fill='x', pady=(2, 6))

        # ── top row: label left, entry right ──────────────────────────────
        top = ttk.Frame(outer, style='Panel.TFrame')
        top.pack(fill='x')
        ttk.Label(top, text=label, style='Panel.TLabel',
                  anchor='w').pack(side='left')

        entry_var = tk.StringVar()
        entry = tk.Entry(top, textvariable=entry_var, width=8,
                         bg=ENTRY_BG, fg=FG, insertbackground=FG,
                         relief='flat', bd=3,
                         font=('Segoe UI', 10),
                         justify='right')
        entry.pack(side='right', padx=(4, 0))

        # ── bottom row: full-width slider ─────────────────────────────────
        sl = ttk.Scale(outer, from_=from_, to=to, variable=var,
                       orient='horizontal')
        sl.pack(fill='x', pady=(4, 0))

        # ── sync helpers ──────────────────────────────────────────────────
        _guard = [False]

        def _fmt(v):
            return str(int(v)) if is_int else f'{round(v, 4):g}'

        def _clamp_round(v):
            v = max(from_, min(to, v))
            if is_int:
                return int(round(v))
            return round(round(v / resolution) * resolution, 4)

        def on_slider(_=None):
            if _guard[0]:
                return
            _guard[0] = True
            v = _clamp_round(var.get())
            var.set(v)
            entry_var.set(_fmt(v))
            _guard[0] = False
            self._schedule_preview()

        def on_entry(_=None):
            if _guard[0]:
                return
            try:
                raw = float(entry_var.get().replace(',', '.'))
                v = _clamp_round(raw)
                _guard[0] = True
                var.set(v)
                entry_var.set(_fmt(v))
                _guard[0] = False
                self._schedule_preview()
            except ValueError:
                # restore from var
                entry_var.set(_fmt(var.get()))

        def on_var_change(*_):
            if _guard[0]:
                return
            entry_var.set(_fmt(var.get()))

        sl.config(command=on_slider)
        entry.bind('<Return>', on_entry)
        entry.bind('<FocusOut>', on_entry)
        var.trace_add('write', on_var_change)

        entry_var.set(_fmt(var.get()))
        return sl

    def _build_heightmap_tab(self):
        outer = ttk.Frame(self._notebook, style='Panel.TFrame')
        self._notebook.add(outer, text=TAB_NAMES[0])
        tab = self._scrollable_tab(outer)

        ttk.Label(tab, text='Yükseklik Kaynağı', style='H2.TLabel').pack(anchor='w', pady=(0, 4))
        self._hm_mode = tk.StringVar(value='luminance')
        modes = [('Parlaklık (Luminance)', 'luminance'), ('Kırmızı Kanal', 'red'),
                 ('Yeşil Kanal', 'green'), ('Mavi Kanal', 'blue')]
        for txt, val in modes:
            ttk.Radiobutton(tab, text=txt, variable=self._hm_mode, value=val,
                            style='TCheckbutton',
                            command=self._schedule_preview).pack(anchor='w')

        self._hm_invert = tk.BooleanVar(value=False)
        ttk.Checkbutton(tab, text='Ters Çevir (Siyah=Yüksek)',
                        variable=self._hm_invert,
                        command=self._schedule_preview,
                        style='TCheckbutton').pack(anchor='w', pady=(8, 4))

        self._hm_ignore_alpha = tk.BooleanVar(value=True)
        ttk.Checkbutton(tab, text='Şeffaf Arka Planı Yoksay',
                        variable=self._hm_ignore_alpha,
                        command=self._schedule_preview,
                        style='TCheckbutton').pack(anchor='w', pady=(0, 4))

        sep = ttk.Separator(tab, orient='horizontal')
        sep.pack(fill='x', pady=8)
        ttk.Label(tab, text='Boyutlar', style='H2.TLabel').pack(anchor='w', pady=(0, 4))

        self._hm_height = tk.DoubleVar(value=10.0)
        self._hm_base = tk.DoubleVar(value=1.5)
        self._hm_scale = tk.DoubleVar(value=0.5)
        self._hm_res = tk.IntVar(value=300)

        self._slider_row(tab, 'Max Yükseklik (mm)', self._hm_height, 1, 30, 0.5)
        self._slider_row(tab, 'Taban Kalınlık (mm)', self._hm_base, 0.5, 10, 0.5)
        self._slider_row(tab, 'Ölçek (mm/piksel)', self._hm_scale, 0.1, 2.0, 0.1)
        self._slider_row(tab, 'Çözünürlük (maks px)', self._hm_res, 50, 1000,
                         is_int=True)

        self._hm_size_lbl = ttk.Label(tab, text='', style='Panel.TLabel',
                                       foreground=GREEN)
        self._hm_size_lbl.pack(anchor='w', pady=(6, 0))
        self._update_hm_size()

        for v in (self._hm_height, self._hm_base, self._hm_scale):
            v.trace_add('write', lambda *_: self._update_hm_size())

    def _update_hm_size(self):
        if self.orig_img:
            w, h = self.orig_img.size
            res = self._hm_res.get()
            sc = self._hm_scale.get()
            if max(w, h) > res:
                ratio = res / max(w, h)
                pw, ph = w * ratio, h * ratio
            else:
                pw, ph = w, h
            self._hm_size_lbl.config(
                text=f'Baskı boyutu: {pw*sc:.0f} × {ph*sc:.0f} mm')

    def _build_color_tab(self):
        outer = ttk.Frame(self._notebook, style='Panel.TFrame')
        self._notebook.add(outer, text=TAB_NAMES[1])
        tab = self._scrollable_tab(outer)

        ttk.Label(tab, text='Renk Sayısı Ön Ayar', style='H2.TLabel').pack(anchor='w', pady=(0, 4))
        self._color_preset = tk.StringVar(value='4 Renk (AMS)')
        preset_cb = ttk.Combobox(tab, textvariable=self._color_preset,
                                  values=list(PRESET_COLORS.keys()),
                                  state='readonly', width=18)
        preset_cb.pack(anchor='w', pady=(0, 6))
        preset_cb.bind('<<ComboboxSelected>>', self._on_preset)

        self._n_colors = tk.IntVar(value=4)
        self._nc_slider = self._slider_row(tab, 'Renk Sayısı', self._n_colors,
                                           2, 32, is_int=True)

        self._cl_ignore_alpha = tk.BooleanVar(value=True)
        ttk.Checkbutton(tab, text='Şeffaf Arka Planı Yoksay',
                        variable=self._cl_ignore_alpha,
                        command=self._schedule_preview,
                        style='TCheckbutton').pack(anchor='w', pady=(0, 4))

        sep = ttk.Separator(tab, orient='horizontal')
        sep.pack(fill='x', pady=8)
        ttk.Label(tab, text='Katman Boyutları', style='H2.TLabel').pack(anchor='w', pady=(0, 4))

        self._cl_layer_h = tk.DoubleVar(value=2.0)
        self._cl_base = tk.DoubleVar(value=1.0)
        self._cl_scale = tk.DoubleVar(value=0.5)
        self._cl_res = tk.IntVar(value=200)

        self._slider_row(tab, 'Katman Yüksekliği (mm)', self._cl_layer_h, 0.5, 10, 0.5)
        self._slider_row(tab, 'Taban Kalınlık (mm)', self._cl_base, 0.5, 10, 0.5)
        self._slider_row(tab, 'Ölçek (mm/piksel)', self._cl_scale, 0.1, 2.0, 0.1)
        self._slider_row(tab, 'Çözünürlük (maks px)', self._cl_res, 50, 800,
                         is_int=True)

        self._cl_size_lbl = ttk.Label(tab, text='', style='Panel.TLabel',
                                       foreground=GREEN)
        self._cl_size_lbl.pack(anchor='w', pady=(6, 0))

        info = ('Çıktı: Her renk için ayrı STL\n'
                'BambuStudio\'ya hepsini birlikte sürükle,\n'
                '"Tek obje" seç, her parçaya renk ata.')
        ttk.Label(tab, text=info, style='Panel.TLabel', foreground=YELLOW,
                  justify='left', wraplength=260).pack(anchor='w', pady=(8, 0))

    def _on_preset(self, _=None):
        n = PRESET_COLORS.get(self._color_preset.get(), 4)
        self._n_colors.set(n)
        self._schedule_preview()

    def _build_stencil_tab(self):
        outer = ttk.Frame(self._notebook, style='Panel.TFrame')
        self._notebook.add(outer, text=TAB_NAMES[2])
        tab = self._scrollable_tab(outer)

        ttk.Label(tab, text='Eşik (Threshold)', style='H2.TLabel').pack(anchor='w', pady=(0, 4))

        self._st_ignore_alpha = tk.BooleanVar(value=True)
        ttk.Checkbutton(tab, text='Şeffaf Arka Planı Yoksay',
                        variable=self._st_ignore_alpha,
                        command=self._schedule_preview,
                        style='TCheckbutton').pack(anchor='w', pady=(0, 4))

        self._st_threshold = tk.IntVar(value=128)
        self._slider_row(tab, 'Eşik Değeri (0-255)', self._st_threshold,
                         0, 255, is_int=True)

        self._st_blur = tk.DoubleVar(value=0.0)
        self._slider_row(tab, 'Kenar Yumuşatma (blur px)', self._st_blur,
                         0.0, 10.0, 0.5)

        self._st_invert = tk.BooleanVar(value=False)
        ttk.Checkbutton(tab, text='Ters Çevir (Beyaz = Katı, Siyah = Boşluk)',
                        variable=self._st_invert,
                        command=self._schedule_preview,
                        style='TCheckbutton').pack(anchor='w', pady=(0, 4))

        sep = ttk.Separator(tab, orient='horizontal')
        sep.pack(fill='x', pady=8)
        ttk.Label(tab, text='Yükseklik & Boyutlar', style='H2.TLabel').pack(anchor='w', pady=(0, 4))

        self._st_height = tk.DoubleVar(value=3.0)
        self._st_scale = tk.DoubleVar(value=0.5)
        self._st_res = tk.IntVar(value=300)
        self._slider_row(tab, 'Katman Yüksekliği (mm)', self._st_height, 0.5, 20, 0.5)
        self._slider_row(tab, 'Ölçek (mm/piksel)', self._st_scale, 0.1, 2.0, 0.1)
        self._slider_row(tab, 'Çözünürlük (maks px)', self._st_res, 50, 1000, is_int=True)

        sep2 = ttk.Separator(tab, orient='horizontal')
        sep2.pack(fill='x', pady=8)
        ttk.Label(tab, text='Taban Plaka', style='H2.TLabel').pack(anchor='w', pady=(0, 4))

        self._st_base_on = tk.BooleanVar(value=False)
        self._st_base_h = tk.DoubleVar(value=1.0)

        base_chk = ttk.Checkbutton(tab, text='Taban Ekle (sadece siyah basılınca önerilir)',
                                    variable=self._st_base_on,
                                    command=self._on_stencil_base_toggle,
                                    style='TCheckbutton')
        base_chk.pack(anchor='w')

        self._st_base_slider_frame = ttk.Frame(tab, style='Panel.TFrame')
        self._st_base_slider_frame.pack(fill='x')
        self._slider_row(self._st_base_slider_frame, 'Taban Kalınlık (mm)',
                         self._st_base_h, 0.2, 5, 0.2)
        self._st_base_slider_frame.pack_forget()  # hidden until checkbox ticked

        self._st_size_lbl = ttk.Label(tab, text='', style='Panel.TLabel',
                                       foreground=GREEN)
        self._st_size_lbl.pack(anchor='w', pady=(10, 0))

        info = ('Çıktı: Tek STL dosyası\n'
                'Eşiğin altındaki pikseller katı bölge,\n'
                'üstündekiler boşluk olur.')
        ttk.Label(tab, text=info, style='Panel.TLabel', foreground=YELLOW,
                  justify='left', wraplength=300).pack(anchor='w', pady=(8, 0))

        for v in (self._st_scale, self._st_res):
            v.trace_add('write', lambda *_: self._update_st_size())

    def _on_stencil_base_toggle(self):
        if self._st_base_on.get():
            self._st_base_slider_frame.pack(fill='x')
        else:
            self._st_base_slider_frame.pack_forget()
        self._schedule_preview()

    def _update_st_size(self):
        if self.orig_img:
            w, h = self.orig_img.size
            res = self._st_res.get()
            sc = self._st_scale.get()
            ratio = min(1.0, res / max(w, h))
            self._st_size_lbl.config(
                text=f'Baskı boyutu: {w*ratio*sc:.0f} × {h*ratio*sc:.0f} mm')

    # ── STL Yüzey sekmesi ─────────────────────────────────────────────────────

    def _build_stlface_tab(self):
        outer = ttk.Frame(self._notebook, style='Panel.TFrame')
        self._notebook.add(outer, text=TAB_NAMES[3])
        tab = self._scrollable_tab(outer)

        # ── Hedef STL ──────────────────────────────────────────────────────
        ttk.Label(tab, text='1. Hedef STL', style='H2.TLabel').pack(anchor='w', pady=(0, 4))
        stl_row = ttk.Frame(tab, style='Panel.TFrame')
        stl_row.pack(fill='x', pady=(0, 2))
        ttk.Button(stl_row, text='STL Yükle', command=self._load_target_stl).pack(side='left')
        self._sf_stl_lbl = ttk.Label(stl_row, text='Seçilmedi',
                                      style='Panel.TLabel', foreground=YELLOW)
        self._sf_stl_lbl.pack(side='left', padx=8)

        self._sf_dim_lbl = ttk.Label(tab, text='', style='Panel.TLabel', foreground=GREEN)
        self._sf_dim_lbl.pack(anchor='w', pady=(0, 4))

        # Face selection
        face_row = ttk.Frame(tab, style='Panel.TFrame')
        face_row.pack(fill='x', pady=(0, 2))
        ttk.Label(face_row, text='Yüzey:', style='Panel.TLabel').pack(side='left')
        self._sf_face = tk.StringVar(value='bottom')
        self._sf_face_cb = ttk.Combobox(face_row, textvariable=self._sf_face,
                                         values=sl.FACE_LABELS, state='readonly', width=20)
        self._sf_face_cb.pack(side='left', padx=6)
        self._sf_face_cb.bind('<<ComboboxSelected>>', lambda e: self._on_sf_face_change())
        self._sf_face_lbl = ttk.Label(face_row, text='', style='Panel.TLabel',
                                       foreground=GREEN)
        self._sf_face_lbl.pack(side='left', padx=4)

        # Model rotation
        ttk.Label(tab, text='Model Döndürme', style='H2.TLabel').pack(anchor='w', pady=(6, 2))
        self._sf_stl_rot_x = tk.DoubleVar(value=0.0)
        self._sf_stl_rot_y = tk.DoubleVar(value=0.0)
        self._sf_stl_rot_z = tk.DoubleVar(value=0.0)
        self._slider_row(tab, 'X Ekseni (°)', self._sf_stl_rot_x, -180.0, 180.0, 1.0)
        self._slider_row(tab, 'Y Ekseni (°)', self._sf_stl_rot_y, -180.0, 180.0, 1.0)
        self._slider_row(tab, 'Z Ekseni (°)', self._sf_stl_rot_z, -180.0, 180.0, 1.0)
        for _rv in (self._sf_stl_rot_x, self._sf_stl_rot_y, self._sf_stl_rot_z):
            _rv.trace_add('write', lambda *_: self._on_stl_rotation_change())

        sep = ttk.Separator(tab, orient='horizontal')
        sep.pack(fill='x', pady=6)

        # ── Görsel Modu ────────────────────────────────────────────────────
        ttk.Label(tab, text='2. Görsel Modu', style='H2.TLabel').pack(anchor='w', pady=(0, 4))
        self._sf_ignore_alpha = tk.BooleanVar(value=True)
        ttk.Checkbutton(tab, text='Şeffaf Arka Planı Yoksay',
                        variable=self._sf_ignore_alpha,
                        command=self._schedule_preview,
                        style='TCheckbutton').pack(anchor='w', pady=(0, 6))
        self._sf_mode = tk.StringVar(value='stencil')
        mode_row = ttk.Frame(tab, style='Panel.TFrame')
        mode_row.pack(fill='x', pady=(0, 4))
        for txt, val in [('Stencil (B&W)', 'stencil'), ('Renk Katmanları', 'color')]:
            ttk.Radiobutton(mode_row, text=txt, variable=self._sf_mode, value=val,
                            style='TCheckbutton',
                            command=self._on_sf_mode_change).pack(side='left', padx=(0, 10))

        self._sf_stencil_frame = ttk.Frame(tab, style='Panel.TFrame')
        self._sf_stencil_frame.pack(fill='x')
        self._sf_threshold = tk.IntVar(value=128)
        self._sf_blur      = tk.DoubleVar(value=0.0)
        self._sf_invert    = tk.BooleanVar(value=False)
        self._slider_row(self._sf_stencil_frame, 'Eşik (0-255)',
                         self._sf_threshold, 0, 255, is_int=True)
        self._slider_row(self._sf_stencil_frame, 'Kenar Yumuşatma (blur px)',
                         self._sf_blur, 0.0, 10.0, 0.5)
        ttk.Checkbutton(self._sf_stencil_frame,
                         text='Ters Çevir (Beyaz = Katı)',
                         variable=self._sf_invert,
                         command=self._schedule_preview,
                         style='TCheckbutton').pack(anchor='w')

        self._sf_color_frame = ttk.Frame(tab, style='Panel.TFrame')
        self._sf_n_colors = tk.IntVar(value=4)
        self._slider_row(self._sf_color_frame, 'Renk Sayısı',
                         self._sf_n_colors, 2, 32, is_int=True)
        self._sf_layer_h = tk.DoubleVar(value=0.4)
        self._slider_row(self._sf_color_frame, 'Renk Katman Adımı (mm)',
                         self._sf_layer_h, 0.2, 3.0, 0.2)

        sep2 = ttk.Separator(tab, orient='horizontal')
        sep2.pack(fill='x', pady=6)

        # ── Boyutlar + Konum ───────────────────────────────────────────────
        ttk.Label(tab, text='3. Boyut & Konum', style='H2.TLabel').pack(anchor='w', pady=(0, 4))
        self._sf_thickness = tk.DoubleVar(value=1.0)
        self._sf_margin    = tk.DoubleVar(value=2.0)
        self._sf_res       = tk.IntVar(value=300)
        self._sf_pos_x     = tk.DoubleVar(value=50.0)
        self._sf_pos_y     = tk.DoubleVar(value=50.0)
        self._sf_size_pct  = tk.DoubleVar(value=100.0)
        self._sf_size_x_pct = tk.DoubleVar(value=100.0)
        self._sf_size_y_pct = tk.DoubleVar(value=100.0)
        self._sf_size_advanced = tk.BooleanVar(value=False)

        # Size container — swaps between simple and advanced frames
        _size_cont = ttk.Frame(tab, style='Panel.TFrame')
        _size_cont.pack(fill='x')

        self._sf_size_simple_frame = ttk.Frame(_size_cont, style='Panel.TFrame')
        self._sf_size_simple_frame.pack(fill='x')
        self._slider_row(self._sf_size_simple_frame, 'Boyut (%)',
                         self._sf_size_pct, 10.0, 300.0, 1.0)

        self._sf_size_adv_frame = ttk.Frame(_size_cont, style='Panel.TFrame')
        self._slider_row(self._sf_size_adv_frame, 'Genişlik (%)',
                         self._sf_size_x_pct, 10.0, 300.0, 1.0)
        self._slider_row(self._sf_size_adv_frame, 'Yükseklik (%)',
                         self._sf_size_y_pct, 10.0, 300.0, 1.0)

        ttk.Checkbutton(tab, text='Gelişmiş boyutlandırma (X ve Y ayrı)',
                        variable=self._sf_size_advanced,
                        command=self._on_sf_size_toggle,
                        style='TCheckbutton').pack(anchor='w', pady=(0, 6))

        self._sf_rotation  = tk.DoubleVar(value=0.0)

        self._slider_row(tab, 'Döndürme (°)',           self._sf_rotation,  0.0, 360.0, 1.0)
        self._slider_row(tab, 'Kalınlık (mm)',          self._sf_thickness, 0.2, 5.0, 0.2)
        self._slider_row(tab, 'Kenar Boşluğu (mm)',     self._sf_margin,    0.0, 20.0, 0.5)
        self._slider_row(tab, 'Çözünürlük (maks px)',   self._sf_res,       50, 1000, is_int=True)
        self._slider_row(tab, 'X Konum (% sol→sağ)',    self._sf_pos_x,     0.0, 100.0, 1.0)
        self._slider_row(tab, 'Y Konum (% üst→alt)',    self._sf_pos_y,     0.0, 100.0, 1.0)

        self._sf_info_lbl = ttk.Label(tab, text='', style='Panel.TLabel',
                                       foreground=GREEN, wraplength=340)
        self._sf_info_lbl.pack(anchor='w', pady=(4, 0))

        self._sf_cov_lbl = ttk.Label(tab, text='', style='Panel.TLabel',
                                      foreground=YELLOW, wraplength=340)
        self._sf_cov_lbl.pack(anchor='w')

        ttk.Separator(tab, orient='horizontal').pack(fill='x', pady=8)

        self._sf_merge_btn = ttk.Button(tab, text='3MF Olarak Birleştir',
                                         command=self._generate_stlface_3mf)
        self._sf_merge_btn.pack(fill='x', pady=(0, 4))
        ttk.Label(tab,
                  text='Hedef STL + görsel STL\'yi tek 3MF dosyasına\n'
                       'ayrı objeler olarak yazar. BambuStudio\'da\n'
                       'ikisine farklı filament atayabilirsin.',
                  style='Panel.TLabel', foreground=YELLOW,
                  justify='left', wraplength=320).pack(anchor='w')

        self._on_sf_mode_change()

    def _on_sf_mode_change(self):
        if self._sf_mode.get() == 'stencil':
            self._sf_stencil_frame.pack(fill='x')
            self._sf_color_frame.pack_forget()
        else:
            self._sf_stencil_frame.pack_forget()
            self._sf_color_frame.pack(fill='x')
        self._schedule_preview()

    def _on_sf_size_toggle(self):
        if self._sf_size_advanced.get():
            s = self._sf_size_pct.get()
            self._sf_size_x_pct.set(s)
            self._sf_size_y_pct.set(s)
            self._sf_size_simple_frame.pack_forget()
            self._sf_size_adv_frame.pack(fill='x')
        else:
            import math
            gm = math.sqrt(self._sf_size_x_pct.get() * self._sf_size_y_pct.get())
            self._sf_size_pct.set(round(gm / 5) * 5 or 100)
            self._sf_size_adv_frame.pack_forget()
            self._sf_size_simple_frame.pack(fill='x')
        self._schedule_preview()

    def _get_sf_size_pcts(self) -> tuple[float, float]:
        if self._sf_size_advanced.get():
            return self._sf_size_x_pct.get(), self._sf_size_y_pct.get()
        s = self._sf_size_pct.get()
        return s, s

    def _on_sf_face_change(self):
        self._sf_coverage_cache.clear()   # invalidate on face change
        self._schedule_preview()

    def _load_target_stl(self):
        path = filedialog.askopenfilename(
            title='Hedef STL Seç',
            filetypes=[('STL', '*.stl *.STL'), ('Tümü', '*.*')])
        if not path:
            return
        try:
            verts = sl.load_stl(path)
            bounds = sl.get_bounds(verts)
            self._target_stl_path   = path
            self._target_stl_bounds = bounds
            self._target_stl_verts  = verts
            self._target_stl_verts_display  = verts
            self._target_stl_bounds_display = bounds
            self._sf_coverage_cache.clear()
            sz = bounds['size']
            self._sf_stl_lbl.config(text=os.path.basename(path), foreground=GREEN)
            self._sf_dim_lbl.config(
                text=f'{sz[0]:.1f} × {sz[1]:.1f} × {sz[2]:.1f} mm  '
                     f'({len(verts):,} üçgen)')

            self._rebuild_face_combobox(auto_select=True)
            self._schedule_preview()
        except Exception as e:
            messagebox.showerror('Hata', f'STL yüklenemedi:\n{e}')

    def _get_sf_face_key(self) -> str:
        val = self._sf_face.get()
        if val in sl.FACE_KEYS:
            return val
        # Exact label match
        if val in sl.FACE_LABELS:
            return sl.FACE_KEYS[sl.FACE_LABELS.index(val)]
        # Label + dimensions prefix match (e.g. "Alt (Bottom)  85×54 mm")
        for i, label in enumerate(sl.FACE_LABELS):
            if val.startswith(label):
                return sl.FACE_KEYS[i]
        return 'bottom'

    def _get_sf_coverage(self, face_key: str, grid_w: int, grid_h: int):
        """Return cached coverage mask, or kick off background computation."""
        if self._target_stl_verts_display is None:
            return None
        rx = self._sf_stl_rot_x.get()
        ry = self._sf_stl_rot_y.get()
        rz = self._sf_stl_rot_z.get()
        cache_key = (self._target_stl_path, face_key, grid_w, grid_h, rx, ry, rz)
        if cache_key in self._sf_coverage_cache:
            return self._sf_coverage_cache[cache_key]
        if self._sf_coverage_computing:
            return None   # still working

        self._sf_coverage_computing = True
        self._sf_cov_lbl.config(text='Yüzey analiz ediliyor...')
        verts = self._target_stl_verts_display
        fi    = sl.get_face_info(self._target_stl_bounds_display, face_key)

        def compute():
            try:
                cov = sl.rasterize_coverage(verts, fi, grid_w, grid_h)
                self._sf_coverage_cache[cache_key] = cov
                self.after(0, self._on_coverage_ready)
            except Exception as e:
                self.after(0, lambda: self._sf_cov_lbl.config(
                    text=f'Analiz hatası: {e}'))
            finally:
                self._sf_coverage_computing = False

        threading.Thread(target=compute, daemon=True).start()
        return None

    def _on_coverage_ready(self):
        self._sf_cov_lbl.config(text='Yüzey analizi tamamlandı ✓')
        self._schedule_preview()

    def _update_sf_info(self):
        pass   # merged into _preview_stlface

    # ── STL rotation helpers ──────────────────────────────────────────────────

    def _on_stl_rotation_change(self):
        self._sf_coverage_cache.clear()
        self._update_stl_display_verts()

    def _update_stl_display_verts(self):
        if self._target_stl_verts is None:
            return
        rx = np.radians(self._sf_stl_rot_x.get())
        ry = np.radians(self._sf_stl_rot_y.get())
        rz = np.radians(self._sf_stl_rot_z.get())
        if rx == 0 and ry == 0 and rz == 0:
            self._target_stl_verts_display  = self._target_stl_verts
            self._target_stl_bounds_display = self._target_stl_bounds
        else:
            cx, sx_ = np.cos(rx), np.sin(rx)
            cy, sy  = np.cos(ry), np.sin(ry)
            cz, sz  = np.cos(rz), np.sin(rz)
            Rx = np.array([[1,0,0],[0,cx,-sx_],[0,sx_,cx]], dtype=np.float32)
            Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]], dtype=np.float32)
            Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]], dtype=np.float32)
            R = Rz @ Ry @ Rx
            flat = self._target_stl_verts.reshape(-1, 3)
            rotated = (flat @ R.T).reshape(self._target_stl_verts.shape)
            self._target_stl_verts_display  = rotated
            self._target_stl_bounds_display = sl.get_bounds(rotated)
        self._rebuild_face_combobox(auto_select=False)
        self._schedule_preview()

    def _rebuild_face_combobox(self, auto_select: bool = False):
        if self._target_stl_bounds_display is None:
            return
        face_labels = []
        best_label = sl.FACE_LABELS[0]
        best_area = -1.0
        for key, label in zip(sl.FACE_KEYS, sl.FACE_LABELS):
            fi = sl.get_face_info(self._target_stl_bounds_display, key)
            w, h = fi['face_w'], fi['face_h']
            face_labels.append(f'{label}  {w:.0f}×{h:.0f} mm')
            if w * h > best_area:
                best_area = w * h
                best_label = face_labels[-1]
        self._sf_face_labels_with_dims = face_labels
        self._sf_face_cb['values'] = face_labels
        if auto_select:
            self._sf_face.set(best_label)
        else:
            cur_key = self._get_sf_face_key()
            idx = sl.FACE_KEYS.index(cur_key) if cur_key in sl.FACE_KEYS else 0
            self._sf_face.set(face_labels[idx])

    # ── Color override helpers ────────────────────────────────────────────────

    def _prepare_img(self, img, ignore_alpha: bool, bg_for_transparent=(255, 255, 255)):
        """Apply transparency compositing. Returns (rgb_img, alpha_mask_or_None).
        alpha_mask is only returned when ignore_alpha=True and image has alpha."""
        if img.mode == 'RGBA' and ignore_alpha:
            alpha_mask = ip.get_alpha_mask(img)
            return ip.apply_transparency(img, bg_for_transparent), alpha_mask
        return ip.apply_transparency(img, bg_for_transparent), None

    @staticmethod
    def _resize_and_apply_alpha(layers, alpha_mask, target_size):
        """Apply (and resize) alpha_mask to layer masks. Static so threads can call it."""
        if alpha_mask is None:
            return layers
        if alpha_mask.shape != (target_size[1], target_size[0]):
            from PIL import Image as PILImage
            a = PILImage.fromarray(alpha_mask.astype(np.uint8) * 255)
            a = a.resize(target_size, PILImage.LANCZOS)
            alpha_mask = np.array(a) > 128
        return [(c, m & alpha_mask) for c, m in layers]

    def _apply_alpha_mask_to_layers(self, layers, alpha_mask, target_size):
        return self._resize_and_apply_alpha(layers, alpha_mask, target_size)

    def _apply_overrides_to_layers(self, layers):
        if not self._color_overrides:
            return layers
        return [(self._color_overrides.get(c, c), m) for c, m in layers]

    def _reconstruct_quantized(self, layers):
        if not layers:
            return Image.new('RGB', (1, 1), (0, 0, 0))
        h, w = layers[0][1].shape
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        for color, mask in layers:
            arr[mask] = color
        return Image.fromarray(arr, 'RGB')

    def _on_palette_click(self, event):
        layers = self._current_layers
        if not layers:
            return
        pw = self._cv_palette.winfo_width() or 1
        n = len(layers)
        sw = pw // n
        idx = min(max(event.x // sw, 0), n - 1)
        orig_color = layers[idx][0]
        init = self._color_overrides.get(orig_color, orig_color)
        from tkinter.colorchooser import askcolor
        result = askcolor(color='#%02x%02x%02x' % init, title='Renk Seç')
        if result[0]:
            r, g, b = (int(x) for x in result[0])
            if (r, g, b) == orig_color:
                self._color_overrides.pop(orig_color, None)
            else:
                self._color_overrides[orig_color] = (r, g, b)
            self._schedule_preview()

    def _on_palette_right_click(self, event):
        layers = self._current_layers
        if not layers:
            return
        pw = self._cv_palette.winfo_width() or 1
        n = len(layers)
        sw = pw // n
        idx = min(max(event.x // sw, 0), n - 1)
        orig_color = layers[idx][0]
        if orig_color in self._color_overrides:
            del self._color_overrides[orig_color]
            self._schedule_preview()

    def _build_bottom(self, parent):
        ttk.Separator(parent, orient='horizontal').pack(fill='x', pady=(0, 8))

        btn_row = ttk.Frame(parent, style='Panel.TFrame')
        btn_row.pack(fill='x', pady=(0, 8))

        self._gen_btn = ttk.Button(btn_row, text='  ▶  STL Üret  ',
                                    style='Accent.TButton',
                                    command=self._generate)
        self._gen_btn.pack(side='left', padx=(0, 14), ipady=4)

        self._status_lbl = ttk.Label(btn_row, text='Görsel seçin ve STL üretin.',
                                      style='Dim.TLabel', wraplength=460)
        self._status_lbl.pack(side='left', fill='x', expand=True)

        self._progress = ttk.Progressbar(parent, orient='horizontal',
                                          mode='determinate', maximum=100)
        self._progress.pack(fill='x')

    # ── Image Loading ─────────────────────────────────────────────────────────

    def _open_image(self):
        path = filedialog.askopenfilename(
            title='Görsel Seç',
            filetypes=[('Görseller', '*.png *.jpg *.jpeg *.bmp *.tiff *.webp'),
                       ('Tümü', '*.*')])
        if not path:
            return
        try:
            self.orig_img = ip.load_image(path)
        except Exception as e:
            messagebox.showerror('Hata', f'Görsel yüklenemedi:\n{e}')
            return

        self._layers_cache = None
        self._color_overrides.clear()
        self._current_layers = None
        self._file_lbl.config(text=os.path.basename(path))
        w, h = self.orig_img.size
        self._size_lbl.config(text=f'{w} × {h} px')
        self._show_original()
        self._schedule_preview()
        self._update_hm_size()

    def _canvas_show(self, canvas, tk_img_ref, badge_text, badge_color=ACCENT):
        """Clear canvas, draw image centered, then overlay a corner badge."""
        cw = canvas.winfo_width() or PREVIEW_SIZE
        ch = canvas.winfo_height() or PREVIEW_SIZE
        canvas.delete('all')
        canvas.create_image(cw // 2, ch // 2, image=tk_img_ref, anchor='center')
        # Badge: rounded pill in top-left corner
        bx, by, bpad = 8, 8, 6
        txt_w = len(badge_text) * 7 + bpad * 2
        canvas.create_rectangle(bx, by, bx + txt_w, by + 18,
                                fill=BG, outline=badge_color, width=1)
        canvas.create_text(bx + bpad, by + 9, text=badge_text,
                           fill=badge_color, font=('Segoe UI', 8, 'bold'), anchor='w')

    def _show_original(self):
        preview = ip.resize_for_preview(ip.apply_transparency(self.orig_img), PREVIEW_SIZE)
        self._tk_orig = pil_to_tk(preview)
        tab = self._notebook.index('current')
        if tab == 3:
            badge = 'STL Yüzey'
        elif tab == 4:
            badge = 'İnlay STL'
        else:
            badge = 'Orijinal'
        self._canvas_show(self._cv_orig, self._tk_orig, badge, ACCENT)

    # ── Preview ───────────────────────────────────────────────────────────────

    def _schedule_preview(self, *_):
        if self._after_id:
            self.after_cancel(self._after_id)
        self._after_id = self.after(300, self._update_preview)

    def _update_preview(self):
        tab = self._notebook.index('current')
        if tab == 3:
            self._preview_stlface()
            return
        if tab == 4:
            self._preview_inlay()
            return
        if self.orig_img is None:
            return
        self._show_original()   # restore left canvas when coming back from STL tab
        if tab == 0:
            self._preview_heightmap()
        elif tab == 1:
            self._preview_colors()
        elif tab == 2:
            self._preview_stencil()

    def _preview_heightmap(self):
        bg = (0, 0, 0) if self._hm_ignore_alpha.get() else (255, 255, 255)
        stl_img = ip.resize_for_stl(ip.apply_transparency(self.orig_img, bg), self._hm_res.get())
        hm = ip.to_heightmap(stl_img, self._hm_mode.get(), self._hm_invert.get())
        prev = heightmap_preview(hm)
        prev = ip.resize_for_preview(prev, PREVIEW_SIZE)
        self._tk_proc = pil_to_tk(prev)
        self._canvas_show(self._cv_proc, self._tk_proc, 'Yükseklik Haritası', PURPLE)
        self._cv_palette.delete('all')
        self._update_hm_size()

    def _preview_colors(self):
        n = self._n_colors.get()
        ignore = self._cl_ignore_alpha.get()
        base_img, alpha_mask = self._prepare_img(self.orig_img, ignore)
        stl_img = ip.resize_for_stl(base_img, self._cl_res.get())
        key = (id(self.orig_img), n, ignore)
        if key != self._layers_img_key:
            self._layers_cache = ip.get_color_layers(stl_img, n)
            self._layers_img_key = key

        layers = self._layers_cache
        layers = self._apply_alpha_mask_to_layers(layers, alpha_mask, stl_img.size)
        self._current_layers = layers
        ov_layers = self._apply_overrides_to_layers(layers)
        quantized = self._reconstruct_quantized(ov_layers)
        prev = ip.resize_for_preview(quantized, PREVIEW_SIZE)
        self._tk_proc = pil_to_tk(prev)
        self._canvas_show(self._cv_proc, self._tk_proc, f'Renk Katmanları ({n})', PURPLE)

        pw = self._cv_palette.winfo_width() or PREVIEW_SIZE
        pal_img = make_palette_image(ov_layers, size=(pw, 32))
        self._tk_palette = pil_to_tk(pal_img)
        self._cv_palette.delete('all')
        self._cv_palette.create_image(0, 0, image=self._tk_palette, anchor='nw')

        # Size info
        w, h = stl_img.size
        sc = self._cl_scale.get()
        self._cl_size_lbl.config(text=f'Baskı boyutu: {w*sc:.0f} × {h*sc:.0f} mm')

    def _preview_stencil(self):
        bg = (255, 255, 255)
        stl_img = ip.resize_for_stl(ip.apply_transparency(self.orig_img, bg), self._st_res.get())
        stl_img = ip.apply_blur(stl_img, self._st_blur.get())
        prev = ip.threshold_preview(stl_img, self._st_threshold.get(),
                                     self._st_invert.get())
        prev = ip.resize_for_preview(prev, PREVIEW_SIZE)
        self._tk_proc = pil_to_tk(prev)
        self._canvas_show(self._cv_proc, self._tk_proc, 'Stencil Önizleme', TEAL)
        self._cv_palette.delete('all')
        self._update_st_size()

    def _preview_stlface(self):
        has_stl = (self._target_stl_verts_display is not None
                   and self._target_stl_bounds_display is not None)

        # Left canvas: depth-shaded STL face render (or original image fallback)
        if has_stl:
            face_key = self._get_sf_face_key()
            fi = sl.get_face_info(self._target_stl_bounds_display, face_key)
            self._sf_face_lbl.config(
                text=f'{fi["face_w"]:.0f} × {fi["face_h"]:.0f} mm')
            cw = self._cv_orig.winfo_width() or PREVIEW_SIZE
            ch = self._cv_orig.winfo_height() or PREVIEW_SIZE
            face_render = sl.render_face_view(self._target_stl_verts_display, fi, cw, ch)
            self._tk_orig = pil_to_tk(face_render)
            self._canvas_show(self._cv_orig, self._tk_orig,
                              f'Yüzey: {fi["face_w"]:.0f}×{fi["face_h"]:.0f} mm', ACCENT)
        elif self.orig_img is not None:
            self._show_original()

        if self.orig_img is None:
            return

        mode     = self._sf_mode.get()
        res      = self._sf_res.get()
        rotation = self._sf_rotation.get()
        ignore   = self._sf_ignore_alpha.get()
        _base_img, _alpha_mask = self._prepare_img(self.orig_img, ignore)
        stl_img  = ip.resize_for_stl(_base_img, res)
        # Apply rotation (white fill = holes in stencil mode)
        if rotation % 360 != 0:
            stl_img = stl_img.rotate(-rotation, expand=True,
                                      resample=Image.BICUBIC,
                                      fillcolor=(255, 255, 255))
        w, h = stl_img.size

        # Processed image (what the logo looks like)
        if mode == 'stencil':
            blurred = ip.apply_blur(stl_img, self._sf_blur.get())
            proc = ip.threshold_preview(blurred, self._sf_threshold.get(),
                                         self._sf_invert.get())
            self._current_layers = None
            self._cv_palette.delete('all')
        else:
            n = self._sf_n_colors.get()
            layers = ip.get_color_layers(stl_img, n)
            layers = self._apply_alpha_mask_to_layers(layers, _alpha_mask, stl_img.size)
            self._current_layers = layers
            ov_layers = self._apply_overrides_to_layers(layers)
            proc = self._reconstruct_quantized(ov_layers)
            pw = self._cv_palette.winfo_width() or PREVIEW_SIZE
            self._tk_palette = pil_to_tk(make_palette_image(ov_layers, size=(pw, 32)))
            self._cv_palette.delete('all')
            self._cv_palette.create_image(0, 0, image=self._tk_palette, anchor='nw')

        # Right canvas: face composite (render background + image overlay)
        if has_stl:
            sx_pct, sy_pct = self._get_sf_size_pcts()
            pl = sl.compute_image_placement(fi, w, h,
                                             self._sf_margin.get(),
                                             self._sf_pos_x.get(),
                                             self._sf_pos_y.get(),
                                             sx_pct, sy_pct)

            cov_w = min(200, max(40, int(200 * fi['face_w'] / max(fi['face_w'], fi['face_h']))))
            cov_h = min(200, max(40, int(200 * fi['face_h'] / max(fi['face_w'], fi['face_h']))))
            coverage = self._get_sf_coverage(face_key, cov_w, cov_h)

            cw_p = self._cv_proc.winfo_width() or PREVIEW_SIZE
            ch_p = self._cv_proc.winfo_height() or PREVIEW_SIZE
            composite = sl.make_face_preview(fi, proc, pl, coverage,
                                              stl_verts=self._target_stl_verts_display,
                                              preview_max=min(cw_p, ch_p))
            if pl['scale_x'] == pl['scale_y']:
                scale_info = f'{pl["scale_x"]:.3f} mm/px'
            else:
                scale_info = f'X:{pl["scale_x"]:.3f}  Y:{pl["scale_y"]:.3f} mm/px'
            self._sf_info_lbl.config(
                text=f'Görsel: {pl["img_w_mm"]:.1f}×{pl["img_h_mm"]:.1f} mm  {scale_info}\n'
                     f'Konum: X={pl["x_off"]:.1f}  Y={pl["y_off"]:.1f} mm')
        else:
            composite = ip.resize_for_preview(proc, PREVIEW_SIZE)

        self._tk_proc = pil_to_tk(composite)
        badge_proc = 'Görsel Yerleşimi' if has_stl else 'Önizleme'
        self._canvas_show(self._cv_proc, self._tk_proc, badge_proc, PURPLE)

    # ── Generate ──────────────────────────────────────────────────────────────

    def _generate(self):
        tab = self._notebook.index('current')
        if tab == 4:
            self._generate_inlay()
            return
        if self.orig_img is None:
            messagebox.showwarning('Uyarı', 'Önce bir görsel seçin.')
            return
        if tab == 0:
            self._generate_heightmap()
        elif tab == 1:
            self._generate_colors()
        elif tab == 2:
            self._generate_stencil()
        else:
            self._generate_stlface()

    def _generate_heightmap(self):
        path = filedialog.asksaveasfilename(
            title='STL Kaydet',
            defaultextension='.stl',
            filetypes=[('STL', '*.stl')])
        if not path:
            return

        scale_xy = self._hm_scale.get()
        scale_z = self._hm_height.get()
        base = self._hm_base.get()
        res = self._hm_res.get()
        mode = self._hm_mode.get()
        invert = self._hm_invert.get()

        self._gen_btn.config(state='disabled')
        self._progress['value'] = 0
        self._status('STL üretiliyor...')

        ignore_alpha = self._hm_ignore_alpha.get()
        orig_img = self.orig_img

        def run():
            try:
                bg = (0, 0, 0) if ignore_alpha else (255, 255, 255)
                stl_img = ip.resize_for_stl(ip.apply_transparency(orig_img, bg), res)
                hm = ip.to_heightmap(stl_img, mode, invert)
                n = sg.heightmap_to_stl(
                    hm, path,
                    scale_xy=scale_xy, scale_z=scale_z,
                    base_thickness=base,
                    progress_cb=lambda v: self.after(0, lambda: self._set_progress(v)))
                self.after(0, lambda: self._done(
                    f'Tamam! {n:,} üçgen → {os.path.basename(path)}'))
            except Exception as e:
                self.after(0, lambda: self._error(str(e)))

        threading.Thread(target=run, daemon=True).start()

    def _generate_colors(self):
        out_dir = filedialog.askdirectory(title='Çıktı Klasörü Seç')
        if not out_dir:
            return

        n = self._n_colors.get()
        scale_xy = self._cl_scale.get()
        layer_h = self._cl_layer_h.get()
        base = self._cl_base.get()
        res = self._cl_res.get()

        self._gen_btn.config(state='disabled')
        self._progress['value'] = 0
        self._status('Renk katmanları üretiliyor...')

        color_overrides = dict(self._color_overrides)
        ignore_alpha = self._cl_ignore_alpha.get()
        orig_img = self.orig_img

        alpha_mask_cl = ip.get_alpha_mask(orig_img) if ignore_alpha else None

        def run():
            try:
                stl_img = ip.resize_for_stl(ip.apply_transparency(orig_img), res)
                layers = ip.get_color_layers(stl_img, n)
                layers = App._resize_and_apply_alpha(layers, alpha_mask_cl, stl_img.size)
                layers = [(color_overrides.get(c, c), m) for c, m in layers]
                base_name = 'model'
                paths = sg.color_layers_to_stl(
                    layers, out_dir, base_name,
                    scale_xy=scale_xy, layer_height=layer_h,
                    base_thickness=base,
                    progress_cb=lambda v: self.after(0, lambda: self._set_progress(v)))
                stl_count = len([p for p in paths if p.endswith('.stl')])
                self.after(0, lambda: self._done(
                    f'{stl_count} STL dosyası üretildi → {out_dir}'))
            except Exception as e:
                self.after(0, lambda: self._error(str(e)))

        threading.Thread(target=run, daemon=True).start()

    def _generate_stencil(self):
        path = filedialog.asksaveasfilename(
            title='Stencil STL Kaydet',
            defaultextension='.stl',
            filetypes=[('STL', '*.stl')])
        if not path:
            return

        threshold = self._st_threshold.get()
        invert    = self._st_invert.get()
        blur_r    = self._st_blur.get()
        height    = self._st_height.get()
        scale_xy  = self._st_scale.get()
        res       = self._st_res.get()
        base_h    = self._st_base_h.get() if self._st_base_on.get() else 0.0

        self._gen_btn.config(state='disabled')
        self._progress['value'] = 0
        self._status('Stencil STL üretiliyor...')

        def run():
            try:
                stl_img = ip.resize_for_stl(ip.apply_transparency(self.orig_img, (255, 255, 255)), res)
                stl_img = ip.apply_blur(stl_img, blur_r)
                mask = ip.threshold_mask(stl_img, threshold, invert)
                n = sg.stencil_to_stl(
                    mask, path,
                    scale_xy=scale_xy, height=height,
                    base_thickness=base_h,
                    progress_cb=lambda v: self.after(0, lambda: self._set_progress(v)))
                self.after(0, lambda: self._done(
                    f'Tamam! {n:,} üçgen → {os.path.basename(path)}'))
            except Exception as e:
                self.after(0, lambda: self._error(str(e)))

        threading.Thread(target=run, daemon=True).start()

    def _generate_stlface(self):
        if self.orig_img is None:
            messagebox.showwarning('Uyarı', 'Önce bir görsel seçin.')
            return
        if self._target_stl_bounds_display is None:
            messagebox.showwarning('Uyarı', 'Önce hedef STL dosyasını yükleyin.')
            return

        mode = self._sf_mode.get()
        face_key = self._get_sf_face_key()
        thickness = self._sf_thickness.get()
        margin = self._sf_margin.get()
        res = self._sf_res.get()
        bounds = self._target_stl_bounds_display

        if mode == 'stencil':
            path = filedialog.asksaveasfilename(
                title='Yüzey STL Kaydet', defaultextension='.stl',
                filetypes=[('STL', '*.stl')])
            if not path:
                return
        else:
            path = filedialog.askdirectory(title='Çıktı Klasörü Seç')
            if not path:
                return

        pos_x    = self._sf_pos_x.get()
        pos_y    = self._sf_pos_y.get()
        threshold = self._sf_threshold.get()
        invert    = self._sf_invert.get()
        n_colors  = self._sf_n_colors.get()
        layer_h   = self._sf_layer_h.get()
        rotation  = self._sf_rotation.get()
        blur_r    = self._sf_blur.get()
        orig_img  = self.orig_img
        size_x_pct, size_y_pct = self._get_sf_size_pcts()
        # Grab coverage from cache if ready
        fi_for_cov = sl.get_face_info(bounds, face_key)
        cov_w = min(200, max(40, int(200 * fi_for_cov['face_w'] /
                                      max(fi_for_cov['face_w'], fi_for_cov['face_h']))))
        cov_h = min(200, max(40, int(200 * fi_for_cov['face_h'] /
                                      max(fi_for_cov['face_w'], fi_for_cov['face_h']))))
        rx = self._sf_stl_rot_x.get()
        ry = self._sf_stl_rot_y.get()
        rz = self._sf_stl_rot_z.get()
        cache_key = (self._target_stl_path, face_key, cov_w, cov_h, rx, ry, rz)
        coverage = self._sf_coverage_cache.get(cache_key)
        color_overrides = dict(self._color_overrides)
        ignore_alpha = self._sf_ignore_alpha.get()
        sf_alpha_mask = ip.get_alpha_mask(orig_img) if ignore_alpha else None

        self._gen_btn.config(state='disabled')
        self._progress['value'] = 0
        self._status('Yüzey STL üretiliyor...')

        def run():
            try:
                stl_img = ip.resize_for_stl(ip.apply_transparency(orig_img, (255, 255, 255)), res)
                if rotation % 360 != 0:
                    stl_img = stl_img.rotate(-rotation, expand=True,
                                             resample=Image.BICUBIC,
                                             fillcolor=(255, 255, 255))
                w, h = stl_img.size
                fi = sl.get_face_info(bounds, face_key)
                pl = sl.compute_image_placement(fi, w, h, margin, pos_x, pos_y,
                                                size_x_pct, size_y_pct)

                # Pre-resize image to bake in any size scaling (handles non-uniform too)
                fit = pl['fit_scale']
                new_w = max(1, round(pl['img_w_mm'] / fit))
                new_h = max(1, round(pl['img_h_mm'] / fit))
                if (new_w, new_h) != (w, h):
                    stl_img = stl_img.resize((new_w, new_h), Image.LANCZOS)
                scale_xy = fit   # uniform scale for generator

                if mode == 'stencil':
                    stl_img_proc = ip.apply_blur(stl_img, blur_r)
                    mask = ip.threshold_mask(stl_img_proc, threshold, invert)
                    n = sg.face_stencil_to_stl(
                        mask, path, fi, scale_xy, thickness,
                        pl['x_off'], pl['y_off'],
                        coverage=coverage,
                        progress_cb=lambda v: self.after(0, lambda: self._set_progress(v)))
                    self.after(0, lambda: self._done(
                        f'Tamam! {n:,} üçgen → {os.path.basename(path)}'))
                else:
                    layers = ip.get_color_layers(stl_img, n_colors)
                    layers = self._resize_and_apply_alpha(layers, sf_alpha_mask, stl_img.size)
                    layers = [(color_overrides.get(c, c), m) for c, m in layers]
                    paths = sg.face_color_layers_to_stl(
                        layers, path, 'logo', fi, scale_xy, layer_h,
                        pl['x_off'], pl['y_off'],
                        coverage=coverage,
                        progress_cb=lambda v: self.after(0, lambda: self._set_progress(v)))
                    stl_count = len([p for p in paths if p.endswith('.stl')])
                    self.after(0, lambda: self._done(
                        f'{stl_count} STL üretildi → {path}'))
            except Exception as e:
                self.after(0, lambda: self._error(str(e)))

        threading.Thread(target=run, daemon=True).start()

    def _generate_stlface_3mf(self):
        if self.orig_img is None:
            messagebox.showwarning('Uyarı', 'Önce bir görsel seçin.')
            return
        if self._target_stl_bounds_display is None:
            messagebox.showwarning('Uyarı', 'Önce hedef STL dosyasını yükleyin.')
            return

        path = filedialog.asksaveasfilename(
            title='3MF Kaydet', defaultextension='.3mf',
            filetypes=[('3MF', '*.3mf'), ('Tümü', '*.*')])
        if not path:
            return

        mode      = self._sf_mode.get()
        face_key  = self._get_sf_face_key()
        thickness = self._sf_thickness.get()
        margin    = self._sf_margin.get()
        res       = self._sf_res.get()
        pos_x     = self._sf_pos_x.get()
        pos_y     = self._sf_pos_y.get()
        threshold = self._sf_threshold.get()
        invert    = self._sf_invert.get()
        n_colors  = self._sf_n_colors.get()
        layer_h   = self._sf_layer_h.get()
        rotation  = self._sf_rotation.get()
        blur_r    = self._sf_blur.get()
        orig_img  = self.orig_img
        bounds    = self._target_stl_bounds_display
        target_verts = self._target_stl_verts_display
        size_x_pct, size_y_pct = self._get_sf_size_pcts()
        color_overrides = dict(self._color_overrides)

        fi_for_cov = sl.get_face_info(bounds, face_key)
        cov_w = min(200, max(40, int(200 * fi_for_cov['face_w'] /
                                      max(fi_for_cov['face_w'], fi_for_cov['face_h']))))
        cov_h = min(200, max(40, int(200 * fi_for_cov['face_h'] /
                                      max(fi_for_cov['face_w'], fi_for_cov['face_h']))))
        rx = self._sf_stl_rot_x.get()
        ry = self._sf_stl_rot_y.get()
        rz = self._sf_stl_rot_z.get()
        cache_key = (self._target_stl_path, face_key, cov_w, cov_h, rx, ry, rz)
        coverage = self._sf_coverage_cache.get(cache_key)
        ignore_alpha = self._sf_ignore_alpha.get()
        sf_alpha_mask = ip.get_alpha_mask(orig_img) if ignore_alpha else None

        self._gen_btn.config(state='disabled')
        self._sf_merge_btn.config(state='disabled')
        self._progress['value'] = 0
        self._status('3MF üretiliyor...')

        def run():
            try:
                stl_img = ip.resize_for_stl(ip.apply_transparency(orig_img, (255, 255, 255)), res)
                if rotation % 360 != 0:
                    stl_img = stl_img.rotate(-rotation, expand=True,
                                             resample=Image.BICUBIC,
                                             fillcolor=(255, 255, 255))
                w, h = stl_img.size
                fi = sl.get_face_info(bounds, face_key)
                pl = sl.compute_image_placement(fi, w, h, margin, pos_x, pos_y,
                                                size_x_pct, size_y_pct)

                fit = pl['fit_scale']
                new_w = max(1, round(pl['img_w_mm'] / fit))
                new_h = max(1, round(pl['img_h_mm'] / fit))
                if (new_w, new_h) != (w, h):
                    stl_img = stl_img.resize((new_w, new_h), Image.LANCZOS)
                scale_xy = fit

                self.after(0, lambda: self._set_progress(20))

                # Object 1: target STL (original model)
                # target_verts is (N,3,3) — convert to (N,4,3) with placeholder normals
                n_t = len(target_verts)
                tgt_tris = np.zeros((n_t, 4, 3), dtype=np.float32)
                tgt_tris[:, 1:, :] = target_verts
                objects = [('hedef_model', tgt_tris)]

                self.after(0, lambda: self._set_progress(40))

                # Objects 2+: image geometry
                if mode == 'stencil':
                    stl_img_proc = ip.apply_blur(stl_img, blur_r)
                    mask = ip.threshold_mask(stl_img_proc, threshold, invert)
                    img_tris = sg.face_stencil_to_tris(
                        mask, fi, scale_xy, thickness,
                        pl['x_off'], pl['y_off'], coverage=coverage)
                    objects.append(('gorsel_stencil', img_tris))
                else:
                    layers = ip.get_color_layers(stl_img, n_colors)
                    layers = self._resize_and_apply_alpha(layers, sf_alpha_mask, stl_img.size)
                    layers = [(color_overrides.get(c, c), m) for c, m in layers]
                    layer_tris_list = sg.face_color_layers_to_tris(
                        layers, fi, scale_xy, layer_h,
                        pl['x_off'], pl['y_off'], coverage=coverage)
                    objects.extend(layer_tris_list)

                self.after(0, lambda: self._set_progress(80))
                s3mf.write_3mf(objects, path)
                n_obj = len(objects)
                self.after(0, lambda: self._done(
                    f'{n_obj} obje → {os.path.basename(path)}'))
            except Exception as e:
                self.after(0, lambda: self._error(str(e)))
            finally:
                self.after(0, lambda: self._sf_merge_btn.config(state='normal'))

        threading.Thread(target=run, daemon=True).start()

    # ── İnlay tab ─────────────────────────────────────────────────────────────

    def _build_inlay_tab(self):
        outer = ttk.Frame(self._notebook, style='Panel.TFrame')
        self._notebook.add(outer, text=TAB_NAMES[4])
        tab = self._scrollable_tab(outer)

        ttk.Label(tab, text='1. Hedef STL', style='H2.TLabel').pack(anchor='w', pady=(0, 4))
        stl_row = ttk.Frame(tab, style='Panel.TFrame')
        stl_row.pack(fill='x', pady=(0, 2))
        ttk.Button(stl_row, text='STL Yükle', command=self._load_il_stl).pack(side='left')
        self._il_stl_lbl = ttk.Label(stl_row, text='Seçilmedi',
                                      style='Panel.TLabel', foreground=YELLOW)
        self._il_stl_lbl.pack(side='left', padx=8)

        self._il_dim_lbl = ttk.Label(tab, text='', style='Panel.TLabel', foreground=GREEN)
        self._il_dim_lbl.pack(anchor='w', pady=(0, 4))

        face_row = ttk.Frame(tab, style='Panel.TFrame')
        face_row.pack(fill='x', pady=(0, 2))
        ttk.Label(face_row, text='Yüzey:', style='Panel.TLabel').pack(side='left')
        self._il_face = tk.StringVar(value='bottom')
        self._il_face_cb = ttk.Combobox(face_row, textvariable=self._il_face,
                                         values=sl.FACE_LABELS, state='readonly', width=20)
        self._il_face_cb.pack(side='left', padx=6)
        self._il_face_cb.bind('<<ComboboxSelected>>', lambda e: self._on_il_face_change())
        self._il_face_lbl = ttk.Label(face_row, text='', style='Panel.TLabel',
                                       foreground=GREEN)
        self._il_face_lbl.pack(side='left', padx=4)

        ttk.Label(tab, text='Model Döndürme', style='H2.TLabel').pack(anchor='w', pady=(6, 2))
        self._il_stl_rot_x = tk.DoubleVar(value=0.0)
        self._il_stl_rot_y = tk.DoubleVar(value=0.0)
        self._il_stl_rot_z = tk.DoubleVar(value=0.0)
        self._slider_row(tab, 'X Ekseni (°)', self._il_stl_rot_x, -180.0, 180.0, 1.0)
        self._slider_row(tab, 'Y Ekseni (°)', self._il_stl_rot_y, -180.0, 180.0, 1.0)
        self._slider_row(tab, 'Z Ekseni (°)', self._il_stl_rot_z, -180.0, 180.0, 1.0)
        for _rv in (self._il_stl_rot_x, self._il_stl_rot_y, self._il_stl_rot_z):
            _rv.trace_add('write', lambda *_: self._on_il_rotation_change())

        ttk.Separator(tab, orient='horizontal').pack(fill='x', pady=6)

        ttk.Label(tab, text='2. Görsel Modu', style='H2.TLabel').pack(anchor='w', pady=(0, 4))
        self._il_ignore_alpha = tk.BooleanVar(value=True)
        ttk.Checkbutton(tab, text='Şeffaf Arka Planı Yoksay',
                        variable=self._il_ignore_alpha,
                        command=self._schedule_preview,
                        style='TCheckbutton').pack(anchor='w', pady=(0, 6))
        self._il_mode = tk.StringVar(value='stencil')
        mode_row = ttk.Frame(tab, style='Panel.TFrame')
        mode_row.pack(fill='x', pady=(0, 4))
        for txt, val in [('Stencil (B&W)', 'stencil'), ('Renk Katmanları', 'color')]:
            ttk.Radiobutton(mode_row, text=txt, variable=self._il_mode, value=val,
                            style='TCheckbutton',
                            command=self._on_il_mode_change).pack(side='left', padx=(0, 10))

        self._il_stencil_frame = ttk.Frame(tab, style='Panel.TFrame')
        self._il_stencil_frame.pack(fill='x')
        self._il_threshold = tk.IntVar(value=128)
        self._il_blur      = tk.DoubleVar(value=0.0)
        self._il_invert    = tk.BooleanVar(value=False)
        self._slider_row(self._il_stencil_frame, 'Eşik (0-255)',
                         self._il_threshold, 0, 255, is_int=True)
        self._slider_row(self._il_stencil_frame, 'Kenar Yumuşatma (blur px)',
                         self._il_blur, 0.0, 10.0, 0.5)
        ttk.Checkbutton(self._il_stencil_frame,
                         text='Ters Çevir (Beyaz = Katı)',
                         variable=self._il_invert,
                         command=self._schedule_preview,
                         style='TCheckbutton').pack(anchor='w')

        self._il_color_frame = ttk.Frame(tab, style='Panel.TFrame')
        self._il_n_colors = tk.IntVar(value=4)
        self._slider_row(self._il_color_frame, 'Renk Sayısı',
                         self._il_n_colors, 2, 32, is_int=True)
        self._il_layer_h = tk.DoubleVar(value=0.4)
        self._slider_row(self._il_color_frame, 'Derinlik Adımı / Renk (mm)',
                         self._il_layer_h, 0.2, 3.0, 0.2)

        ttk.Separator(tab, orient='horizontal').pack(fill='x', pady=6)

        ttk.Label(tab, text='3. Boyut & Konum', style='H2.TLabel').pack(anchor='w', pady=(0, 4))
        self._il_depth      = tk.DoubleVar(value=2.0)
        self._il_margin     = tk.DoubleVar(value=2.0)
        self._il_res        = tk.IntVar(value=300)
        self._il_pos_x      = tk.DoubleVar(value=50.0)
        self._il_pos_y      = tk.DoubleVar(value=50.0)
        self._il_size_pct   = tk.DoubleVar(value=80.0)
        self._il_size_x_pct = tk.DoubleVar(value=80.0)
        self._il_size_y_pct = tk.DoubleVar(value=80.0)
        self._il_size_advanced = tk.BooleanVar(value=False)
        self._il_rotation   = tk.DoubleVar(value=0.0)

        _sz_cont = ttk.Frame(tab, style='Panel.TFrame')
        _sz_cont.pack(fill='x')
        self._il_size_simple_frame = ttk.Frame(_sz_cont, style='Panel.TFrame')
        self._il_size_simple_frame.pack(fill='x')
        self._slider_row(self._il_size_simple_frame, 'Boyut (%)',
                         self._il_size_pct, 10.0, 300.0, 1.0)
        self._il_size_adv_frame = ttk.Frame(_sz_cont, style='Panel.TFrame')
        self._slider_row(self._il_size_adv_frame, 'Genişlik (%)',
                         self._il_size_x_pct, 10.0, 300.0, 1.0)
        self._slider_row(self._il_size_adv_frame, 'Yükseklik (%)',
                         self._il_size_y_pct, 10.0, 300.0, 1.0)
        ttk.Checkbutton(tab, text='Gelişmiş boyutlandırma (X ve Y ayrı)',
                        variable=self._il_size_advanced,
                        command=self._on_il_size_toggle,
                        style='TCheckbutton').pack(anchor='w', pady=(0, 6))

        self._slider_row(tab, 'Döndürme (°)',         self._il_rotation, 0.0, 360.0, 1.0)
        self._slider_row(tab, 'Cep Derinliği (mm)',   self._il_depth,    0.2, 10.0,  0.2)
        self._slider_row(tab, 'Kenar Boşluğu (mm)',   self._il_margin,   0.0, 20.0,  0.5)
        self._slider_row(tab, 'Çözünürlük (maks px)', self._il_res,      50,  1000,  is_int=True)
        self._slider_row(tab, 'X Konum (% sol→sağ)',  self._il_pos_x,    0.0, 100.0, 1.0)
        self._slider_row(tab, 'Y Konum (% üst→alt)',  self._il_pos_y,    0.0, 100.0, 1.0)

        self._il_info_lbl = ttk.Label(tab, text='', style='Panel.TLabel',
                                       foreground=GREEN, wraplength=340)
        self._il_info_lbl.pack(anchor='w', pady=(4, 0))

        self._il_cov_lbl = ttk.Label(tab, text='', style='Panel.TLabel',
                                      foreground=YELLOW, wraplength=340)
        self._il_cov_lbl.pack(anchor='w')

        ttk.Separator(tab, orient='horizontal').pack(fill='x', pady=8)

        ttk.Label(tab,
                  text='İnlay: Görsel şeklinde cep oyulur — parça cebe tam oturur.\n'
                       '"İnlay Üret" ile 2 obje içeren 3MF dosyası oluşturulur:\n'
                       '  • oyulmus_taban  → ana parça (cepli)\n'
                       '  • inlay_insert   → cebe giren parça\n'
                       'BambuStudio\'da farklı filament atayabilirsin.\n\n'
                       'Gereksinim: pip install trimesh manifold3d',
                  style='Panel.TLabel', foreground=BTN_BG,
                  justify='left', wraplength=340).pack(anchor='w')

        self._on_il_mode_change()

    def _on_il_mode_change(self):
        if self._il_mode.get() == 'stencil':
            self._il_stencil_frame.pack(fill='x')
            self._il_color_frame.pack_forget()
        else:
            self._il_stencil_frame.pack_forget()
            self._il_color_frame.pack(fill='x')
        self._schedule_preview()

    def _on_il_size_toggle(self):
        if self._il_size_advanced.get():
            s = self._il_size_pct.get()
            self._il_size_x_pct.set(s)
            self._il_size_y_pct.set(s)
            self._il_size_simple_frame.pack_forget()
            self._il_size_adv_frame.pack(fill='x')
        else:
            import math
            gm = math.sqrt(self._il_size_x_pct.get() * self._il_size_y_pct.get())
            self._il_size_pct.set(round(gm / 5) * 5 or 80)
            self._il_size_adv_frame.pack_forget()
            self._il_size_simple_frame.pack(fill='x')
        self._schedule_preview()

    def _get_il_size_pcts(self) -> tuple[float, float]:
        if self._il_size_advanced.get():
            return self._il_size_x_pct.get(), self._il_size_y_pct.get()
        s = self._il_size_pct.get()
        return s, s

    def _on_il_face_change(self):
        self._il_coverage_cache.clear()
        self._schedule_preview()

    def _load_il_stl(self):
        path = filedialog.askopenfilename(
            title='Hedef STL Seç',
            filetypes=[('STL', '*.stl *.STL'), ('Tümü', '*.*')])
        if not path:
            return
        try:
            verts = sl.load_stl(path)
            bounds = sl.get_bounds(verts)
            self._il_target_stl_path   = path
            self._il_target_stl_bounds = bounds
            self._il_target_stl_verts  = verts
            self._il_target_stl_verts_display  = verts
            self._il_target_stl_bounds_display = bounds
            self._il_coverage_cache.clear()
            sz = bounds['size']
            self._il_stl_lbl.config(text=os.path.basename(path), foreground=GREEN)
            self._il_dim_lbl.config(
                text=f'{sz[0]:.1f} × {sz[1]:.1f} × {sz[2]:.1f} mm  '
                     f'({len(verts):,} üçgen)')
            self._rebuild_il_face_combobox(auto_select=True)
            self._schedule_preview()
        except Exception as e:
            messagebox.showerror('Hata', f'STL yüklenemedi:\n{e}')

    def _get_il_face_key(self) -> str:
        val = self._il_face.get()
        if val in sl.FACE_KEYS:
            return val
        if val in sl.FACE_LABELS:
            return sl.FACE_KEYS[sl.FACE_LABELS.index(val)]
        for i, label in enumerate(sl.FACE_LABELS):
            if val.startswith(label):
                return sl.FACE_KEYS[i]
        return 'bottom'

    def _on_il_rotation_change(self):
        self._il_coverage_cache.clear()
        self._update_il_display_verts()

    def _update_il_display_verts(self):
        if self._il_target_stl_verts is None:
            return
        rx = np.radians(self._il_stl_rot_x.get())
        ry = np.radians(self._il_stl_rot_y.get())
        rz = np.radians(self._il_stl_rot_z.get())
        if rx == 0 and ry == 0 and rz == 0:
            self._il_target_stl_verts_display  = self._il_target_stl_verts
            self._il_target_stl_bounds_display = self._il_target_stl_bounds
        else:
            cx, sx_ = np.cos(rx), np.sin(rx)
            cy, sy  = np.cos(ry), np.sin(ry)
            cz, sz  = np.cos(rz), np.sin(rz)
            Rx = np.array([[1,0,0],[0,cx,-sx_],[0,sx_,cx]], dtype=np.float32)
            Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]], dtype=np.float32)
            Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]], dtype=np.float32)
            R = Rz @ Ry @ Rx
            flat = self._il_target_stl_verts.reshape(-1, 3)
            rotated = (flat @ R.T).reshape(self._il_target_stl_verts.shape)
            self._il_target_stl_verts_display  = rotated
            self._il_target_stl_bounds_display = sl.get_bounds(rotated)
        self._rebuild_il_face_combobox(auto_select=False)
        self._schedule_preview()

    def _rebuild_il_face_combobox(self, auto_select: bool = False):
        if self._il_target_stl_bounds_display is None:
            return
        face_labels = []
        best_label = sl.FACE_LABELS[0]
        best_area = -1.0
        for key, label in zip(sl.FACE_KEYS, sl.FACE_LABELS):
            fi = sl.get_face_info(self._il_target_stl_bounds_display, key)
            w, h = fi['face_w'], fi['face_h']
            face_labels.append(f'{label}  {w:.0f}×{h:.0f} mm')
            if w * h > best_area:
                best_area = w * h
                best_label = face_labels[-1]
        self._il_face_labels_with_dims = face_labels
        self._il_face_cb['values'] = face_labels
        if auto_select:
            self._il_face.set(best_label)
        else:
            cur_key = self._get_il_face_key()
            idx = sl.FACE_KEYS.index(cur_key) if cur_key in sl.FACE_KEYS else 0
            self._il_face.set(face_labels[idx])

    def _get_il_coverage(self, face_key: str, grid_w: int, grid_h: int):
        if self._il_target_stl_verts_display is None:
            return None
        rx = self._il_stl_rot_x.get()
        ry = self._il_stl_rot_y.get()
        rz = self._il_stl_rot_z.get()
        cache_key = (self._il_target_stl_path, face_key, grid_w, grid_h, rx, ry, rz)
        if cache_key in self._il_coverage_cache:
            return self._il_coverage_cache[cache_key]
        if self._il_coverage_computing:
            return None

        self._il_coverage_computing = True
        self._il_cov_lbl.config(text='Yüzey analiz ediliyor...')
        verts = self._il_target_stl_verts_display
        fi    = sl.get_face_info(self._il_target_stl_bounds_display, face_key)

        def compute():
            try:
                cov = sl.rasterize_coverage(verts, fi, grid_w, grid_h)
                self._il_coverage_cache[cache_key] = cov
                self.after(0, self._on_il_coverage_ready)
            except Exception as e:
                self.after(0, lambda: self._il_cov_lbl.config(
                    text=f'Analiz hatası: {e}'))
            finally:
                self._il_coverage_computing = False

        threading.Thread(target=compute, daemon=True).start()
        return None

    def _on_il_coverage_ready(self):
        self._il_cov_lbl.config(text='Yüzey analizi tamamlandı ✓')
        self._schedule_preview()

    def _preview_inlay(self):
        has_stl = (self._il_target_stl_verts_display is not None
                   and self._il_target_stl_bounds_display is not None)

        if has_stl:
            face_key = self._get_il_face_key()
            fi = sl.get_face_info(self._il_target_stl_bounds_display, face_key)
            self._il_face_lbl.config(
                text=f'{fi["face_w"]:.0f} × {fi["face_h"]:.0f} mm')
            cw = self._cv_orig.winfo_width() or PREVIEW_SIZE
            ch = self._cv_orig.winfo_height() or PREVIEW_SIZE
            face_render = sl.render_face_view(self._il_target_stl_verts_display, fi, cw, ch)
            self._tk_orig = pil_to_tk(face_render)
            self._canvas_show(self._cv_orig, self._tk_orig,
                              f'Yüzey: {fi["face_w"]:.0f}×{fi["face_h"]:.0f} mm', ACCENT)
        elif self.orig_img is not None:
            self._show_original()

        if self.orig_img is None:
            return

        mode   = self._il_mode.get()
        res    = self._il_res.get()
        rot    = self._il_rotation.get()
        ignore = self._il_ignore_alpha.get()
        _base_img, _alpha_mask = self._prepare_img(self.orig_img, ignore)
        stl_img = ip.resize_for_stl(_base_img, res)
        if rot % 360 != 0:
            stl_img = stl_img.rotate(-rot, expand=True,
                                      resample=Image.BICUBIC,
                                      fillcolor=(255, 255, 255))
        w, h = stl_img.size

        if mode == 'stencil':
            blurred = ip.apply_blur(stl_img, self._il_blur.get())
            proc = ip.threshold_preview(blurred, self._il_threshold.get(),
                                         self._il_invert.get())
            self._current_layers = None
            self._cv_palette.delete('all')
        else:
            n = self._il_n_colors.get()
            layers = ip.get_color_layers(stl_img, n)
            layers = self._apply_alpha_mask_to_layers(layers, _alpha_mask, stl_img.size)
            self._current_layers = layers
            ov_layers = self._apply_overrides_to_layers(layers)
            proc = self._reconstruct_quantized(ov_layers)
            pw = self._cv_palette.winfo_width() or PREVIEW_SIZE
            self._tk_palette = pil_to_tk(make_palette_image(ov_layers, size=(pw, 32)))
            self._cv_palette.delete('all')
            self._cv_palette.create_image(0, 0, image=self._tk_palette, anchor='nw')

        if has_stl:
            sx_pct, sy_pct = self._get_il_size_pcts()
            pl = sl.compute_image_placement(fi, w, h,
                                             self._il_margin.get(),
                                             self._il_pos_x.get(),
                                             self._il_pos_y.get(),
                                             sx_pct, sy_pct)

            cov_w = min(200, max(40, int(200 * fi['face_w'] / max(fi['face_w'], fi['face_h']))))
            cov_h = min(200, max(40, int(200 * fi['face_h'] / max(fi['face_w'], fi['face_h']))))
            coverage = self._get_il_coverage(face_key, cov_w, cov_h)

            cw_p = self._cv_proc.winfo_width() or PREVIEW_SIZE
            ch_p = self._cv_proc.winfo_height() or PREVIEW_SIZE
            composite = sl.make_face_preview(fi, proc, pl, coverage,
                                              stl_verts=self._il_target_stl_verts_display,
                                              preview_max=min(cw_p, ch_p))
            if pl['scale_x'] == pl['scale_y']:
                scale_info = f'{pl["scale_x"]:.3f} mm/px'
            else:
                scale_info = f'X:{pl["scale_x"]:.3f}  Y:{pl["scale_y"]:.3f} mm/px'
            self._il_info_lbl.config(
                text=f'Görsel: {pl["img_w_mm"]:.1f}×{pl["img_h_mm"]:.1f} mm  {scale_info}\n'
                     f'Konum: X={pl["x_off"]:.1f}  Y={pl["y_off"]:.1f} mm')
        else:
            composite = ip.resize_for_preview(proc, PREVIEW_SIZE)

        self._tk_proc = pil_to_tk(composite)
        badge_proc = 'İnlay Yerleşimi' if has_stl else 'Önizleme'
        self._canvas_show(self._cv_proc, self._tk_proc, badge_proc, TEAL)

    def _generate_inlay(self):
        if self.orig_img is None:
            messagebox.showwarning('Uyarı', 'Önce bir görsel seçin.')
            return
        if self._il_target_stl_bounds_display is None:
            messagebox.showwarning('Uyarı', 'Önce hedef STL dosyasını yükleyin.')
            return

        try:
            import manifold3d as _m3d  # noqa
            import trimesh as _tm     # noqa
        except ImportError as _ie:
            messagebox.showerror(
                'Kütüphane Eksik',
                f'İnlay için trimesh ve manifold3d gerekli.\n({_ie})\n\n'
                'Yüklemek için:\n'
                '  pip install trimesh manifold3d\n\n'
                'Sonra programı yeniden başlatın.')
            return

        path = filedialog.asksaveasfilename(
            title='İnlay 3MF Kaydet', defaultextension='.3mf',
            filetypes=[('3MF', '*.3mf'), ('Tümü', '*.*')])
        if not path:
            return

        mode      = self._il_mode.get()
        face_key  = self._get_il_face_key()
        depth     = self._il_depth.get()
        margin    = self._il_margin.get()
        res       = self._il_res.get()
        pos_x     = self._il_pos_x.get()
        pos_y     = self._il_pos_y.get()
        threshold = self._il_threshold.get()
        invert    = self._il_invert.get()
        n_colors  = self._il_n_colors.get()
        layer_h   = self._il_layer_h.get()
        rotation  = self._il_rotation.get()
        blur_r    = self._il_blur.get()
        orig_img  = self.orig_img
        bounds    = self._il_target_stl_bounds_display
        target_verts = self._il_target_stl_verts_display
        size_x_pct, size_y_pct = self._get_il_size_pcts()
        color_overrides = dict(self._color_overrides)

        fi_cov = sl.get_face_info(bounds, face_key)
        cov_w = min(200, max(40, int(200 * fi_cov['face_w'] /
                                      max(fi_cov['face_w'], fi_cov['face_h']))))
        cov_h = min(200, max(40, int(200 * fi_cov['face_h'] /
                                      max(fi_cov['face_w'], fi_cov['face_h']))))
        rx = self._il_stl_rot_x.get()
        ry = self._il_stl_rot_y.get()
        rz = self._il_stl_rot_z.get()
        cache_key = (self._il_target_stl_path, face_key, cov_w, cov_h, rx, ry, rz)
        coverage = self._il_coverage_cache.get(cache_key)
        ignore_alpha = self._il_ignore_alpha.get()
        il_alpha_mask = ip.get_alpha_mask(orig_img) if ignore_alpha else None

        self._gen_btn.config(state='disabled')
        self._progress['value'] = 0
        self._status('İnlay üretiliyor (boolean işlem)...')

        def run():
            try:
                # Prepare image
                stl_img = ip.resize_for_stl(
                    ip.apply_transparency(orig_img, (255, 255, 255)), res)
                if rotation % 360 != 0:
                    stl_img = stl_img.rotate(-rotation, expand=True,
                                             resample=Image.BICUBIC,
                                             fillcolor=(255, 255, 255))
                w, h = stl_img.size
                fi = sl.get_face_info(bounds, face_key)
                pl = sl.compute_image_placement(fi, w, h, margin, pos_x, pos_y,
                                                size_x_pct, size_y_pct)
                fit = pl['fit_scale']
                new_w = max(1, round(pl['img_w_mm'] / fit))
                new_h = max(1, round(pl['img_h_mm'] / fit))
                if (new_w, new_h) != (w, h):
                    stl_img = stl_img.resize((new_w, new_h), Image.LANCZOS)
                scale_xy = fit

                self.after(0, lambda: self._set_progress(10))

                # Generate insert geometry (goes inward)
                if mode == 'stencil':
                    mask = ip.threshold_mask(ip.apply_blur(stl_img, blur_r),
                                             threshold, invert)
                    insert_tris = sg.face_stencil_to_tris_inward(
                        mask, fi, scale_xy, depth,
                        pl['x_off'], pl['y_off'], coverage=coverage)
                    insert_list  = [('inlay_insert', insert_tris)]
                    pocket_tris  = insert_tris  # same shape used for boolean
                else:
                    layers = ip.get_color_layers(stl_img, n_colors)
                    layers = self._resize_and_apply_alpha(layers, il_alpha_mask, stl_img.size)
                    layers = [(color_overrides.get(c, c), m) for c, m in layers]
                    insert_list = sg.face_color_layers_to_tris_inward(
                        layers, fi, scale_xy, layer_h,
                        pl['x_off'], pl['y_off'], coverage=coverage)
                    # Union pocket (non-overlapping solid) for boolean subtraction
                    pocket_tris = sg.face_inlay_pocket_tris(
                        layers, fi, scale_xy, layer_h,
                        pl['x_off'], pl['y_off'], coverage=coverage)

                self.after(0, lambda: self._set_progress(30))

                # Boolean subtraction: carve pocket in target STL using manifold3d
                base_m   = sg.tris_to_manifold(target_verts)
                insert_m = sg.tris_to_manifold(pocket_tris)

                self.after(0, lambda: self._set_progress(45))

                carved_m = base_m - insert_m
                if carved_m.status().name != 'NoError' or carved_m.is_empty():
                    raise RuntimeError(
                        f'Boolean başarısız ({carved_m.status().name}).\n'
                        'Olası nedenler:\n'
                        '  • Hedef STL non-manifold (kapalı katı değil)\n'
                        '  • İnlay alanı STL sınırları dışına taşıyor\n'
                        'Çözüm: STL\'yi Meshmixer → Analysis → Inspector ile onarın.')

                self.after(0, lambda: self._set_progress(80))

                carved_tris = sg.manifold_to_tris(carved_m)
                objects = [('oyulmus_taban', carved_tris)] + insert_list
                s3mf.write_3mf(objects, path)

                self.after(0, lambda: self._done(
                    f'İnlay hazır! {len(objects)} obje → {os.path.basename(path)}'))

            except Exception as e:
                self.after(0, lambda: self._error(str(e)))

        threading.Thread(target=run, daemon=True).start()

    # ── Status helpers ────────────────────────────────────────────────────────

    def _status(self, msg):
        self._status_lbl.config(text=msg, foreground=FG)

    def _set_progress(self, v):
        self._progress['value'] = v

    def _done(self, msg):
        self._status_lbl.config(text=msg, foreground=GREEN)
        self._progress['value'] = 100
        self._gen_btn.config(state='normal')

    def _error(self, msg):
        self._status_lbl.config(text=f'Hata: {msg}', foreground=RED)
        self._progress['value'] = 0
        self._gen_btn.config(state='normal')
        messagebox.showerror('Hata', msg)


# ── Entry ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    app = App()
    app.geometry('1050x720')
    app.mainloop()
