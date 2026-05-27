import struct
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def load_stl(path: str) -> np.ndarray:
    """
    Load binary or ASCII STL. Returns (N, 3, 3) – N triangles × 3 vertices × xyz.
    """
    with open(path, 'rb') as f:
        header = f.read(80)
        n_raw = f.read(4)
        if len(n_raw) < 4:
            raise ValueError('Geçersiz STL dosyası.')
        n_tris = struct.unpack('<I', n_raw)[0]
        expected = 80 + 4 + n_tris * 50
        f.seek(0, 2)
        actual = f.tell()
        is_binary = abs(actual - expected) < 100

    if is_binary:
        return _read_binary(path)
    return _read_ascii(path)


def _read_binary(path: str) -> np.ndarray:
    with open(path, 'rb') as f:
        f.seek(80)
        n = struct.unpack('<I', f.read(4))[0]
        dtype = np.dtype([
            ('normal', '<f4', (3,)),
            ('v0',     '<f4', (3,)),
            ('v1',     '<f4', (3,)),
            ('v2',     '<f4', (3,)),
            ('attr',   '<u2'),
        ])
        data = np.frombuffer(f.read(n * 50), dtype=dtype)
    return np.stack([data['v0'], data['v1'], data['v2']], axis=1)  # (N,3,3)


def _read_ascii(path: str) -> np.ndarray:
    tris, verts = [], []
    with open(path, 'r', errors='replace') as f:
        for line in f:
            line = line.strip()
            if line.startswith('vertex'):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(verts) == 3:
                    tris.append(verts[:])
                    verts.clear()
    return np.array(tris, dtype=np.float32) if tris else np.zeros((0, 3, 3), np.float32)


def get_bounds(vertices: np.ndarray) -> dict:
    """vertices: (N,3,3) or (M,3). Returns bounding box dict."""
    v = vertices.reshape(-1, 3)
    vmin = v.min(axis=0)
    vmax = v.max(axis=0)
    return {
        'min':    vmin.astype(np.float32),
        'max':    vmax.astype(np.float32),
        'size':   (vmax - vmin).astype(np.float32),
        'center': ((vmin + vmax) / 2).astype(np.float32),
    }


FACE_LABELS = ['Alt (Bottom)', 'Üst (Top)',
               'Ön (Front)', 'Arka (Back)',
               'Sol (Left)', 'Sağ (Right)']
FACE_KEYS   = ['bottom', 'top', 'front', 'back', 'left', 'right']


def get_face_info(bounds: dict, face: str) -> dict:
    """
    Returns the local coordinate frame and world-space anchor for the chosen face.
    x_axis/y_axis: face-local 2D axes mapped to world XYZ.
    depth_axis: outward normal direction (thickness grows along this).
    anchor: world position of face corner (min x/y in face-local space).
    face_w, face_h: millimeters.
    """
    lo, hi = bounds['min'], bounds['max']

    frames = {
        'bottom': dict(
            face_w=float(hi[0]-lo[0]), face_h=float(hi[1]-lo[1]),
            anchor=np.array([lo[0], lo[1], lo[2]], np.float32),
            x_axis=np.array([1,0,0], np.float32),
            y_axis=np.array([0,1,0], np.float32),
            depth_axis=np.array([0,0,1], np.float32),   # outward = down when flipped
        ),
        'top': dict(
            face_w=float(hi[0]-lo[0]), face_h=float(hi[1]-lo[1]),
            anchor=np.array([lo[0], lo[1], hi[2]], np.float32),
            x_axis=np.array([1,0,0], np.float32),
            y_axis=np.array([0,1,0], np.float32),
            depth_axis=np.array([0,0,1], np.float32),
        ),
        'front': dict(
            face_w=float(hi[0]-lo[0]), face_h=float(hi[2]-lo[2]),
            anchor=np.array([lo[0], lo[1], lo[2]], np.float32),
            x_axis=np.array([1,0,0], np.float32),
            y_axis=np.array([0,0,1], np.float32),
            depth_axis=np.array([0,-1,0], np.float32),
        ),
        'back': dict(
            face_w=float(hi[0]-lo[0]), face_h=float(hi[2]-lo[2]),
            anchor=np.array([lo[0], hi[1], lo[2]], np.float32),
            x_axis=np.array([1,0,0], np.float32),
            y_axis=np.array([0,0,1], np.float32),
            depth_axis=np.array([0,1,0], np.float32),
        ),
        'left': dict(
            face_w=float(hi[1]-lo[1]), face_h=float(hi[2]-lo[2]),
            anchor=np.array([lo[0], lo[1], lo[2]], np.float32),
            x_axis=np.array([0,1,0], np.float32),
            y_axis=np.array([0,0,1], np.float32),
            depth_axis=np.array([-1,0,0], np.float32),
        ),
        'right': dict(
            face_w=float(hi[1]-lo[1]), face_h=float(hi[2]-lo[2]),
            anchor=np.array([hi[0], lo[1], lo[2]], np.float32),
            x_axis=np.array([0,1,0], np.float32),
            y_axis=np.array([0,0,1], np.float32),
            depth_axis=np.array([1,0,0], np.float32),
        ),
    }
    return frames[face]


def compute_image_placement(face_info: dict, img_w_px: int, img_h_px: int,
                             margin_mm: float,
                             pos_x_pct: float = 50.0,
                             pos_y_pct: float = 50.0,
                             size_x_pct: float = 100.0,
                             size_y_pct: float = 100.0) -> dict:
    """
    Compute placement of the image on the face.
    size_x/y_pct: 100 = max-fit, 200 = 2× fit (may overflow margin), etc.
    Returns: {fit_scale, scale_x, scale_y, scale_xy, x_off, y_off, img_w_mm, img_h_mm, ...}
    """
    avail_w = max(face_info['face_w'] - 2 * margin_mm, 0.1)
    avail_h = max(face_info['face_h'] - 2 * margin_mm, 0.1)
    fit_scale = min(avail_w / img_w_px, avail_h / img_h_px)
    scale_x = fit_scale * size_x_pct / 100.0
    scale_y = fit_scale * size_y_pct / 100.0
    img_w_mm = img_w_px * scale_x
    img_h_mm = img_h_px * scale_y
    room_x = max(avail_w - img_w_mm, 0.0)
    room_y = max(avail_h - img_h_mm, 0.0)
    x_off = margin_mm + room_x * pos_x_pct / 100.0
    y_off = margin_mm + room_y * pos_y_pct / 100.0
    return dict(fit_scale=fit_scale, scale_x=scale_x, scale_y=scale_y,
                scale_xy=scale_x,   # backward compat
                x_off=x_off, y_off=y_off,
                img_w_mm=img_w_mm, img_h_mm=img_h_mm,
                room_x=room_x, room_y=room_y)


# ── Surface rasterization ─────────────────────────────────────────────────────

def rasterize_coverage(stl_verts: np.ndarray, face_info: dict,
                        grid_w: int, grid_h: int) -> np.ndarray:
    """
    Project all STL triangles onto the face plane using PIL polygon fill.
    Returns bool array (grid_h, grid_w): True = solid surface material present.
    Fast: uses PIL's C-level polygon rasterizer.
    """
    xa = face_info['x_axis']
    ya = face_info['y_axis']
    anchor = face_info['anchor']
    fw = face_info['face_w']
    fh = face_info['face_h']

    if fw <= 0 or fh <= 0:
        return np.ones((grid_h, grid_w), dtype=bool)

    # Project all vertices to face-local 2D
    verts_flat = stl_verts.reshape(-1, 3).astype(np.float32)
    rel = verts_flat - anchor
    xl = (rel @ xa).reshape(-1, 3)   # (N, 3)
    yl = (rel @ ya).reshape(-1, 3)

    # Scale to pixel coords
    sx = grid_w / fw
    sy = grid_h / fh

    img = Image.new('L', (grid_w, grid_h), 0)
    draw = ImageDraw.Draw(img)

    for i in range(len(xl)):
        pts = [(float(xl[i, j] * sx), float(yl[i, j] * sy)) for j in range(3)]
        draw.polygon(pts, fill=255)

    # Small dilation to fill single-pixel gaps from numerical noise
    img = img.filter(ImageFilter.MaxFilter(3))
    return np.array(img, dtype=np.uint8) > 128


def render_face_view(stl_verts: np.ndarray, face_info: dict,
                     render_w: int, render_h: int,
                     max_tris: int = 3000) -> Image.Image:
    """
    Depth-shaded orthographic render of STL from the selected face's viewpoint.
    Painter's algorithm: triangles sorted back-to-front, shade by depth.
    Subsamples to max_tris triangles so it stays fast for large models.
    """
    xa = face_info['x_axis']
    ya = face_info['y_axis']
    da = face_info['depth_axis']
    anchor = face_info['anchor']
    fw = face_info['face_w']
    fh = face_info['face_h']

    bg = (28, 30, 42)
    img = Image.new('RGB', (render_w, render_h), bg)

    if fw <= 0 or fh <= 0 or len(stl_verts) == 0:
        return img

    verts = stl_verts
    if len(verts) > max_tris:
        step = max(1, len(verts) // max_tris)
        verts = verts[::step]

    verts_flat = verts.reshape(-1, 3).astype(np.float32)
    rel = verts_flat - anchor
    xl = (rel @ xa).reshape(-1, 3)
    yl = (rel @ ya).reshape(-1, 3)
    dl = (rel @ da).reshape(-1, 3)

    depths = dl.mean(axis=1)
    d_min = float(depths.min())
    d_max = float(depths.max())
    d_range = max(d_max - d_min, 1e-6)

    order = np.argsort(depths)  # ascending = back first

    sx = render_w / fw
    sy = render_h / fh

    draw = ImageDraw.Draw(img)
    for i in order:
        pts = [(float(xl[i, j] * sx), float(yl[i, j] * sy)) for j in range(3)]
        t = float((depths[i] - d_min) / d_range)
        gray = int(60 + 145 * t)
        draw.polygon(pts, fill=(gray, gray + 5, gray + 20))

    return img


def make_face_preview(face_info: dict,
                       processed_img: Image.Image,
                       placement: dict,
                       coverage: np.ndarray | None,
                       stl_verts: np.ndarray | None = None,
                       preview_max: int = 500) -> Image.Image:
    """
    Composite preview: face background + hole mask + image overlay.
    Returns PIL RGB image sized to fit preview_max on longest side.
    """
    fw = face_info['face_w']
    fh = face_info['face_h']

    # Canvas size keeps face aspect ratio
    if fw >= fh:
        pv_w = preview_max
        pv_h = max(1, int(preview_max * fh / fw))
    else:
        pv_h = preview_max
        pv_w = max(1, int(preview_max * fw / fh))

    scale = pv_w / fw   # mm → pixel

    # 1. Face background — depth render if verts available, plain gray otherwise
    if stl_verts is not None and len(stl_verts) > 0:
        canvas = render_face_view(stl_verts, face_info, pv_w, pv_h)
    else:
        canvas = Image.new('RGB', (pv_w, pv_h), (70, 72, 85))

    # 2. Hole overlay: where coverage is False → darker (only when no render)
    if stl_verts is None and coverage is not None and coverage.size > 0:
        cov_scaled = Image.fromarray(coverage.astype(np.uint8) * 200, 'L')
        cov_scaled = cov_scaled.resize((pv_w, pv_h), Image.NEAREST)
        # Pixels where surface exists: lighter; holes: darker
        face_bg   = Image.new('RGB', (pv_w, pv_h), (120, 124, 140))  # solid surface
        hole_bg   = Image.new('RGB', (pv_w, pv_h), (25,  27,  35))   # holes
        canvas.paste(face_bg, mask=cov_scaled)
        # Invert for holes
        hole_mask = Image.fromarray((~coverage).astype(np.uint8) * 200, 'L')
        hole_mask = hole_mask.resize((pv_w, pv_h), Image.NEAREST)
        canvas.paste(hole_bg, mask=hole_mask)

    # 3. Image overlay at computed position
    img_w_px = max(1, int(placement['img_w_mm'] * scale))
    img_h_px = max(1, int(placement['img_h_mm'] * scale))
    x_px     = int(placement['x_off'] * scale)
    y_px     = int(placement['y_off'] * scale)

    x_px = max(0, min(pv_w - img_w_px, x_px))
    y_px = max(0, min(pv_h - img_h_px, y_px))

    img_scaled = processed_img.resize((img_w_px, img_h_px), Image.LANCZOS)
    canvas.paste(img_scaled, (x_px, y_px))

    # 4. Border around image area
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([x_px, y_px, x_px + img_w_px - 1, y_px + img_h_px - 1],
                   outline=(100, 220, 100), width=2)

    # 5. Face border
    draw.rectangle([0, 0, pv_w - 1, pv_h - 1], outline=(180, 180, 200), width=2)

    return canvas
