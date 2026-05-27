import numpy as np
import struct
import os

from image_processor import color_file_name


# ── Binary STL writer ────────────────────────────────────────────────────────

def _write_stl(triangles: np.ndarray, path: str):
    """Write (N,4,3) float32 array as binary STL. [normal, v0, v1, v2]"""
    n = len(triangles)
    dtype = np.dtype([
        ('normal', '<f4', (3,)),
        ('v0',     '<f4', (3,)),
        ('v1',     '<f4', (3,)),
        ('v2',     '<f4', (3,)),
        ('attr',   '<u2'),
    ])
    rec = np.zeros(n, dtype=dtype)
    t = triangles.astype(np.float32)
    # Round vertices to 4 decimal places to eliminate float drift that causes
    # non-manifold edges when adjacent triangles share a geometrically identical
    # vertex but with slightly different floating-point representations.
    t[:, 1:, :] = np.round(t[:, 1:, :], 4)
    rec['normal'] = t[:, 0]
    rec['v0']     = t[:, 1]
    rec['v1']     = t[:, 2]
    rec['v2']     = t[:, 3]
    with open(path, 'wb') as f:
        f.write(b'\x00' * 80)
        f.write(struct.pack('<I', n))
        f.write(rec.tobytes())


# ── Vectorized helpers ───────────────────────────────────────────────────────

def _normals(v0, v1, v2):
    a = v1 - v0
    b = v2 - v0
    n = np.cross(a, b)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    length = np.where(length == 0, 1.0, length)
    return n / length


def _quads(v00, v10, v01, v11):
    """Two triangles per quad. Winding: (v00,v10,v01) and (v10,v11,v01)."""
    n1 = _normals(v00, v10, v01)
    n2 = _normals(v10, v11, v01)
    t1 = np.stack([n1, v00, v10, v01], axis=1)
    t2 = np.stack([n2, v10, v11, v01], axis=1)
    return np.concatenate([t1, t2], axis=0)


# ── Heightmap → STL ──────────────────────────────────────────────────────────

def heightmap_to_stl(heightmap: np.ndarray, output_path: str,
                     scale_xy: float = 1.0, scale_z: float = 10.0,
                     base_thickness: float = 1.0, progress_cb=None) -> int:
    H, W = heightmap.shape
    sx = scale_xy
    z = heightmap.astype(np.float32) * scale_z + base_thickness

    i = np.arange(H - 1)
    j = np.arange(W - 1)
    ii, jj = np.meshgrid(i, j, indexing='ij')
    ii = ii.ravel()
    jj = jj.ravel()
    parts = []

    # Top surface — normal roughly +Z
    v00 = np.stack([jj * sx,       ii * sx,       z[ii,   jj  ]], axis=1)
    v10 = np.stack([(jj+1) * sx,   ii * sx,       z[ii,   jj+1]], axis=1)
    v01 = np.stack([jj * sx,       (ii+1) * sx,   z[ii+1, jj  ]], axis=1)
    v11 = np.stack([(jj+1) * sx,   (ii+1) * sx,   z[ii+1, jj+1]], axis=1)
    parts.append(_quads(v00, v10, v01, v11))
    if progress_cb: progress_cb(20)

    # Bottom face — normal -Z (swap v10↔v01)
    b00 = np.stack([jj * sx,       ii * sx,       np.zeros(len(ii))], axis=1)
    b10 = np.stack([jj * sx,       (ii+1) * sx,   np.zeros(len(ii))], axis=1)  # swapped
    b01 = np.stack([(jj+1) * sx,   ii * sx,       np.zeros(len(ii))], axis=1)  # swapped
    b11 = np.stack([(jj+1) * sx,   (ii+1) * sx,   np.zeros(len(ii))], axis=1)
    parts.append(_quads(b00, b10, b01, b11))
    if progress_cb: progress_cb(40)

    # Front wall (row=0, normal -Y): swap x order → _quads gives -Y
    jj_ = np.arange(W - 1)
    fw00 = np.stack([(jj_+1)*sx, np.zeros(W-1), np.zeros(W-1)    ], axis=1)
    fw10 = np.stack([jj_*sx,     np.zeros(W-1), np.zeros(W-1)    ], axis=1)
    fw01 = np.stack([(jj_+1)*sx, np.zeros(W-1), z[0, jj_+1]     ], axis=1)
    fw11 = np.stack([jj_*sx,     np.zeros(W-1), z[0, jj_]       ], axis=1)
    parts.append(_quads(fw00, fw10, fw01, fw11))

    # Back wall (row=H-1, normal +Y): standard x order → +Y
    yb = (H-1) * sx
    bw00 = np.stack([jj_*sx,     np.full(W-1, yb), np.zeros(W-1)    ], axis=1)
    bw10 = np.stack([(jj_+1)*sx, np.full(W-1, yb), np.zeros(W-1)    ], axis=1)
    bw01 = np.stack([jj_*sx,     np.full(W-1, yb), z[H-1, jj_]      ], axis=1)
    bw11 = np.stack([(jj_+1)*sx, np.full(W-1, yb), z[H-1, jj_+1]    ], axis=1)
    parts.append(_quads(bw00, bw10, bw01, bw11))
    if progress_cb: progress_cb(60)

    # Left wall (col=0, normal -X): swap y order → -X
    ii_ = np.arange(H - 1)
    lw00 = np.stack([np.zeros(H-1), (ii_+1)*sx, np.zeros(H-1)    ], axis=1)
    lw10 = np.stack([np.zeros(H-1), ii_*sx,     np.zeros(H-1)    ], axis=1)
    lw01 = np.stack([np.zeros(H-1), (ii_+1)*sx, z[ii_+1, 0]      ], axis=1)
    lw11 = np.stack([np.zeros(H-1), ii_*sx,     z[ii_, 0]        ], axis=1)
    parts.append(_quads(lw00, lw10, lw01, lw11))

    # Right wall (col=W-1, normal +X): standard y order → +X
    xr = (W-1) * sx
    rw00 = np.stack([np.full(H-1, xr), ii_*sx,     np.zeros(H-1)    ], axis=1)
    rw10 = np.stack([np.full(H-1, xr), (ii_+1)*sx, np.zeros(H-1)    ], axis=1)
    rw01 = np.stack([np.full(H-1, xr), ii_*sx,     z[ii_, W-1]      ], axis=1)
    rw11 = np.stack([np.full(H-1, xr), (ii_+1)*sx, z[ii_+1, W-1]    ], axis=1)
    parts.append(_quads(rw00, rw10, rw01, rw11))
    if progress_cb: progress_cb(85)

    tris = np.concatenate(parts, axis=0)
    _write_stl(tris, output_path)
    if progress_cb: progress_cb(100)
    return len(tris)


# ── Color mask → solid STL ───────────────────────────────────────────────────

def _mask_to_solid(mask: np.ndarray, z_bot: float, z_top: float, sx: float) -> np.ndarray:
    H, W = mask.shape
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return np.zeros((0, 4, 3), dtype=np.float32)

    parts = []
    x0, x1 = xs * sx, (xs + 1) * sx
    y0, y1 = ys * sx, (ys + 1) * sx
    zt = np.full(len(xs), z_top)
    zb = np.full(len(xs), z_bot)

    # Top face (+Z)
    parts.append(_quads(
        np.stack([x0, y0, zt], 1), np.stack([x1, y0, zt], 1),
        np.stack([x0, y1, zt], 1), np.stack([x1, y1, zt], 1)))

    # Bottom face (-Z, swapped)
    parts.append(_quads(
        np.stack([x0, y0, zb], 1), np.stack([x0, y1, zb], 1),
        np.stack([x1, y0, zb], 1), np.stack([x1, y1, zb], 1)))

    pad = np.zeros((H + 2, W + 2), dtype=bool)
    pad[1:H+1, 1:W+1] = mask

    # Right wall (+X): exposed where neighbor to the right is False
    sel = mask & ~pad[1:H+1, 2:W+2]
    ry, rx = np.where(sel)
    if len(ry):
        px = (rx + 1) * sx
        py0_, py1_ = ry * sx, (ry + 1) * sx
        parts.append(_quads(
            np.stack([px, py0_, np.full(len(ry), z_bot)], 1),
            np.stack([px, py1_, np.full(len(ry), z_bot)], 1),
            np.stack([px, py0_, np.full(len(ry), z_top)], 1),
            np.stack([px, py1_, np.full(len(ry), z_top)], 1)))

    # Left wall (-X): swap y
    sel = mask & ~pad[1:H+1, 0:W]
    ly, lx = np.where(sel)
    if len(ly):
        px = lx * sx
        py0_, py1_ = ly * sx, (ly + 1) * sx
        parts.append(_quads(
            np.stack([px, py1_, np.full(len(ly), z_bot)], 1),
            np.stack([px, py0_, np.full(len(ly), z_bot)], 1),
            np.stack([px, py1_, np.full(len(ly), z_top)], 1),
            np.stack([px, py0_, np.full(len(ly), z_top)], 1)))

    # Back wall (+Y): exposed where neighbor below is False
    sel = mask & ~pad[2:H+2, 1:W+1]
    by, bx = np.where(sel)
    if len(by):
        py = (by + 1) * sx
        px0_, px1_ = bx * sx, (bx + 1) * sx
        parts.append(_quads(
            np.stack([px0_, py, np.full(len(by), z_bot)], 1),
            np.stack([px1_, py, np.full(len(by), z_bot)], 1),
            np.stack([px0_, py, np.full(len(by), z_top)], 1),
            np.stack([px1_, py, np.full(len(by), z_top)], 1)))

    # Front wall (-Y): swap x
    sel = mask & ~pad[0:H, 1:W+1]
    fy, fx = np.where(sel)
    if len(fy):
        py = fy * sx
        px0_, px1_ = fx * sx, (fx + 1) * sx
        parts.append(_quads(
            np.stack([px1_, py, np.full(len(fy), z_bot)], 1),
            np.stack([px0_, py, np.full(len(fy), z_bot)], 1),
            np.stack([px1_, py, np.full(len(fy), z_top)], 1),
            np.stack([px0_, py, np.full(len(fy), z_top)], 1)))

    return np.concatenate(parts, axis=0)


# ── Face-projection transform ────────────────────────────────────────────────

def _transform_to_face(tris: np.ndarray, face_info: dict,
                        x_off: float, y_off: float) -> np.ndarray:
    """
    Map image-space geometry (local X/Y/Z) to world space on a chosen STL face.
    Local Z (0..thickness) maps to face_info['depth_axis'].
    """
    xa = face_info['x_axis']
    ya = face_info['y_axis']
    da = face_info['depth_axis']
    anchor = face_info['anchor']

    # Rotation matrix: local→world  (columns = local basis vectors in world coords)
    R = np.column_stack([xa, ya, da]).astype(np.float32)   # (3,3)

    result = tris.astype(np.float32).copy()

    # Transform vertices
    verts = tris[:, 1:, :].reshape(-1, 3)          # (N*3, 3) local coords
    offset = np.array([x_off, y_off, 0.0], np.float32)
    world  = (verts + offset) @ R.T + anchor        # (N*3, 3) world coords
    result[:, 1:, :] = world.reshape(tris.shape[0], 3, 3)

    # Transform normals (rotation only, no translation)
    n = tris[:, 0, :]                               # (N, 3)
    n_world = n @ R.T
    length = np.linalg.norm(n_world, axis=1, keepdims=True)
    length = np.where(length == 0, 1.0, length)
    result[:, 0, :] = n_world / length

    return result


def _apply_coverage(mask: np.ndarray,
                     coverage: np.ndarray | None,
                     img_shape: tuple,
                     cov_shape: tuple) -> np.ndarray:
    """
    AND image mask with coverage mask (resized to match image pixels).
    Holes in the STL surface → False in combined mask → no geometry there.
    """
    if coverage is None:
        return mask
    from PIL import Image as _Img
    cov_img = _Img.fromarray(coverage.astype(np.uint8) * 255, 'L')
    cov_img = cov_img.resize((img_shape[1], img_shape[0]), _Img.NEAREST)
    cov_resized = np.array(cov_img) > 128
    return mask & cov_resized


def face_stencil_to_stl(mask: np.ndarray, output_path: str,
                          face_info: dict, scale_xy: float,
                          thickness: float, x_off: float, y_off: float,
                          coverage: np.ndarray | None = None,
                          progress_cb=None) -> int:
    """Generate stencil geometry positioned on an STL face, respecting holes."""
    combined = _apply_coverage(mask, coverage,
                                mask.shape,
                                coverage.shape if coverage is not None else mask.shape)
    tris = _mask_to_solid(combined, 0.0, thickness, scale_xy)
    if progress_cb: progress_cb(60)
    tris = _transform_to_face(tris, face_info, x_off, y_off)
    _write_stl(tris, output_path)
    if progress_cb: progress_cb(100)
    return len(tris)


def face_color_layers_to_stl(layers: list, output_dir: str, base_name: str,
                               face_info: dict, scale_xy: float,
                               layer_height: float, x_off: float, y_off: float,
                               coverage: np.ndarray | None = None,
                               progress_cb=None) -> list:
    """Generate per-color STL files positioned on an STL face."""
    os.makedirs(output_dir, exist_ok=True)
    from image_processor import color_file_name
    paths = []
    n = len(layers)

    for idx, (color, mask) in enumerate(layers):
        z_top = (idx + 1) * layer_height
        combined = _apply_coverage(mask, coverage,
                                    mask.shape,
                                    coverage.shape if coverage is not None else mask.shape)
        tris = _mask_to_solid(combined, 0.0, z_top, scale_xy)
        tris = _transform_to_face(tris, face_info, x_off, y_off)
        fname = f"{base_name}_{color_file_name(color, idx + 1)}.stl"
        path = os.path.join(output_dir, fname)
        _write_stl(tris, path)
        paths.append(path)
        if progress_cb:
            progress_cb(int((idx + 1) / n * 100))

    info_path = os.path.join(output_dir, 'README_bambu.txt')
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write("BambuStudio – STL Yüzey Gömme\n")
        f.write("=" * 40 + "\n\n")
        f.write("1. Orijinal kartlık/kılıf STL'ini aç\n")
        f.write("2. Bu klasördeki TÜM STL dosyalarını da sürükle\n")
        f.write("3. 'Assemble' / 'Tek obje olarak birleştir' seç\n")
        f.write("4. Her logo parçasına farklı filament rengi ata\n\n")
        f.write("Renk sırası (altta koyu, üstte açık):\n")
        for idx, (color, _) in enumerate(layers):
            r, g, b = color
            f.write(f"  Slot {idx+1}: RGB({r},{g},{b}) → {color_file_name(color,idx+1)}.stl\n")
    paths.append(info_path)
    return paths


def face_stencil_to_tris(mask: np.ndarray,
                          face_info: dict, scale_xy: float,
                          thickness: float, x_off: float, y_off: float,
                          coverage: np.ndarray | None = None) -> np.ndarray:
    """Like face_stencil_to_stl but returns (N,4,3) tris in memory (no file write)."""
    combined = _apply_coverage(mask, coverage,
                                mask.shape,
                                coverage.shape if coverage is not None else mask.shape)
    tris = _mask_to_solid(combined, 0.0, thickness, scale_xy)
    return _transform_to_face(tris, face_info, x_off, y_off)


def face_color_layers_to_tris(layers: list,
                               face_info: dict, scale_xy: float,
                               layer_height: float, x_off: float, y_off: float,
                               coverage: np.ndarray | None = None) -> list:
    """Like face_color_layers_to_stl but returns list of (name, tris) in memory."""
    from image_processor import color_file_name
    result = []
    for idx, (color, mask) in enumerate(layers):
        z_top = (idx + 1) * layer_height
        combined = _apply_coverage(mask, coverage,
                                    mask.shape,
                                    coverage.shape if coverage is not None else mask.shape)
        tris = _mask_to_solid(combined, 0.0, z_top, scale_xy)
        tris = _transform_to_face(tris, face_info, x_off, y_off)
        result.append((color_file_name(color, idx + 1), tris))
    return result


def _rect_box(W: int, H: int, z_bot: float, z_top: float, sx: float) -> np.ndarray:
    """Solid rectangular box (0,0,z_bot)→(W*sx, H*sx, z_top). 6 faces, 12 triangles."""
    xm, ym = W * sx, H * sx

    def q(v00, v10, v01, v11):
        a = np.array(v00, np.float32).reshape(1, 3)
        b = np.array(v10, np.float32).reshape(1, 3)
        c = np.array(v01, np.float32).reshape(1, 3)
        d = np.array(v11, np.float32).reshape(1, 3)
        return _quads(a, b, c, d)

    return np.concatenate([
        q([0,0,z_top],  [xm,0,z_top],  [0,ym,z_top],  [xm,ym,z_top]),   # top +Z
        q([0,0,z_bot],  [0,ym,z_bot],  [xm,0,z_bot],  [xm,ym,z_bot]),   # bot -Z
        q([xm,0,z_bot], [0,0,z_bot],   [xm,0,z_top],  [0,0,z_top]),     # front -Y
        q([0,ym,z_bot], [xm,ym,z_bot], [0,ym,z_top],  [xm,ym,z_top]),   # back +Y
        q([0,ym,z_bot], [0,0,z_bot],   [0,ym,z_top],  [0,0,z_top]),     # left -X
        q([xm,0,z_bot], [xm,ym,z_bot], [xm,0,z_top],  [xm,ym,z_top]),   # right +X
    ], axis=0)


def stencil_to_stl(mask: np.ndarray, output_path: str,
                   scale_xy: float = 1.0, height: float = 3.0,
                   base_thickness: float = 0.0, progress_cb=None) -> int:
    """
    Flat-height STL from a boolean mask (True = solid region).
    base_thickness > 0 adds a full rectangular plate underneath.
    """
    H, W = mask.shape
    parts = []

    if base_thickness > 0.0:
        parts.append(_rect_box(W, H, 0.0, base_thickness, scale_xy))
        if progress_cb: progress_cb(20)

    z_bot = base_thickness
    z_top = base_thickness + height
    parts.append(_mask_to_solid(mask, z_bot, z_top, scale_xy))

    tris = np.concatenate(parts, axis=0) if parts else np.zeros((0, 4, 3), np.float32)
    _write_stl(tris, output_path)
    if progress_cb: progress_cb(100)
    return len(tris)


# ── Inward geometry (inlay) ──────────────────────────────────────────────────

def _inward_face_info(face_info: dict) -> dict:
    """Return a copy of face_info with depth_axis negated — geometry enters the face."""
    fi = dict(face_info)
    fi['depth_axis'] = -face_info['depth_axis']
    return fi


def face_stencil_to_tris_inward(mask: np.ndarray,
                                  face_info: dict, scale_xy: float,
                                  depth: float, x_off: float, y_off: float,
                                  coverage: np.ndarray | None = None) -> np.ndarray:
    """Generate stencil geometry going INTO the face (inlay insert/pocket shape)."""
    combined = _apply_coverage(mask, coverage,
                                mask.shape,
                                coverage.shape if coverage is not None else mask.shape)
    tris = _mask_to_solid(combined, 0.0, depth, scale_xy)
    return _transform_to_face(tris, _inward_face_info(face_info), x_off, y_off)


def face_color_layers_to_tris_inward(layers: list,
                                      face_info: dict, scale_xy: float,
                                      layer_height: float, x_off: float, y_off: float,
                                      coverage: np.ndarray | None = None) -> list:
    """
    Generate color-layer geometry going INTO the face (stacked slices — no overlap).
    Layer idx occupies z=[idx*lh, (idx+1)*lh] inward — adjacent layers never share walls.
    """
    fi_in = _inward_face_info(face_info)
    result = []
    for idx, (color, mask) in enumerate(layers):
        z_bot = idx * layer_height
        z_top = (idx + 1) * layer_height
        combined = _apply_coverage(mask, coverage,
                                    mask.shape,
                                    coverage.shape if coverage is not None else mask.shape)
        tris = _mask_to_solid(combined, z_bot, z_top, scale_xy)
        tris = _transform_to_face(tris, fi_in, x_off, y_off)
        result.append((color_file_name(color, idx + 1), tris))
    return result


def face_inlay_pocket_tris(layers: list,
                            face_info: dict, scale_xy: float,
                            layer_height: float, x_off: float, y_off: float,
                            coverage: np.ndarray | None = None) -> np.ndarray:
    """
    Single solid covering ALL color layers at full depth (union mask).
    Used only for the boolean subtraction — not exported as a separate insert.
    """
    fi_in = _inward_face_info(face_info)
    total_depth = len(layers) * layer_height
    all_mask = np.zeros(layers[0][1].shape, dtype=bool)
    for _, mask in layers:
        all_mask |= mask
    combined = _apply_coverage(all_mask, coverage,
                                all_mask.shape,
                                coverage.shape if coverage is not None else all_mask.shape)
    tris = _mask_to_solid(combined, 0.0, total_depth, scale_xy)
    return _transform_to_face(tris, fi_in, x_off, y_off)


def tris_to_manifold(tris: np.ndarray):
    """
    Convert (N,4,3) [normal+verts] or (N,3,3) [verts] array to manifold3d.Manifold.
    Uses trimesh for winding/hole repair, then tries increasing tolerances in manifold3d.
    Requires: pip install trimesh manifold3d
    """
    import trimesh
    import manifold3d
    verts_raw = tris[:, 1:, :] if (tris.ndim == 3 and tris.shape[1] == 4) else tris
    all_v = np.round(verts_raw.reshape(-1, 3).astype(np.float64), 4)
    unique_v, inv = np.unique(all_v, axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3)
    # Repair with trimesh
    tm = trimesh.Trimesh(vertices=unique_v, faces=faces, process=True)
    tm.merge_vertices(digits_vertex=4)
    trimesh.repair.fix_winding(tm)
    trimesh.repair.fill_holes(tm)
    tm = tm.process()
    vf = np.ascontiguousarray(tm.vertices, dtype=np.float32)
    fi = np.ascontiguousarray(tm.faces, dtype=np.uint32)
    # Try increasing merge tolerances until manifold3d accepts the mesh
    for tol in (0.0, 1e-4, 1e-3, 0.01, 0.1, 1.0):
        try:
            mesh = manifold3d.Mesh(vert_properties=vf, tri_verts=fi, tolerance=tol)
            m = manifold3d.Manifold(mesh=mesh)
            if m.status().name == 'NoError' and not m.is_empty():
                return m
        except Exception:
            continue
    raise RuntimeError(
        'Mesh manifold haline getirilemedi.\n'
        'STL dosyasını Meshmixer veya netfabb ile onarıp tekrar deneyin.'
    )


def manifold_to_tris(manifold_obj) -> np.ndarray:
    """Convert manifold3d.Manifold to (N,3,3) float32 vertex array."""
    out = manifold_obj.to_mesh()
    verts = np.array(out.vert_properties, dtype=np.float32)
    faces = np.array(out.tri_verts, dtype=np.int64)
    return verts[faces]


def color_layers_to_stl(layers: list, output_dir: str, base_name: str,
                         scale_xy: float = 1.0, layer_height: float = 2.0,
                         base_thickness: float = 1.0, progress_cb=None) -> list:
    os.makedirs(output_dir, exist_ok=True)
    paths = []
    n = len(layers)

    for idx, (color, mask) in enumerate(layers):
        z_top = base_thickness + (idx + 1) * layer_height
        tris = _mask_to_solid(mask, 0.0, z_top, scale_xy)
        fname = f"{base_name}_{color_file_name(color, idx + 1)}.stl"
        path = os.path.join(output_dir, fname)
        _write_stl(tris, path)
        paths.append(path)
        if progress_cb:
            progress_cb(int((idx + 1) / n * 100))

    # Info file for BambuStudio
    info_path = os.path.join(output_dir, 'README_bambu.txt')
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write("BambuStudio / PrusaSlicer Multi-Color Import\n")
        f.write("=" * 45 + "\n\n")
        f.write("1. BambuStudio'yu aç\n")
        f.write("2. Tüm STL dosyalarını sürükle-bırak yap\n")
        f.write("3. 'Combine as one object' sorusuna EVET de\n")
        f.write("4. Her parçaya farklı filament rengi ata\n")
        f.write("5. Filament sırası (altta koyu, üstte açık):\n\n")
        for idx, (color, _) in enumerate(layers):
            r, g, b = color
            f.write(f"   Slot {idx+1}: RGB({r},{g},{b}) — "
                    f"{color_file_name(color, idx+1)}.stl\n")

    paths.append(info_path)
    return paths
