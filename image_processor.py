import numpy as np
from PIL import Image, ImageFilter


def load_image(path: str) -> Image.Image:
    """Load image. Returns RGBA when transparent so callers can composite per-mode."""
    img = Image.open(path)
    if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
        return img.convert('RGBA')
    return img.convert('RGB')


def apply_transparency(img: Image.Image, bg_color=(255, 255, 255)) -> Image.Image:
    """Composite RGBA onto a solid background colour. No-op for RGB images.
    Use bg_color=(255,255,255) for stencil (transparent→hole),
    bg_color=(0,0,0) for heightmap/color (transparent→base level)."""
    if img.mode != 'RGBA':
        return img
    bg = Image.new('RGBA', img.size, (*bg_color, 255))
    bg.paste(img, mask=img.split()[3])
    return bg.convert('RGB')


def get_alpha_mask(img: Image.Image, target_size=None):
    """Return bool numpy array (True=opaque) or None if image has no alpha."""
    if img.mode != 'RGBA':
        return None
    alpha = img.split()[3]
    if target_size is not None and target_size != img.size:
        alpha = alpha.resize(target_size, Image.LANCZOS)
    return np.array(alpha) > 128


def apply_blur(img: Image.Image, radius: float) -> Image.Image:
    if radius <= 0:
        return img
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def resize_for_preview(img: Image.Image, max_dim: int = 600) -> Image.Image:
    img = img.copy()
    img.thumbnail((max_dim, max_dim), Image.LANCZOS)
    return img


def resize_for_stl(img: Image.Image, max_px: int) -> Image.Image:
    if max_px <= 0:
        return img
    w, h = img.size
    if max(w, h) <= max_px:
        return img
    if w >= h:
        return img.resize((max_px, int(h * max_px / w)), Image.LANCZOS)
    return img.resize((int(w * max_px / h), max_px), Image.LANCZOS)


def to_heightmap(img: Image.Image, mode: str = 'luminance', invert: bool = False) -> np.ndarray:
    if mode == 'luminance':
        arr = np.array(img.convert('L'), dtype=np.float32) / 255.0
    elif mode == 'red':
        arr = np.array(img, dtype=np.float32)[:, :, 0] / 255.0
    elif mode == 'green':
        arr = np.array(img, dtype=np.float32)[:, :, 1] / 255.0
    elif mode == 'blue':
        arr = np.array(img, dtype=np.float32)[:, :, 2] / 255.0
    else:
        arr = np.array(img.convert('L'), dtype=np.float32) / 255.0
    return 1.0 - arr if invert else arr


def quantize_image(img: Image.Image, n_colors: int) -> Image.Image:
    if n_colors == 2:
        gray = img.convert('L')
        bw = gray.point(lambda x: 255 if x >= 128 else 0)
        return bw.convert('RGB')
    quantized = img.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT, dither=0)
    return quantized.convert('RGB')


def get_color_layers(img: Image.Image, n_colors: int) -> list:
    """Returns list of (color_rgb_tuple, bool_mask) sorted dark→bright."""
    quantized_rgb = quantize_image(img, n_colors)
    arr = np.array(quantized_rgb)
    unique_colors = np.unique(arr.reshape(-1, 3), axis=0)

    layers = []
    for color in unique_colors:
        mask = np.all(arr == color, axis=2)
        layers.append((tuple(int(c) for c in color), mask))

    layers.sort(key=lambda x: 0.299 * x[0][0] + 0.587 * x[0][1] + 0.114 * x[0][2])
    return layers


def threshold_mask(img: Image.Image, threshold: int = 128,
                   invert: bool = False) -> np.ndarray:
    """Return boolean mask: True = solid material region."""
    gray = np.array(img.convert('L'), dtype=np.uint8)
    mask = gray < threshold   # dark pixels = solid by default
    return ~mask if invert else mask


def threshold_preview(img: Image.Image, threshold: int = 128,
                      invert: bool = False) -> Image.Image:
    """Pure B&W preview image (no gray tones)."""
    gray = np.array(img.convert('L'), dtype=np.uint8)
    out = np.where(gray < threshold, 0, 255).astype(np.uint8)
    if invert:
        out = 255 - out
    return Image.fromarray(out, 'L').convert('RGB')


def color_file_name(rgb: tuple, index: int) -> str:
    r, g, b = rgb
    if r < 50 and g < 50 and b < 50:
        label = 'black'
    elif r > 200 and g > 200 and b > 200:
        label = 'white'
    elif r > g and r > b:
        label = f'red_{r:02x}{g:02x}{b:02x}'
    elif g > r and g > b:
        label = f'green_{r:02x}{g:02x}{b:02x}'
    elif b > r and b > g:
        label = f'blue_{r:02x}{g:02x}{b:02x}'
    else:
        label = f'color_{r:02x}{g:02x}{b:02x}'
    return f'{index:02d}_{label}'
