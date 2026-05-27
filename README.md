```
██████╗ ███████╗██╗     ██╗███████╗██╗   ██╗ ██████╗ 
██╔══██╗██╔════╝██║     ██║██╔════╝██║   ██║██╔═══██╗
██████╔╝█████╗  ██║     ██║█████╗  ██║   ██║██║   ██║
██╔══██╗██╔══╝  ██║     ██║██╔══╝  ╚██╗ ██╔╝██║   ██║
██║  ██║███████╗███████╗██║███████╗ ╚████╔╝ ╚██████╔╝
╚═╝  ╚═╝╚══════╝╚══════╝╚═╝╚══════╝  ╚═══╝   ╚═════╝ 
```

> **Image → Printable 3D Geometry** — A desktop tool that turns any image into
> STL/3MF files ready for multi-color FDM printing on BambuLab P1S (AMS).

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square)
![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey?style=flat-square)
![Printer](https://img.shields.io/badge/Printer-BambuLab%20P1S-brightgreen?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

---

## What is Relievo?

Relievo converts flat images into printable 3D geometry using five different
techniques — from simple depth maps to boolean-carved inlays. It is built around
**BambuLab's AMS multi-color system**: output files are pre-aligned, multi-part
3MF assemblies that you drop straight into BambuStudio and assign filaments.

No mesh editing experience required. Pick an image, tune a few sliders, click
**STL Üret** or **İnlay Üret**.

---

## Features

- **5 generation modes** in a single tabbed interface
- **Live preview** — left canvas shows the source face / original image;
  right canvas shows the processed result or face composite
- **Color palette editor** — click any color swatch to remap it before export
- **STL surface embedding** — project an image onto any face of an existing STL
- **Boolean inlay** — carve a precise pocket into any STL and get a matching
  insert piece; exported as a single aligned 3MF assembly
- **3MF assembly output** — all parts share one coordinate frame so BambuStudio
  places them as a unit (no manual re-alignment needed)
- **Coverage masking** — detects holes and non-flat areas so geometry is only
  placed where the surface actually exists
- **Model rotation** — rotate the target STL along X/Y/Z before selecting a face

---

## Tabs

### Height — Heightmap
Converts image brightness (or a single RGB channel) to a Z-height surface.
Outputs a single solid STL with a configurable base plate.

| Setting | Description |
|---|---|
| Source | Luminance / Red / Green / Blue channel |
| Invert | Dark pixels become peaks |
| Max Height | Top-to-bottom relief depth (mm) |
| Base Thickness | Flat floor under the relief |
| Scale | mm per pixel |
| Resolution | Max image dimension before processing |

---

### Renkler — Color Layers
Quantizes the image into N colors and produces one STL per color layer,
stacked from dark (bottom) to bright (top).  Import all STLs into BambuStudio,
merge as one object, assign a filament per part.

> Optimized for BambuLab AMS: keep colors ≤ 4 for single-tray printing.

---

### Stencil — B&W Stencil
Threshold-based silhouette. Pixels below the threshold become solid geometry;
above become voids. Optional Gaussian blur softens edges before thresholding.
Optional base plate turns it into a stamp/coin shape.

---

### Yüzey — STL Surface Embed
Load a target STL, pick any of its six bounding faces, and the image is
projected onto that face as raised geometry. Two sub-modes:

- **Stencil** — single raised layer (good for logos, text)
- **Renk Katmanları** — stacked color layers fused to the face

A **3MF Merge** button packages the target STL + all image layers into one
pre-aligned 3MF assembly.

---

### İnlay — Boolean Pocket (Inlay)
The most powerful mode. Uses **manifold3d** boolean subtraction to carve a
precise pocket into the target STL, then generates a matching insert piece.
Both are written to a single 3MF assembly:

```
oyulmus_taban  →  base model with carved pocket
inlay_insert   →  piece that fits exactly into the pocket
```

Print in two filament colors: the pocket piece becomes a flush inlay.

Sub-modes:
- **Stencil** — binary pocket (full-depth uniform cavity)
- **Renk Katmanları** — stepped multi-color pocket (each color at its own depth)

> Requires a manifold (watertight) target STL. If the boolean fails, repair
> your STL with Meshmixer (Analysis → Inspector → Auto Repair) or Bambu's
> built-in repair tool.

---

## Requirements

| Package | Minimum Version |
|---|---|
| Python | 3.10 |
| Pillow | 10.2.0 |
| NumPy | 2.2.0 |
| trimesh | 4.12.0 |
| manifold3d | 3.5.0 |
| scipy | 1.15.0 |

> `trimesh` and `manifold3d` are only needed for the **İnlay** tab.
> The other four tabs work with just Pillow + NumPy.

---

## Installation

```bash
# 1 — Clone
git clone https://github.com/YOUR_USERNAME/relievo.git
cd relievo

# 2 — Install dependencies
pip install -r requirements.txt

# 3 — Run
python main.py
```

On **Windows** you can also double-click `Baslat.bat`.

---

## Project Structure

```
relievo/
├── main.py             # Tkinter GUI — all five tabs and preview logic
├── image_processor.py  # PIL-based image utilities (blur, quantize, threshold)
├── stl_generator.py    # Vectorized STL/geometry generation (NumPy)
├── stl_loader.py       # Binary/ASCII STL reader, face analysis, rasterizer
├── stl_to_3mf.py       # Minimal 3MF writer (ZIP + XML, component assembly)
├── requirements.txt
├── Baslat.bat          # Windows one-click launcher
└── README.md
```

---

## BambuStudio Workflow

### STL Yüzey (Surface Embed)

1. Click **3MF Olarak Birleştir** to export a multi-part 3MF.
2. Open BambuStudio → drag the `.3mf` file in.
3. The base model and image layer(s) arrive pre-aligned as one assembly.
4. Right-click each part → **Change Filament** → assign colors.
5. Slice and print.

### İnlay (Boolean Inlay)

1. Click **İnlay Üret (3MF)**.
2. Open BambuStudio → drag the `.3mf` file in.
3. You will see two parts: `oyulmus_taban` (pocket model) and `inlay_insert`.
4. Assign different filaments to each part.
5. Print — the insert drops flush into the pocket.

---

## Tips

**Resolution vs. Speed**  
Lower the *Çözünürlük* slider for fast previews; raise it before final export.
A 300 px limit is a good balance for most logos.

**Scale (mm/pixel)**  
0.3–0.5 mm/px works well for logos on 50–100 mm faces.
Increase for large flat surfaces; decrease for tiny detail work.

**Color count**  
BambuLab AMS holds 4 filaments per tray.  Use ≤ 4 colors for a single-tray
print. The app supports up to 32 colors for multi-tray or future AMS setups.

**Non-manifold STLs (İnlay)**  
If boolean fails with "NotManifold", the target STL has geometry errors.
Fix it in **Meshmixer → Analysis → Inspector → Auto Repair All**, or use
BambuStudio's built-in STL repair.  Then reload and try again.

**Transparent PNGs**  
Enable *Şeffaf Arka Planı Yoksay* (per tab) to treat transparent pixels as
holes — useful for logos on colored backgrounds.

---

## License

MIT — do whatever you want, no warranty implied.
