"""
Minimal 3MF writer.
3MF is a ZIP archive containing XML geometry data.
Each object is a separate <object> in the model — BambuStudio shows them
as separate parts that can be assigned different filaments.
"""
import zipfile
import numpy as np

_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
    '</Types>'
)

_RELS = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Target="/3D/3dmodel.model" Id="rel0"'
    ' Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
    '</Relationships>'
)


def _tris_to_xml(obj_id: int, name: str, tris: np.ndarray) -> str:
    """
    Convert triangle array to a 3MF <object> XML block.
    tris: (N,4,3) with [normal,v0,v1,v2]  OR  (N,3,3) with [v0,v1,v2]
    Vertices are deduplicated (np.unique) so adjacent triangles share exact nodes.
    """
    if tris.ndim == 3 and tris.shape[1] == 4:
        verts_per_tri = tris[:, 1:, :]          # (N,3,3)
    else:
        verts_per_tri = tris                     # already (N,3,3)

    all_v = np.round(verts_per_tri.reshape(-1, 3).astype(np.float64), 4)
    unique_v, inv = np.unique(all_v, axis=0, return_inverse=True)
    tri_idx = inv.reshape(-1, 3)

    vlines = '\n'.join(
        f'        <vertex x="{v[0]:.4f}" y="{v[1]:.4f}" z="{v[2]:.4f}"/>'
        for v in unique_v)
    tlines = '\n'.join(
        f'        <triangle v1="{t[0]}" v2="{t[1]}" v3="{t[2]}"/>'
        for t in tri_idx)

    return (
        f'    <object id="{obj_id}" name="{name}" type="model">\n'
        f'      <mesh>\n'
        f'        <vertices>\n{vlines}\n        </vertices>\n'
        f'        <triangles>\n{tlines}\n        </triangles>\n'
        f'      </mesh>\n'
        f'    </object>'
    )


def write_3mf(objects: list, output_path: str):
    """
    Write multiple triangle arrays as separate objects in a single 3MF file.

    objects: list of (name: str, tris: np.ndarray)
             tris shape: (N,4,3) [normal+3verts] or (N,3,3) [3verts only]
    output_path: file path ending in .3mf

    When multiple objects are given they are wrapped inside a single assembly
    <object> with <component> references.  BambuStudio then treats them as one
    multi-part unit and moves/places them together, preserving relative alignment.
    """
    obj_blocks = []
    for i, (name, tris) in enumerate(objects, start=1):
        obj_blocks.append(_tris_to_xml(i, name, tris))

    n = len(objects)
    if n > 1:
        # Group all mesh objects as components of one parent assembly so that
        # BambuStudio places the whole set as a single unit (no auto-rearrange).
        comp_lines = '\n'.join(
            f'      <component objectid="{i}"/>' for i in range(1, n + 1))
        assembly_id = n + 1
        assembly_block = (
            f'    <object id="{assembly_id}" name="assembly" type="model">\n'
            f'      <components>\n{comp_lines}\n      </components>\n'
            f'    </object>'
        )
        all_resources = '\n'.join(obj_blocks) + '\n' + assembly_block
        item_entry = f'    <item objectid="{assembly_id}"/>'
    else:
        all_resources = '\n'.join(obj_blocks)
        item_entry = '    <item objectid="1"/>'

    model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="en-US"'
        ' xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
        '  <resources>\n'
        + all_resources +
        '\n  </resources>\n'
        '  <build>\n'
        + item_entry +
        '\n  </build>\n'
        '</model>'
    )

    with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('[Content_Types].xml', _CONTENT_TYPES)
        zf.writestr('_rels/.rels', _RELS)
        zf.writestr('3D/3dmodel.model', model_xml)
