#!/usr/bin/env python3
"""
Fix Windows PowerPoint SVG rendering anomalies on Slides 6, 9, 10, 20, 22 by:
  1. Rendering all 5 architecture SVGs at 4x Ultra-HD Retina resolution (lossless PNG)
     via headless Chromium.
  2. Replacing the 5 <asvg:svgBlip> picture shapes in 王京汇_中期答辩.pptx with pure
     4x Ultra-HD PNGs at the exact same bounding boxes (zero <asvg:svgBlip> left).
  3. Stripping any orphaned .svg relationships/media parts and validating OpenXML.
"""
import os
import re
import subprocess
import zipfile
import xml.etree.ElementTree as ET
from PIL import Image
from pptx import Presentation
from pptx.oxml.ns import qn

SCRATCH = "/home/user/.gemini/antigravity/brain/dddf002a-5f26-44ca-b65f-6393b81b0834/scratch"
SVG_DIR = "/home/user/下载/MixBroker-main/svg_figures"
HD_DIR = os.path.join(SCRATCH, "hd_pngs_4x")
VERIFY_DIR = os.path.join(SCRATCH, "ppt_verify_winfix")
PPTX_PATH = "/home/user/下载/MixBroker-main/王京汇_中期答辩.pptx"
PDF_PATH = "/home/user/下载/MixBroker-main/王京汇_中期答辩.pdf"
os.makedirs(HD_DIR, exist_ok=True)
os.makedirs(VERIFY_DIR, exist_ok=True)

SLIDE_SVG_MAP = {
    6:  (12, "fig1_overall_framework.svg"),
    9:  (12, "fig2_mixguard_v2_arch.svg"),
    10: (12, "fig4_virtual_bridge_simple.svg"),
    20: (15, "fig3_edgeresgat_gate.svg"),
    22: (12, "fig4_virtual_bridge.svg"),
}


def get_svg_size(svg_path):
    with open(svg_path, "r", encoding="utf-8") as f:
        txt = f.read(1000)
    m_vb = re.search(r'viewBox="0\s+0\s+([0-9.]+)\s+([0-9.]+)"', txt)
    if m_vb:
        return int(round(float(m_vb.group(1)))), int(round(float(m_vb.group(2))))
    m_w = re.search(r'width="([0-9.]+)"', txt)
    m_h = re.search(r'height="([0-9.]+)"', txt)
    return int(round(float(m_w.group(1)))), int(round(float(m_h.group(1))))


def render_4x_png(svg_path, png_path, scale=4):
    w, h = get_svg_size(svg_path)
    with open(svg_path, "r", encoding="utf-8") as f:
        svg_txt = f.read()
    html_wrap = png_path + ".tmp.html"
    html_doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
html, body {{ width: {w}px; height: {h}px; overflow: hidden; background: #ffffff; }}
svg {{ display: block; width: {w}px; height: {h}px; }}
</style></head><body>{svg_txt}</body></html>"""
    with open(html_wrap, "w", encoding="utf-8") as f:
        f.write(html_doc)

    cmd = [
        "/usr/bin/google-chrome",
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        f"--force-device-scale-factor={scale}",
        f"--window-size={w},{h + 120}",
        f"--screenshot={png_path}",
        f"file://{html_wrap}",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(html_wrap)

    im = Image.open(png_path)
    im = im.crop((0, 0, w * scale, h * scale))
    im.save(png_path, dpi=(300, 300), optimize=True)
    print(f"Rendered 4x Ultra-HD PNG: {os.path.basename(png_path)} ({im.size[0]}x{im.size[1]} px)")


def normalize_slide_shape_ids(slide):
    used = set()
    next_id = 100
    for cNvPr in slide._element.iter(qn("p:cNvPr")):
        cid = int(cNvPr.get("id", "0"))
        if cid in used or cid <= 0:
            while next_id in used:
                next_id += 1
            cNvPr.set("id", str(next_id))
            used.add(next_id)
            next_id += 1
        else:
            used.add(cid)


def prune_unused_svg_parts(pptx_path):
    """Remove any unreferenced .svg rels and media files so the PPTX is 100% pure PNG."""
    tmp = pptx_path + ".clean.tmp"
    with zipfile.ZipFile(pptx_path, "r") as zin:
        # First pass: inspect slide XMLs to see if any svg rId is still referenced (should be 0)
        all_names = zin.namelist()
        rels_to_drop_targets = set()

        updated_files = {}
        for fn in all_names:
            if fn.endswith(".rels"):
                data = zin.read(fn)
                ET.register_namespace("", "http://schemas.openxmlformats.org/package/2006/relationships")
                root = ET.fromstring(data)
                changed = False
                base_dir = os.path.dirname(os.path.dirname(fn))
                for rel in list(root):
                    tgt = rel.get("Target", "")
                    if tgt.lower().endswith(".svg"):
                        resolved = tgt.lstrip("/") if tgt.startswith("/") else os.path.normpath(os.path.join(base_dir, tgt))
                        rels_to_drop_targets.add(resolved)
                        root.remove(rel)
                        changed = True
                if changed:
                    updated_files[fn] = ET.tostring(root, encoding="utf-8", xml_declaration=True)

        # Clean [Content_Types].xml if no .svg remains
        ct_data = zin.read("[Content_Types].xml")
        ET.register_namespace("", "http://schemas.openxmlformats.org/package/2006/content-types")
        ct_root = ET.fromstring(ct_data)
        ns = "{http://schemas.openxmlformats.org/package/2006/content-types}"
        for el in list(ct_root):
            if el.tag == f"{ns}Default" and el.get("Extension", "").lower() == "svg":
                ct_root.remove(el)
            elif el.tag == f"{ns}Override" and el.get("PartName", "").lower().endswith(".svg"):
                ct_root.remove(el)
        updated_files["[Content_Types].xml"] = ET.tostring(ct_root, encoding="utf-8", xml_declaration=True)

        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename.lower().endswith(".svg"):
                    continue
                if item.filename in updated_files:
                    zout.writestr(item, updated_files[item.filename])
                else:
                    zout.writestr(item, zin.read(item.filename))
    os.replace(tmp, pptx_path)
    print(f"Pruned {len(rels_to_drop_targets)} orphaned SVG media parts.")


def main():
    # 1. Render all 5 SVGs to 4x Ultra-HD PNGs
    png_map = {}
    for slide_no, (shape_idx, svg_name) in SLIDE_SVG_MAP.items():
        svg_path = os.path.join(SVG_DIR, svg_name)
        png_path = os.path.join(HD_DIR, svg_name.replace(".svg", "_4x.png"))
        render_4x_png(svg_path, png_path, scale=4)
        png_map[slide_no] = (shape_idx, png_path)

    # 2. Replace all 5 svgBlip pictures with pure 4x Ultra-HD PNGs
    prs = Presentation(PPTX_PATH)
    for slide_no, (shape_idx, png_path) in png_map.items():
        slide = prs.slides[slide_no - 1]
        old_sh = slide.shapes[shape_idx]
        assert old_sh.shape_type == 13, f"Slide {slide_no} shape[{shape_idx}] is not a PICTURE!"
        l, t, w, h = old_sh.left, old_sh.top, old_sh.width, old_sh.height
        old_sh._element.getparent().remove(old_sh._element)
        slide.shapes.add_picture(png_path, l, t, width=w, height=h)
        normalize_slide_shape_ids(slide)
        print(f"Replaced Slide {slide_no:02d} shape[{shape_idx}] with pure 4x HD PNG")

    prs.save(PPTX_PATH)
    prune_unused_svg_parts(PPTX_PATH)

    # 3. Verify 0 svgBlip and 0 OpenXML errors
    prs_chk = Presentation(PPTX_PATH)
    svg_blips = 0
    for idx, slide in enumerate(prs_chk.slides, 1):
        for sh in slide.shapes:
            if sh.shape_type == 13 and "svgBlip" in sh._element.xml:
                svg_blips += 1
                print(f"WARNING: svgBlip still found on Slide {idx}")

    errs = []
    with zipfile.ZipFile(PPTX_PATH, "r") as z:
        names = set(z.namelist())
        svg_files = [n for n in names if n.lower().endswith(".svg")]
        if svg_files:
            errs.append(f"Remaining svg files: {svg_files}")
        for fn in names:
            if fn.endswith(".rels"):
                root = ET.fromstring(z.read(fn))
                base_dir = os.path.dirname(os.path.dirname(fn))
                for rel in root:
                    if rel.get("TargetMode") == "External":
                        continue
                    tgt = rel.get("Target", "")
                    resolved = tgt.lstrip("/") if tgt.startswith("/") else os.path.normpath(os.path.join(base_dir, tgt))
                    if resolved not in names:
                        errs.append(f"Broken rel in {fn}: {tgt} -> {resolved}")
    print(f"Verification: svgBlips={svg_blips}, OpenXML errors={len(errs)} {errs}")

    # 4. Re-export PDF and render Slides 6, 9, 10, 20, 22
    subprocess.run([
        "libreoffice", "--headless", "--convert-to", "pdf",
        "--outdir", os.path.dirname(PDF_PATH), PPTX_PATH
    ], check=True)
    for pg in [6, 9, 10, 20, 22]:
        subprocess.run([
            "pdftoppm", "-png", "-r", "160", "-f", str(pg), "-l", str(pg),
            PDF_PATH, os.path.join(VERIFY_DIR, f"p{pg}")
        ], check=True)
    print("Rendered verification PNGs in", VERIFY_DIR)


if __name__ == "__main__":
    main()
