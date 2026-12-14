#!/usr/bin/env python3
"""
Apply 4 surgical refinements directly on top of the user's latest uploaded PPTX
(media_1796284677582_a13688cf.pptx):
  1 & 2. Slide 6: Regenerate fig1_overall_framework.svg with centered ETH icons
         and enlarged MixLaunder multi-hop graph.
  3. Slide 16: Add patent publication number CN120162650A to the published patent.
  4. Slide 17: Add Chapter 5 (System Design & Implementation) before Chapter 6
     (Summary & Outlook) in Column 3, and update Slide 17 speaker note.
"""
import os
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.opc.package import Part
from pptx.opc.packuri import PackURI
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

SCRATCH = "/home/user/.gemini/antigravity/brain/dddf002a-5f26-44ca-b65f-6393b81b0834/scratch"
SVG_DIR = "/home/user/下载/MixBroker-main/svg_figures"
PNG_DIR = os.path.join(SCRATCH, "svg_renders")
USER_PPTX = "/home/user/.gemini/antigravity/brain/dddf002a-5f26-44ca-b65f-6393b81b0834/.user_uploaded/media_1796284677582_a13688cf.pptx"
OUT_PPTX = "/home/user/下载/MixBroker-main/王京汇_中期答辩.pptx"
OUT_PDF = "/home/user/下载/MixBroker-main/王京汇_中期答辩.pdf"
VERIFY_DIR = os.path.join(SCRATCH, "ppt_verify_v3")
os.makedirs(VERIFY_DIR, exist_ok=True)


def add_svg_picture(slide, png_path, svg_path, left, top, width, height):
    pic = slide.shapes.add_picture(png_path, left, top, width=width, height=height)
    with open(svg_path, "rb") as f:
        svg_bytes = f.read()
    pkg = slide.part.package
    existing = {str(p.partname) for p in pkg.iter_parts()}
    idx = 1
    while f"/ppt/media/image_svg_v3_{idx}.svg" in existing:
        idx += 1
    svg_part = Part(PackURI(f"/ppt/media/image_svg_v3_{idx}.svg"), "image/svg+xml", pkg, svg_bytes)
    rId = slide.part.relate_to(
        svg_part,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
    )
    blip = pic._element.find(".//" + qn("a:blip"))
    ext_lst = blip.find(qn("a:extLst"))
    if ext_lst is None:
        ext_lst = parse_xml('<a:extLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>')
        blip.append(ext_lst)
    ext = parse_xml(
        f'<a:ext xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        f'uri="{{96DAC541-7B7A-43D3-8B79-37D633B846F1}}">'
        f'<asvg:svgBlip xmlns:asvg="http://schemas.microsoft.com/office/drawing/2016/SVG/main" '
        f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" r:embed="{rId}"/>'
        f'</a:ext>'
    )
    ext_lst.append(ext)
    return pic


def set_run_style(run, size_pt, bold=False, color=RGBColor(0x1E, 0x29, 0x3B), font_name="微软雅黑"):
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font_name
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = parse_xml(f'<{tag} xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" typeface="{font_name}"/>')
            rPr.append(el)
        else:
            el.set("typeface", font_name)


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


def patch_content_types_svg(pptx_path):
    tmp = pptx_path + ".tmp"
    with zipfile.ZipFile(pptx_path, "r") as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                ET.register_namespace("", "http://schemas.openxmlformats.org/package/2006/content-types")
                root = ET.fromstring(data)
                ns = "{http://schemas.openxmlformats.org/package/2006/content-types}"
                if not any(el.tag == f"{ns}Default" and el.get("Extension", "").lower() == "svg" for el in root):
                    root.insert(0, ET.Element(f"{ns}Default", {"Extension": "svg", "ContentType": "image/svg+xml"}))
                for el in list(root):
                    if el.tag == f"{ns}Override" and el.get("PartName", "").lower().endswith(".svg"):
                        root.remove(el)
                data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            zout.writestr(item, data)
    os.replace(tmp, pptx_path)


def main():
    # Step 1: Regenerate fig1_overall_framework.svg + PNG only
    sys.path.insert(0, SCRATCH)
    import generate_svg_networks as gsn
    svg_str, w, h = gsn.build_svg1_overall()
    fig1_svg = os.path.join(SVG_DIR, "fig1_overall_framework.svg")
    fig1_png = os.path.join(PNG_DIR, "fig1_overall_framework.png")
    with open(fig1_svg, "w", encoding="utf-8") as f:
        f.write(svg_str)
    gsn.render_svg_to_png(fig1_svg, fig1_png, w, h, scale=3)
    print(f"Regenerated {fig1_svg} ({w}x{h}) -> {fig1_png}")

    prs = Presentation(USER_PPTX)

    # Step 2: Slide 6 — replace fig1_overall_framework picture
    s6 = prs.slides[5]
    old_pic = s6.shapes[12]
    l, t, pw, ph = old_pic.left, old_pic.top, old_pic.width, old_pic.height
    old_pic._element.getparent().remove(old_pic._element)
    add_svg_picture(s6, fig1_png, fig1_svg, left=l, top=t, width=pw, height=ph)
    normalize_slide_shape_ids(s6)

    # Step 3: Slide 16 — add patent publication number CN120162650A with clean single aligned line-break
    s16 = prs.slides[15]
    ach_sh = s16.shapes[11]
    for p in ach_sh.text_frame.paragraphs:
        if "以太坊匿名洗钱账户对识别方法" in p.text and "CN120162650A" not in p.text:
            for r in p.runs:
                if "【已公开】" in r.text:
                    r.text = "公开号：CN120162650A    【已公开】"
                elif r.text.strip() == "" and len(r.text) >= 4:
                    r.text = ""
                elif "[P]." in r.text:
                    idx_p = r.text.find("[P].")
                    r.text = r.text[:idx_p + 4] + "\n        "

    # Step 4: Slide 17 — Add Chapter 5 (System Design & Implementation) before Chapter 6
    s17 = prs.slides[16]
    col3 = s17.shapes[4]
    col3.left = Inches(7.16)
    col3.top = Inches(0.55)
    col3.width = Inches(2.64)
    col3.height = Inches(4.55)

    tf = col3.text_frame
    tf.clear()
    tf.word_wrap = True

    DARK_BLUE = RGBColor(0x0A, 0x4C, 0x96)
    DARK_TEXT = RGBColor(0x1F, 0x1F, 0x1F)
    SUB_TEXT = RGBColor(0x33, 0x33, 0x33)

    lines = [
        ("第五章  以太坊混币洗钱追踪原型系统设计与实现", 9.8, True, DARK_BLUE, 0),
        ("    5.1 系统需求分析与总体架构设计", 8.8, False, DARK_TEXT, 2),
        ("    5.2 核心功能模块设计与实现", 8.8, False, DARK_TEXT, 1),
        ("        5.2.1 链上交易采集与多跳子图构建模块", 8.2, False, SUB_TEXT, 1),
        ("        5.2.2 匿名账户对溯源与高危地址检测模块", 8.2, False, SUB_TEXT, 1),
        ("        5.2.3 跨池洗钱团伙归并与可视化追踪模块", 8.2, False, SUB_TEXT, 1),
        ("    5.3 系统功能测试与典型案例展示", 8.8, False, DARK_TEXT, 1),
        ("    5.4 本章小结", 8.8, False, DARK_TEXT, 1),
        ("第六章  总结与展望", 9.8, True, DARK_BLUE, 8),
        ("    6.1 全文总结", 8.8, False, DARK_TEXT, 2),
        ("    6.2 未来工作展望", 8.8, False, DARK_TEXT, 1),
        ("参考文献", 9.5, True, DARK_BLUE, 8),
        ("致谢", 9.5, True, DARK_BLUE, 3),
        ("攻读硕士学位期间从事的科研工作及取得的成果", 9.2, True, DARK_BLUE, 3),
    ]
    for i, (txt, sz, is_b, col, sb) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(sb)
        p.space_after = Pt(1.5)
        p.line_spacing = 1.15
        r = p.add_run()
        r.text = txt
        set_run_style(r, sz, is_b, col, "微软雅黑")

    # Update Slide 17 speaker note to reflect 6 chapters including prototype system
    s17.notes_slide.notes_text_frame.text = (
        "【第 17 页 | 12s | 累计 4:42】\n"
        "大论文共六章：第三、四章分别对应两项核心追踪算法，第五章完成以太坊混币洗钱追踪原型系统的设计与实现，目前主体算法与实验均已完成。"
    )

    prs.save(OUT_PPTX)
    patch_content_types_svg(OUT_PPTX)
    print("Saved", OUT_PPTX)

    # Validate OpenXML integrity
    errs = []
    with zipfile.ZipFile(OUT_PPTX, "r") as z:
        names = set(z.namelist())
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
    print("OpenXML validation errors:", len(errs), errs)

    # Export PDF and render Slides 6, 16, 17 for visual check
    subprocess.run([
        "libreoffice", "--headless", "--convert-to", "pdf",
        "--outdir", os.path.dirname(OUT_PDF), OUT_PPTX
    ], check=True)
    for pg in [6, 16, 17]:
        subprocess.run([
            "pdftoppm", "-png", "-r", "160", "-f", str(pg), "-l", str(pg),
            OUT_PDF, os.path.join(VERIFY_DIR, f"p{pg}")
        ], check=True)
    print("Rendered verification slides in", VERIFY_DIR)


if __name__ == "__main__":
    main()
