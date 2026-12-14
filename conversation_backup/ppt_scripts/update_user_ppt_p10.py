#!/usr/bin/env python3
"""
Generate a sleek, clean, minimalist high-level framework diagram for Slide 10
(fig4_virtual_bridge_simple.svg) and apply surgical updates directly on top of
the user's modified PPTX (media_1796220757808_36d074f5.pptx).
"""
import copy
import os
import subprocess
import zipfile
import xml.etree.ElementTree as ET
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml
from pptx.util import Inches, Pt
import pptx.opc.serialized as _opc_ser

# Ensure native SVG content type is registered as <Default Extension="svg"/>
_orig_dct = _opc_ser._PackageWriter._write_content_types_stream if hasattr(_opc_ser, '_PackageWriter') else None

SCRATCH = "/home/user/.gemini/antigravity/brain/dddf002a-5f26-44ca-b65f-6393b81b0834/scratch"
SVG_DIR = "/home/user/下载/MixBroker-main/svg_figures"
USER_PPTX = "/home/user/.gemini/antigravity/brain/dddf002a-5f26-44ca-b65f-6393b81b0834/.user_uploaded/media_1796220757808_36d074f5.pptx"
OUT_PPTX = "/home/user/下载/MixBroker-main/王京汇_中期答辩.pptx"
OUT_PDF = "/home/user/下载/MixBroker-main/王京汇_中期答辩.pdf"
VERIFY_DIR = os.path.join(SCRATCH, "ppt_verify_v2")
os.makedirs(VERIFY_DIR, exist_ok=True)
os.makedirs(SVG_DIR, exist_ok=True)

P9_SVG_PATH = os.path.join(SVG_DIR, "fig2_mixguard_v2_arch.svg")
P9_PNG_PATH = os.path.join(SCRATCH, "svg_renders", "fig2_mixguard_v2_arch.png")
SIMPLE_SVG_PATH = os.path.join(SVG_DIR, "fig4_virtual_bridge_simple.svg")
SIMPLE_PNG_PATH = os.path.join(SCRATCH, "svg_renders", "fig4_virtual_bridge_simple.png")
DETAIL_SVG_PATH = os.path.join(SVG_DIR, "fig4_virtual_bridge.svg")
DETAIL_PNG_PATH = os.path.join(SCRATCH, "svg_renders", "fig4_virtual_bridge.png")


def build_simple_svg():
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 350" width="1120" height="350">
  <defs>
    <style>
      text { font-family: "Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", sans-serif; }
      .sec-title { font-size: 16px; font-weight: 700; fill: #1E3A5F; }
      .sec-sub   { font-size: 13px; fill: #64748B; }
      .box-title { font-size: 15px; font-weight: 700; }
      .box-text  { font-size: 14px; font-weight: 600; fill: #1E293B; }
      .small-lbl { font-size: 13px; fill: #475569; }
      .math-lbl  { font-size: 14px; font-weight: 700; font-style: italic; font-family: "Times New Roman", serif; }
      .badge-txt { font-size: 13px; font-weight: 700; }
    </style>

    <!-- Soft drop shadow -->
    <filter id="cardShadow" x="-4%" y="-6%" width="108%" height="116%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>

    <!-- Arrowheads -->
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#2563EB"/>
    </marker>
    <marker id="arrAmber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#D97706"/>
    </marker>
    <marker id="arrGreen" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#059669"/>
    </marker>
    <marker id="arrSlate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#475569"/>
    </marker>
  </defs>

  <!-- Clean white background -->
  <rect width="1120" height="350" fill="#FFFFFF" rx="8"/>

  <!-- ==================== COLUMN 1: STAGE 2 INPUT ==================== -->
  <g filter="url(#cardShadow)">
    <rect x="16" y="18" width="246" height="296" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
  </g>
  <rect x="16" y="18" width="246" height="40" rx="14" fill="#EBF3FD"/>
  <rect x="16" y="42" width="246" height="16" fill="#EBF3FD"/>
  <line x1="16" y1="58" x2="262" y2="58" stroke="#BFDBFE" stroke-width="1.2"/>
  <text x="139" y="44" text-anchor="middle" class="sec-title">阶段二：局部初始子簇</text>

  <!-- Deposit Sub-cluster Ca -->
  <rect x="32" y="76" width="84" height="168" rx="10" fill="#FFFFFF" stroke="#93C5FD" stroke-width="1.5"/>
  <text x="74" y="99" text-anchor="middle" class="box-text" fill="#1D4ED8">存款簇 C<tspan baseline-shift="sub" font-size="11">a</tspan></text>
  <line x1="74" y1="126" x2="74" y2="210" stroke="#3B82F6" stroke-width="2"/>
  <circle cx="74" cy="126" r="11" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.8"/>
  <circle cx="74" cy="168" r="11" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.8"/>
  <circle cx="74" cy="210" r="11" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.8"/>

  <!-- Mixer ZK Barrier -->
  <line x1="139" y1="84" x2="139" y2="236" stroke="#94A3B8" stroke-width="1.8" stroke-dasharray="5,4"/>
  <rect x="119" y="138" width="40" height="44" rx="6" fill="#FEF3C7" stroke="#F59E0B" stroke-width="1.3"/>
  <text x="139" y="157" text-anchor="middle" font-size="11.5" font-weight="700" fill="#B45309">混币</text>
  <text x="139" y="173" text-anchor="middle" font-size="11.5" font-weight="700" fill="#B45309">隔离</text>

  <!-- Withdrawal Sub-cluster Cb -->
  <rect x="162" y="76" width="84" height="168" rx="10" fill="#FFFFFF" stroke="#93C5FD" stroke-width="1.5"/>
  <text x="204" y="99" text-anchor="middle" class="box-text" fill="#1D4ED8">提款簇 C<tspan baseline-shift="sub" font-size="11">b</tspan></text>
  <line x1="204" y1="126" x2="204" y2="210" stroke="#3B82F6" stroke-width="2"/>
  <circle cx="204" cy="126" r="11" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.8"/>
  <circle cx="204" cy="168" r="11" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.8"/>
  <circle cx="204" cy="210" r="11" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.8"/>

  <!-- Bottom note inside Col 1 -->
  <rect x="32" y="258" width="214" height="38" rx="8" fill="#F1F5F9"/>
  <text x="139" y="282" text-anchor="middle" class="small-lbl">零知识切断边连 · 簇呈碎片化</text>

  <!-- ==================== ARROWS COL 1 -> COL 2 ==================== -->
  <path d="M 262 126 L 306 126" fill="none" stroke="#2563EB" stroke-width="2.2" marker-end="url(#arrBlue)"/>
  <path d="M 262 224 L 306 224" fill="none" stroke="#D97706" stroke-width="2.2" marker-end="url(#arrAmber)"/>

  <!-- ==================== COLUMN 2: STAGE 3 DUAL BRANCH ==================== -->
  <g filter="url(#cardShadow)">
    <rect x="312" y="18" width="510" height="296" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
  </g>
  <rect x="312" y="18" width="510" height="40" rx="14" fill="#EBF3FD"/>
  <rect x="312" y="42" width="510" height="16" fill="#EBF3FD"/>
  <line x1="312" y1="58" x2="822" y2="58" stroke="#BFDBFE" stroke-width="1.2"/>
  <text x="567" y="44" text-anchor="middle" class="sec-title">阶段三：解耦双分支亲和度评估与归并</text>

  <!-- Branch 1 Row (Blue) -->
  <rect x="328" y="76" width="380" height="96" rx="11" fill="#FFFFFF" stroke="#93C5FD" stroke-width="1.5"/>
  <rect x="340" y="85" width="144" height="24" rx="12" fill="#DBEAFE"/>
  <text x="412" y="102" text-anchor="middle" class="badge-txt" fill="#1D4ED8">分支一 · 局部同源边</text>

  <!-- B1 Box 1 -->
  <rect x="342" y="118" width="140" height="40" rx="8" fill="#EFF6FF" stroke="#60A5FA" stroke-width="1.2"/>
  <text x="412" y="143" text-anchor="middle" class="box-text">局部拓扑与嵌入</text>

  <line x1="482" y1="138" x2="516" y2="138" stroke="#2563EB" stroke-width="2" marker-end="url(#arrBlue)"/>

  <!-- B1 Box 2 -->
  <rect x="522" y="118" width="132" height="40" rx="8" fill="#2563EB"/>
  <text x="588" y="143" text-anchor="middle" font-size="14.5" font-weight="700" fill="#FFFFFF">LightGBM</text>

  <text x="680" y="143" text-anchor="middle" class="math-lbl" fill="#1D4ED8">s<tspan baseline-shift="sub" font-size="11" font-style="normal">real</tspan></text>

  <!-- Branch 2 Row (Amber) -->
  <rect x="328" y="186" width="380" height="110" rx="11" fill="#FFFFFF" stroke="#FCD34D" stroke-width="1.6"/>
  <rect x="340" y="195" width="154" height="24" rx="12" fill="#FEF3C7"/>
  <text x="417" y="212" text-anchor="middle" class="badge-txt" fill="#B45309">分支二 · 跨池虚拟桥梁</text>

  <!-- B2 Box 1 -->
  <rect x="338" y="229" width="148" height="46" rx="8" fill="#FFFBEB" stroke="#F59E0B" stroke-width="1.3"/>
  <text x="412" y="249" text-anchor="middle" class="box-text">12 维跨池特征</text>
  <text x="412" y="267" text-anchor="middle" font-size="10.5" fill="#92400E">时序/FIFO/池/金额/嵌入</text>

  <line x1="486" y1="252" x2="516" y2="252" stroke="#D97706" stroke-width="2" marker-end="url(#arrAmber)"/>

  <!-- B2 Box 2 -->
  <rect x="522" y="229" width="132" height="46" rx="8" fill="#D97706"/>
  <text x="588" y="249" text-anchor="middle" font-size="14" font-weight="700" fill="#FFFFFF">可疑度护栏</text>
  <text x="588" y="267" text-anchor="middle" font-size="11.5" fill="#FEF3C7">阻断良性巨鲸误连</text>

  <text x="682" y="257" text-anchor="middle" class="math-lbl" fill="#B45309">s<tspan baseline-shift="sub" font-size="11" font-style="normal">bridge</tspan></text>

  <!-- Converge into Union-Find -->
  <path d="M 708 138 L 742 138 L 742 172" fill="none" stroke="#2563EB" stroke-width="2" marker-end="url(#arrBlue)"/>
  <path d="M 708 252 L 742 252 L 742 218" fill="none" stroke="#D97706" stroke-width="2" marker-end="url(#arrAmber)"/>

  <!-- Union-Find Pill -->
  <rect x="722" y="177" width="86" height="36" rx="18" fill="#ECFDF5" stroke="#10B981" stroke-width="1.8"/>
  <text x="765" y="200" text-anchor="middle" font-size="13.5" font-weight="700" fill="#065F46">并查集归并</text>

  <!-- ==================== ARROW COL 2 -> COL 3 ==================== -->
  <line x1="808" y1="195" x2="858" y2="195" stroke="#059669" stroke-width="2.4" marker-end="url(#arrGreen)"/>

  <!-- ==================== COLUMN 3: OUTPUT ==================== -->
  <g filter="url(#cardShadow)">
    <rect x="866" y="18" width="238" height="296" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
  </g>
  <rect x="866" y="18" width="238" height="40" rx="14" fill="#ECFDF5"/>
  <rect x="866" y="42" width="238" height="16" fill="#ECFDF5"/>
  <line x1="866" y1="58" x2="1104" y2="58" stroke="#A7F3D0" stroke-width="1.2"/>
  <text x="985" y="44" text-anchor="middle" class="sec-title" fill="#065F46">案件级团伙还原</text>

  <!-- Merged Gang Graph -->
  <rect x="884" y="76" width="202" height="168" rx="11" fill="#FFFFFF" stroke="#6EE7B7" stroke-width="1.6"/>
  <text x="985" y="99" text-anchor="middle" class="box-text" fill="#065F46">完整洗钱团伙 C*</text>

  <!-- Left chain -->
  <line x1="932" y1="126" x2="932" y2="210" stroke="#3B82F6" stroke-width="2"/>
  <!-- Right chain -->
  <line x1="1038" y1="126" x2="1038" y2="210" stroke="#3B82F6" stroke-width="2"/>
  <!-- Virtual bridge links -->
  <line x1="943" y1="126" x2="1027" y2="126" stroke="#D97706" stroke-width="2.2" stroke-dasharray="5,4"/>
  <line x1="943" y1="168" x2="1027" y2="168" stroke="#D97706" stroke-width="2.2" stroke-dasharray="5,4"/>
  <text x="985" y="158" text-anchor="middle" font-size="11.5" font-weight="700" fill="#B45309">跨池虚拟桥</text>

  <!-- Nodes -->
  <circle cx="932" cy="126" r="11" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.8"/>
  <circle cx="932" cy="168" r="11" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.8"/>
  <circle cx="932" cy="210" r="11" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.8"/>
  <circle cx="1038" cy="126" r="11" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.8"/>
  <circle cx="1038" cy="168" r="11" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.8"/>
  <circle cx="1038" cy="210" r="11" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.8"/>

  <!-- Metric Badge -->
  <rect x="878" y="258" width="214" height="38" rx="8" fill="#ECFDF5" stroke="#A7F3D0" stroke-width="1"/>
  <text x="985" y="282" text-anchor="middle" font-size="11.8" font-weight="700" fill="#047857">57 → 13 簇 (-77.2%) | 纯度 98.8%</text>

  <!-- Footnote -->
  <text x="1104" y="338" text-anchor="end" font-size="12" fill="#64748B">注：12 维跨池桥梁特征、护栏阈值与详细交互流程见附录 P21–P22</text>
</svg>'''
    with open(SIMPLE_SVG_PATH, "w", encoding="utf-8") as f:
        f.write(svg)
    print("Wrote", SIMPLE_SVG_PATH)


def render_svg_to_png(svg_path, png_path, width, height, scale=3):
    html_path = png_path + ".html"
    with open(svg_path, "r", encoding="utf-8") as f:
        svg_text = f.read()
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
html, body {{ margin:0; padding:0; width:{width}px; height:{height}px; overflow:hidden; background:#FFFFFF; }}
svg {{ width:{width}px; height:{height}px; display:block; }}
</style></head><body>{svg_text}</body></html>"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    cmd = [
        "/usr/bin/google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox",
        f"--window-size={width},{height}",
        f"--force-device-scale-factor={scale}",
        f"--screenshot={png_path}",
        f"file://{html_path}"
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(html_path)
    print("Rendered", png_path)


def add_svg_picture(slide, png_path, svg_path, left, top, width, height):
    """Add picture with PNG fallback + native OpenXML <asvg:svgBlip>."""
    from pptx.opc.package import Part
    from pptx.opc.packuri import PackURI
    pic = slide.shapes.add_picture(png_path, left, top, width=width, height=height)
    with open(svg_path, "rb") as f:
        svg_bytes = f.read()
    pkg = slide.part.package
    existing = [str(p.partname) for p in pkg.iter_parts() if str(p.partname).startswith("/ppt/media/image")]
    idx = 1
    while f"/ppt/media/image_svg_{idx}.svg" in existing:
        idx += 1
    svg_part = Part(PackURI(f"/ppt/media/image_svg_{idx}.svg"), "image/svg+xml", pkg, svg_bytes)
    rId = slide.part.relate_to(
        svg_part,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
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


def sanitize_cloned_element(el):
    """Strip any custDataLst / tags with dangling rIds."""
    for bad in list(el.iter()):
        if bad.tag.endswith("}custDataLst"):
            parent = bad.getparent()
            if parent is not None:
                parent.remove(bad)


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
    """Ensure [Content_Types].xml has <Default Extension="svg" ContentType="image/svg+xml"/>."""
    tmp = pptx_path + ".tmp"
    with zipfile.ZipFile(pptx_path, "r") as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                ET.register_namespace("", "http://schemas.openxmlformats.org/package/2006/content-types")
                root = ET.fromstring(data)
                ns = "{http://schemas.openxmlformats.org/package/2006/content-types}"
                has_svg_default = any(
                    el.tag == f"{ns}Default" and el.get("Extension", "").lower() == "svg"
                    for el in root
                )
                if not has_svg_default:
                    d = ET.Element(f"{ns}Default", {"Extension": "svg", "ContentType": "image/svg+xml"})
                    root.insert(0, d)
                # Remove any redundant Override for .svg
                for el in list(root):
                    if el.tag == f"{ns}Override" and el.get("PartName", "").lower().endswith(".svg"):
                        root.remove(el)
                data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            zout.writestr(item, data)
    os.replace(tmp, pptx_path)


def main():
    prs = Presentation(USER_PPTX)

    # 1. Slide 9: update cross-reference P20-P21 -> P20-P22 AND replace diagram with Scheme A SVG
    s9 = prs.slides[8]
    for sh in s9.shapes:
        if sh.has_text_frame and "P20" in sh.text_frame.text:
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    if "P20–P21" in r.text:
                        r.text = r.text.replace("P20–P21", "P20–P22")
                    elif "P20-P21" in r.text:
                        r.text = r.text.replace("P20-P21", "P20–P22")
    old_p9_pic = s9.shapes[12]
    p9_l, p9_t, p9_w, p9_h = old_p9_pic.left, old_p9_pic.top, old_p9_pic.width, old_p9_pic.height
    old_p9_pic._element.getparent().remove(old_p9_pic._element)
    add_svg_picture(s9, P9_PNG_PATH, P9_SVG_PATH, left=p9_l, top=p9_t, width=p9_w, height=p9_h)
    normalize_slide_shape_ids(s9)

    # 2. Slide 10: Fix 阶段一 -> 阶段二 -> 阶段三 + replace diagram with sleek simplified SVG
    s10 = prs.slides[9]
    # Replace bullet text box (shape 11)
    bullet_sh = s10.shapes[11]
    bullet_sh.left = Inches(0.42)
    bullet_sh.top = Inches(0.95)
    bullet_sh.width = Inches(9.18)
    bullet_sh.height = Inches(0.94)
    tf = bullet_sh.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    bullets = [
        ("➢  ", RGBColor(0x1D, 0x4E, 0xD8), False,
         "阶段一（多视图表征与检测）：", RGBColor(0x1D, 0x4E, 0xD8), True,
         "按充提角色动态调权融合三视图，并对未标注样本降权（γ=0.35）以减少伪负例排斥。"),
        ("➢  ", RGBColor(0x0F, 0x76, 0x6E), False,
         "阶段二（局部强连接成簇）：", RGBColor(0x0F, 0x76, 0x6E), True,
         "基于嵌入 kNN 近邻与局部高置信关联构建初始子簇（承上启下，保留原局部成簇流程）。"),
        ("➢  ", RGBColor(0xB4, 0x53, 0x09), False,
         "阶段三（双分支跨池归并）：", RGBColor(0xB4, 0x53, 0x09), True,
         "解耦局部同源边与 12 维跨池虚拟桥梁，配合可疑度护栏阻断良性巨鲸误连，还原团伙。"),
    ]
    for idx, (sym, scol, sbold, head, hcol, hbold, body) in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_before = Pt(1.5 if idx > 0 else 0)
        p.space_after = Pt(1.5)
        p.line_spacing = 1.15
        r0 = p.add_run(); r0.text = sym; set_run_style(r0, 11.5, sbold, scol)
        r1 = p.add_run(); r1.text = head; set_run_style(r1, 11.5, hbold, hcol)
        r2 = p.add_run(); r2.text = body; set_run_style(r2, 11.5, False, RGBColor(0x1E, 0x29, 0x3B))

    # Remove old picture on Slide 10 (shape 12)
    old_pic = s10.shapes[12]
    old_pic._element.getparent().remove(old_pic._element)

    # Add new academic P9-style simplified SVG diagram on Slide 10 (1140x336)
    add_svg_picture(
        s10, SIMPLE_PNG_PATH, SIMPLE_SVG_PATH,
        left=Inches(0.32), top=Inches(2.04),
        width=Inches(9.36), height=Inches(2.76)
    )
    normalize_slide_shape_ids(s10)

    # 3. Add Slide 22: Appendix for detailed Stage 3 Virtual Bridge mechanism
    s21 = prs.slides[20]
    s22 = prs.slides.add_slide(s21.slide_layout)
    # Copy header/nav chrome (shapes 0..10) from Slide 21
    for i in range(11):
        src = s21.shapes[i]
        if src.shape_type == 13:  # Top blue bar picture
            blob = src.image.blob
            ext = src.image.ext
            tmp_img = os.path.join(SCRATCH, f"topbar_tmp.{ext}")
            with open(tmp_img, "wb") as f:
                f.write(blob)
            s22.shapes.add_picture(tmp_img, src.left, src.top, src.width, src.height)
        else:
            new_el = copy.deepcopy(src._element)
            sanitize_cloned_element(new_el)
            s22.shapes._spTree.append(new_el)

    # Update Slide 22 title and page number
    for sh in s22.shapes:
        if sh.has_text_frame:
            t = sh.text_frame.text.strip()
            if t.startswith("附录补充—阶段三"):
                for p in sh.text_frame.paragraphs:
                    for r in p.runs:
                        if "12 维" in r.text or "阶段三" in r.text:
                            r.text = "附录补充—阶段三：双分支跨池虚拟桥梁详细机制"
                            break
                    # remove extra runs if split
                    while len(p.runs) > 1:
                        p._p.remove(p.runs[-1]._r)
            elif t == "21":
                for p in sh.text_frame.paragraphs:
                    for r in p.runs:
                        r.text = "22"

    # Add concise subtitle on Slide 22
    sub_box = s22.shapes.add_textbox(Inches(0.45), Inches(0.98), Inches(9.10), Inches(0.48))
    stf = sub_box.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sr = sp.add_run()
    sr.text = "      展示阶段三解耦双分支的详细交互流程：Branch 1 评估同源局部真实边对，Branch 2 提取 12 维跨池桥梁特征并经可疑度护栏拦截良性高频巨鲸误连，最终通过并查集完成案件级团伙归并："
    set_run_style(sr, 11.5, False, RGBColor(0x1E, 0x29, 0x3B))

    # Add detailed fig4_virtual_bridge.svg cleanly centered on Slide 22
    add_svg_picture(
        s22, DETAIL_PNG_PATH, DETAIL_SVG_PATH,
        left=Inches(0.32), top=Inches(1.62),
        width=Inches(9.36), height=Inches(3.27)
    )
    normalize_slide_shape_ids(s22)

    prs.save(OUT_PPTX)
    patch_content_types_svg(OUT_PPTX)
    print("Saved", OUT_PPTX)

    # Validate OpenXML integrity
    errs = []
    with zipfile.ZipFile(OUT_PPTX, "r") as z:
        names = set(z.namelist())
        ct = z.read("[Content_Types].xml").decode("utf-8")
        if 'Extension="svg"' not in ct:
            errs.append("Missing svg Default in [Content_Types].xml")
        for fn in names:
            if fn.endswith(".rels"):
                root = ET.fromstring(z.read(fn))
                base_dir = os.path.dirname(os.path.dirname(fn))
                for rel in root:
                    if rel.get("TargetMode") == "External":
                        continue
                    tgt = rel.get("Target", "")
                    if tgt.startswith("/"):
                        resolved = tgt.lstrip("/")
                    else:
                        resolved = os.path.normpath(os.path.join(base_dir, tgt))
                    if resolved not in names:
                        errs.append(f"Broken rel in {fn}: {tgt} -> {resolved}")
    print("OpenXML validation errors:", len(errs), errs)

    # Export to PDF and render key slides for visual check
    subprocess.run([
        "libreoffice", "--headless", "--convert-to", "pdf",
        "--outdir", os.path.dirname(OUT_PDF), OUT_PPTX
    ], check=True)
    for page in [9, 10, 21, 22]:
        subprocess.run([
            "pdftoppm", "-png", "-r", "160", "-f", str(page), "-l", str(page),
            OUT_PDF, os.path.join(VERIFY_DIR, f"p{page}")
        ], check=True)
    print("Rendered verification slides in", VERIFY_DIR)


if __name__ == "__main__":
    main()
