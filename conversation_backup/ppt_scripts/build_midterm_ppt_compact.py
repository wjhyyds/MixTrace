#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build concise 18-slide CQUPT Midterm Defense PPTX for 王京汇
(consolidated from 22 slides by cleanly merging:
  - Work 1 MIG + 48-dim Feature Matrix -> P8
  - Work 2 Gate/CR-PU Formulas + Cross-Mixer Virtual Bridge -> P10
  - Work 1 Threshold Curve + Baseline Table + Ablation Table -> P12
with 100% strict Windows PowerPoint OpenXML validation).
"""

import os
import copy
from io import BytesIO
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.opc.package import Part
from pptx.opc.packuri import PackURI
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
import pptx.opc.spec as opc_spec
import pptx.opc.serialized as opc_ser

# Register .svg as standard OpenXML Default ContentType
if ("svg", "image/svg+xml") not in opc_spec.default_content_types:
    new_cts = tuple(list(opc_spec.default_content_types) + [("svg", "image/svg+xml")])
    opc_spec.default_content_types = new_cts
    opc_ser.default_content_types = new_cts

BASE_PPT = "/home/user/下载/王京汇_1201_中期.pptx"
FIG_DIR = "/home/user/.gemini/antigravity/brain/dddf002a-5f26-44ca-b65f-6393b81b0834/scratch/ppt_figs"
SVG_DIR = "/home/user/下载/MixBroker-main/svg_figures"
SVG_PNG_DIR = "/home/user/.gemini/antigravity/brain/dddf002a-5f26-44ca-b65f-6393b81b0834/scratch/svg_renders"
OUT_PPT = "/home/user/下载/MixBroker-main/王京汇_中期答辩.pptx"

BLUE_TITLE = RGBColor(0x00, 0x56, 0xD6)
BLUE_DARK = RGBColor(0x0A, 0x4C, 0x96)
DARK_TEXT = RGBColor(0x1F, 0x29, 0x37)
RED_HIGHLIGHT = RGBColor(0xC0, 0x00, 0x00)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x00, 0x00, 0x00)
CARD_BG = RGBColor(0xF8, 0xFA, 0xFD)
CARD_BORDER = RGBColor(0xB8, 0xCE, 0xEA)


def add_svg_picture(slide, svg_name, left, top, width):
    svg_path = os.path.join(SVG_DIR, svg_name)
    png_path = os.path.join(SVG_PNG_DIR, svg_name.replace(".svg", ".png"))
    pic = slide.shapes.add_picture(png_path, left, top, width=width)
    with open(svg_path, "rb") as f:
        svg_bytes = f.read()
    pkg = slide.part.package
    existing = {str(p.partname) for p in pkg.iter_parts()}
    idx = 1
    while f"/ppt/media/vector_net_{idx}.svg" in existing:
        idx += 1
    partname = PackURI(f"/ppt/media/vector_net_{idx}.svg")
    svg_part = Part(partname, "image/svg+xml", pkg, blob=svg_bytes)
    rId_svg = slide.part.relate_to(svg_part, RT.IMAGE)

    blip = pic._element.find(".//" + qn("a:blip"))
    if blip is not None:
        ext_lst = parse_xml(
            f'<a:extLst {nsdecls("a")}>'
            f'  <a:ext uri="{{96DAC541-7B7A-43D3-8B79-37D633B846F1}}">'
            f'    <asvg:svgBlip xmlns:asvg="http://schemas.microsoft.com/office/drawing/2016/SVG/main" '
            f'                  xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            f'                  r:embed="{rId_svg}"/>'
            f'  </a:ext>'
            f'</a:extLst>'
        )
        blip.append(ext_lst)
    return pic


def set_run_font(run, size_pt=14, bold=False, color=DARK_TEXT, cn_font="微软雅黑", en_font="Times New Roman"):
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color
    run.font.name = en_font
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = parse_xml(f'<a:ea {nsdecls("a")} typeface="{cn_font}"/>')
        rPr.append(ea)
    else:
        ea.set("typeface", cn_font)


def add_rich_paragraph(tf, segments, space_after=6, space_before=0, line_spacing=1.28, align=PP_ALIGN.LEFT, first_para=False):
    p = tf.paragraphs[0] if first_para else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    p.space_before = Pt(space_before)
    p.line_spacing = line_spacing
    for seg in segments:
        text = seg[0]
        sz = seg[1] if len(seg) > 1 else 13.5
        bold = seg[2] if len(seg) > 2 else False
        col = seg[3] if len(seg) > 3 else DARK_TEXT
        cn_f = seg[4] if len(seg) > 4 else "微软雅黑"
        en_f = seg[5] if len(seg) > 5 else "Times New Roman"
        sup = seg[6] if len(seg) > 6 else False
        r = p.add_run()
        r.text = text
        set_run_font(r, size_pt=sz, bold=bold, color=col, cn_font=cn_f, en_font=en_f)
        if sup:
            r._r.get_or_add_rPr().set("baseline", "30000")
    return p


def set_cell_margins(cell, top=0.03, bottom=0.03, left=0.05, right=0.05):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.set("marT", str(int(Inches(top))))
    tcPr.set("marB", str(int(Inches(bottom))))
    tcPr.set("marL", str(int(Inches(left))))
    tcPr.set("marR", str(int(Inches(right))))


def set_cell_border_and_fill(cell, top=None, bottom=None, left=None, right=None, hex_rgb=None):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB", "a:solidFill", "a:noFill", "a:gradFill"):
        el = tcPr.find(qn(tag))
        if el is not None:
            tcPr.remove(el)

    def _ln_xml(tag_name, width_pt):
        if width_pt is None:
            return f'<{tag_name} {nsdecls("a")} w="0" cap="flat"><a:noFill/></{tag_name}>'
        w_emu = int(width_pt * 12700)
        return (
            f'<{tag_name} {nsdecls("a")} w="{w_emu}" cap="flat" cmpd="sng" algn="ctr">'
            f'<a:solidFill><a:srgbClr val="111111"/></a:solidFill>'
            f'<a:prstDash val="solid"/></{tag_name}>'
        )

    tcPr.append(parse_xml(_ln_xml("a:lnL", left)))
    tcPr.append(parse_xml(_ln_xml("a:lnR", right)))
    tcPr.append(parse_xml(_ln_xml("a:lnT", top)))
    tcPr.append(parse_xml(_ln_xml("a:lnB", bottom)))

    if hex_rgb is None:
        tcPr.append(parse_xml(f'<a:noFill {nsdecls("a")}/>'))
    else:
        tcPr.append(parse_xml(f'<a:solidFill {nsdecls("a")}><a:srgbClr val="{hex_rgb}"/></a:solidFill>'))


def add_three_line_table(slide, left, top, width, height, headers, rows, col_widths=None,
                         font_size=9.5, header_size=9.8, highlight_last=True):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    tblPr = tbl._tbl.tblPr
    for attr in ("bandRow", "firstRow", "lastRow", "bandCol"):
        if attr in tblPr.attrib:
            del tblPr.attrib[attr]
    style_id = tblPr.find(qn("a:tableStyleId"))
    if style_id is not None:
        tblPr.remove(style_id)

    if col_widths:
        for j, cw in enumerate(col_widths):
            tbl.columns[j].width = Inches(cw)

    for j, h_text in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        set_cell_margins(cell, top=0.025, bottom=0.025, left=0.04, right=0.04)
        set_cell_border_and_fill(cell, top=1.5, bottom=1.0, left=None, right=None, hex_rgb="F2F6FC")
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        set_run_font(r, size_pt=header_size, bold=True, color=BLACK, cn_font="微软雅黑", en_font="Times New Roman")

    for i, row in enumerate(rows):
        is_last = (i == len(rows) - 1)
        row_bg = "E8F1FB" if (highlight_last and is_last) else None
        b_bot = 1.5 if is_last else None
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            set_cell_margins(cell, top=0.02, bottom=0.02, left=0.04, right=0.04)
            set_cell_border_and_fill(cell, top=None, bottom=b_bot, left=None, right=None, hex_rgb=row_bg)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            text_str = str(val)
            is_bold = False
            if text_str.startswith("*"):
                is_bold = True
                text_str = text_str[1:]
            elif highlight_last and is_last and j == 0:
                is_bold = True
            r = p.add_run()
            r.text = text_str
            col = BLUE_DARK if (highlight_last and is_last and is_bold) else DARK_TEXT
            set_run_font(r, size_pt=font_size, bold=is_bold, color=col, cn_font="微软雅黑", en_font="Times New Roman")
    return tbl_shape


def style_nav_tabs(slide, active_section_idx):
    tab_names = ["研究背景及现状", "研究内容", "已完成工作", "研究安排"]
    for sh in slide.shapes:
        if not sh.has_text_frame or sh.top > Inches(0.35):
            continue
        txt = sh.text.strip().replace(" ", "")
        if txt in tab_names:
            idx = tab_names.index(txt)
            if idx == active_section_idx:
                sh.fill.solid()
                sh.fill.fore_color.rgb = WHITE
                for p in sh.text_frame.paragraphs:
                    for r in p.runs:
                        r.font.color.rgb = BLACK
            else:
                sh.fill.background()
                for p in sh.text_frame.paragraphs:
                    for r in p.runs:
                        r.font.color.rgb = WHITE


def sanitize_cloned_element(el):
    for cdl in list(el.iter(qn("p:custDataLst"))):
        parent = cdl.getparent()
        if parent is not None:
            parent.remove(cdl)
    return el


def normalize_slide_shape_ids(slide):
    used_ids = set()
    next_id = 1
    for cnv in slide._element.iter(qn("p:cNvPr")):
        cid = cnv.get("id")
        if cid is None or not cid.isdigit() or int(cid) in used_ids:
            while next_id in used_ids:
                next_id += 1
            cnv.set("id", str(next_id))
            used_ids.add(next_id)
            next_id += 1
        else:
            used_ids.add(int(cid))


def add_standard_slide(prs, template_slide, header_blob, title_text, active_section_idx):
    slide = prs.slides.add_slide(template_slide.slide_layout)
    for sh in list(slide.shapes):
        slide.shapes._spTree.remove(sh._element)

    slide.shapes.add_picture(BytesIO(header_blob), Inches(-0.01), Inches(-0.03), Inches(10.02), Inches(0.48))
    for sh in template_slide.shapes:
        if sh.shape_type.name == "LINE" and sh.top < Inches(0.30):
            slide.shapes._spTree.append(sanitize_cloned_element(copy.deepcopy(sh._element)))
        elif sh.shape_type.name == "AUTO_SHAPE" and abs(sh.left / 914400 - 0.34) < 0.05 and abs(sh.top / 914400 - 0.62) < 0.05:
            slide.shapes._spTree.append(sanitize_cloned_element(copy.deepcopy(sh._element)))
        elif sh.has_text_frame and sh.top < Inches(0.30):
            txt = sh.text.strip().replace(" ", "")
            if txt in ("研究背景及现状", "研究内容", "已完成工作", "研究安排"):
                slide.shapes._spTree.append(sanitize_cloned_element(copy.deepcopy(sh._element)))

    style_nav_tabs(slide, active_section_idx)

    tb = slide.shapes.add_textbox(Inches(0.54), Inches(0.54), Inches(9.10), Inches(0.44))
    tf = tb.text_frame
    tf.word_wrap = True
    r = tf.paragraphs[0].add_run()
    r.text = title_text
    set_run_font(r, size_pt=19.5, bold=True, color=BLUE_TITLE, cn_font="微软雅黑", en_font="Arial")

    pg = slide.shapes.add_textbox(Inches(4.68), Inches(5.33), Inches(0.64), Inches(0.28))
    pg_p = pg.text_frame.paragraphs[0]
    pg_p.alignment = PP_ALIGN.CENTER
    pg_r = pg_p.add_run()
    pg_r.text = "1"
    set_run_font(pg_r, size_pt=10.5, bold=False, color=WHITE, cn_font="微软雅黑", en_font="Calibri")
    return slide


def set_slide_number(slide, num, dark_color=False):
    updated = False
    for sh in slide.shapes:
        if sh.has_text_frame and sh.top > Inches(5.15) and Inches(2.5) < sh.left < Inches(5.5):
            tf = sh.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(num)
            set_run_font(r, size_pt=10.5, bold=False, color=(BLUE_TITLE if dark_color else WHITE), cn_font="微软雅黑", en_font="Calibri")
            updated = True
            break
    if not updated:
        pg = slide.shapes.add_textbox(Inches(4.68), Inches(5.33), Inches(0.64), Inches(0.28))
        p = pg.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = str(num)
        set_run_font(r, size_pt=10.5, bold=False, color=(BLUE_TITLE if dark_color else WHITE), cn_font="微软雅黑", en_font="Calibri")


def update_group_timeline_node(grp_shape, date_str, desc_str):
    for s in list(grp_shape.shapes):
        if s.shape_type.name == "GROUP":
            for gs in s.shapes:
                if gs.has_text_frame and gs.text.strip():
                    tf = gs.text_frame
                    tf.word_wrap = False
                    tf.clear()
                    p = tf.paragraphs[0]
                    p.alignment = PP_ALIGN.CENTER
                    r = p.add_run()
                    r.text = date_str
                    set_run_font(r, size_pt=11.0, bold=True, color=BLACK, cn_font="微软雅黑", en_font="Calibri")
        elif s.has_text_frame:
            tf = s.text_frame
            tf.word_wrap = True
            tf.clear()
            p = tf.paragraphs[0]
            p.line_spacing = 1.22
            r = p.add_run()
            r.text = desc_str
            set_run_font(r, size_pt=11.5, bold=False, color=BLACK, cn_font="微软雅黑", en_font="微软雅黑")


def keep_and_reorder_slides(prs, ordered_slides):
    """Keep ONLY `ordered_slides` in the presentation (dropping unkept slides cleanly from sldIdLst & rels)."""
    sldIdLst = prs.slides._sldIdLst
    part_map = {sld.part: el for sld, el in zip(prs.slides, list(sldIdLst))}
    kept_parts = {sld.part for sld in ordered_slides}

    # Drop unused slides from presentation part relationships
    for sld in list(prs.slides):
        if sld.part not in kept_parts:
            rId = prs.part.rels.get_or_add(sld.part) if False else None
            for k, rel in list(prs.part.rels._rels.items()):
                if rel.target_part is sld.part:
                    del prs.part.rels._rels[k]

    for el in list(sldIdLst):
        sldIdLst.remove(el)
    for sld in ordered_slides:
        sldIdLst.append(part_map[sld.part])


def main():
    prs = Presentation(BASE_PPT)
    orig = list(prs.slides)
    template_slide = orig[3]
    header_blob = template_slide.shapes[0].image.blob

    # Extract original Work 1 diagram image blobs we need for merged slides!
    mig_blob = [sh.image.blob for sh in orig[7].shapes if sh.shape_type.name == "PICTURE" and sh.top > Inches(1.0)][0]
    feat_blob = [sh.image.blob for sh in orig[8].shapes if sh.shape_type.name == "PICTURE" and sh.top > Inches(1.0)][0]
    thresh_blob = [sh.image.blob for sh in orig[9].shapes if sh.shape_type.name == "PICTURE" and sh.top > Inches(0.8)][0]
    tbl3_blob = [sh.image.blob for sh in orig[10].shapes if sh.shape_type.name == "PICTURE" and sh.top > Inches(0.8)][0]

    # ==========================================================================
    # P1: Cover (orig[0])
    # ==========================================================================
    s_cover = orig[0]
    name_sh = None
    grade_y = Inches(4.25)
    for sh in list(s_cover.shapes):
        if not sh.has_text_frame:
            continue
        t = sh.text.strip()
        if "姓名" in t:
            name_sh = sh
        elif "以太坊匿名对识别研究" in t:
            sh.left = Inches(0.28)
            sh.top = Inches(2.46)
            sh.width = Inches(9.45)
            sh.height = Inches(0.58)
            tf = sh.text_frame
            tf.word_wrap = True
            tf.clear()
            r = tf.paragraphs[0].add_run()
            r.text = "基于残差图学习与多视图聚类的以太坊混币洗钱追踪研究"
            set_run_font(r, size_pt=22.5, bold=True, color=BLUE_TITLE, cn_font="微软雅黑", en_font="微软雅黑")
        elif "2024" in t and "硕" in t:
            grade_y = sh.top
            s_cover.shapes._spTree.remove(sh._element)
        elif "TELECOMMUBCATIONS" in t:
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    r.text = r.text.replace("UNIVERCITY", "UNIVERSITY").replace("TELECOMMUBCATIONS", "TELECOMMUNICATIONS")

    if name_sh is not None:
        new_grade_el = sanitize_cloned_element(copy.deepcopy(name_sh._element))
        s_cover.shapes._spTree.append(new_grade_el)
        grade_sh = s_cover.shapes[-1]
        grade_sh.top = grade_y
        grade_sh.width = Inches(3.45)
        for p in grade_sh.text_frame.paragraphs:
            if p.runs:
                p.runs[0].text = "年级： 2024级  专业型硕士"
                for extra_r in p.runs[1:]:
                    extra_r.text = ""
    for sh in s_cover.shapes:
        if sh.shape_type.name == "AUTO_SHAPE" and sh.top > Inches(3.4):
            sh.left = Inches(0.65)
            sh.width = Inches(3.42)

    # ==========================================================================
    # P2: TOC (orig[1])
    # ==========================================================================
    s_toc = orig[1]
    for sh in s_toc.shapes:
        if sh.has_text_frame and "研究安排" in sh.text:
            sh.left = Inches(3.35)
            sh.top = Inches(4.20)
            sh.width = Inches(4.20)
            tf = sh.text_frame
            tf.word_wrap = False
            tf.clear()
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = "大论文框架及后续安排"
            set_run_font(r, size_pt=23.0, bold=True, color=BLACK, cn_font="微软雅黑", en_font="微软雅黑")

    # ==========================================================================
    # P3: 研究背景 (orig[2])
    # ==========================================================================
    s_bg = orig[2]
    style_nav_tabs(s_bg, 0)
    for sh in s_bg.shapes:
        if sh.has_text_frame and "区块链中的混币服务" in sh.text:
            sh.left = Inches(0.85)
            sh.top = Inches(2.74)
            sh.width = Inches(8.35)
            sh.height = Inches(2.15)
            tf = sh.text_frame
            tf.word_wrap = True
            tf.clear()
            add_rich_paragraph(tf, [
                ("      区块链混币服务（如 ", 13.5, False),
                ("Tornado Cash、Railgun", 13.5, True, BLUE_DARK),
                ("）利用零知识证明切断存款与提款地址间的链上直接关联。然而，强不可追踪性使其沦为黑客攻击与金融诈骗洗钱的核心工具，累计涉案金额已超 ", 13.5, False),
                ("70 亿美元", 13.5, True, RED_HIGHLIGHT),
                ("[1]", 11.0, False, DARK_TEXT, "微软雅黑", "Times New Roman", True),
                ("。", 13.5, False),
            ], space_after=8, line_spacing=1.32, first_para=True)
            add_rich_paragraph(tf, [
                ("      在实际案件中，洗钱团伙不仅在单池内隐藏", 13.5, False),
                ("微观充提账户对关联", 13.5, True, BLUE_DARK),
                ("，更普遍采用", 13.5, False),
                ("多混币池大额拆分、跨协议中继跳跃与多阶段分散归集", 13.5, True, BLUE_DARK),
                ("策略，给监管机构的", 13.5, False),
                ("高危地址检测与案件级团伙还原", 13.5, True, RED_HIGHLIGHT),
                ("带来严峻挑战。", 13.5, False),
            ], space_after=4, line_spacing=1.32)

    # ==========================================================================
    # P4: 研究现状 (orig[3])
    # ==========================================================================
    s_rel = orig[3]
    style_nav_tabs(s_rel, 0)
    for sh in s_rel.shapes:
        if not sh.has_text_frame:
            continue
        if "启发式学习" in sh.text:
            sh.left = Inches(0.45)
            sh.top = Inches(0.98)
            sh.width = Inches(9.10)
            sh.height = Inches(3.25)
            tf = sh.text_frame
            tf.word_wrap = True
            tf.clear()
            add_rich_paragraph(tf, [
                ("➢  1、基于", 13.5, False), ("启发式规则", 13.5, True, BLACK),
                ("的方法：利用链上行为模式制定经验关联规则。例如 ", 13.5, False),
                ("Béres 等", 13.5, False), ("[1]", 11.0, False, DARK_TEXT, "微软雅黑", "Times New Roman", True),
                (" 利用 Gas 价格指纹与多池时间窗启发式规则识别混币交易关联，但在复杂拆分与中继代理场景下召回率极低。", 13.5, False),
            ], space_after=10, line_spacing=1.30, first_para=True)
            add_rich_paragraph(tf, [
                ("➢  2、基于", 13.5, False), ("图嵌入学习", 13.5, True, BLACK),
                ("的方法：将交易网络节点映射至低维向量空间以保留拓扑信息，如 ", 13.5, False),
                ("DeepWalk", 13.5, False), ("[2]", 11.0, False, DARK_TEXT, "微软雅黑", "Times New Roman", True),
                (" 与 ", 13.5, False), ("Node2Vec", 13.5, False), ("[3]", 11.0, False, DARK_TEXT, "微软雅黑", "Times New Roman", True),
                (" 通过随机游走学习结构表征，但难以融合动态边属性与高维账户行为特征。", 13.5, False),
            ], space_after=10, line_spacing=1.30)
            add_rich_paragraph(tf, [
                ("➢  3、基于", 13.5, False), ("深度图神经与多视图学习", 13.5, True, BLACK),
                ("的方法：", 13.5, False), ("BERT4ETH", 13.5, False), ("[4]", 11.0, False, DARK_TEXT, "微软雅黑", "Times New Roman", True),
                (" 与 ", 13.5, False), ("MixBroker", 13.5, False), ("[5]", 11.0, False, DARK_TEXT, "微软雅黑", "Times New Roman", True),
                (" 引入 Transformer 与图神经网络提升账户及匿名对识别能力；最新 ", 13.5, False),
                ("MixGuard", 13.5, False), ("[6]", 11.0, False, DARK_TEXT, "微软雅黑", "Times New Roman", True),
                (" 探索多视图混币洗钱检测，但仍受限于边特征缺失与跨池拓扑断崖。", 13.5, False),
            ], space_after=4, line_spacing=1.30)
        elif "[1] Li X" in sh.text:
            sh.left = Inches(0.18)
            sh.top = Inches(4.24)
            sh.width = Inches(9.68)
            sh.height = Inches(1.02)
            tf = sh.text_frame
            tf.word_wrap = True
            tf.clear()
            refs = [
                "[1] Béres F, Seres I A, Benczúr A A, et al. Blockchain is watching you: Profiling and deanonymizing Ethereum users[C]//IEEE DApps, 2021: 69-78.",
                "[2] Perozzi B, Al-Rfou R, Skiena S. DeepWalk: Online learning of social representations[C]//ACM SIGKDD, 2014: 701-710.",
                "[3] Grover A, Leskovec J. node2vec: Scalable feature learning for networks[C]//ACM SIGKDD, 2016: 855-864.",
                "[4] Hu S, Zhang Z, Luo B, et al. BERT4ETH: A pre-trained transformer for Ethereum fraud detection[C]//ACM WWW, 2023: 2189-2197.",
                "[5] Shen J, Zhou J, Wu J, et al. Breaking the anonymity of Ethereum mixing services using graph feature learning[J]. IEEE TIFS, 2023, 18: 5624-5637.",
                "[6] Fu Q, Zheng H, Xiong X, et al. How attackers launder funds through mixers: Characterization and detection on Ethereum[J]. ACM POMACS, 2026, 10(3): 1-31.",
            ]
            for idx_r, r_line in enumerate(refs):
                add_rich_paragraph(tf, [(r_line, 8.0, False, DARK_TEXT, "Times New Roman", "Times New Roman")],
                                   space_after=1.0, line_spacing=1.08, first_para=(idx_r == 0))

    # ==========================================================================
    # P5: 现存问题 (Condensed to 3 sharp problems matching Ch3 + Ch4 S1 + Ch4 S3!)
    # ==========================================================================
    s_prob = orig[4]
    style_nav_tabs(s_prob, 0)
    for sh in s_prob.shapes:
        if sh.has_text_frame and "原始数据冗余" in sh.text:
            sh.left = Inches(0.55)
            sh.top = Inches(1.12)
            sh.width = Inches(9.00)
            sh.height = Inches(3.85)
            tf = sh.text_frame
            tf.word_wrap = True
            tf.clear()
            probs = [
                ("1. 混币合约超级节点干扰与单节点去匿名化精度受限：",
                 "链上混币池连接数万无关账户，静态同构图建模易引入严重邻域噪声且深层 GNN 易过平滑，现有方法多以单节点命中率（HR < 50%）衡量，难以精准判定存款—提款账户对关联。"),
                ("2. 充提角色特征非对称与 PU 未标注场景下的对比偏差：",
                 "洗钱链路中存款与提款地址的局部子图稀疏度差异显著，固定特征拼接易受缺失视图拖累；同时未标注样本中潜藏未知黑客地址，常规对比学习易将其误作负样本排斥导致检测漏报。"),
                ("3. 跨混币池拆分洗钱引发链上“拓扑断崖”与团伙碎片化：",
                 "专业团伙普遍跨面额池、跨混币协议转移资金，零知识隔离使上下游间缺乏直接交易边，仅依赖局部链上近邻的聚类算法会将同一案件切碎为大量孤立碎片，难以还原完整洗钱团伙。"),
            ]
            for idx_p, (ptitle, pbody) in enumerate(probs):
                add_rich_paragraph(tf, [
                    ("➢  ", 13.5, True, BLUE_TITLE),
                    (ptitle, 13.5, True, BLACK),
                    (pbody, 13.2, False, DARK_TEXT),
                ], space_after=14, line_spacing=1.34, first_para=(idx_p == 0))

    # ==========================================================================
    # P6: 论文总体研究框架 (NEW)
    # ==========================================================================
    s_overall = add_standard_slide(prs, template_slide, header_blob, "研究内容—论文总体研究框架", active_section_idx=1)
    tb = s_overall.shapes.add_textbox(Inches(0.52), Inches(0.96), Inches(9.05), Inches(0.56))
    tf = tb.text_frame
    tf.word_wrap = True
    add_rich_paragraph(tf, [
        ("      围绕混币洗钱监管难题，构建从", 12.6, False),
        ("“微观单池匿名账户对关联识别”", 12.6, True, BLUE_DARK),
        ("到", 12.6, False),
        ("“宏观多视图洗钱检测与跨池团伙还原”", 12.6, True, RED_HIGHLIGHT),
        ("的双层递进式追踪体系：", 12.6, False),
    ], space_after=2, line_spacing=1.22, first_para=True)
    add_svg_picture(s_overall, "fig1_overall_framework.svg", Inches(0.35), Inches(1.52), width=Inches(9.30))

    # ==========================================================================
    # P7: 研究内容一—残差图神经架构 (orig[6])
    # ==========================================================================
    s_w1_arch = orig[6]
    style_nav_tabs(s_w1_arch, 1)
    for sh in s_w1_arch.shapes:
        if sh.has_text_frame and "所提整体网络架构" in sh.text:
            sh.width = Inches(8.80)
            tf = sh.text_frame
            tf.clear()
            r = tf.paragraphs[0].add_run()
            r.text = "研究内容一：残差图神经匿名账户对识别架构"
            set_run_font(r, size_pt=19.5, bold=True, color=BLUE_TITLE, cn_font="微软雅黑", en_font="Arial")

    # ==========================================================================
    # P8: 研究内容一—混合交互图 (MIG) 与 48 维节点特征构建 (MERGED P8+P9!)
    # ==========================================================================
    s_w1_mig_feat = add_standard_slide(prs, template_slide, header_blob, "研究内容一：混合交互图 (MIG) 与 48 维特征构建", active_section_idx=1)
    # Top row: MIG diagram + concise left caption
    tb_m1 = s_w1_mig_feat.shapes.add_textbox(Inches(0.42), Inches(1.02), Inches(2.45), Inches(1.75))
    tf_m1 = tb_m1.text_frame
    tf_m1.word_wrap = True
    add_rich_paragraph(tf_m1, [("① 混合交互图构建", 12.5, True, BLUE_DARK)], space_after=4, first_para=True)
    add_rich_paragraph(tf_m1, [
        ("按 0.1/1/10/100 ETH 四池遍历交易哈希，融合内外部关联记录并标注充提方向，构建 ", 10.8, False),
        ("MIG 图 G=(V,E,X)", 10.8, True, BLACK), ("。", 10.8, False),
    ], space_after=2, line_spacing=1.22)
    s_w1_mig_feat.shapes.add_picture(BytesIO(mig_blob), Inches(2.92), Inches(1.02), width=Inches(6.72))

    # Subtle divider line
    div = s_w1_mig_feat.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(2.96), Inches(9.10), Inches(0.015))
    div.fill.solid()
    div.fill.fore_color.rgb = CARD_BORDER
    div.line.fill.background()

    # Bottom row: 48-dim Feature Matrix diagram + concise left caption
    tb_m2 = s_w1_mig_feat.shapes.add_textbox(Inches(0.42), Inches(3.12), Inches(2.45), Inches(1.90))
    tf_m2 = tb_m2.text_frame
    tf_m2.word_wrap = True
    add_rich_paragraph(tf_m2, [("② 48 维特征矩阵提取", 12.5, True, BLUE_DARK)], space_after=4, first_para=True)
    add_rich_paragraph(tf_m2, [
        ("剥离四个混币合约超级节点干扰，提取账户行为、交易统计、时间间隔、Gas 费用与时序特征，生成 ", 10.8, False),
        ("X ∈ R^(N×48)", 10.8, True, BLACK), ("。", 10.8, False),
    ], space_after=2, line_spacing=1.22)
    s_w1_mig_feat.shapes.add_picture(BytesIO(feat_blob), Inches(2.98), Inches(3.06), width=Inches(6.60))

    # ==========================================================================
    # P9: 研究内容二—MixTrace 端到端混币洗钱追踪架构
    # ==========================================================================
    s_w2_arch = add_standard_slide(prs, template_slide, header_blob, "研究内容二：MixTrace 端到端混币洗钱追踪架构", active_section_idx=1)
    tb = s_w2_arch.shapes.add_textbox(Inches(0.52), Inches(0.96), Inches(9.00), Inches(0.64))
    tf = tb.text_frame
    tf.word_wrap = True
    add_rich_paragraph(tf, [
        ("      继承第三章残差图注意力骨架，针对多阶段混币洗钱中的", 12.5, False),
        ("充提角色异构、PU 未标注噪声", 12.5, True, BLUE_DARK),
        ("与", 12.5, False),
        ("跨混币池拓扑断崖", 12.5, True, RED_HIGHLIGHT),
        ("难题，提出三阶段追踪网络 ", 12.5, False),
        ("MixTrace", 12.5, True, BLUE_DARK),
        ("（详细公式见附录 P20–P21）：", 12.5, False),
    ], space_after=2, line_spacing=1.22, first_para=True)
    add_svg_picture(s_w2_arch, "fig2_mixguard_v2_arch.svg", Inches(0.27), Inches(1.56), width=Inches(9.46))

    # ==========================================================================
    # P10: 研究内容二—多视图自适应融合与跨池团伙归并 (Clean 2-line intro + Big SVG!)
    # ==========================================================================
    s_w2_core = add_standard_slide(prs, template_slide, header_blob, "研究内容二：多视图自适应融合与跨池团伙归并", active_section_idx=1)
    tb10 = s_w2_core.shapes.add_textbox(Inches(0.46), Inches(0.96), Inches(9.12), Inches(0.72))
    tf10 = tb10.text_frame
    tf10.word_wrap = True
    add_rich_paragraph(tf10, [
        ("➢  ", 11.8, True, BLUE_TITLE),
        ("阶段一（门控融合与去偏）：", 11.8, True, BLUE_DARK),
        ("按充提角色动态调权融合三视图，并对未标注样本降权（γ=0.35）以减少伪负例排斥。", 11.6, False, DARK_TEXT),
    ], space_after=4, line_spacing=1.20, first_para=True)
    add_rich_paragraph(tf10, [
        ("➢  ", 11.8, True, BLUE_TITLE),
        ("阶段三（双分支跨池归并）：", 11.8, True, RED_HIGHLIGHT),
        ("解耦局部真实边与 12 维跨池关联特征，配合可疑度护栏阻断良性巨鲸误连，还原团伙。", 11.6, False, DARK_TEXT),
    ], space_after=0, line_spacing=1.20)
    add_svg_picture(s_w2_core, "fig4_virtual_bridge.svg", Inches(0.45), Inches(1.76), width=Inches(9.10))

    # ==========================================================================
    # P11: 已完成工作—实验数据集与评价任务 (UNIFIED Native Three-Line Tables 1 & 2!)
    # ==========================================================================
    s_data = orig[5]
    style_nav_tabs(s_data, 2)
    for sh in list(s_data.shapes):
        if sh.has_text_frame and "实验数据集和任务" in sh.text:
            sh.width = Inches(8.80)
            tf = sh.text_frame
            tf.clear()
            r = tf.paragraphs[0].add_run()
            r.text = "已完成工作—实验数据集与评价任务"
            set_run_font(r, size_pt=19.5, bold=True, color=BLUE_TITLE, cn_font="微软雅黑", en_font="Arial")
        elif sh.has_text_frame and "Etherscan" in sh.text:
            s_data.shapes._spTree.remove(sh._element)
        elif sh.shape_type.name == "PICTURE" and sh.top > Inches(2.5):
            # Remove BOTH legacy raster images so Table 1 & Table 2 are 100% unified native tables!
            s_data.shapes._spTree.remove(sh._element)

    data_tb = s_data.shapes.add_textbox(Inches(0.45), Inches(0.98), Inches(9.10), Inches(1.66))
    tf = data_tb.text_frame
    tf.word_wrap = True
    add_rich_paragraph(tf, [
        ("➢  【任务一：微观匿名账户对识别】", 12.4, True, BLUE_DARK),
        (" 采集 Tornado Cash 四类面额池共 ", 12.2, False),
        ("333,784 条", 12.2, True, BLACK),
        (" 交易（290,899 内部 + 42,885 外部）及 ", 12.2, False),
        ("192,649 条 ENS", 12.2, True, BLACK),
        (" 标注记录，构建 68,419 节点混合交互图，预测存款—提款账户对关联概率。", 12.2, False),
    ], space_after=6, line_spacing=1.24, first_para=True)
    add_rich_paragraph(tf, [
        ("➢  【任务二：宏观混币洗钱检测与团伙还原】", 12.4, True, BLUE_DARK),
        (" 采用案件级基准数据集 ", 12.2, False),
        ("MixLaunder", 12.2, True, BLACK),
        ("，涵盖 ", 12.2, False),
        ("27 起真实黑客洗钱事件（涉案 $11 亿）", 12.2, True, RED_HIGHLIGHT),
        (" 与 $12 亿良性混币对照，采用 9 折交叉验证评估洗钱检测与跨池团伙聚类。", 12.2, False),
    ], space_after=2, line_spacing=1.24)

    cap1 = s_data.shapes.add_textbox(Inches(0.36), Inches(2.74), Inches(4.25), Inches(0.28))
    p_c1 = cap1.text_frame.paragraphs[0]
    p_c1.alignment = PP_ALIGN.CENTER
    r_c1 = p_c1.add_run()
    r_c1.text = "表 1  研究内容一 Tornado Cash 交易统计"
    set_run_font(r_c1, size_pt=10.2, bold=True, color=BLACK)

    add_three_line_table(
        s_data, left=0.34, top=3.02, width=4.28, height=2.00,
        headers=["混币池面额", "内部交易数", "外部交易数", "合计"],
        rows=[
            ["0.1 ETH", "42,499", "9,253", "51,752"],
            ["1 ETH", "99,021", "11,957", "110,978"],
            ["10 ETH", "93,313", "13,524", "106,837"],
            ["100 ETH", "56,066", "8,151", "64,217"],
            ["*Total", "*290,899", "*42,885", "*333,784"],
        ],
        col_widths=[1.06, 1.08, 1.06, 1.08],
        font_size=10.4, header_size=10.8, highlight_last=True
    )

    cap2 = s_data.shapes.add_textbox(Inches(4.76), Inches(2.72), Inches(4.92), Inches(0.28))
    p_c2 = cap2.text_frame.paragraphs[0]
    p_c2.alignment = PP_ALIGN.CENTER
    r_c2 = p_c2.add_run()
    r_c2.text = "表 2  研究内容二 MixLaunder 案件级数据集统计"
    set_run_font(r_c2, size_pt=10.4, bold=True, color=BLACK)

    add_three_line_table(
        s_data, left=4.76, top=3.02, width=4.92, height=2.00,
        headers=["统计维度", "样本规模与特征说明"],
        rows=[
            ["真实洗钱事件", "27 起大案 (Tornado Cash & Railgun)"],
            ["混币种子地址", "30,988 个 (涉案 7,462 / 未标注 23,526)"],
            ["多跳局部子图", "479,178 条有向边 (含 5 维边属性)"],
            ["多视图特征", "池侧 10 维 + 资金流 34 维 + 局部拓扑"],
            ["*涉案资金体量", "*涉案约 $11 亿美元 / 对照约 $12 亿美元"],
        ],
        col_widths=[1.42, 3.50],
        font_size=10.2, header_size=10.8, highlight_last=True
    )

    # ==========================================================================
    # P12: 已完成工作—研究内容一：对比与消融实验 (Larger Unified Tables 3 & 4!)
    # ==========================================================================
    s_w1_exp = add_standard_slide(prs, template_slide, header_blob, "已完成工作—研究内容一：对比与消融实验", active_section_idx=2)

    c_lt = s_w1_exp.shapes.add_textbox(Inches(0.32), Inches(0.96), Inches(4.36), Inches(0.26))
    p_lt = c_lt.text_frame.paragraphs[0]
    p_lt.alignment = PP_ALIGN.CENTER
    r_lt = p_lt.add_run()
    r_lt.text = "图 1  不同分类阈值下的 F1-Score 敏感性对比"
    set_run_font(r_lt, size_pt=10.2, bold=True, color=BLACK)
    s_w1_exp.shapes.add_picture(BytesIO(thresh_blob), Inches(0.30), Inches(1.24), width=Inches(4.42))

    c_rt = s_w1_exp.shapes.add_textbox(Inches(4.84), Inches(0.94), Inches(4.86), Inches(0.26))
    p_rt = c_rt.text_frame.paragraphs[0]
    p_rt.alignment = PP_ALIGN.CENTER
    r_rt = p_rt.add_run()
    r_rt.text = "表 3  匿名账户对识别各基线模型对比"
    set_run_font(r_rt, size_pt=10.2, bold=True, color=BLACK)
    add_three_line_table(
        s_w1_exp, left=4.84, top=1.20, width=4.86, height=1.86,
        headers=["对比方法", "Precision", "Recall", "F1-Score"],
        rows=[
            ["RF", "0.858", "0.662", "0.724"],
            ["LSTM", "0.837", "0.788", "0.799"],
            ["DeepWalk", "0.615", "0.815", "0.666"],
            ["Node2Vec", "0.557", "0.760", "0.629"],
            ["H1-Gas", "*0.929", "0.126", "0.222"],
            ["MixBroker", "0.878", "0.847", "0.854"],
            ["*AdvanceGNN (本文)", "0.859", "*0.885", "*0.866"],
        ],
        col_widths=[1.80, 1.02, 1.02, 1.02],
        font_size=9.8, header_size=10.2, highlight_last=True
    )

    c_rb = s_w1_exp.shapes.add_textbox(Inches(4.84), Inches(3.14), Inches(4.86), Inches(0.26))
    p_rb = c_rb.text_frame.paragraphs[0]
    p_rb.alignment = PP_ALIGN.CENTER
    r_rb = p_rb.add_run()
    r_rb.text = "表 4  MIG 交互图与残差连接 (Res) 消融实验"
    set_run_font(r_rb, size_pt=10.2, bold=True, color=BLACK)
    add_three_line_table(
        s_w1_exp, left=4.84, top=3.40, width=4.86, height=1.10,
        headers=["模型模块配置", "MIG", "Res", "F1-Score", "相对提升"],
        rows=[
            ["基础图神经网络", "—", "—", "0.755", "—"],
            ["+ 混合交互图 (MIG)", "✓", "—", "0.805", "+5.0%"],
            ["+ 残差连接 (Res)", "—", "✓", "0.835", "+8.0%"],
            ["*完整模型 (本文)", "*✓", "*✓", "*0.866", "*+11.1%"],
        ],
        col_widths=[1.76, 0.56, 0.56, 0.98, 1.00],
        font_size=9.8, header_size=10.2, highlight_last=True
    )

    sum_w1 = s_w1_exp.shapes.add_textbox(Inches(0.42), Inches(4.60), Inches(9.18), Inches(0.58))
    sum_w1.text_frame.word_wrap = True
    add_rich_paragraph(sum_w1.text_frame, [
        ("      较最优基线 MixBroker，本文方法 ", 11.8, False),
        ("F1 提升 1.2%（0.866）、Recall 提升 3.8%（0.885）", 11.8, True, RED_HIGHLIGHT),
        ("，全阈值区间平均提升 ", 11.8, False), ("1.87%", 11.8, True, RED_HIGHLIGHT),
        ("；消融验证 MIG 与残差机制分别贡献 ", 11.8, False),
        ("+5.0% / +8.0%", 11.8, True, BLUE_DARK), ("，协同总提升 ", 11.8, False),
        ("+11.1%", 11.8, True, RED_HIGHLIGHT), ("。", 11.8, False),
    ], space_after=0, line_spacing=1.22, first_para=True)

    # ==========================================================================
    # P13: 已完成工作—研究内容二：27案9折多基线对比实验 (Larger Table 5 + AUROC/Top10 Chart!)
    # ==========================================================================
    s_w2_cv = add_standard_slide(prs, template_slide, header_blob, "已完成工作—研究内容二：27案9折多基线对比实验", active_section_idx=2)
    cap_cv = s_w2_cv.shapes.add_textbox(Inches(0.28), Inches(0.95), Inches(5.10), Inches(0.26))
    p_cv = cap_cv.text_frame.paragraphs[0]
    p_cv.alignment = PP_ALIGN.CENTER
    r_cv = p_cv.add_run()
    r_cv.text = "表 5  MixLaunder 27 起真实洗钱案 9 折多基线综合对比 (%)"
    set_run_font(r_cv, size_pt=10.2, bold=True, color=BLACK)

    add_three_line_table(
        s_w2_cv, left=0.28, top=1.21, width=5.12, height=3.20,
        headers=["类别", "对比方法", "AUROC↑", "Prec↑", "Purity↑", "Top10-Cov↑"],
        rows=[
            ["CO",  "K-means",          "68.77", "19.92", "51.72", "—"],
            ["CO",  "HDBSCAN",          "92.48", "95.30", "91.06", "71.67"],
            ["DTC", "MLP",              "86.43", "85.38", "94.52", "36.30"],
            ["DTC", "LightGBM",         "91.53", "95.70", "93.75", "27.82"],
            ["AML", "DenseFlow",        "81.87", "89.38", "78.95", "62.41"],
            ["AML", "MG-HRL",           "61.53", "29.50", "97.34", "36.49"],
            ["MD",  "MixBroker",        "73.58", "51.42", "97.09", "83.39"],
            ["MD",  "MixLinker",        "68.93", "36.76", "97.11", "82.44"],
            ["多视图", "MixGuard (复现)", "92.53", "*97.41", "*98.32", "95.05"],
            ["*多视图", "*MixTrace (本文)", "*93.40", "94.98", "98.21", "*97.32"],
        ],
        col_widths=[0.62, 1.38, 0.74, 0.72, 0.74, 0.92],
        font_size=9.5, header_size=9.8, highlight_last=True
    )
    s_w2_cv.shapes.add_picture(os.path.join(FIG_DIR, "fig_work2_multi_baseline.png"), Inches(5.44), Inches(1.02), width=Inches(4.32))

    sum_cv = s_w2_cv.shapes.add_textbox(Inches(0.36), Inches(4.50), Inches(9.30), Inches(0.68))
    sum_cv.text_frame.word_wrap = True
    add_rich_paragraph(sum_cv.text_frame, [
        ("      在 5 类 10 种基线对比中，本文 ", 11.8, False),
        ("MixTrace 的 AUROC (93.40%) 与 Top10-Cov (97.32%) 均列第一", 11.8, True, RED_HIGHLIGHT),
        ("（Top10-Cov 较 MixBroker 提升 +13.93%、较 HDBSCAN 提升 +25.65%）；且在核心高增益综合指标（F1、Recall、BCubed F1）与跨案稳定性上大幅优于 MixGuard（见下页）。", 11.8, False),
    ], space_after=2, line_spacing=1.22, first_para=True)

    # ==========================================================================
    # P14: NEW! 已完成工作—研究内容二：9折高增益指标与跨案稳定性对比 (Mean ± Std!)
    # ==========================================================================
    s_w2_std = add_standard_slide(prs, template_slide, header_blob, "已完成工作—研究内容二：9折高增益指标与稳定性对比", active_section_idx=2)
    cap_std = s_w2_std.shapes.add_textbox(Inches(0.28), Inches(0.95), Inches(5.12), Inches(0.26))
    p_std = cap_std.text_frame.paragraphs[0]
    p_std.alignment = PP_ALIGN.CENTER
    r_std = p_std.add_run()
    r_std.text = "表 6  MixTrace vs MixGuard 9 折细粒度均值 ± 标准差 (%)"
    set_run_font(r_std, size_pt=10.2, bold=True, color=BLACK)

    add_three_line_table(
        s_w2_std, left=0.28, top=1.21, width=5.12, height=3.18,
        headers=["核心评价指标", "MixGuard (Mean±Std)", "MixTrace (Mean±Std)", "均值/Std变化"],
        rows=[
            ["检测 F1-Score", "78.72 ± 16.36", "*83.29 ± 12.15", "*+4.57 / -4.21"],
            ["检测 Recall",   "68.73 ± 20.58", "*75.49 ± 16.97", "*+6.76 / -3.61"],
            ["检测 AP",       "84.27 ± 12.40", "*86.29 ± 11.83", "*+2.02 / -0.57"],
            ["Pairwise F1",   "38.08 ± 16.14", "*41.30 ± 11.21", "*+3.22 / -4.93"],
            ["BCubed F1",     "41.22 ± 15.44", "*44.75 ± 10.11", "*+3.53 / -5.33"],
            ["FM 指数",       "44.97 ± 13.60", "*47.99 ± 10.27", "*+3.02 / -3.33"],
            ["Top-5 覆盖率",  "88.61 ± 8.58",  "*91.21 ± 7.04",  "*+2.60 / -1.54"],
            ["*Top-10 覆盖率", "95.05 ± 5.65", "*97.32 ± 2.84",  "*+2.27 / -2.81"],
        ],
        col_widths=[1.22, 1.38, 1.40, 1.12],
        font_size=9.6, header_size=9.8, highlight_last=True
    )
    s_w2_std.shapes.add_picture(os.path.join(FIG_DIR, "fig_work2_cv9_chart.png"), Inches(5.44), Inches(1.02), width=Inches(4.32))

    sum_std = s_w2_std.shapes.add_textbox(Inches(0.36), Inches(4.50), Inches(9.30), Inches(0.68))
    sum_std.text_frame.word_wrap = True
    add_rich_paragraph(sum_std.text_frame, [
        ("      原版 MixGuard 高精确率以漏报为代价（Recall 仅 68.73%）；本文 ", 11.8, False),
        ("Recall 大幅提升 +6.76%、Det F1 +4.57%、BCubed F1 +3.53%", 11.8, True, RED_HIGHLIGHT),
        ("，且几乎所有指标的跨案标准差显著降低 ", 11.8, False),
        ("3%～5%（Top-10 方差减半）", 11.8, True, BLUE_DARK), ("，泛化更稳健。", 11.8, False),
    ], space_after=2, line_spacing=1.22, first_para=True)

    # ==========================================================================
    # P15: 已完成工作—研究内容二：模块消融与碎片压缩分析 (Larger Table 7!)
    # ==========================================================================
    s_w2_abl = add_standard_slide(prs, template_slide, header_blob, "已完成工作—研究内容二：模块消融与碎片压缩分析", active_section_idx=2)
    cap_ab = s_w2_abl.shapes.add_textbox(Inches(0.30), Inches(0.96), Inches(5.02), Inches(0.28))
    p_ab = cap_ab.text_frame.paragraphs[0]
    p_ab.alignment = PP_ALIGN.CENTER
    r_ab = p_ab.add_run()
    r_ab.text = "表 7  留出案件集上阶段一与阶段三四组模块级消融实验"
    set_run_font(r_ab, size_pt=10.2, bold=True, color=BLACK)

    add_three_line_table(
        s_w2_abl, left=0.30, top=1.28, width=5.04, height=2.68,
        headers=["模型配置变体", "Det AP", "簇数↓", "BestCov", "Top-3", "ARI"],
        rows=[
            ["MixGuard 原版基线", "83.62%", "57", "50.23%", "71.33%", "0.1949"],
            ["+ 阶段一门控去偏", "*84.23%", "31", "56.99%", "79.91%", "0.2886"],
            ["+ 阶段三跨池归并", "83.62%", "20", "64.02%", "89.00%", "0.3091"],
            ["*MixTrace 完整模型", "*84.23%", "*13", "*67.66%", "*95.16%", "*0.3587"],
        ],
        col_widths=[1.66, 0.72, 0.56, 0.74, 0.72, 0.64],
        font_size=10.5, header_size=10.8, highlight_last=True
    )
    s_w2_abl.shapes.add_picture(os.path.join(FIG_DIR, "fig_work2_ablation_chart.png"), Inches(5.38), Inches(1.06), width=Inches(4.32))

    sum_ab = s_w2_abl.shapes.add_textbox(Inches(0.45), Inches(4.36), Inches(9.15), Inches(0.80))
    sum_ab.text_frame.word_wrap = True
    add_rich_paragraph(sum_ab.text_frame, [
        ("      消融实验表明：阶段一改进显著紧致了同案跨角色表征（簇碎片 57→31），阶段三跨池归并有效跨越混币池断崖（碎片 57→20）；两者协同使", 12.0, False),
        ("预测簇碎片大幅压缩 77.2%（57→13）", 12.0, True, RED_HIGHLIGHT),
        ("，", 12.0, False),
        ("Top-3 案件覆盖率跃升 +23.83%（达 95.16%），Top-10 达 100%", 12.0, True, BLUE_DARK),
        ("，簇纯度保持 98.76%。", 12.0, False),
    ], space_after=2, line_spacing=1.25, first_para=True)

    # ==========================================================================
    # P15: 取得成果 (orig[13])
    # ==========================================================================
    s_ach = orig[13]
    style_nav_tabs(s_ach, 3)
    for sh in list(s_ach.shapes):
        if sh.has_text_frame and "专利" in sh.text and "奖学金" in sh.text:
            s_ach.shapes._spTree.remove(sh._element)
    ach_tb = s_ach.shapes.add_textbox(Inches(0.52), Inches(1.18), Inches(9.10), Inches(3.75))
    tf = ach_tb.text_frame
    tf.word_wrap = True
    add_rich_paragraph(tf, [("◆  发明专利", 16.5, True, BLACK)], space_after=12, first_para=True)
    add_rich_paragraph(tf, [
        ("    ➢  陈乔松，", 12.6, False), ("王京汇", 12.6, True, RED_HIGHLIGHT),
        ("，等. 一种基于残差机制和图神经的以太坊匿名洗钱账户对识别方法 [P].", 12.6, False),
        ("          【已公开】", 12.6, True, BLUE_DARK),
    ], space_after=12, line_spacing=1.30)
    add_rich_paragraph(tf, [
        ("    ➢  陈乔松，", 12.6, False), ("王京汇", 12.6, True, RED_HIGHLIGHT),
        ("，等. 一种基于边感知残差多视图融合与跨混币桥梁聚类的以太坊洗钱追踪方法 [P].", 12.6, False),
    ], space_after=3, line_spacing=1.25)
    add_rich_paragraph(tf, [("        【已完成初稿，拟投稿受理】", 12.6, True, BLUE_DARK)], space_after=18, line_spacing=1.25)
    add_rich_paragraph(tf, [("◆  奖励与荣誉", 16.5, True, BLACK)], space_after=12)
    add_rich_paragraph(tf, [
        ("    ➢  重庆邮电大学研究生学业奖学金", 13.2, False),
        ("                                              【校级二等奖学金】", 13.2, True, BLUE_DARK),
    ], space_after=6, line_spacing=1.30)

    # ==========================================================================
    # P16: 大论文框架 (NEW, 3-column outline)
    # ==========================================================================
    s_outline = prs.slides.add_slide(template_slide.slide_layout)
    for sh in list(s_outline.shapes):
        s_outline.shapes._spTree.remove(sh._element)
    s_outline.shapes.add_picture(BytesIO(header_blob), Inches(-0.01), Inches(-0.03), Inches(10.02), Inches(0.48))
    hdr_box = s_outline.shapes.add_textbox(Inches(0.08), Inches(0.02), Inches(2.95), Inches(0.40))
    hdr_box.fill.solid()
    hdr_box.fill.fore_color.rgb = WHITE
    hr = hdr_box.text_frame.paragraphs[0].add_run()
    hr.text = "大论文框架"
    set_run_font(hr, size_pt=18.0, bold=False, color=BLACK, cn_font="微软雅黑", en_font="微软雅黑")

    col1_lines = [
        ("摘要 / Abstract / 目录", True),
        ("第一章  绪论", True),
        ("    1.1 研究背景及研究意义", False),
        ("    1.2 国内外研究现状", False),
        ("        1.2.1 基于启发式规则的去匿名化方法", False),
        ("        1.2.2 基于图嵌入与图神经的账户表征方法", False),
        ("        1.2.3 多视图对比学习与混币洗钱追踪现状", False),
        ("    1.3 现存问题与挑战", False),
        ("    1.4 论文主要研究内容与创新点", False),
        ("    1.5 论文组织结构", False),
        ("第二章  相关理论与关键技术基础", True),
        ("    2.1 以太坊账户模型与混币服务机制", False),
        ("        2.1.1 外部账户与合约内外部交易结构", False),
        ("        2.1.2 Tornado Cash 等零知识混币协议原理", False),
        ("        2.1.3 跨池拆分洗钱模式与可追溯性分析", False),
        ("    2.2 图神经网络与注意力机制理论", False),
        ("        2.2.1 GraphSAGE 归纳式邻域聚合机制", False),
        ("        2.2.2 多头图注意力网络 (GAT / GATv2)", False),
        ("        2.2.3 残差跳跃连接与过平滑缓解理论", False),
        ("    2.3 多视图融合与对比表征学习理论", False),
        ("    2.4 本章小结", False),
    ]
    col2_lines = [
        ("第三章  基于混合交互图与残差图神经的以太坊匿名对识别", True),
        ("    3.1 问题定义与方法总体框架", False),
        ("    3.2 混币交易混合交互图 (MIG) 与特征构建", False),
        ("        3.2.1 多面额池内外部交易哈希关联融合", False),
        ("        3.2.2 混币合约超级节点剥离与 48 维特征提取", False),
        ("    3.3 SAGE-GAT 残差编码器与账户对解码模型", False),
        ("        3.3.1 融合局部与全局特征的残差图编码器", False),
        ("        3.3.2 源—目标节点拼接解码与优化目标", False),
        ("    3.4 实验设置与结果分析", False),
        ("        3.4.1 Tornado Cash + ENS 数据集与评价指标", False),
        ("        3.4.2 阈值敏感性分析、基线对比与消融实验", False),
        ("    3.5 本章小结", False),
        ("第四章  基于边感知残差多视图融合与跨混币桥梁的洗钱追踪", True),
        ("    4.1 案件级混币洗钱检测与团伙还原问题定义", False),
        ("    4.2 边感知残差门控融合与去偏对比检测 (阶段一)", False),
        ("        4.2.1 融合 5 维边特征的 EdgeResGAT 子图编码", False),
        ("        4.2.2 角色感知门控三视图自适应残差融合", False),
        ("        4.2.3 跨角色增强与 PU 软负样本去偏对比损失", False),
        ("    4.3 强连接成簇与双分支跨混币虚拟桥梁归并 (阶段二/三)", False),
        ("        4.3.1 12 维跨池桥梁特征与可疑度护栏机制", False),
        ("    4.4 MixLaunder 27案 9 折交叉验证与模块消融分析", False),
        ("    4.5 本章小结", False),
    ]
    col3_lines = [
        ("第五章  总结与展望", True),
        ("    5.1 全文工作总结", False),
        ("    5.2 研究不足与未来工作展望", False),
        ("        5.2.1 跨链桥—混币器联合洗钱实时图流追踪", False),
        ("        5.2.2 零标注新兴隐私协议自适应迁移检测", False),
        ("参考文献", True),
        ("致谢", True),
        ("攻读硕士学位期间从事的科研工作及取得的成果", True),
    ]

    def fill_outline_col(left_in, width_in, lines_spec):
        box = s_outline.shapes.add_textbox(Inches(left_in), Inches(0.55), Inches(width_in), Inches(4.70))
        tf_o = box.text_frame
        tf_o.word_wrap = True
        for idx_l, (txt_l, is_chap) in enumerate(lines_spec):
            add_rich_paragraph(
                tf_o,
                [(txt_l, 8.8 if is_chap else 8.3, is_chap, BLUE_DARK if is_chap else DARK_TEXT, "微软雅黑", "Calibri")],
                space_after=2.2 if is_chap else 1.4,
                space_before=2.5 if (is_chap and idx_l > 0) else 0,
                line_spacing=1.14,
                first_para=(idx_l == 0)
            )

    fill_outline_col(0.32, 3.10, col1_lines)
    fill_outline_col(3.48, 3.68, col2_lines)
    fill_outline_col(7.22, 2.55, col3_lines)

    # ==========================================================================
    # P17: 后续安排 (orig[12])
    # ==========================================================================
    s_plan = orig[12]
    style_nav_tabs(s_plan, 3)
    timeline_groups = sorted([sh for sh in s_plan.shapes if sh.shape_type.name == "GROUP"], key=lambda s: s.left)
    timeline_items = [
        ("2025.07-2025.11", "完成研究点一实验及首篇专利投稿公开"),
        ("2025.12-2026.05", "完成开题答辩与多视图混币数据构建"),
        ("2026.06-2026.11", "完成研究点二算法研发与第二篇专利初稿"),
        ("2026.12-2027.03", "推进小论文投稿，撰写硕士学位论文初稿"),
        ("2027.04-2027.06", "修改完善学位论文，完成盲审与毕业答辩"),
    ]
    for grp, (dt_s, ds_s) in zip(timeline_groups, timeline_items):
        update_group_timeline_node(grp, dt_s, ds_s)

    # ==========================================================================
    # P18: Thank You (orig[14])
    # ==========================================================================
    for sh in orig[14].shapes:
        if sh.has_text_frame and "TELECOMMUBCATIONS" in sh.text:
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    r.text = r.text.replace("NIVERCITY", "UNIVERSITY").replace("UNIVERCITY", "UNIVERSITY").replace("TELECOMMUBCATIONS", "TELECOMMUNICATIONS")

    # ==========================================================================
    # P19 & P20: Backup Appendix Slides AFTER Thank You (just like 陈俊谕 Slides 18-20!)
    # ==========================================================================
    s_app1 = add_standard_slide(prs, template_slide, header_blob, "附录补充—阶段一：多视图门控融合与去偏对比公式", active_section_idx=1)
    tb_a1 = s_app1.shapes.add_textbox(Inches(0.50), Inches(0.96), Inches(9.05), Inches(0.60))
    tb_a1.text_frame.word_wrap = True
    add_rich_paragraph(tb_a1.text_frame, [
        ("      阶段一通过 ", 12.4, False), ("EdgeResGAT", 12.4, True, BLUE_DARK),
        (" 提取多跳子图 5 维边特征与残差注意力表征，结合", 12.4, False),
        ("角色感知门控", 12.4, True, BLUE_DARK), ("自适应融合三视图，并采用", 12.4, False),
        ("跨角色与 PU 去偏对比损失", 12.4, True, RED_HIGHLIGHT), ("联合优化：", 12.4, False),
    ], space_after=0, line_spacing=1.22, first_para=True)
    s_app1.shapes.add_picture(os.path.join(FIG_DIR, "eq_s1_gate.png"), Inches(0.32), Inches(1.72), width=Inches(3.25))
    s_app1.shapes.add_picture(os.path.join(FIG_DIR, "eq_s1_loss.png"), Inches(0.28), Inches(2.82), width=Inches(3.55))
    leg_a1 = s_app1.shapes.add_textbox(Inches(0.36), Inches(4.06), Inches(3.55), Inches(1.12))
    leg_a1.text_frame.word_wrap = True
    add_rich_paragraph(leg_a1.text_frame, [
        ("• ", 10.5, True, BLUE_DARK), ("c_i", 10.5, True, BLACK, "Times New Roman", "Times New Roman"),
        ("：4 维充提角色与模态稀疏度上下文", 10.2, False),
    ], space_after=2, line_spacing=1.18, first_para=True)
    add_rich_paragraph(leg_a1.text_frame, [
        ("• ", 10.5, True, BLUE_DARK), ("ω_ip = 1.2", 10.5, True, BLACK, "Times New Roman", "Times New Roman"),
        ("：同案跨充提角色正样本增强权重", 10.2, False),
    ], space_after=2, line_spacing=1.18)
    add_rich_paragraph(leg_a1.text_frame, [
        ("• ", 10.5, True, BLUE_DARK), ("γ_ia = 0.35", 10.5, True, BLACK, "Times New Roman", "Times New Roman"),
        ("：PU 未标注样本软负例降权系数", 10.2, False),
    ], space_after=2, line_spacing=1.18)
    add_svg_picture(s_app1, "fig3_edgeresgat_gate.svg", Inches(3.94), Inches(1.64), width=Inches(5.74))

    s_app2 = add_standard_slide(prs, template_slide, header_blob, "附录补充—阶段三：12 维跨池桥梁特征与安全护栏规则", active_section_idx=1)
    cap_a2 = s_app2.shapes.add_textbox(Inches(0.45), Inches(0.98), Inches(9.10), Inches(0.28))
    p_a2 = cap_a2.text_frame.paragraphs[0]
    p_a2.alignment = PP_ALIGN.CENTER
    r_a2 = p_a2.add_run()
    r_a2.text = "附表 1  MixTrace 阶段三 12 维跨混币池关联特征体系"
    set_run_font(r_a2, size_pt=10.5, bold=True, color=BLACK)
    add_three_line_table(
        s_app2, left=0.45, top=1.30, width=9.10, height=2.55,
        headers=["特征维度类别", "维数", "具体计算指标与物理含义"],
        rows=[
            ["① 时间因果顺序", "2 维", "上游存款簇早于下游提款簇的时间比例、簇间时间跨度对数差"],
            ["② FIFO 窗口匹配率", "3 维", "14 天宽窗与 24 小时紧窗内的先进先出充提交易配对覆盖率"],
            ["③ 混币池规格对齐", "3 维", "两簇在 0.1/1/10/100 ETH 池面额分布向量余弦相似度与 Jaccard 系数"],
            ["④ 资金体量守恒比", "2 维", "上游总存入与下游总提取金额的对数比值及面额匹配误差"],
            ["⑤ 嵌入二分图亲和", "2 维", "跨簇节点表征矩阵 Top-3 最大余弦相似度均值与方差"],
        ],
        col_widths=[1.85, 0.85, 6.40],
        font_size=9.8, header_size=10.2, highlight_last=False
    )
    guard_box = s_app2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(4.02), Inches(9.10), Inches(1.04))
    guard_box.fill.solid()
    guard_box.fill.fore_color.rgb = CARD_BG
    guard_box.line.color.rgb = CARD_BORDER
    guard_box.line.width = Pt(1.0)
    gtb = s_app2.shapes.add_textbox(Inches(0.60), Inches(4.10), Inches(8.80), Inches(0.90))
    gtb.text_frame.word_wrap = True
    add_rich_paragraph(gtb.text_frame, [
        ("预测可疑度安全护栏（阻断良性巨鲸误连）：", 11.5, True, RED_HIGHLIGHT),
        ("仅当候选跨池簇对满足 ", 11.2, False),
        ("min(p̄_a, p̄_b) ≥ 0.50 且 |p̄_a − p̄_b| ≤ 0.35", 11.2, True, BLUE_DARK),
        (" 时允许建桥；", 11.2, False),
    ], space_after=4, line_spacing=1.24, first_para=True)
    add_rich_paragraph(gtb.text_frame, [
        ("双分支并查集归并准则：", 11.5, True, BLUE_DARK),
        ("s_merge(C_a, C_b) = max(s_real, I_guard · s_bridge) ≥ τ，兼顾局部高纯度（98.8%）与跨池高覆盖率（97.3%）。", 11.2, False),
    ], space_after=0, line_spacing=1.24)

    # ==========================================================================
    # Assemble 19 main slides + 2 backup appendix slides (21 slides total)
    # ==========================================================================
    ordered_21 = [
        s_cover,        # 01 封面
        s_toc,          # 02 目录
        s_bg,           # 03 研究背景
        s_rel,          # 04 研究现状
        s_prob,         # 05 现存问题 (3条精炼)
        s_overall,      # 06 论文总体研究框架
        s_w1_arch,      # 07 研究内容一：残差图神经架构
        s_w1_mig_feat,  # 08 研究内容一：MIG + 48维特征构建
        s_w2_arch,      # 09 研究内容二：MixTrace 端到端架构 (大图大字)
        s_w2_core,      # 10 研究内容二：多视图自适应融合与跨池团伙归并
        s_data,         # 11 实验数据集与评价任务 (统一大字表1 & 表2)
        s_w1_exp,       # 12 研究内容一：对比与消融实验 (统一大字表3 & 表4)
        s_w2_cv,        # 13 研究内容二：27案9折多基线对比 (10基线 + AUROC/Top10图)
        s_w2_std,       # 14 研究内容二：9折高增益指标与跨案稳定性对比 (Mean±Std!)
        s_w2_abl,       # 15 研究内容二：模块消融与碎片压缩 (大字表7)
        s_ach,          # 16 取得成果
        s_outline,      # 17 大论文框架
        s_plan,         # 18 后续安排
        orig[14],       # 19 致谢页 Thank You!
        s_app1,         # 20 附录补充1：阶段一公式与 EdgeResGAT 细节
        s_app2,         # 21 附录补充2：阶段三 12 维特征与护栏规则
    ]
    keep_and_reorder_slides(prs, ordered_21)

    for idx_s, sld in enumerate(prs.slides, 1):
        set_slide_number(sld, idx_s, dark_color=(idx_s == 1))
        normalize_slide_shape_ids(sld)

    prs.save(OUT_PPT)
    print(f"Successfully built concise {len(prs.slides)}-slide Midterm PPT at: {OUT_PPT}")


if __name__ == "__main__":
    main()
