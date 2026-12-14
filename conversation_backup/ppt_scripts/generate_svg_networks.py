#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate 4 clean Visio/Draw.io-style SVG network architecture diagrams
matching the exact visual style of 王京汇's Slide 7, 8, 9:
- Dashed rounded containers (#222222)
- Isometric 3D neural layer cuboids (#CDE9B9 green, #DAE8FC blue, #FFE6CC apricot, #E1D5E7 lavender)
- Stacked 3D feature slices, matrix grids, segmented vector strips, curly braces
- Circular math operators (R, C, L, σ, ⊗, ⊕) with compact legend
- Real SVG <tspan> math subscripts/superscripts & overlines
"""

import os
import html
import subprocess

SVG_DIR = "/home/user/下载/MixBroker-main/svg_figures"
PNG_DIR = "/home/user/.gemini/antigravity/brain/dddf002a-5f26-44ca-b65f-6393b81b0834/scratch/svg_renders"
os.makedirs(SVG_DIR, exist_ok=True)
os.makedirs(PNG_DIR, exist_ok=True)

THEMES = {
    "green":    ("#CDE9B9", "#E8F6DD", "#A8D08D", "#6B9E54"),  # User's Slide 7 exact!
    "blue":     ("#DAE8FC", "#EDF4FE", "#B1CCF0", "#6C8EBF"),
    "apricot":  ("#FFE6CC", "#FFF4E8", "#F4C79B", "#D79B00"),
    "lavender": ("#E1D5E7", "#F2ECF5", "#C7B2D3", "#9673A6"),
    "red":      ("#FADBD8", "#FDEDEC", "#F1948A", "#C0392B"),
    "gray":     ("#EAECEE", "#F4F6F6", "#CFD4D8", "#7F8C8D"),
}

FONT_EN = "'Times New Roman', Times, serif"
FONT_CN = "'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif"


def esc(s):
    return html.escape(str(s))


def m_sub(base, sub):
    return f'<tspan font-style="italic">{esc(base)}</tspan><tspan dy="3.5" font-size="76%">{esc(sub)}</tspan><tspan dy="-3.5" font-size="100%"> </tspan>'


def m_sub_sup(base, sub, sup):
    return (
        f'<tspan font-style="italic">{esc(base)}</tspan>'
        f'<tspan dy="3.5" font-size="74%">{esc(sub)}</tspan>'
        f'<tspan dy="-8.5" font-size="74%">{esc(sup)}</tspan>'
        f'<tspan dy="5.0" font-size="100%"> </tspan>'
    )


def m_bar_sub(base, sub, rest=""):
    return (
        f'<tspan font-style="italic" text-decoration="overline">{esc(base)}</tspan>'
        f'<tspan dy="3.5" font-size="75%">{esc(sub)}</tspan>'
        f'<tspan dy="-3.5" font-size="100%">{esc(rest)}</tspan>'
    )


def svg_header(w, h):
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#1F1F1F"/>
    </marker>
    <marker id="arrow-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#2F5597"/>
    </marker>
    <marker id="arrow-orange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#C55A11"/>
    </marker>
    <marker id="arrow-green" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#38761D"/>
    </marker>
    <marker id="arrow-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#C0392B"/>
    </marker>
    <filter id="soft-shadow" x="-8%" y="-8%" width="120%" height="122%">
      <feDropShadow dx="1.5" dy="2.2" stdDeviation="1.8" flood-color="#000000" flood-opacity="0.13"/>
    </filter>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>
'''


def text_width_est(s, font_size):
    w = 0.0
    for ch in s:
        if ord(ch) > 127:
            w += font_size * 1.02
        else:
            w += font_size * 0.58
    return w


def dashed_box(x, y, w, h, title="", title_pos="top", rx=18, stroke="#222222", dash="9,5", fill="none", title_color="#1F1F1F", font_size=14.5):
    parts = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" ry="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.7" stroke-dasharray="{dash}"/>']
    if title:
        if title_pos == "bottom":
            parts.append(f'<text x="{x + w/2}" y="{y + h + 21}" text-anchor="middle" font-family="{FONT_CN}" font-size="{font_size}" font-weight="bold" fill="{title_color}">{esc(title)}</text>')
        elif title_pos == "top-badge":
            bw = text_width_est(title, font_size) + 30
            bx = x + 18
            by = y - 13
            parts.append(f'<rect x="{bx}" y="{by}" width="{bw:.1f}" height="26" rx="6" fill="#FFFFFF" stroke="{stroke}" stroke-width="1.3"/>')
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{by + 18}" text-anchor="middle" font-family="{FONT_CN}" font-size="{font_size}" font-weight="bold" fill="{title_color}">{esc(title)}</text>')
        elif title_pos == "inside-top":
            parts.append(f'<text x="{x + w/2}" y="{y + 23}" text-anchor="middle" font-family="{FONT_CN}" font-size="{font_size}" font-weight="bold" fill="{title_color}">{esc(title)}</text>')
    return "\n".join(parts)


def block_3d(x, y, w, h, d=10, label="", sub_raw="", theme="green", font_size=16.5, is_cn=False):
    front, top_c, side_c, stroke = THEMES[theme]
    dx, dy = d, -d * 0.72
    p_top = f"{x},{y} {x+dx},{y+dy} {x+w+dx},{y+dy} {x+w},{y}"
    p_side = f"{x+w},{y} {x+w+dx},{y+dy} {x+w+dx},{y+h+dy} {x+w},{y+h}"
    ff = FONT_CN if is_cn else FONT_EN
    out = [
        f'<g filter="url(#soft-shadow)">',
        f'  <polygon points="{p_top}" fill="{top_c}" stroke="{stroke}" stroke-width="1.1" stroke-linejoin="round"/>',
        f'  <polygon points="{p_side}" fill="{side_c}" stroke="{stroke}" stroke-width="1.1" stroke-linejoin="round"/>',
        f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{front}" stroke="{stroke}" stroke-width="1.2"/>',
        f'</g>',
    ]
    if label and sub_raw:
        out.append(f'<text x="{x + w/2}" y="{y + h/2 - 6}" text-anchor="middle" dominant-baseline="middle" font-family="{ff}" font-size="{font_size}" font-weight="bold" fill="#111111">{esc(label)}</text>')
        out.append(f'<text x="{x + w/2}" y="{y + h/2 + 14}" text-anchor="middle" dominant-baseline="middle" font-family="{FONT_CN}" font-size="12.5" fill="#222222">{sub_raw}</text>')
    elif label:
        out.append(f'<text x="{x + w/2}" y="{y + h/2 + 1}" text-anchor="middle" dominant-baseline="middle" font-family="{ff}" font-size="{font_size}" font-weight="bold" fill="#111111">{esc(label)}</text>')
    return "\n".join(out)


def tensor_stack(x, y, w=18, h=58, slices=4, step_x=6.5, step_y=-4.5, theme="green", label_raw="", sub_dim=""):
    front, top_c, side_c, stroke = THEMES[theme]
    out = ['<g filter="url(#soft-shadow)">']
    skew_x, skew_y = 14, 10
    for i in range(slices - 1, -1, -1):
        ox = x + i * step_x
        oy = y + i * step_y
        pts = f"{ox},{oy} {ox+skew_x},{oy+skew_y} {ox+skew_x},{oy+h+skew_y} {ox},{oy+h}"
        out.append(f'  <polygon points="{pts}" fill="{front}" stroke="{stroke}" stroke-width="1.0" stroke-linejoin="round"/>')
    out.append('</g>')
    cx = x + (slices - 1) * step_x / 2 + skew_x / 2
    if label_raw:
        out.append(f'<text x="{cx}" y="{y + h + skew_y + 17}" text-anchor="middle" font-family="{FONT_EN}" font-size="14.0" font-weight="bold" fill="#111111">{label_raw}</text>')
    if sub_dim:
        out.append(f'<text x="{cx}" y="{y + h + skew_y + 33}" text-anchor="middle" font-family="{FONT_EN}" font-size="12.0" fill="#444444">{esc(sub_dim)}</text>')
    return "\n".join(out)


def op_circle(cx, cy, r=16.5, sym_raw="R", label_below_raw="", fill="#FFFFFF", stroke="#444444", font_size=17.5, pill_bg=False):
    out = [
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>',
        f'<text x="{cx}" y="{cy + 1}" text-anchor="middle" dominant-baseline="middle" font-family="{FONT_EN}" font-size="{font_size}" font-weight="bold" fill="#111111">{sym_raw}</text>'
    ]
    if label_below_raw:
        ly = cy + r + 15
        if pill_bg:
            out.append(f'<rect x="{cx - 38}" y="{ly - 11}" width="76" height="16" rx="3" fill="#FFFFFF"/>')
        out.append(f'<text x="{cx}" y="{ly}" text-anchor="middle" font-family="{FONT_CN}" font-size="12.2" fill="#222222">{label_below_raw}</text>')
    return "\n".join(out)


def matrix_grid(x, y, rows=4, cols=4, cell=15, fill="#E2F0D9", label="", dim_raw=""):
    w = cols * cell
    h = rows * cell
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="#222222" stroke-width="1.3"/>']
    for r in range(1, rows):
        yy = y + r * cell
        out.append(f'<line x1="{x}" y1="{yy}" x2="{x+w}" y2="{yy}" stroke="#333333" stroke-width="0.9"/>')
    for c in range(1, cols):
        xx = x + c * cell
        out.append(f'<line x1="{xx}" y1="{y}" x2="{xx}" y2="{y+h}" stroke="#333333" stroke-width="0.9"/>')
    if label:
        out.append(f'<text x="{x + w/2}" y="{y + h + 17}" text-anchor="middle" font-family="{FONT_CN}" font-size="12.8" fill="#1F1F1F">{esc(label)}</text>')
    if dim_raw:
        out.append(f'<text x="{x + w/2}" y="{y - 7}" text-anchor="middle" font-family="{FONT_EN}" font-size="13.0" font-weight="bold" fill="#222222">{dim_raw}</text>')
    return "\n".join(out)


def feature_strip(x, y, items_raw, cell_w=48, h=28, fill="#E2F0D9", stroke="#222222", brace_text="", top_raw="", font_size=12.5):
    w = len(items_raw) * cell_w
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>']
    for i, raw_txt in enumerate(items_raw):
        if i > 0:
            xx = x + i * cell_w
            out.append(f'<line x1="{xx}" y1="{y}" x2="{xx}" y2="{y+h}" stroke="{stroke}" stroke-width="1.0"/>')
        cx = x + (i + 0.5) * cell_w
        has_cn = any('\u4e00' <= ch <= '\u9fff' for ch in raw_txt) and "<tspan" not in raw_txt
        ff = FONT_CN if has_cn else FONT_EN
        content = esc(raw_txt) if "<tspan" not in raw_txt else raw_txt
        out.append(f'<text x="{cx}" y="{y + h/2 + 1}" text-anchor="middle" dominant-baseline="middle" font-family="{ff}" font-size="{font_size}" fill="#111111">{content}</text>')
    if top_raw:
        out.append(f'<text x="{x + w/2}" y="{y - 8}" text-anchor="middle" font-family="{FONT_CN}" font-size="13.0" font-weight="bold" fill="#1F1F1F">{top_raw}</text>')
    if brace_text:
        out.append(curly_brace_h(x + 2, x + w - 2, y + h + 3, h=8))
        out.append(f'<text x="{x + w/2}" y="{y + h + 25}" text-anchor="middle" font-family="{FONT_CN}" font-size="12.5" font-weight="bold" fill="#111111">{esc(brace_text)}</text>')
    return "\n".join(out)


def curly_brace_v(x, y1, y2, side="right", w=11):
    ym = (y1 + y2) / 2
    s = 1 if side == "right" else -1
    return (
        f'<path d="M {x} {y1} Q {x + s*w*0.55} {y1} {x + s*w*0.55} {y1 + 10} '
        f'L {x + s*w*0.55} {ym - 8} Q {x + s*w*0.55} {ym} {x + s*w} {ym} '
        f'Q {x + s*w*0.55} {ym} {x + s*w*0.55} {ym + 8} '
        f'L {x + s*w*0.55} {y2 - 10} Q {x + s*w*0.55} {y2} {x} {y2}" '
        f'fill="none" stroke="#1F1F1F" stroke-width="1.5"/>'
    )


def curly_brace_h(x1, x2, y, side="down", h=9):
    xm = (x1 + x2) / 2
    s = 1 if side == "down" else -1
    return (
        f'<path d="M {x1} {y} Q {x1} {y + s*h*0.55} {x1 + 9} {y + s*h*0.55} '
        f'L {xm - 8} {y + s*h*0.55} Q {xm} {y + s*h*0.55} {xm} {y + s*h} '
        f'Q {xm} {y + s*h*0.55} {xm + 8} {y + s*h*0.55} '
        f'L {x2 - 9} {y + s*h*0.55} Q {x2} {y + s*h*0.55} {x2} {y}" '
        f'fill="none" stroke="#1F1F1F" stroke-width="1.4"/>'
    )


def arrow_poly(pts, dashed=False, color="#1F1F1F", sw=1.6, marker="arrow"):
    pts_s = " ".join(f"{p[0]},{p[1]}" for p in pts)
    dash_attr = ' stroke-dasharray="6,4"' if dashed else ""
    mk_attr = f' marker-end="url(#{marker})"' if marker else ""
    return f'<polyline points="{pts_s}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round"{dash_attr}{mk_attr}/>'


def mini_graph(cx, cy, scale=1.0, mode="raw", label="", r_node=9.5):
    pts = [
        (cx - 18*scale, cy - 26*scale),  # 0
        (cx + 22*scale, cy - 16*scale),  # 1
        (cx - 28*scale, cy + 2*scale),   # 2
        (cx + 2*scale,  cy + 6*scale),   # 3
        (cx - 16*scale, cy + 28*scale),  # 4
        (cx + 24*scale, cy + 25*scale),  # 5
    ]
    out = ['<g>']
    base_edges = [(0, 1), (0, 2), (2, 3), (2, 4), (3, 5)]
    for u, v in base_edges:
        out.append(f'  <line x1="{pts[u][0]}" y1="{pts[u][1]}" x2="{pts[v][0]}" y2="{pts[v][1]}" stroke="#333333" stroke-width="1.2"/>')
    if mode == "raw":
        out.append(f'  <line x1="{pts[1][0]}" y1="{pts[1][1]}" x2="{pts[3][0]}" y2="{pts[3][1]}" stroke="#333333" stroke-width="1.2"/>')
        out.append(f'  <line x1="{pts[4][0]}" y1="{pts[4][1]}" x2="{pts[5][0]}" y2="{pts[5][1]}" stroke="#333333" stroke-width="1.2"/>')
    elif mode == "weighted":
        out.append(f'  <line x1="{pts[1][0]}" y1="{pts[1][1]}" x2="{pts[3][0]}" y2="{pts[3][1]}" stroke="#C55A11" stroke-width="2.4"/>')
        out.append(f'  <line x1="{pts[4][0]}" y1="{pts[4][1]}" x2="{pts[5][0]}" y2="{pts[5][1]}" stroke="#2F5597" stroke-width="2.0"/>')
    elif mode == "pred":
        out.append(f'  <line x1="{pts[0][0]}" y1="{pts[0][1]}" x2="{pts[3][0]}" y2="{pts[3][1]}" stroke="#C0392B" stroke-width="1.5" stroke-dasharray="4,3"/>')
        out.append(f'  <line x1="{pts[1][0]}" y1="{pts[1][1]}" x2="{pts[3][0]}" y2="{pts[3][1]}" stroke="#C0392B" stroke-width="1.5" stroke-dasharray="4,3"/>')
        out.append(f'  <line x1="{pts[4][0]}" y1="{pts[4][1]}" x2="{pts[5][0]}" y2="{pts[5][1]}" stroke="#27AE60" stroke-width="1.6" stroke-dasharray="4,3"/>')

    for i, (px, py) in enumerate(pts):
        fc = "#F5B7B1" if (mode == "weighted" and i == 3) else "#BACEEF"
        out.append(f'  <circle cx="{px}" cy="{py}" r="{r_node*scale}" fill="{fc}" stroke="#595959" stroke-width="1.1"/>')
    if label:
        out.append(f'  <text x="{cx}" y="{cy + 28*scale + r_node*scale + 17}" text-anchor="middle" font-family="{FONT_CN}" font-size="12.8" font-weight="bold" fill="#1F1F1F">{esc(label)}</text>')
    out.append('</g>')
    return "\n".join(out)


def tornado_icon(x, y, label="10ETH", scale=0.85):
    w, h = 34 * scale, 42 * scale
    cx, cy = x + w * 0.38, y + h * 0.72
    r = 10 * scale
    return f'''<g>
  <path d="M {x} {y+4} Q {x} {y} {x+4} {y} L {x+w-9} {y} L {x+w} {y+9} L {x+w} {y+h-4} Q {x+w} {y+h} {x+w-4} {y+h} L {x+4} {y+h} Q {x} {y+h} {x} {y+h-4} Z" fill="#FFFFFF" stroke="#111111" stroke-width="2.0"/>
  <polyline points="{x+w-9},{y} {x+w-9},{y+9} {x+w},{y+9}" fill="none" stroke="#111111" stroke-width="1.8"/>
  <line x1="{x+6*scale}" y1="{y+12*scale}" x2="{x+w-12*scale}" y2="{y+12*scale}" stroke="#111111" stroke-width="2.0"/>
  <line x1="{x+6*scale}" y1="{y+20*scale}" x2="{x+w-6*scale}" y2="{y+20*scale}" stroke="#111111" stroke-width="2.0"/>
  <line x1="{x+6*scale}" y1="{y+28*scale}" x2="{x+w-6*scale}" y2="{y+28*scale}" stroke="#111111" stroke-width="2.0"/>
  <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#6EE7B7" stroke-width="{4.2*scale}"/>
  <path d="M {cx-r} {cy} A {r} {r} 0 0 1 {cx+r*0.5} {cy-r*0.85}" fill="none" stroke="#34D399" stroke-width="{2.5*scale}"/>
  <text x="{x + w/2}" y="{y + h + 13}" text-anchor="middle" font-family="{FONT_EN}" font-size="10.5" fill="#111111">{esc(label)}</text>
</g>'''


def bipartite_mlp(x, y, n1=4, n2=4, dx=46, dy=23, r=8.5, l1_raw="", l2_raw=""):
    out = ['<g>']
    ys1 = [y + i * dy for i in range(n1)]
    ys2 = [y + i * dy for i in range(n2)]
    for y_a in ys1:
        for y_b in ys2:
            out.append(f'  <line x1="{x}" y1="{y_a}" x2="{x+dx}" y2="{y_b}" stroke="#333333" stroke-width="0.75"/>')
    for y_a in ys1:
        out.append(f'  <circle cx="{x}" cy="{y_a}" r="{r}" fill="#BACEEF" stroke="#595959" stroke-width="1.0"/>')
    for y_b in ys2:
        out.append(f'  <circle cx="{x+dx}" cy="{y_b}" r="{r}" fill="#BACEEF" stroke="#595959" stroke-width="1.0"/>')
    if l1_raw:
        out.append(f'  <text x="{x}" y="{ys1[-1] + 20}" text-anchor="middle" font-family="{FONT_EN}" font-size="11.5" fill="#111111">{l1_raw}</text>')
    if l2_raw:
        out.append(f'  <text x="{x+dx}" y="{ys2[-1] + 20}" text-anchor="middle" font-family="{FONT_EN}" font-size="11.5" fill="#111111">{l2_raw}</text>')
    out.append('</g>')
    return "\n".join(out)


def op_legend_box(x, y, items):
    out = ['<g>']
    for i, (sym, desc) in enumerate(items):
        cy = y + i * 24
        out.append(f'  <circle cx="{x}" cy="{cy}" r="10.0" fill="#FFFFFF" stroke="#444444" stroke-width="1.1"/>')
        out.append(f'  <text x="{x}" y="{cy + 0.8}" text-anchor="middle" dominant-baseline="middle" font-family="{FONT_EN}" font-size="12.5" font-weight="bold" fill="#111111">{sym}</text>')
        out.append(f'  <text x="{x + 16}" y="{cy + 1}" text-anchor="start" dominant-baseline="middle" font-family="{FONT_EN}" font-size="12.5" fill="#111111">{esc(desc)}</text>')
    out.append('</g>')
    return "\n".join(out)


# ==============================================================================
# SVG 1 (Slide 6): Overall Two-Stage Thesis Architecture
# ==============================================================================
def build_svg1_overall():
    W, H = 1160, 455
    s = [svg_header(W, H)]
    s.append(dashed_box(14, 12, 1132, 430, rx=22))

    # Left Input Container (Balanced vertical distribution with symmetrically centered ETH icons & larger graph!)
    s.append(dashed_box(32, 34, 185, 386, title="链上多源交易数据", title_pos="inside-top", rx=16, fill="#FAFAFA"))
    s.append(tornado_icon(68, 76, "0.1/1 ETH", 0.88))
    s.append(tornado_icon(151, 76, "10/100 ETH", 0.88))
    s.append(f'<text x="124.5" y="148" text-anchor="middle" font-family="{FONT_CN}" font-size="11.5" fill="#222222">Tornado Cash 混币池</text>')

    # Subtle divider + evenly centered ENS strip + enlarged MixLaunder graph
    s.append('<line x1="48" y1="166" x2="201" y2="166" stroke="#D5D8DC" stroke-width="1.0" stroke-dasharray="4,3"/>')
    s.append(feature_strip(46.5, 202, ["ENS", "0x7a..", "0x9f.."], cell_w=52, h=26, fill="#DAE8FC", top_raw="ENS 域名关联对"))
    s.append('<line x1="48" y1="246" x2="201" y2="246" stroke="#D5D8DC" stroke-width="1.0" stroke-dasharray="4,3"/>')
    s.append(mini_graph(124.5, 322, scale=1.28, mode="weighted", label="MixLaunder 27案多跳图", r_node=10.5))
    s.append(curly_brace_v(225, 65, 390, side="right", w=14))

    # TOP BRANCH: Work 1 (No chapter numbers)
    s.append(dashed_box(262, 30, 668, 174, title="研究内容一：微观匿名账户对识别网络", title_pos="top-badge", rx=16, stroke="#2F5597", title_color="#0A4C96", font_size=12.2))
    s.append(arrow_poly([(243, 125), (260, 125)], marker="arrow-blue", color="#2F5597"))

    s.append(matrix_grid(284, 64, rows=3, cols=3, cell=13, fill="#E2F0D9", dim_raw='<tspan font-style="italic">X</tspan> (N×48)'))
    s.append(f'<text x="303" y="118" text-anchor="middle" font-family="{FONT_EN}" font-size="15" font-weight="bold">+</text>')
    s.append(mini_graph(304, 146, scale=0.58, mode="raw", label="MIG"))
    s.append(curly_brace_v(336, 60, 178, side="right", w=10))

    s.append(block_3d(360, 92, 74, 56, d=9, label="SAGE", theme="green", font_size=15))
    s.append(arrow_poly([(348, 120), (358, 120)]))
    s.append(op_circle(464, 120, r=14, sym_raw="R"))
    s.append(arrow_poly([(436, 120), (448, 120)]))

    s.append(block_3d(502, 48, 72, 46, d=8, label="GAT", theme="green", font_size=15))
    s.append(arrow_poly([(464, 106), (464, 71), (500, 71)]))
    s.append(tensor_stack(525, 114, w=13, h=42, slices=3, step_x=5, step_y=-3, theme="green"))
    s.append(arrow_poly([(478, 120), (522, 120)]))

    s.append(op_circle(612, 120, r=14, sym_raw="C"))
    s.append(arrow_poly([(578, 71), (612, 71), (612, 104)]))
    s.append(arrow_poly([(556, 120), (596, 120)]))

    s.append(tensor_stack(650, 98, w=13, h=46, slices=5, step_x=4.5, step_y=-3, theme="green"))
    s.append(arrow_poly([(626, 120), (647, 120)]))

    s.append(op_circle(726, 120, r=14, sym_raw="L"))
    s.append(arrow_poly([(688, 120), (710, 120)]))

    s.append(bipartite_mlp(766, 78, n1=4, n2=4, dx=38, dy=22, r=7, l1_raw="src", l2_raw="dst"))
    s.append(arrow_poly([(740, 120), (755, 120)]))

    s.append(arrow_poly([(814, 112), (838, 112)]))
    s.append('<circle cx="854" cy="112" r="9.5" fill="#BACEEF" stroke="#595959"/>')
    s.append('<line x1="864" y1="112" x2="892" y2="112" stroke="#C0392B" stroke-width="1.8" stroke-dasharray="4,3"/>')
    s.append('<circle cx="902" cy="112" r="9.5" fill="#BACEEF" stroke="#595959"/>')
    s.append(f'<text x="878" y="95" text-anchor="middle" font-family="{FONT_EN}" font-size="12.5">{m_sub("ŷ", "pair")}</text>')
    s.append(f'<text x="878" y="142" text-anchor="middle" font-family="{FONT_CN}" font-size="11" fill="#0A4C96">充提匿名对</text>')

    # Synergy Transition Arrow
    s.append(arrow_poly([(540, 206), (540, 240)], dashed=True, color="#C55A11", sw=1.8, marker="arrow-orange"))
    s.append('<rect x="554" y="211" width="242" height="24" rx="6" fill="#FFF8EC" stroke="#D79B00" stroke-width="1.0"/>')
    s.append(f'<text x="675" y="227" text-anchor="middle" font-family="{FONT_CN}" font-size="11.5" font-weight="bold" fill="#8A4B08">残差注意力演进 → 跨池多视图追踪</text>')

    # BOTTOM BRANCH: Work 2 - MixTrace (No chapter numbers)
    s.append(dashed_box(262, 248, 668, 178, title="研究内容二：多视图融合与跨池聚类追踪网络 (MixTrace)", title_pos="top-badge", rx=16, stroke="#C55A11", title_color="#9C4100", font_size=12.0))
    s.append(arrow_poly([(243, 338), (260, 338)], marker="arrow-orange", color="#C55A11"))

    s.append(block_3d(282, 272, 102, 36, d=7, label="EdgeResGAT", theme="green", font_size=12.5))
    s.append(block_3d(282, 322, 102, 34, d=7, label="Pool MLP", theme="blue", font_size=12.5))
    s.append(block_3d(282, 370, 102, 34, d=7, label="Flow MLP", theme="blue", font_size=12.5))

    s.append(op_circle(432, 338, r=16, sym_raw="⊗", label_below_raw="Gate β", fill="#FFF4E8", stroke="#D79B00"))
    s.append(arrow_poly([(392, 290), (420, 326)]))
    s.append(arrow_poly([(392, 338), (414, 338)]))
    s.append(arrow_poly([(392, 386), (420, 350)]))

    s.append(tensor_stack(482, 306, w=14, h=50, slices=4, step_x=5, step_y=-3.5, theme="lavender",
                          label_raw=f'{m_sub("z", "i")}, {m_sub("p̂", "i")}', sub_dim="BCE + SupCon"))
    s.append(arrow_poly([(448, 338), (478, 338)]))

    s.append(mini_graph(584, 330, scale=0.64, mode="raw", label="kNN 子簇"))
    s.append(arrow_poly([(528, 338), (552, 338)]))

    s.append(block_3d(646, 280, 98, 38, d=7, label="LightGBM", theme="blue", font_size=12.5))
    s.append(block_3d(646, 350, 98, 42, d=7, label="12d 虚拟桥", sub_raw=f'{m_bar_sub("p", "", " ≥ 0.5 护栏")}', theme="apricot", font_size=12.0, is_cn=True))
    s.append(arrow_poly([(614, 324), (644, 300)]))
    s.append(arrow_poly([(614, 344), (644, 372)]))

    s.append(op_circle(786, 338, r=15, sym_raw="⊕", label_below_raw="并查集"))
    s.append(arrow_poly([(752, 300), (775, 327)]))
    s.append(arrow_poly([(752, 372), (775, 349)]))

    s.append(mini_graph(868, 330, scale=0.68, mode="pred", label="完整洗钱团伙"))
    s.append(arrow_poly([(802, 338), (834, 338)]))

    # RIGHT OUTPUT COLUMN
    s.append(dashed_box(952, 34, 176, 386, title="多尺度监管输出", title_pos="inside-top", rx=16, fill="#F7FBF8", stroke="#38761D", title_color="#275317"))
    s.append(arrow_poly([(930, 112), (950, 112)], marker="arrow-green", color="#38761D"))
    s.append(arrow_poly([(930, 338), (950, 338)], marker="arrow-green", color="#38761D"))

    s.append(block_3d(972, 82, 132, 62, d=7, label="账户对溯源", sub_raw="F1 = 0.866", theme="green", font_size=13.5, is_cn=True))
    s.append(block_3d(972, 196, 132, 62, d=7, label="高危种子检测", sub_raw="F1 = 83.29%", theme="blue", font_size=13.5, is_cn=True))
    s.append(block_3d(972, 310, 132, 66, d=7, label="跨池团伙还原", sub_raw="57→13簇 | 97.3%", theme="apricot", font_size=13.5, is_cn=True))
    s.append(arrow_poly([(1038, 150), (1038, 190)], dashed=True, color="#38761D"))
    s.append(arrow_poly([(1038, 264), (1038, 304)], dashed=True, color="#38761D"))

    s.append("</svg>")
    return "\n".join(s), W, H


# ==============================================================================
# SVG 2 (Slide 10): Work 2 Overall Network Architecture (MixGuard-v2)
# ==============================================================================
def build_svg2_work2_arch():
    W, H = 1180, 445
    s = [svg_header(W, H)]
    s.append(dashed_box(14, 12, 1152, 420, rx=22))

    # Operator Legend at top-left of middle area (below E_attr dashed route y=24!)
    s.append(op_legend_box(246, 48, [
        ("R", "GELU func"),
        ("C", "Concat"),
        ("σ", "Softmax"),
        ("⊗", "Gate Scale"),
    ]))

    # 1. Left Input Box
    s.append(dashed_box(32, 30, 184, 384, rx=16))
    s.append(mini_graph(90, 92, scale=0.76, mode="weighted"))
    s.append(matrix_grid(144, 66, rows=4, cols=2, cell=13, fill="#FFE6CC", dim_raw='<tspan font-style="italic">E</tspan> (m×5)'))
    s.append(f'<text x="124" y="148" text-anchor="middle" font-family="{FONT_CN}" font-size="11.5">多跳子图 {m_sub("G", "i")} + 边特征</text>')

    s.append(feature_strip(46, 198, ["0.1", "1", "10", "Δt"], cell_w=38, h=25, fill="#DAE8FC",
                           top_raw=f'池侧行为 {m_sub("X", "P")} (10d)'))
    s.append(feature_strip(46, 286, ["deg", "gas", "val", "life"], cell_w=38, h=25, fill="#DAE8FC",
                           top_raw=f'资金流统计 {m_sub("X", "F")} (34d)'))
    s.append(feature_strip(46, 368, ["wd", m_sub("m", "G"), m_sub("ρ", "P"), m_sub("ρ", "F")], cell_w=38, h=24, fill="#FFE6CC",
                           top_raw=f'角色上下文 {m_sub("c", "i")} (4d)'))

    # 2. Stage 1 Encoders
    s.append(block_3d(244, 134, 72, 48, d=9, label="SAGE", theme="green", font_size=15))
    s.append(arrow_poly([(216, 110), (230, 110), (230, 158), (242, 158)]))

    s.append(op_circle(348, 158, r=14, sym_raw="R"))
    s.append(arrow_poly([(324, 158), (332, 158)]))

    s.append(block_3d(382, 56, 98, 48, d=9, label="Edge-GATv2", sub_raw="4 Heads", theme="apricot", font_size=13.5))
    s.append(arrow_poly([(348, 144), (348, 80), (380, 80)]))
    # Route E(m×5) cleanly along y=24 ABOVE the legend!
    s.append(arrow_poly([(157, 48), (157, 24), (432, 24), (432, 48)], dashed=True, color="#C55A11", sw=1.4, marker="arrow-orange"))

    s.append(tensor_stack(410, 134, w=13, h=40, slices=3, step_x=5, step_y=-3, theme="green"))
    s.append(arrow_poly([(362, 158), (406, 158)]))

    s.append(op_circle(512, 158, r=14, sym_raw="C", label_below_raw="AttnPool"))
    s.append(arrow_poly([(488, 80), (512, 80), (512, 142)]))
    s.append(arrow_poly([(442, 158), (496, 158)]))

    s.append(block_3d(356, 200, 92, 40, d=8, label="Pool MLP", theme="blue", font_size=14))
    s.append(arrow_poly([(200, 212), (354, 212)]))

    s.append(block_3d(356, 280, 92, 40, d=8, label="Flow MLP", theme="blue", font_size=14))
    s.append(arrow_poly([(200, 298), (354, 298)]))

    s.append(block_3d(356, 358, 92, 40, d=8, label="Gate MLP", theme="apricot", font_size=14))
    s.append(arrow_poly([(200, 380), (354, 380)]))
    s.append(op_circle(492, 378, r=14, sym_raw="σ", label_below_raw="0.5 + 1.5β"))
    s.append(arrow_poly([(456, 378), (476, 378)]))

    # 3. Role-Aware Gated Scaling (⊗) + Concat + z_i
    s.append(op_circle(576, 158, r=13, sym_raw="⊗", fill="#FFF4E8", stroke="#D79B00"))
    s.append(op_circle(576, 220, r=13, sym_raw="⊗", fill="#FFF4E8", stroke="#D79B00"))
    s.append(op_circle(576, 300, r=13, sym_raw="⊗", fill="#FFF4E8", stroke="#D79B00"))

    s.append(arrow_poly([(526, 158), (561, 158)]))
    s.append(arrow_poly([(456, 220), (561, 220)]))
    s.append(arrow_poly([(456, 300), (561, 300)]))

    s.append(arrow_poly([(506, 378), (544, 378), (544, 167), (562, 167)], dashed=True, color="#C55A11", marker="arrow-orange"))
    s.append(arrow_poly([(544, 229), (562, 229)], dashed=True, color="#C55A11", marker="arrow-orange"))
    s.append(arrow_poly([(544, 309), (562, 309)], dashed=True, color="#C55A11", marker="arrow-orange"))

    s.append(op_circle(632, 220, r=14, sym_raw="C"))
    s.append(arrow_poly([(589, 158), (632, 158), (632, 204)]))
    s.append(arrow_poly([(589, 220), (616, 220)]))
    s.append(arrow_poly([(589, 300), (632, 300), (632, 236)]))

    s.append(tensor_stack(668, 190, w=15, h=54, slices=4, step_x=5.5, step_y=-3.5, theme="lavender",
                          label_raw=f'{m_sub("z", "i")} (128d)'))
    s.append(arrow_poly([(646, 220), (665, 220)]))

    # Dual Optimization Heads
    s.append(dashed_box(734, 42, 154, 128, title="去偏对比头", title_pos="inside-top", rx=14, stroke="#9673A6", fill="#FBF8FC", title_color="#5B2C6F", font_size=12))
    s.append('<circle cx="772" cy="96" r="10" fill="#CDE9B9" stroke="#38761D" stroke-width="1.3"/>')
    s.append(f'<text x="772" y="99" text-anchor="middle" font-family="{FONT_EN}" font-size="9.5">dep</text>')
    s.append('<circle cx="848" cy="96" r="10" fill="#CDE9B9" stroke="#38761D" stroke-width="1.3"/>')
    s.append(f'<text x="848" y="99" text-anchor="middle" font-family="{FONT_EN}" font-size="9.5">wd</text>')
    s.append('<line x1="784" y1="96" x2="836" y2="96" stroke="#38761D" stroke-width="1.8"/>')
    s.append(f'<text x="810" y="86" text-anchor="middle" font-family="{FONT_EN}" font-size="10.5" fill="#38761D">ω = 1.2</text>')
    s.append('<circle cx="810" cy="136" r="8.5" fill="#EAECEE" stroke="#7F8C8D" stroke-dasharray="3,2"/>')
    s.append(f'<text x="810" y="158" text-anchor="middle" font-family="{FONT_EN}" font-size="10.5" fill="#5B2C6F">PU γ=0.35 | {m_sub("L", "SupCon")}</text>')

    s.append(bipartite_mlp(766, 274, n1=4, n2=3, dx=44, dy=22, r=7.5, l1_raw=m_sub("z", "i"), l2_raw=m_sub("p̂", "i")))
    s.append(f'<text x="788" y="380" text-anchor="middle" font-family="{FONT_EN}" font-size="11.5" fill="#0A4C96">{m_sub("L", "BCE")}({m_sub("p̂", "i")}, {m_sub("y", "i")})</text>')

    s.append(arrow_poly([(708, 204), (722, 204), (722, 108), (732, 108)]))
    s.append(arrow_poly([(708, 232), (722, 232), (722, 306), (754, 306)]))

    # 4. Right Stage 2 & Stage 3 (Scheme A: Symmetrical Top-to-Bottom Flow)
    s.append(dashed_box(912, 30, 238, 384, title="局部成簇与双分支跨池归并", title_pos="inside-top", rx=16, stroke="#38761D", title_color="#275317", font_size=12.5))
    s.append(arrow_poly([(822, 306), (910, 306)], marker="arrow-green", color="#38761D"))
    s.append(arrow_poly([(712, 220), (910, 220)], dashed=True, color="#5B2C6F"))

    # Top centered kNN sub-clusters
    s.append(mini_graph(1031, 88, scale=0.50, mode="raw", label="kNN 子簇"))
    s.append(arrow_poly([(1006, 128), (976, 152)]))
    s.append(arrow_poly([(1056, 128), (1086, 152)]))

    # Symmetrical Left & Right 3D blocks
    s.append(block_3d(928, 156, 90, 38, d=7, label="LightGBM", theme="blue", font_size=12.5))
    s.append(block_3d(1038, 156, 94, 38, d=7, label="12d 虚拟桥", theme="apricot", font_size=12.0, is_cn=True))

    # Converging arrows into centered Union-Find with non-overlapping math labels
    s.append(arrow_poly([(973, 196), (973, 246), (1014, 246)]))
    s.append(arrow_poly([(1085, 196), (1085, 246), (1048, 246)]))
    s.append(f'<text x="952" y="224" text-anchor="middle" font-family="{FONT_EN}" font-size="12.0" fill="#0A4C96">{m_sub("s", "real")}</text>')
    s.append(f'<text x="1114" y="224" text-anchor="middle" font-family="{FONT_EN}" font-size="12.0" fill="#9C4100">{m_sub("s", "bridge")}</text>')

    s.append(op_circle(1031, 246, r=14, sym_raw="⊕", label_below_raw="Union-Find"))

    # Bottom centered merged gang cluster
    s.append(arrow_poly([(1031, 276), (1031, 300)], marker="arrow-green", color="#38761D"))
    s.append(mini_graph(1031, 338, scale=0.72, mode="pred", label="案件级洗钱团伙簇 C*"))

    s.append("</svg>")
    return "\n".join(s), W, H


# ==============================================================================
# SVG 3 (Slide 11 Right): EdgeResGAT & Role-Aware Gated Fusion Layer Diagram
# ==============================================================================
def build_svg3_s1_detail():
    W, H = 760, 455
    s = [svg_header(W, H)]

    # Upper Sub-frame: EdgeResGAT
    s.append(dashed_box(12, 18, 736, 214, title="EdgeResGAT 边感知残差注意力编码器", title_pos="top-badge", rx=16, stroke="#2F5597", title_color="#0A4C96", font_size=12.5))

    s.append(matrix_grid(32, 54, rows=3, cols=3, cell=13, fill="#E2F0D9", dim_raw=m_sub("X", "G")))
    s.append(mini_graph(52, 146, scale=0.60, mode="weighted"))
    s.append(curly_brace_v(84, 52, 174, side="right", w=9))

    s.append(block_3d(108, 86, 86, 52, d=8, label="SAGEConv", theme="green", font_size=13.5))
    s.append(arrow_poly([(95, 112), (106, 112)]))

    s.append(op_circle(228, 112, r=14, sym_raw="R", label_below_raw="LN+GELU"))
    s.append(arrow_poly([(202, 112), (212, 112)]))

    s.append(block_3d(282, 66, 116, 42, d=8, label="Edge-GATv2", sub_raw="Head 1..4", theme="apricot", font_size=13.5))
    s.append(block_3d(290, 82, 116, 42, d=8, label="Edge-GATv2", sub_raw="4-Head Attn", theme="apricot", font_size=13.5))
    s.append(arrow_poly([(242, 112), (288, 104)]))

    s.append(feature_strip(168, 176, ["val", "cnt", "Δt", "gas", "dir"], cell_w=34, h=22, fill="#FFE6CC", font_size=10.5))
    s.append(f'<text x="160" y="191" text-anchor="end" font-family="{FONT_EN}" font-size="11.5">{m_sub("e", "uv")} (5d):</text>')
    s.append(arrow_poly([(338, 187), (350, 187), (350, 128)], color="#C55A11", sw=1.5, marker="arrow-orange"))

    s.append(arrow_poly([(228, 96), (228, 42), (458, 42), (458, 96)], dashed=True, color="#38761D", sw=1.6, marker="arrow-green"))
    s.append(f'<text x="345" y="36" text-anchor="middle" font-family="{FONT_CN}" font-size="11" fill="#38761D">跳跃残差连接 {m_sub_sup("h", "", "(1)")}</text>')

    s.append(op_circle(458, 112, r=15, sym_raw="C", label_below_raw="JK Concat"))
    s.append(arrow_poly([(414, 104), (441, 112)]))

    s.append(block_3d(506, 86, 86, 50, d=8, label="AttnPool", sub_raw=f'∑ {m_sub("α", "v")} {m_sub("h", "v")}', theme="green", font_size=13.5))
    s.append(arrow_poly([(473, 112), (504, 112)]))

    s.append(tensor_stack(636, 82, w=15, h=50, slices=4, step_x=5.5, step_y=-3.5, theme="green",
                          label_raw=m_sub_sup("h", "i", "(G)"), sub_dim="128 dims"))
    s.append(arrow_poly([(600, 112), (632, 112)]))

    # Lower Sub-frame: Role-Aware Gated Fusion
    s.append(dashed_box(12, 254, 736, 188, title="Role-Aware Gated Fusion 角色感知门控残差融合", title_pos="top-badge", rx=16, stroke="#C55A11", title_color="#9C4100", font_size=12.5))

    s.append(feature_strip(32, 336, ["is_wd", "has_G", m_sub("ρ", "P"), m_sub("ρ", "F")], cell_w=42, h=26, fill="#FFE6CC",
                           top_raw=f'角色与稀疏上下文 {m_sub("c", "i")}', brace_text="4 dims", font_size=10.5))

    s.append(block_3d(226, 326, 82, 46, d=8, label="Gate MLP", theme="apricot", font_size=13.5))
    s.append(arrow_poly([(200, 349), (224, 349)]))

    s.append(op_circle(348, 349, r=15, sym_raw="σ", label_below_raw=f'{m_sub("β", "G")}, {m_sub("β", "P")}, {m_sub("β", "F")}'))
    s.append(arrow_poly([(316, 349), (331, 349)]))

    for v_raw, yy, thm in [(m_sub_sup("h", "i", "(G)"), 288, "green"),
                           (m_sub_sup("h", "i", "(P)"), 348, "blue"),
                           (m_sub_sup("h", "i", "(F)"), 408, "blue")]:
        fc = THEMES[thm][0]
        sc = THEMES[thm][3]
        s.append(f'<rect x="416" y="{yy-12}" width="64" height="24" rx="4" fill="{fc}" stroke="{sc}" stroke-width="1.2"/>')
        s.append(f'<text x="448" y="{yy+1}" text-anchor="middle" dominant-baseline="middle" font-family="{FONT_EN}" font-size="12.5">{v_raw}</text>')
        s.append(op_circle(518, yy, r=12.5, sym_raw="⊗", fill="#FFF4E8", stroke="#D79B00", font_size=14))
        s.append(arrow_poly([(480, yy), (504, yy)]))

    # Continuous orange gate trunk x=392 from y=270 to y=389!
    s.append('<line x1="363" y1="349" x2="392" y2="349" stroke="#C55A11" stroke-width="1.5" stroke-dasharray="6,4"/>')
    s.append('<line x1="392" y1="270" x2="392" y2="390" stroke="#C55A11" stroke-width="1.5" stroke-dasharray="6,4"/>')
    s.append(arrow_poly([(392, 270), (518, 270), (518, 274)], dashed=True, color="#C55A11", marker="arrow-orange"))
    s.append(arrow_poly([(392, 330), (518, 330), (518, 334)], dashed=True, color="#C55A11", marker="arrow-orange"))
    s.append(arrow_poly([(392, 390), (518, 390), (518, 394)], dashed=True, color="#C55A11", marker="arrow-orange"))

    # Link h_i^(G) starting BELOW "128 dims" (y=180) so zero text overlap!
    s.append(arrow_poly([(652, 180), (652, 240), (448, 240), (448, 274)], dashed=True, color="#38761D", marker="arrow-green"))

    s.append(op_circle(576, 348, r=15, sym_raw="C"))
    s.append(arrow_poly([(531, 288), (576, 288), (576, 331)]))
    s.append(arrow_poly([(531, 348), (559, 348)]))
    s.append(arrow_poly([(531, 408), (576, 408), (576, 365)]))

    s.append(op_circle(628, 348, r=15, sym_raw="L", label_below_raw="LN+Linear"))
    s.append(arrow_poly([(591, 348), (611, 348)]))

    s.append(tensor_stack(672, 318, w=15, h=52, slices=4, step_x=5.5, step_y=-3.5, theme="lavender",
                          label_raw=f'{m_sub("z", "i")} (128d)'))
    s.append(arrow_poly([(643, 348), (668, 348)]))

    s.append("</svg>")
    return "\n".join(s), W, H


# ==============================================================================
# SVG 4 (Slide 12): Decoupled Dual-Branch Cross-Mixer Virtual Bridge Clustering
# ==============================================================================
def build_svg4_virtual_bridge():
    W, H = 1160, 405
    s = [svg_header(W, H)]

    # Stage 1 Box (Left)
    s.append(dashed_box(16, 18, 278, 348, title="局部初始子簇（跨池拓扑断崖）", title_pos="bottom", rx=18))

    s.append(dashed_box(30, 42, 86, 178, rx=12, stroke="#2F5597", dash="5,4", fill="#F4F8FD"))
    s.append(f'<text x="73" y="60" text-anchor="middle" font-family="{FONT_CN}" font-size="11.5" font-weight="bold" fill="#0A4C96">存款簇 {m_sub("C", "a")}</text>')
    for cy_n in (92, 134, 176):
        s.append(f'<circle cx="73" cy="{cy_n}" r="11" fill="#BACEEF" stroke="#2F5597" stroke-width="1.2"/>')
    s.append('<line x1="73" y1="103" x2="73" y2="123" stroke="#333333" stroke-width="1.2"/>')
    s.append('<line x1="73" y1="145" x2="73" y2="165" stroke="#333333" stroke-width="1.2"/>')
    s.append(f'<text x="73" y="206" text-anchor="middle" font-family="{FONT_EN}" font-size="11.5" fill="#0A4C96">{m_bar_sub("p", "a", " = 0.88")}</text>')

    s.append(tornado_icon(138, 62, "10 ETH", 0.78))
    s.append(tornado_icon(138, 136, "100 ETH", 0.78))
    s.append(f'<text x="152" y="212" text-anchor="middle" font-family="{FONT_CN}" font-size="10.5" fill="#C0392B">零知识隔离</text>')
    s.append(arrow_poly([(90, 110), (132, 88)], dashed=True, color="#555555"))
    s.append(arrow_poly([(172, 88), (206, 110)], dashed=True, color="#555555"))
    s.append(arrow_poly([(90, 160), (132, 158)], dashed=True, color="#555555"))
    s.append(arrow_poly([(172, 158), (206, 160)], dashed=True, color="#555555"))

    s.append(dashed_box(194, 42, 86, 178, rx=12, stroke="#2F5597", dash="5,4", fill="#F4F8FD"))
    s.append(f'<text x="237" y="60" text-anchor="middle" font-family="{FONT_CN}" font-size="11.5" font-weight="bold" fill="#0A4C96">提款簇 {m_sub("C", "b")}</text>')
    for cy_n in (92, 134, 176):
        s.append(f'<circle cx="237" cy="{cy_n}" r="11" fill="#BACEEF" stroke="#2F5597" stroke-width="1.2"/>')
    s.append('<line x1="237" y1="103" x2="237" y2="123" stroke="#333333" stroke-width="1.2"/>')
    s.append('<line x1="237" y1="145" x2="237" y2="165" stroke="#333333" stroke-width="1.2"/>')
    s.append(f'<text x="237" y="206" text-anchor="middle" font-family="{FONT_EN}" font-size="11.5" fill="#0A4C96">{m_bar_sub("p", "b", " = 0.84")}</text>')

    s.append(dashed_box(52, 248, 206, 88, rx=12, stroke="#7F8C8D", dash="4,4", fill="#F8F9F9"))
    s.append('<circle cx="90" cy="288" r="11" fill="#EAECEE" stroke="#7F8C8D" stroke-width="1.2"/>')
    s.append('<circle cx="128" cy="288" r="11" fill="#EAECEE" stroke="#7F8C8D" stroke-width="1.2"/>')
    s.append('<line x1="101" y1="288" x2="117" y2="288" stroke="#7F8C8D" stroke-width="1.2"/>')
    s.append(f'<text x="198" y="283" text-anchor="middle" font-family="{FONT_CN}" font-size="11" fill="#555555">良性高频巨鲸簇</text>')
    s.append(f'<text x="198" y="304" text-anchor="middle" font-family="{FONT_EN}" font-size="11.2" fill="#C0392B">{m_bar_sub("p", "w", " = 0.12")}</text>')

    # Stage 2 Box (Center): Decoupled Dual-Branch Scoring
    s.append(dashed_box(334, 18, 502, 348, title="解耦双分支亲和度评估与可疑度护栏", title_pos="bottom", rx=18))

    # Branch 1 (Top)
    s.append(dashed_box(354, 38, 462, 108, title="Branch 1：同源局部真实边对", title_pos="top-badge", rx=14, stroke="#2F5597", title_color="#0A4C96", font_size=12))
    s.append(arrow_poly([(294, 92), (352, 92)], color="#2F5597", marker="arrow-blue"))

    s.append(feature_strip(374, 78, ["kNN边", "共享中继", "同池窗", "cos(z)"], cell_w=54, h=26, fill="#DAE8FC", font_size=11))
    s.append(block_3d(624, 66, 98, 46, d=8, label="LightGBM", theme="blue", font_size=14))
    s.append(arrow_poly([(590, 91), (622, 91)]))
    s.append(op_circle(774, 91, r=16, sym_raw=m_sub("s", "1"), label_below_raw=m_sub("s", "real"), fill="#EDF4FE", stroke="#2F5597", font_size=14))
    s.append(arrow_poly([(730, 91), (756, 91)]))

    # Branch 2 (Bottom)
    s.append(dashed_box(354, 168, 462, 180, title="Branch 2：跨混币虚拟桥梁分支", title_pos="top-badge", rx=14, stroke="#C55A11", title_color="#9C4100", font_size=12))
    s.append(arrow_poly([(294, 215), (352, 215)], color="#C55A11", marker="arrow-orange"))

    s.append(feature_strip(370, 200, ["Δt因果", "14d/24h FIFO", "Pool cos", "金额守恒", "Top3亲和"], cell_w=66, h=28, fill="#FFE6CC", brace_text="12 dims 跨池桥梁特征", font_size=10.8))

    s.append(block_3d(396, 286, 206, 44, d=7, label="可疑度护栏 Gate",
                      sub_raw=f'min({m_bar_sub("p", "")}) ≥ 0.50, |Δ{m_bar_sub("p", "")}| ≤ 0.35',
                      theme="red", font_size=12.5, is_cn=True))
    s.append(arrow_poly([(258, 298), (392, 308)], dashed=True, color="#C0392B", marker="arrow-red"))
    s.append('<rect x="294" y="278" width="56" height="16" fill="#FFFFFF"/>')
    s.append(f'<text x="318" y="290" text-anchor="middle" font-family="{FONT_CN}" font-size="11" font-weight="bold" fill="#C0392B">✕ 拦截误连</text>')

    # Linear (L) at top-right -> (⊗) at (774, 264); Guard enters LEFT of (⊗) so s_bridge below is 100% clear!
    s.append(op_circle(774, 214, r=14.5, sym_raw="L"))
    s.append(arrow_poly([(700, 214), (758, 214)]))
    s.append(op_circle(774, 268, r=15.5, sym_raw="⊗", label_below_raw=m_sub("s", "bridge"), fill="#FFF4E8", stroke="#D79B00", font_size=16))
    s.append(arrow_poly([(774, 229), (774, 250)]))
    s.append(arrow_poly([(610, 308), (732, 308), (732, 268), (756, 268)], color="#C0392B", marker="arrow-red"))

    # Stage 3 (Right): Union-Find Merge & Unified Case Cluster Output
    s.append(arrow_poly([(790, 91), (878, 91), (878, 160)]))
    s.append(arrow_poly([(790, 268), (878, 268), (878, 200)]))
    s.append(op_circle(878, 180, r=17.5, sym_raw="⊕", fill="#E8F6DD", stroke="#38761D", font_size=18))
    s.append('<rect x="844" y="204" width="68" height="16" rx="3" fill="#FFFFFF"/>')
    s.append(f'<text x="878" y="216" text-anchor="middle" font-family="{FONT_CN}" font-size="11" fill="#275317">并查集归并</text>')

    s.append(dashed_box(926, 18, 218, 348, title="案件级团伙还原结果", title_pos="bottom", rx=18))
    s.append(arrow_poly([(896, 180), (924, 180)], color="#38761D", marker="arrow-green"))

    s.append(dashed_box(944, 42, 182, 188, rx=16, stroke="#38761D", dash="6,4", fill="#F2FBF4"))
    s.append(f'<text x="1035" y="62" text-anchor="middle" font-family="{FONT_CN}" font-size="12" font-weight="bold" fill="#275317">合并洗钱团伙 C*</text>')

    for cy_n in (98, 142, 186):
        s.append(f'<circle cx="982" cy="{cy_n}" r="11" fill="#BACEEF" stroke="#2F5597" stroke-width="1.2"/>')
        s.append(f'<circle cx="1088" cy="{cy_n}" r="11" fill="#BACEEF" stroke="#2F5597" stroke-width="1.2"/>')
    s.append('<line x1="982" y1="109" x2="982" y2="131" stroke="#333333" stroke-width="1.2"/>')
    s.append('<line x1="982" y1="153" x2="982" y2="175" stroke="#333333" stroke-width="1.2"/>')
    s.append('<line x1="1088" y1="109" x2="1088" y2="131" stroke="#333333" stroke-width="1.2"/>')
    s.append('<line x1="1088" y1="153" x2="1088" y2="175" stroke="#333333" stroke-width="1.2"/>')

    s.append('<line x1="994" y1="98" x2="1076" y2="98" stroke="#C55A11" stroke-width="2.4" stroke-dasharray="6,4"/>')
    s.append('<line x1="994" y1="142" x2="1076" y2="142" stroke="#C55A11" stroke-width="2.4" stroke-dasharray="6,4"/>')
    s.append(f'<text x="1035" y="132" text-anchor="middle" font-family="{FONT_CN}" font-size="10.5" font-weight="bold" fill="#C55A11">跨池虚拟桥</text>')
    s.append(f'<text x="1035" y="216" text-anchor="middle" font-family="{FONT_CN}" font-size="11.5" font-weight="bold" fill="#275317">57 簇 → 13 簇 (-77.2%)</text>')

    s.append(dashed_box(958, 256, 154, 76, rx=12, stroke="#7F8C8D", dash="4,4", fill="#F8F9F9"))
    s.append('<circle cx="998" cy="288" r="10" fill="#EAECEE" stroke="#7F8C8D"/>')
    s.append('<circle cx="1034" cy="288" r="10" fill="#EAECEE" stroke="#7F8C8D"/>')
    s.append('<line x1="1008" y1="288" x2="1024" y2="288" stroke="#7F8C8D"/>')
    s.append(f'<text x="1035" y="318" text-anchor="middle" font-family="{FONT_CN}" font-size="10.8" fill="#555555">良性簇保持隔离 (纯度98.8%)</text>')

    s.append("</svg>")
    return "\n".join(s), W, H


# ==============================================================================
# SVG 4-Simple (Slide 10): Academic P9-Style Simplified Dual-Branch Overview
# ==============================================================================
def build_svg4_simple_academic():
    W, H = 1140, 336
    s = [svg_header(W, H)]

    # 1. Left Box: Stage 2 Input Sub-clusters
    s.append(dashed_box(14, 14, 254, 290, title="阶段二：局部初始子簇", title_pos="inside-top", rx=16, stroke="#555555", title_color="#1F1F1F", font_size=13.0))

    # Deposit sub-cluster Ca
    s.append(dashed_box(30, 62, 88, 178, rx=12, stroke="#2F5597", fill="#F8FBFF"))
    s.append(f'<text x="74" y="84" text-anchor="middle" font-family="{FONT_CN}" font-size="12.2" font-weight="bold" fill="#0A4C96">存款簇 {m_sub("C", "a")}</text>')
    s.append('<line x1="74" y1="114" x2="74" y2="202" stroke="#333333" stroke-width="1.3"/>')
    for cy in (114, 158, 202):
        s.append(f'<circle cx="74" cy="{cy}" r="10.5" fill="#BACEEF" stroke="#595959" stroke-width="1.1"/>')

    # Clean ZK Isolation Divider
    s.append('<line x1="141" y1="70" x2="141" y2="232" stroke="#888888" stroke-width="1.4" stroke-dasharray="5,4"/>')
    s.append('<rect x="122" y="138" width="38" height="38" rx="4" fill="#FFFFFF" stroke="#D79B00" stroke-width="1.0"/>')
    s.append(f'<text x="141" y="154" text-anchor="middle" font-family="{FONT_CN}" font-size="10.5" font-weight="bold" fill="#9C4100">混币</text>')
    s.append(f'<text x="141" y="169" text-anchor="middle" font-family="{FONT_CN}" font-size="10.5" font-weight="bold" fill="#9C4100">隔离</text>')

    # Withdrawal sub-cluster Cb
    s.append(dashed_box(164, 62, 88, 178, rx=12, stroke="#2F5597", fill="#F8FBFF"))
    s.append(f'<text x="208" y="84" text-anchor="middle" font-family="{FONT_CN}" font-size="12.2" font-weight="bold" fill="#0A4C96">提款簇 {m_sub("C", "b")}</text>')
    s.append('<line x1="208" y1="114" x2="208" y2="202" stroke="#333333" stroke-width="1.3"/>')
    for cy in (114, 158, 202):
        s.append(f'<circle cx="208" cy="{cy}" r="10.5" fill="#BACEEF" stroke="#595959" stroke-width="1.1"/>')

    s.append(f'<text x="141" y="274" text-anchor="middle" font-family="{FONT_CN}" font-size="12.0" fill="#555555">零知识切断边连 · 簇呈碎片化</text>')

    # Arrows Left -> Middle
    s.append(arrow_poly([(268, 114), (306, 114)], marker="arrow-blue", color="#2F5597", sw=1.7))
    s.append(arrow_poly([(268, 214), (306, 214)], marker="arrow-orange", color="#C55A11", sw=1.7))

    # 2. Middle Box: Stage 3 Decoupled Dual-Branch
    s.append(dashed_box(308, 14, 534, 290, title="阶段三：解耦双分支亲和度评估与归并", title_pos="inside-top", rx=16, stroke="#2F5597", title_color="#0A4C96", font_size=13.0))

    # Branch 1 (Top row - Blue 3D blocks)
    s.append(f'<text x="330" y="74" text-anchor="start" font-family="{FONT_CN}" font-size="11.8" font-weight="bold" fill="#0A4C96">Branch 1: 同源局部真实边</text>')
    s.append(block_3d(330, 88, 134, 46, d=8, label="局部拓扑与嵌入", theme="blue", font_size=13.0, is_cn=True))
    s.append(arrow_poly([(472, 111), (508, 111)], sw=1.5))
    s.append(block_3d(512, 88, 126, 46, d=8, label="LightGBM", theme="blue", font_size=14.0))

    # Branch 2 (Bottom row - Apricot 3D blocks)
    s.append(f'<text x="330" y="176" text-anchor="start" font-family="{FONT_CN}" font-size="11.8" font-weight="bold" fill="#9C4100">Branch 2: 跨混币虚拟桥梁</text>')
    s.append(block_3d(330, 190, 134, 46, d=8, label="12维跨池特征", theme="apricot", font_size=13.0, is_cn=True))
    s.append(arrow_poly([(472, 213), (508, 213)], sw=1.5))
    s.append(block_3d(512, 190, 126, 46, d=8, label="可疑度护栏", theme="apricot", font_size=13.0, is_cn=True))
    s.append(f'<text x="575" y="262" text-anchor="middle" font-family="{FONT_CN}" font-size="11.5" fill="#8A4B08">阻断良性高频巨鲸误连</text>')

    # Converging arrows into Union-Find operator circle
    s.append(arrow_poly([(646, 111), (714, 111), (714, 152), (748, 152)], sw=1.5))
    s.append(arrow_poly([(646, 213), (714, 213), (714, 174), (748, 174)], sw=1.5))
    s.append(f'<text x="680" y="102" text-anchor="middle" font-family="{FONT_EN}" font-size="12.8" fill="#0A4C96">{m_sub("s", "real")}</text>')
    s.append(f'<text x="680" y="204" text-anchor="middle" font-family="{FONT_EN}" font-size="12.8" fill="#9C4100">{m_sub("s", "bridge")}</text>')

    s.append(op_circle(766, 163, r=16, sym_raw="⊕", label_below_raw="并查集归并", fill="#EEF7EE", stroke="#38761D"))

    # Arrow Middle -> Right
    s.append(arrow_poly([(782, 163), (880, 163)], marker="arrow-green", color="#38761D", sw=1.8))

    # 3. Right Box: Case-level Gang Restoration
    s.append(dashed_box(882, 14, 244, 290, title="案件级团伙还原", title_pos="inside-top", rx=16, stroke="#38761D", title_color="#275317", fill="#F7FBF8", font_size=13.0))

    s.append(dashed_box(904, 62, 200, 178, rx=12, stroke="#38761D", fill="#FFFFFF"))
    s.append(f'<text x="1004" y="84" text-anchor="middle" font-family="{FONT_CN}" font-size="12.5" font-weight="bold" fill="#275317">完整洗钱团伙 C*</text>')
    s.append('<line x1="948" y1="114" x2="948" y2="202" stroke="#333333" stroke-width="1.3"/>')
    s.append('<line x1="1060" y1="114" x2="1060" y2="202" stroke="#333333" stroke-width="1.3"/>')
    s.append('<line x1="959" y1="114" x2="1049" y2="114" stroke="#C55A11" stroke-width="2.0" stroke-dasharray="5,4"/>')
    s.append('<line x1="959" y1="158" x2="1049" y2="158" stroke="#C55A11" stroke-width="2.0" stroke-dasharray="5,4"/>')
    s.append(f'<text x="1004" y="146" text-anchor="middle" font-family="{FONT_CN}" font-size="11.2" font-weight="bold" fill="#9C4100">跨池虚拟桥</text>')
    for cy in (114, 158, 202):
        s.append(f'<circle cx="948" cy="{cy}" r="10.5" fill="#BACEEF" stroke="#595959" stroke-width="1.1"/>')
        s.append(f'<circle cx="1060" cy="{cy}" r="10.5" fill="#BACEEF" stroke="#595959" stroke-width="1.1"/>')

    s.append(f'<text x="1004" y="274" text-anchor="middle" font-family="{FONT_CN}" font-size="12.0" font-weight="bold" fill="#275317">57 → 13 簇 (-77.2%) | 纯度 98.8%</text>')

    # Footnote
    s.append(f'<text x="1126" y="326" text-anchor="end" font-family="{FONT_CN}" font-size="11.5" fill="#666666">注：12 维跨池桥梁特征、可疑度护栏阈值与详细交互流程见附录 P21–P22</text>')

    s.append("</svg>")
    return "\n".join(s), W, H


def render_svg_to_png(svg_path, png_path, w, h, scale=3):
    html_wrap = svg_path + ".tmp.html"
    with open(svg_path, "r", encoding="utf-8") as f:
        svg_txt = f.read()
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

    from PIL import Image
    im = Image.open(png_path)
    im = im.crop((0, 0, w * scale, h * scale))
    im.save(png_path, dpi=(300, 300))


def main():
    specs = [
        ("fig1_overall_framework.svg", build_svg1_overall),
        ("fig2_mixguard_v2_arch.svg", build_svg2_work2_arch),
        ("fig3_edgeresgat_gate.svg", build_svg3_s1_detail),
        ("fig4_virtual_bridge.svg", build_svg4_virtual_bridge),
        ("fig4_virtual_bridge_simple.svg", build_svg4_simple_academic),
    ]
    for fname, builder in specs:
        svg_str, w, h = builder()
        svg_path = os.path.join(SVG_DIR, fname)
        png_path = os.path.join(PNG_DIR, fname.replace(".svg", ".png"))
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(svg_str)
        render_svg_to_png(svg_path, png_path, w, h, scale=3)
        print(f"Saved SVG: {svg_path}  ({w}x{h}) -> PNG: {png_path}")


if __name__ == "__main__":
    main()
