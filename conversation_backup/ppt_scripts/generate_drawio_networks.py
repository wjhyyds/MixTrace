#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate native, 100% component-editable Draw.io (.drawio / mxfile) XML diagrams
matching 王京汇's Slide 7-9 visual grammar (dashed rounded frames, 3D cubes,
operator circles, matrix grids, segmented vector strips, curly braces,
periwinkle graph nodes, Tornado pool icons, and live orthogonal port-snapped edges).
"""

import os
import html
import xml.etree.ElementTree as ET

OUT_DIR = "/home/user/下载/MixBroker-main/drawio_figures"
os.makedirs(OUT_DIR, exist_ok=True)


class DrawioCanvas:
    """Builder for one Draw.io <diagram> page with strictly unique mxCell IDs."""

    def __init__(self, name, page_w=1200, page_h=500):
        self.name = name
        self.page_w = page_w
        self.page_h = page_h
        self._next_id = 2
        self.cells = []

    def _uid(self):
        cid = str(self._next_id)
        self._next_id += 1
        return cid

    def add_vertex(self, x, y, w, h, value="", style="", parent="1"):
        cid = self._uid()
        val_esc = html.escape(str(value), quote=True)
        self.cells.append(
            f'        <mxCell id="{cid}" value="{val_esc}" style="{style}" vertex="1" parent="{parent}">\n'
            f'          <mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry" />\n'
            f'        </mxCell>'
        )
        return cid

    def add_edge(self, src=None, tgt=None, style="", value="", waypoints=None,
                 src_pt=None, tgt_pt=None, parent="1"):
        cid = self._uid()
        val_esc = html.escape(str(value), quote=True)
        attrs = [f'id="{cid}"', f'value="{val_esc}"', f'style="{style}"', 'edge="1"', f'parent="{parent}"']
        if src:
            attrs.append(f'source="{src}"')
        if tgt:
            attrs.append(f'target="{tgt}"')
        geom_inner = []
        if src_pt:
            geom_inner.append(f'            <mxPoint x="{src_pt[0]}" y="{src_pt[1]}" as="sourcePoint" />')
        if tgt_pt:
            geom_inner.append(f'            <mxPoint x="{tgt_pt[0]}" y="{tgt_pt[1]}" as="targetPoint" />')
        if waypoints:
            pts_xml = "\n".join(f'              <mxPoint x="{px}" y="{py}" />' for px, py in waypoints)
            geom_inner.append(f'            <Array as="points">\n{pts_xml}\n            </Array>')
        if geom_inner:
            geom = '          <mxGeometry relative="1" as="geometry">\n' + "\n".join(geom_inner) + '\n          </mxGeometry>'
        else:
            geom = '          <mxGeometry relative="1" as="geometry" />'
        self.cells.append(f'        <mxCell {" ".join(attrs)}>\n{geom}\n        </mxCell>')
        return cid

    # -------------------- Reusable Academic Components --------------------

    def dashed_box(self, x, y, w, h, title="", title_pos="none",
                   stroke="#222222", fill="none", title_color="#1F1F1F", font_size=12.5, arc=10):
        style = (
            f"rounded=1;whiteSpace=wrap;html=1;dashed=1;dashPattern=8 4;arcSize={arc};"
            f"fillColor={fill};strokeColor={stroke};strokeWidth=1.5;verticalAlign=top;"
            f"fontFamily=Microsoft YaHei;fontSize={font_size};fontStyle=1;fontColor={title_color};spacingTop=4;"
        )
        box_val = title if title_pos == "inside-top" else ""
        bid = self.add_vertex(x, y, w, h, value=box_val, style=style)
        if title and title_pos == "top-badge":
            est_w = sum(font_size * (1.05 if ord(c) > 127 else 0.62) for c in title) + 26
            b_style = (
                f"rounded=1;whiteSpace=wrap;html=1;arcSize=24;fillColor=#FFFFFF;"
                f"strokeColor={stroke};strokeWidth=1.2;fontFamily=Microsoft YaHei;"
                f"fontSize={font_size};fontStyle=1;fontColor={title_color};"
            )
            self.add_vertex(x + 16, y - 12, round(est_w), 24, value=title, style=b_style)
        elif title and title_pos == "bottom":
            self.label(x, y + h + 4, w, 22, title, font_size=12, bold=False, color=title_color)
        return bid

    def label(self, x, y, w, h, value, font_size=11.5, bold=False, color="#1F1F1F",
              align="center", font="Microsoft YaHei", fill="none", stroke="none"):
        st = (
            f"text;html=1;align={align};verticalAlign=middle;whiteSpace=wrap;rounded=1;"
            f"fillColor={fill};strokeColor={stroke};fontFamily={font};fontSize={font_size};"
            f"fontColor={color};fontStyle={1 if bold else 0};"
        )
        return self.add_vertex(x, y, w, h, value=value, style=st)

    def cube_3d(self, x, y, w, h, label="", sub="", theme="green", font_size=14, size=10):
        pal = {
            "green":    ("#CDE9B9", "#6B9E54"),
            "blue":     ("#DAE8FC", "#6C8EBF"),
            "apricot":  ("#FFE6CC", "#D79B00"),
            "lavender": ("#E1D5E7", "#9673A6"),
            "red":      ("#FADBD8", "#C0392B"),
            "gray":     ("#EAECEE", "#7F8C8D"),
        }
        fc, sc = pal[theme]
        val = f"<b>{label}</b>" if not sub else f"<b>{label}</b><br><span style='font-size:10.5px;font-weight:normal;color:#333333'>{sub}</span>"
        # Native Draw.io isometric 3D cube!
        st = (
            f"shape=cube;whiteSpace=wrap;html=1;boundedLbl=1;backgroundOutline=1;"
            f"darkOpacity=0.06;darkOpacity2=0.14;size={size};flipH=1;shadow=1;"
            f"fillColor={fc};strokeColor={sc};strokeWidth=1.2;"
            f"fontFamily=Times New Roman;fontSize={font_size};fontColor=#111111;"
        )
        return self.add_vertex(x, y, w, h, value=val, style=st)

    def tensor_stack(self, x, y, w=18, h=48, slices=4, step_x=6, step_y=-4, theme="green", label=""):
        pal = {
            "green":    ("#CDE9B9", "#6B9E54"),
            "blue":     ("#DAE8FC", "#6C8EBF"),
            "apricot":  ("#FFE6CC", "#D79B00"),
            "lavender": ("#E1D5E7", "#9673A6"),
        }
        fc, sc = pal[theme]
        st = (
            f"shape=parallelogram;perimeter=parallelogramPerimeter;whiteSpace=wrap;html=1;"
            f"fixedSize=1;size=6;direction=south;fillColor={fc};strokeColor={sc};"
            f"strokeWidth=1.0;shadow=1;"
        )
        last_id = None
        for i in range(slices - 1, -1, -1):
            cid = self.add_vertex(x + i * step_x, y + i * step_y, w, h, value="", style=st)
            if i == 0:
                last_id = cid
        if label:
            cx = x + (slices - 1) * step_x / 2 + w / 2
            self.label(cx - 46, y + h + 4, 92, 28, label, font_size=11, font="Times New Roman")
        return last_id

    def op_circle(self, cx, cy, r=15, sym="R", label_below="", fill="#FFFFFF", stroke="#444444", font_size=15):
        st = (
            f"ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor={fill};"
            f"strokeColor={stroke};strokeWidth=1.2;fontFamily=Times New Roman;"
            f"fontSize={font_size};fontColor=#111111;"
        )
        cid = self.add_vertex(cx - r, cy - r, 2 * r, 2 * r, value=sym, style=st)
        if label_below:
            self.label(cx - 42, cy + r + 1, 84, 18, label_below, font_size=10.5, font="Microsoft YaHei", fill="#FFFFFF")
        return cid

    def matrix_grid(self, x, y, rows=3, cols=3, cell=14, fill="#E2F0D9", top_label=""):
        ids = []
        st = f"rounded=0;whiteSpace=wrap;html=1;fillColor={fill};strokeColor=#333333;strokeWidth=1.0;"
        for r in range(rows):
            for c in range(cols):
                ids.append(self.add_vertex(x + c * cell, y + r * cell, cell, cell, value="", style=st))
        if top_label:
            self.label(x - 16, y - 20, cols * cell + 32, 18, top_label, font_size=11, font="Times New Roman")
        return ids[0]

    def feature_strip(self, x, y, items, cell_w=48, h=26, fill="#DAE8FC", stroke="#333333",
                      top_label="", brace_label="", font_size=11):
        st = (
            f"rounded=0;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
            f"strokeWidth=1.1;fontFamily=Times New Roman;fontSize={font_size};fontColor=#111111;"
        )
        cell_ids = []
        for i, txt in enumerate(items):
            cell_ids.append(self.add_vertex(x + i * cell_w, y, cell_w, h, value=txt, style=st))
        total_w = len(items) * cell_w
        if top_label:
            self.label(x - 10, y - 22, total_w + 20, 20, top_label, font_size=11.2, font="Microsoft YaHei")
        if brace_label:
            self.brace_h(x + 2, y + h + 2, total_w - 4, 10)
            self.label(x - 10, y + h + 13, total_w + 20, 18, brace_label, font_size=10.8, font="Microsoft YaHei")
        return cell_ids[0], cell_ids[-1]

    def brace_v(self, x, y, w=14, h=110, flip_h=True):
        st = f"shape=curlyBracket;whiteSpace=wrap;html=1;rounded=1;flipH={1 if flip_h else 0};strokeColor=#1F1F1F;strokeWidth=1.4;fillColor=none;"
        return self.add_vertex(x, y, w, h, value="", style=st)

    def brace_h(self, x, y, w=120, h=12):
        # Horizontal downward curly bracket using rotated curlyBracket
        st = "shape=curlyBracket;whiteSpace=wrap;html=1;rounded=1;direction=south;strokeColor=#1F1F1F;strokeWidth=1.3;fillColor=none;"
        return self.add_vertex(x, y, w, h, value="", style=st)

    def tornado_pool(self, x, y, eth_label="10 ETH", scale=1.0):
        w, h = round(32 * scale), round(40 * scale)
        doc_st = "shape=note;whiteSpace=wrap;html=1;backgroundOutline=1;size=9;fillColor=#FFFFFF;strokeColor=#111111;strokeWidth=1.6;"
        did = self.add_vertex(x, y, w, h, value="", style=doc_st)
        swirl_d = round(18 * scale)
        sw_st = "ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=none;strokeColor=#34D399;strokeWidth=3.5;"
        self.add_vertex(x + round(4 * scale), y + round(16 * scale), swirl_d, swirl_d, value="", style=sw_st)
        self.label(x - 14, y + h + 1, w + 28, 16, eth_label, font_size=10, font="Times New Roman")
        return did

    def mini_graph(self, cx, cy, scale=1.0, mode="raw", label=""):
        """Editable graph of individual periwinkle nodes & live connecting edges!"""
        rel = [(-18, -24), (20, -15), (-26, 2), (2, 6), (-15, 26), (22, 23)]
        r = max(6, round(8.5 * scale))
        nids = []
        for i, (dx, dy) in enumerate(rel):
            fc = "#F5B7B1" if (mode == "weighted" and i == 3) else "#BACEEF"
            st = f"ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor={fc};strokeColor=#595959;strokeWidth=1.1;"
            nids.append(self.add_vertex(round(cx + dx * scale - r), round(cy + dy * scale - r), 2 * r, 2 * r, style=st))

        e_norm = "endArrow=none;html=1;strokeColor=#333333;strokeWidth=1.1;"
        for u, v in [(0, 1), (0, 2), (2, 3), (2, 4), (3, 5)]:
            self.add_edge(nids[u], nids[v], style=e_norm)
        if mode == "raw":
            self.add_edge(nids[1], nids[3], style=e_norm)
            self.add_edge(nids[4], nids[5], style=e_norm)
        elif mode == "weighted":
            self.add_edge(nids[1], nids[3], style="endArrow=none;html=1;strokeColor=#C55A11;strokeWidth=2.2;")
            self.add_edge(nids[4], nids[5], style="endArrow=none;html=1;strokeColor=#2F5597;strokeWidth=2.0;")
        elif mode == "pred":
            self.add_edge(nids[0], nids[3], style="endArrow=none;dashed=1;html=1;strokeColor=#C0392B;strokeWidth=1.5;")
            self.add_edge(nids[1], nids[3], style="endArrow=none;dashed=1;html=1;strokeColor=#C0392B;strokeWidth=1.5;")
            self.add_edge(nids[4], nids[5], style="endArrow=none;dashed=1;html=1;strokeColor=#27AE60;strokeWidth=1.5;")

        if label:
            self.label(cx - 56, round(cy + 28 * scale + r + 2), 112, 18, label, font_size=11)
        return nids[3]  # center node id

    def bipartite_mlp(self, x, y, n1=4, n2=4, dx=44, dy=22, r=7, l1="src", l2="dst"):
        st = "ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#BACEEF;strokeColor=#595959;strokeWidth=1.0;"
        left_ids, right_ids = [], []
        for i in range(n1):
            left_ids.append(self.add_vertex(x - r, y + i * dy - r, 2 * r, 2 * r, style=st))
        for j in range(n2):
            right_ids.append(self.add_vertex(x + dx - r, y + j * dy - r, 2 * r, 2 * r, style=st))
        e_st = "endArrow=none;html=1;strokeColor=#444444;strokeWidth=0.75;"
        for a in left_ids:
            for b in right_ids:
                self.add_edge(a, b, style=e_st)
        bot_y = y + (max(n1, n2) - 1) * dy + r + 2
        if l1:
            self.label(x - 18, bot_y, 36, 16, l1, font_size=11, font="Times New Roman")
        if l2:
            self.label(x + dx - 18, bot_y, 36, 16, l2, font_size=11, font="Times New Roman")
        return left_ids, right_ids

    def arrow(self, src=None, tgt=None, ex=1.0, ey=0.5, enx=0.0, eny=0.5,
              color="#1F1F1F", dashed=False, sw=1.5, waypoints=None, src_pt=None, tgt_pt=None, label=""):
        d_s = "dashed=1;dashPattern=6 4;" if dashed else ""
        port_s = ""
        if src:
            port_s += f"exitX={ex};exitY={ey};exitDx=0;exitDy=0;"
        if tgt:
            port_s += f"entryX={enx};entryY={eny};entryDx=0;entryDy=0;"
        st = (
            f"edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
            f"{port_s}{d_s}strokeColor={color};strokeWidth={sw};endArrow=classic;endFill=1;"
            f"fontFamily=Microsoft YaHei;fontSize=10.5;fontColor={color};labelBackgroundColor=#FFFFFF;"
        )
        return self.add_edge(src=src, tgt=tgt, style=st, value=label,
                             waypoints=waypoints, src_pt=src_pt, tgt_pt=tgt_pt)

    def legend_ops(self, x, y, items):
        for i, (sym, desc) in enumerate(items):
            cy = y + i * 24
            self.op_circle(x, cy, r=9, sym=sym, font_size=11)
            self.label(x + 14, cy - 9, 86, 18, desc, font_size=10.8, align="left", font="Times New Roman")

    def to_diagram_xml(self, diagram_id):
        cells_str = "\n".join(self.cells)
        return f'''  <diagram id="{diagram_id}" name="{html.escape(self.name, quote=True)}">
    <mxGraphModel dx="1320" dy="760" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{self.page_w}" pageHeight="{self.page_h}" math="0" shadow="0">
      <root>
        <mxCell id="0" />
        <mxCell id="1" parent="0" />
{cells_str}
      </root>
    </mxGraphModel>
  </diagram>'''


def wrap_mxfile(diagrams_xml_list):
    body = "\n".join(diagrams_xml_list)
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<mxfile host="app.diagrams.net" modified="2026-12-01T14:00:00.000Z" agent="Antigravity" version="24.7.0" type="device">
{body}
</mxfile>
'''


# ==============================================================================
# Page 1 (Slide 6): Overall Two-Stage Thesis Framework
# ==============================================================================
def build_page1():
    c = DrawioCanvas("P6-论文总体研究框架", 1220, 490)
    # Outer dashed border
    c.dashed_box(14, 14, 1188, 460, arc=6)

    # Left Multi-source Data Box (centered ETH icons + enlarged multi-hop graph!)
    data_box = c.dashed_box(30, 34, 190, 420, title="链上多源交易数据", title_pos="inside-top", fill="#FAFAFA")
    c.tornado_pool(66, 78, "0.1/1 ETH", 0.90)
    c.tornado_pool(155, 78, "10/100 ETH", 0.90)
    c.label(40, 140, 170, 18, "Tornado Cash 混币池", font_size=11.5)
    c.feature_strip(44, 206, ["ENS", "0x7a..", "0x9f.."], cell_w=54, h=26, fill="#DAE8FC", top_label="ENS 域名关联对")
    c.mini_graph(125, 340, scale=1.28, mode="weighted", label="MixLaunder 27案多跳图")
    br_main = c.brace_v(226, 66, 14, 356, flip_h=True)

    # TOP BRANCH: Work 1 (No chapter numbers)
    b_ch3 = c.dashed_box(264, 34, 712, 182, title="研究内容一：微观匿名账户对识别网络 (AdvanceGNN)", title_pos="top-badge", stroke="#2F5597", title_color="#0A4C96", font_size=12)
    c.arrow(src=br_main, tgt=b_ch3, ex=1.0, ey=0.25, enx=0.0, eny=0.50, color="#2F5597")

    c.matrix_grid(282, 68, rows=3, cols=3, cell=13, fill="#E2F0D9", top_label="<i>X</i> (N×48)")
    c.label(292, 110, 20, 18, "+", font_size=14, bold=True, font="Times New Roman")
    c.mini_graph(302, 152, scale=0.56, mode="raw", label="MIG")
    br_ch3 = c.brace_v(334, 62, 11, 126, flip_h=True)

    sage = c.cube_3d(358, 98, 74, 52, label="SAGE", theme="green", font_size=14)
    c.arrow(br_ch3, sage, ex=1.0, ey=0.5, enx=0.0, eny=0.5)

    r1 = c.op_circle(464, 124, r=14, sym="R")
    c.arrow(sage, r1)

    gat = c.cube_3d(500, 56, 74, 46, label="GAT", theme="green", font_size=14)
    c.arrow(r1, gat, ex=0.5, ey=0.0, enx=0.0, eny=0.5)

    r2 = c.op_circle(614, 79, r=14, sym="R")
    c.arrow(gat, r2)

    st_res = c.tensor_stack(528, 120, w=14, h=42, slices=3, step_x=5, step_y=-3, theme="green")
    c.arrow(r1, st_res, ex=1.0, ey=0.5, enx=0.0, eny=0.5)

    cc1 = c.op_circle(614, 140, r=14, sym="C")
    c.arrow(r2, cc1, ex=0.5, ey=1.0, enx=0.5, eny=0.0)
    c.arrow(st_res, cc1, ex=1.0, ey=0.5, enx=0.0, eny=0.5)

    st_jk = c.tensor_stack(654, 112, w=14, h=48, slices=5, step_x=4.5, step_y=-3, theme="green")
    c.arrow(cc1, st_jk)

    lin1 = c.op_circle(736, 136, r=14, sym="L")
    c.arrow(st_jk, lin1)

    l_nodes, r_nodes = c.bipartite_mlp(786, 94, n1=4, n2=4, dx=40, dy=22, r=7, l1="src", l2="dst")
    c.arrow(lin1, l_nodes[1], ex=1.0, ey=0.5, enx=0.0, eny=0.5)

    n_a = c.add_vertex(872, 114, 20, 20, style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#BACEEF;strokeColor=#595959;")
    n_b = c.add_vertex(932, 114, 20, 20, style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#BACEEF;strokeColor=#595959;")
    c.add_edge(n_a, n_b, style="endArrow=none;dashed=1;html=1;strokeColor=#C0392B;strokeWidth=1.8;")
    c.arrow(r_nodes[1], n_a, ex=1.0, ey=0.5, enx=0.0, eny=0.5)
    c.label(870, 92, 84, 20, "<i>ŷ</i><sub>pair</sub>", font_size=12.5, font="Times New Roman")
    c.label(870, 140, 84, 20, "充提匿名对", font_size=11, color="#0A4C96")

    # Vertical Evolution Arrow between Chapter 3 and Chapter 4
    b_ch4 = c.dashed_box(264, 254, 712, 200, title="研究内容二：多视图融合与跨池聚类追踪网络 (MixTrace)", title_pos="top-badge", stroke="#C55A11", title_color="#9C4100", font_size=12)
    c.arrow(b_ch3, b_ch4, ex=0.5, ey=1.0, enx=0.5, eny=0.0, color="#C55A11", dashed=True, sw=1.8, label="残差注意力演进 → 跨池多视图追踪")
    c.arrow(src=br_main, tgt=b_ch4, ex=1.0, ey=0.78, enx=0.0, eny=0.50, color="#C55A11")

    # BOTTOM BRANCH: Chapter 4 (Work 2 — includes c_i context input clearly!)
    enc_g = c.cube_3d(280, 276, 102, 34, label="EdgeResGAT", theme="green", font_size=12)
    enc_p = c.cube_3d(280, 322, 102, 32, label="Pool MLP", theme="blue", font_size=12)
    enc_f = c.cube_3d(280, 364, 102, 32, label="Flow MLP", theme="blue", font_size=12)
    ctx_c = c.add_vertex(280, 412, 102, 24, value="上下文 <i>c</i><sub>i</sub> (4d)", style="rounded=0;whiteSpace=wrap;html=1;fillColor=#FFE6CC;strokeColor=#D79B00;fontFamily=Microsoft YaHei;fontSize=10.5;")

    gate_op = c.op_circle(436, 340, r=16, sym="⊗", label_below="Gate β", fill="#FFF4E8", stroke="#D79B00")
    c.arrow(enc_g, gate_op, ex=1.0, ey=0.5, enx=0.5, eny=0.0)
    c.arrow(enc_p, gate_op, ex=1.0, ey=0.5, enx=0.0, eny=0.5)
    c.arrow(enc_f, gate_op, ex=1.0, ey=0.5, enx=0.0, eny=0.75)
    c.arrow(ctx_c, gate_op, ex=1.0, ey=0.5, enx=0.5, eny=1.0, color="#C55A11", dashed=True)

    st_z = c.tensor_stack(492, 310, w=16, h=52, slices=4, step_x=5, step_y=-3.5, theme="lavender",
                          label="<i>z</i><sub>i</sub> , <i>p̂</i><sub>i</sub><br><span style='font-size:10px;color:#555'>BCE + CR-PU</span>")
    c.arrow(gate_op, st_z)

    knn_g = c.mini_graph(600, 336, scale=0.64, mode="raw", label="kNN 局部子簇")
    c.arrow(st_z, knn_g, ex=1.0, ey=0.5, enx=0.0, eny=0.5)

    lgb = c.cube_3d(672, 286, 104, 38, label="LightGBM", sub="<i>s</i><sub>real</sub>", theme="blue", font_size=12.5)
    brg = c.cube_3d(672, 360, 104, 42, label="12d 虚拟桥", sub="<span style='text-decoration:overline'><i>p</i></span> ≥ 0.5 护栏", theme="apricot", font_size=12)
    c.arrow(knn_g, lgb, ex=1.0, ey=0.25, enx=0.0, eny=0.5)
    c.arrow(knn_g, brg, ex=1.0, ey=0.75, enx=0.0, eny=0.5)

    uf = c.op_circle(824, 340, r=15, sym="⊕", label_below="并查集")
    c.arrow(lgb, uf, ex=1.0, ey=0.5, enx=0.5, eny=0.0)
    c.arrow(brg, uf, ex=1.0, ey=0.5, enx=0.5, eny=1.0)

    out_g = c.mini_graph(912, 336, scale=0.68, mode="pred", label="洗钱团伙簇 C*")
    c.arrow(uf, out_g, ex=1.0, ey=0.5, enx=0.0, eny=0.5)

    # RIGHT OUTPUT COLUMN
    out_box = c.dashed_box(998, 34, 184, 420, title="多尺度监管输出", title_pos="inside-top", fill="#F7FBF8", stroke="#38761D", title_color="#275317")
    c.arrow(b_ch3, out_box, ex=1.0, ey=0.5, enx=0.0, eny=0.25, color="#38761D")
    c.arrow(b_ch4, out_box, ex=1.0, ey=0.5, enx=0.0, eny=0.75, color="#38761D")

    o1 = c.cube_3d(1020, 86, 138, 66, label="账户对溯源", sub="F1 = 0.866 | Rec 0.885", theme="green", font_size=13)
    o2 = c.cube_3d(1020, 210, 138, 66, label="高危种子检测", sub="F1 = 83.29% (+4.57%)", theme="blue", font_size=13)
    o3 = c.cube_3d(1020, 336, 138, 68, label="跨池团伙还原", sub="57→13簇 | Cov 97.3%", theme="apricot", font_size=13)
    c.arrow(o1, o2, ex=0.5, ey=1.0, enx=0.5, eny=0.0, color="#38761D", dashed=True)
    c.arrow(o2, o3, ex=0.5, ey=1.0, enx=0.5, eny=0.0, color="#38761D", dashed=True)
    return c


# ==============================================================================
# Page 2 (Slide 10): MixTrace End-to-End Network Architecture
# ==============================================================================
def build_page2():
    c = DrawioCanvas("P9-MixTrace整体网络架构", 1240, 480)
    c.dashed_box(14, 14, 1210, 450, arc=6)

    # Top-left Operator Legend (just like Slide 7!)
    c.legend_ops(250, 56, [
        ("R", "GELU func"),
        ("C", "Concat"),
        ("σ", "Softmax"),
        ("⊗", "Gate Scale"),
    ])

    # 1. Left Multi-View Inputs Box
    in_box = c.dashed_box(30, 32, 192, 412, arc=8)
    c.mini_graph(88, 92, scale=0.74, mode="weighted")
    e_mat = c.matrix_grid(152, 68, rows=4, cols=2, cell=13, fill="#FFE6CC", top_label="<i>E</i> (m×5)")
    c.label(38, 138, 176, 18, "多跳子图 <i>G</i><sub>i</sub> + 边特征", font_size=11.5)

    _, xp_r = c.feature_strip(44, 206, ["0.1", "1", "10", "Δt"], cell_w=40, h=26, fill="#DAE8FC", top_label="池侧行为 <i>X</i><sub>P</sub> (10d)")
    _, xf_r = c.feature_strip(44, 294, ["deg", "gas", "val", "life"], cell_w=40, h=26, fill="#DAE8FC", top_label="资金流统计 <i>X</i><sub>F</sub> (34d)")
    _, ci_r = c.feature_strip(44, 382, ["wd", "<i>m</i><sub>G</sub>", "<i>ρ</i><sub>P</sub>", "<i>ρ</i><sub>F</sub>"], cell_w=40, h=26, fill="#FFE6CC", top_label="角色上下文 <i>c</i><sub>i</sub> (4d)")

    # 2. Stage 1 Encoders (Properly separating JK Concat (C) and AttnPool!)
    sage = c.cube_3d(244, 146, 70, 46, label="SAGE", theme="green", font_size=14)
    c.arrow(in_box, sage, ex=1.0, ey=0.22, enx=0.0, eny=0.5)

    r_op = c.op_circle(344, 169, r=13.5, sym="R")
    c.arrow(sage, r_op)

    egat = c.cube_3d(376, 62, 96, 46, label="Edge-GATv2", sub="4 Heads", theme="apricot", font_size=13)
    c.arrow(r_op, egat, ex=0.5, ey=0.0, enx=0.0, eny=0.5)
    # Route E(m×5) cleanly along top y=26 above legend!
    c.arrow(e_mat, egat, ex=0.5, ey=0.0, enx=0.5, eny=0.0, color="#C55A11", dashed=True, waypoints=[(165, 26), (424, 26)])

    st_r = c.tensor_stack(398, 142, w=13, h=38, slices=3, step_x=5, step_y=-3, theme="green")
    c.arrow(r_op, st_r)

    jk_c = c.op_circle(492, 162, r=13.5, sym="C", label_below="JK")
    c.arrow(egat, jk_c, ex=1.0, ey=0.5, enx=0.5, eny=0.0)
    c.arrow(st_r, jk_c)

    apool = c.cube_3d(526, 142, 66, 40, label="AttnPool", theme="green", font_size=11.5, size=7)
    c.arrow(jk_c, apool)

    pool_mlp = c.cube_3d(374, 200, 96, 40, label="Pool MLP", theme="blue", font_size=13.5)
    c.arrow(xp_r, pool_mlp)

    flow_mlp = c.cube_3d(374, 288, 96, 40, label="Flow MLP", theme="blue", font_size=13.5)
    c.arrow(xf_r, flow_mlp)

    gate_mlp = c.cube_3d(374, 376, 96, 40, label="Gate MLP", theme="apricot", font_size=13.5)
    c.arrow(ci_r, gate_mlp)

    sig = c.op_circle(516, 396, r=14, sym="σ", label_below="0.5 + 1.5β")
    c.arrow(gate_mlp, sig)

    # 3. Role-Aware Gated Scaling (⊗) -> Concat (C) -> Unified z_i (128d)
    m1 = c.op_circle(632, 162, r=13, sym="⊗", fill="#FFF4E8", stroke="#D79B00")
    m2 = c.op_circle(632, 220, r=13, sym="⊗", fill="#FFF4E8", stroke="#D79B00")
    m3 = c.op_circle(632, 308, r=13, sym="⊗", fill="#FFF4E8", stroke="#D79B00")

    c.arrow(apool, m1)
    c.arrow(pool_mlp, m2)
    c.arrow(flow_mlp, m3)

    c.arrow(sig, m1, ex=1.0, ey=0.5, enx=0.5, eny=1.0, color="#C55A11", dashed=True, waypoints=[(604, 396), (604, 184), (632, 184)])
    c.arrow(sig, m2, ex=1.0, ey=0.5, enx=0.5, eny=1.0, color="#C55A11", dashed=True, waypoints=[(604, 396), (604, 242), (632, 242)])
    c.arrow(sig, m3, ex=1.0, ey=0.5, enx=0.5, eny=1.0, color="#C55A11", dashed=True, waypoints=[(604, 396), (604, 330), (632, 330)])

    fuse_c = c.op_circle(690, 220, r=14, sym="C")
    c.arrow(m1, fuse_c, ex=1.0, ey=0.5, enx=0.5, eny=0.0)
    c.arrow(m2, fuse_c)
    c.arrow(m3, fuse_c, ex=1.0, ey=0.5, enx=0.5, eny=1.0)

    z_stack = c.tensor_stack(726, 192, w=16, h=52, slices=4, step_x=5, step_y=-3.5, theme="lavender", label="<i>z</i><sub>i</sub> (128d)")
    c.arrow(fuse_c, z_stack)

    # 4. Dual Heads: CR-PU Debiased SupCon (Top) + Bipartite BCE Detector (Bottom)
    sup_box = c.dashed_box(792, 42, 158, 136, title="跨角色 / PU 去偏对比头", title_pos="inside-top", stroke="#9673A6", fill="#FBF8FC", title_color="#5B2C6F", font_size=11.5)
    dep_n = c.add_vertex(814, 90, 24, 24, value="dep", style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#CDE9B9;strokeColor=#38761D;fontSize=10;fontFamily=Times New Roman;")
    wd_n = c.add_vertex(902, 90, 24, 24, value="wd", style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#CDE9B9;strokeColor=#38761D;fontSize=10;fontFamily=Times New Roman;")
    c.add_edge(dep_n, wd_n, style="endArrow=classic;startArrow=classic;html=1;strokeColor=#38761D;strokeWidth=1.6;fontSize=10;fontColor=#38761D;labelBackgroundColor=#FBF8FC;", value="拉近 ω=1.2")
    unlab = c.add_vertex(860, 130, 20, 20, value="U", style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;dashed=1;fillColor=#EAECEE;strokeColor=#7F8C8D;fontSize=10;fontFamily=Times New Roman;")
    c.add_edge(dep_n, unlab, style="endArrow=none;dashed=1;html=1;strokeColor=#7F8C8D;strokeWidth=1.1;")
    c.label(798, 154, 146, 18, "PU 软负例 γ=0.35 | <i>L</i><sub>CR-PU</sub>", font_size=10, color="#5B2C6F", font="Times New Roman")

    bl, br = c.bipartite_mlp(828, 290, n1=4, n2=3, dx=44, dy=22, r=7.5, l1="<i>z</i><sub>i</sub>", l2="<i>p̂</i><sub>i</sub>")
    c.label(800, 396, 108, 20, "<i>L</i><sub>BCE</sub>(<i>p̂</i><sub>i</sub>, <i>y</i><sub>i</sub>)", font_size=11.5, color="#0A4C96", font="Times New Roman")

    c.arrow(z_stack, sup_box, ex=1.0, ey=0.25, enx=0.0, eny=0.5)
    c.arrow(z_stack, bl[1], ex=1.0, ey=0.75, enx=0.0, eny=0.5)

    # 5. Right Stage 2 & Stage 3 Box (Scheme A: Symmetrical Top-to-Bottom Flow)
    s3_box = c.dashed_box(974, 32, 234, 412, title="局部成簇与双分支跨池归并", title_pos="inside-top", stroke="#38761D", title_color="#275317", font_size=12)
    c.arrow(z_stack, s3_box, ex=1.0, ey=0.5, enx=0.0, eny=0.46, color="#5B2C6F", dashed=True, label="<i>z</i><sub>i</sub>")
    c.arrow(br[1], s3_box, ex=1.0, ey=0.5, enx=0.0, eny=0.68, color="#38761D", label="<i>p̂</i><sub>i</sub>")

    knn_n = c.mini_graph(1091, 96, scale=0.52, mode="raw", label="kNN 子簇")
    lgb2 = c.cube_3d(988, 166, 92, 40, label="LightGBM", theme="blue", font_size=12, size=7)
    brg2 = c.cube_3d(1100, 166, 94, 40, label="12d 虚拟桥", theme="apricot", font_size=11.5, size=7)
    c.arrow(knn_n, lgb2, ex=0.2, ey=1.0, enx=0.5, eny=0.0)
    c.arrow(knn_n, brg2, ex=0.8, ey=1.0, enx=0.5, eny=0.0)

    uf2 = c.op_circle(1091, 258, r=15, sym="⊕", label_below="Union-Find")
    c.arrow(lgb2, uf2, ex=0.5, ey=1.0, enx=0.0, eny=0.5, label="<i>s</i><sub>real</sub>")
    c.arrow(brg2, uf2, ex=0.5, ey=1.0, enx=1.0, eny=0.5, label="<i>s</i><sub>bridge</sub>")

    c_out = c.mini_graph(1091, 362, scale=0.72, mode="pred", label="案件级洗钱团伙簇 C*")
    c.arrow(uf2, c_out, ex=0.5, ey=1.0, enx=0.5, eny=0.0, color="#38761D")
    return c


# ==============================================================================
# Page 3 (Slide 11 Right): EdgeResGAT & Role-Aware Gated Fusion Detail
# ==============================================================================
def build_page3():
    c = DrawioCanvas("P11-EdgeResGAT与角色感知门控细节", 820, 480)

    # Upper Sub-frame: EdgeResGAT
    c.dashed_box(14, 20, 790, 214, title="EdgeResGAT 边感知残差注意力编码器", title_pos="top-badge", stroke="#2F5597", title_color="#0A4C96", font_size=12.5)

    c.matrix_grid(32, 56, rows=3, cols=3, cell=13, fill="#E2F0D9", top_label="<i>X</i><sub>G</sub>")
    c.mini_graph(52, 152, scale=0.58, mode="weighted")
    br_in = c.brace_v(84, 54, 10, 124, flip_h=True)

    sage = c.cube_3d(108, 86, 86, 52, label="SAGEConv", theme="green", font_size=13)
    c.arrow(br_in, sage)

    act = c.op_circle(228, 112, r=14, sym="R", label_below="LN+GELU")
    c.arrow(sage, act)

    # Clean unlabeled back cube + labeled front cube (ZERO hidden text peeking out!)
    c.cube_3d(284, 68, 120, 44, label="", theme="apricot", size=8)
    egat = c.cube_3d(292, 82, 120, 46, label="Edge-GATv2", sub="4-Head Edge Attn", theme="apricot", font_size=13, size=8)
    c.arrow(act, egat, ex=1.0, ey=0.5, enx=0.0, eny=0.5)

    # 5-dim Edge Attributes -> Linear_e (L) -> Edge-GATv2
    c.label(106, 178, 66, 22, "<i>e</i><sub>uv</sub> (5d):", font_size=11.5, align="right", font="Times New Roman")
    _, e_last = c.feature_strip(174, 178, ["val", "cnt", "Δt", "gas", "dir"], cell_w=34, h=22, fill="#FFE6CC", font_size=10.5)
    e_lin = c.op_circle(374, 189, r=12, sym="L", font_size=12)
    c.arrow(e_last, e_lin, color="#C55A11")
    c.arrow(e_lin, egat, ex=0.5, ey=0.0, enx=0.68, eny=1.0, color="#C55A11")

    # JK Concat + Top Residual Skip
    jk = c.op_circle(464, 112, r=15, sym="C", label_below="JK Concat")
    c.arrow(egat, jk)
    c.arrow(act, jk, ex=0.5, ey=0.0, enx=0.5, eny=0.0, color="#38761D", dashed=True, sw=1.6,
            waypoints=[(228, 44), (464, 44)], label="跳跃残差 h⁽¹⁾")

    ap = c.cube_3d(516, 86, 94, 52, label="AttnPool", sub="∑ <i>α</i><sub>v</sub> <i>h</i><sub>v</sub>", theme="green", font_size=13)
    c.arrow(jk, ap)

    hg_st = c.tensor_stack(662, 84, w=16, h=52, slices=4, step_x=5.5, step_y=-3.5, theme="green",
                           label="<i>h</i><sub>i</sub><sup>(G)</sup><br><span style='font-size:10px;color:#555'>128 dims</span>")
    c.arrow(ap, hg_st)

    # Lower Sub-frame: Role-Aware Gated Fusion
    c.dashed_box(14, 260, 790, 204, title="Role-Aware Gated Fusion 角色感知门控残差融合", title_pos="top-badge", stroke="#C55A11", title_color="#9C4100", font_size=12.5)

    _, ci_last = c.feature_strip(32, 344, ["is_wd", "has_G", "<i>ρ</i><sub>P</sub>", "<i>ρ</i><sub>F</sub>"], cell_w=44, h=26, fill="#FFE6CC",
                                 top_label="角色与稀疏上下文 <i>c</i><sub>i</sub>", brace_label="4 dims", font_size=10.5)

    gmlp = c.cube_3d(238, 334, 86, 46, label="Gate MLP", theme="apricot", font_size=13)
    c.arrow(ci_last, gmlp)

    s_op = c.op_circle(364, 357, r=15, sym="σ", label_below="0.5 + 1.5β")
    c.arrow(gmlp, s_op)

    # Three modality vector pills + elementwise (⊗)
    v_ids, m_ids = [], []
    specs_v = [
        ("<i>h</i><sub>i</sub><sup>(G)</sup>", 296, "#CDE9B9", "#6B9E54"),
        ("<i>h</i><sub>i</sub><sup>(P)</sup>", 357, "#DAE8FC", "#6C8EBF"),
        ("<i>h</i><sub>i</sub><sup>(F)</sup>", 418, "#DAE8FC", "#6C8EBF"),
    ]
    for v_lbl, yy, fc, sc in specs_v:
        vid = c.add_vertex(448, yy - 13, 68, 26, value=v_lbl,
                           style=f"rounded=1;whiteSpace=wrap;html=1;fillColor={fc};strokeColor={sc};strokeWidth=1.2;fontFamily=Times New Roman;fontSize=12.5;")
        mid = c.op_circle(558, yy, r=13, sym="⊗", fill="#FFF4E8", stroke="#D79B00", font_size=14)
        c.arrow(vid, mid)
        v_ids.append(vid)
        m_ids.append(mid)

    # Connect h_i^(G) from upper tensor stack cleanly into lower h_i^(G) pill!
    c.arrow(hg_st, v_ids[0], ex=0.5, ey=1.0, enx=0.5, eny=0.0, color="#38761D", dashed=True,
            waypoints=[(678, 246), (482, 246)])

    # Gate β dashed fan-out cleanly into top of all 3 (⊗) circles
    c.arrow(s_op, m_ids[0], ex=1.0, ey=0.5, enx=0.5, eny=0.0, color="#C55A11", dashed=True, waypoints=[(418, 357), (418, 276), (558, 276)])
    c.arrow(s_op, m_ids[1], ex=1.0, ey=0.5, enx=0.5, eny=0.0, color="#C55A11", dashed=True, waypoints=[(418, 357), (418, 336), (558, 336)])
    c.arrow(s_op, m_ids[2], ex=1.0, ey=0.5, enx=0.5, eny=0.0, color="#C55A11", dashed=True, waypoints=[(418, 357), (418, 398), (558, 398)])

    c_cat = c.op_circle(618, 357, r=15, sym="C")
    c.arrow(m_ids[0], c_cat, ex=1.0, ey=0.5, enx=0.5, eny=0.0)
    c.arrow(m_ids[1], c_cat)
    c.arrow(m_ids[2], c_cat, ex=1.0, ey=0.5, enx=0.5, eny=1.0)

    l_out = c.op_circle(674, 357, r=15, sym="L", label_below="LN+Linear")
    c.arrow(c_cat, l_out)

    z_out = c.tensor_stack(724, 326, w=16, h=52, slices=4, step_x=5.5, step_y=-3.5, theme="lavender", label="<i>z</i><sub>i</sub> (128d)")
    c.arrow(l_out, z_out)
    return c


# ==============================================================================
# Page 4 (Slide 12): Decoupled Dual-Branch Cross-Mixer Virtual Bridge Clustering
# ==============================================================================
def build_page4():
    c = DrawioCanvas("P12-双分支跨混币虚拟桥梁聚类", 1200, 430)

    # Stage 1 (Left): Isolated Subclusters across Mixer Pools + Benign Whale
    b_left = c.dashed_box(16, 18, 286, 368, title="局部初始子簇（跨池拓扑断崖）", title_pos="bottom", arc=8)

    ca_box = c.dashed_box(30, 40, 88, 188, title="存款簇 <i>C</i><sub>a</sub>", title_pos="inside-top", stroke="#2F5597", fill="#F4F8FD", title_color="#0A4C96", font_size=11.5)
    ca_ns = []
    for yy in (78, 120, 162):
        ca_ns.append(c.add_vertex(63, yy, 22, 22, style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#BACEEF;strokeColor=#2F5597;"))
    c.add_edge(ca_ns[0], ca_ns[1], style="endArrow=none;html=1;strokeColor=#333333;")
    c.add_edge(ca_ns[1], ca_ns[2], style="endArrow=none;html=1;strokeColor=#333333;")
    c.label(34, 198, 80, 20, "<span style='text-decoration:overline'><i>p</i></span><sub>a</sub> = 0.88", font_size=11.5, color="#0A4C96", font="Times New Roman")

    t1 = c.tornado_pool(142, 62, "10 ETH", 0.82)
    t2 = c.tornado_pool(142, 138, "100 ETH", 0.82)
    c.label(122, 206, 74, 18, "零知识隔离", font_size=10.5, color="#C0392B")

    cb_box = c.dashed_box(200, 40, 88, 188, title="提款簇 <i>C</i><sub>b</sub>", title_pos="inside-top", stroke="#2F5597", fill="#F4F8FD", title_color="#0A4C96", font_size=11.5)
    cb_ns = []
    for yy in (78, 120, 162):
        cb_ns.append(c.add_vertex(233, yy, 22, 22, style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#BACEEF;strokeColor=#2F5597;"))
    c.add_edge(cb_ns[0], cb_ns[1], style="endArrow=none;html=1;strokeColor=#333333;")
    c.add_edge(cb_ns[1], cb_ns[2], style="endArrow=none;html=1;strokeColor=#333333;")
    c.label(204, 198, 80, 20, "<span style='text-decoration:overline'><i>p</i></span><sub>b</sub> = 0.84", font_size=11.5, color="#0A4C96", font="Times New Roman")

    c.arrow(ca_ns[0], t1, ex=1.0, ey=0.5, enx=0.0, eny=0.5, color="#555555", dashed=True, sw=1.2)
    c.arrow(t1, cb_ns[0], ex=1.0, ey=0.5, enx=0.0, eny=0.5, color="#555555", dashed=True, sw=1.2)
    c.arrow(ca_ns[2], t2, ex=1.0, ey=0.5, enx=0.0, eny=0.5, color="#555555", dashed=True, sw=1.2)
    c.arrow(t2, cb_ns[2], ex=1.0, ey=0.5, enx=0.0, eny=0.5, color="#555555", dashed=True, sw=1.2)

    whale_box = c.dashed_box(46, 256, 222, 96, stroke="#7F8C8D", fill="#F8F9F9")
    w1 = c.add_vertex(74, 290, 22, 22, style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#EAECEE;strokeColor=#7F8C8D;")
    w2 = c.add_vertex(116, 290, 22, 22, style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#EAECEE;strokeColor=#7F8C8D;")
    c.add_edge(w1, w2, style="endArrow=none;html=1;strokeColor=#7F8C8D;")
    c.label(144, 280, 114, 20, "良性高频巨鲸簇", font_size=11, color="#555555")
    c.label(144, 304, 114, 20, "<span style='text-decoration:overline'><i>p</i></span><sub>w</sub> = 0.12", font_size=11.5, color="#C0392B", font="Times New Roman")

    # Stage 2 (Center): Decoupled Dual-Branch Scoring
    b_mid = c.dashed_box(344, 18, 514, 368, title="解耦双分支亲和度评估与可疑度护栏", title_pos="bottom", arc=8)

    # Branch 1 (Top)
    br1_box = c.dashed_box(364, 42, 474, 110, title="Branch 1：同源局部真实边对", title_pos="top-badge", stroke="#2F5597", title_color="#0A4C96", font_size=12)
    c.arrow(b_left, br1_box, ex=1.0, ey=0.22, enx=0.0, eny=0.5, color="#2F5597")

    _, f1_last = c.feature_strip(382, 84, ["kNN边", "共享中继", "同池窗", "cos(z)"], cell_w=54, h=26, fill="#DAE8FC", font_size=11)
    lgb3 = c.cube_3d(630, 72, 98, 46, label="LightGBM", theme="blue", font_size=13.5)
    c.arrow(f1_last, lgb3)
    s1_op = c.op_circle(788, 95, r=16, sym="<i>s</i><sub>1</sub>", label_below="<i>s</i><sub>real</sub>", fill="#EDF4FE", stroke="#2F5597", font_size=14)
    c.arrow(lgb3, s1_op)

    # Branch 2 (Bottom)
    br2_box = c.dashed_box(364, 176, 474, 192, title="Branch 2：跨混币虚拟桥梁分支", title_pos="top-badge", stroke="#C55A11", title_color="#9C4100", font_size=12)
    c.arrow(b_left, br2_box, ex=1.0, ey=0.56, enx=0.0, eny=0.24, color="#C55A11")

    _, f2_last = c.feature_strip(378, 208, ["Δt因果", "14d/24h FIFO", "Pool cos", "金额守恒", "Top3亲和"],
                                 cell_w=68, h=28, fill="#FFE6CC", brace_label="12 dims 跨池桥梁特征", font_size=10.8)

    guard = c.cube_3d(406, 300, 212, 46, label="可疑度护栏 Gate",
                      sub="min(<span style='text-decoration:overline'><i>p</i></span>) ≥ 0.50, |Δ<span style='text-decoration:overline'><i>p</i></span>| ≤ 0.35",
                      theme="red", font_size=12.5, size=7)
    c.arrow(whale_box, guard, ex=1.0, ey=0.65, enx=0.0, eny=0.5, color="#C0392B", dashed=True, label="✕ 拦截误连")

    l_br = c.op_circle(788, 222, r=14, sym="L")
    c.arrow(f2_last, l_br)
    s2_op = c.op_circle(788, 278, r=16, sym="⊗", label_below="<i>s</i><sub>bridge</sub>", fill="#FFF4E8", stroke="#D79B00", font_size=15)
    c.arrow(l_br, s2_op, ex=0.5, ey=1.0, enx=0.5, eny=0.0)
    c.arrow(guard, s2_op, ex=1.0, ey=0.5, enx=0.0, eny=0.5, color="#C0392B")

    # Stage 3 (Right): Union-Find + Unified Cluster Result
    uf3 = c.op_circle(902, 188, r=18, sym="⊕", label_below="并查集归并", fill="#E8F6DD", stroke="#38761D", font_size=17)
    c.arrow(s1_op, uf3, ex=1.0, ey=0.5, enx=0.5, eny=0.0)
    c.arrow(s2_op, uf3, ex=1.0, ey=0.5, enx=0.5, eny=1.0)

    b_right = c.dashed_box(954, 18, 228, 368, title="案件级团伙还原结果", title_pos="bottom", arc=8)
    c.arrow(uf3, b_right, ex=1.0, ey=0.5, enx=0.0, eny=0.46, color="#38761D")

    c.dashed_box(972, 42, 192, 198, title="合并洗钱团伙 C*", title_pos="inside-top", stroke="#38761D", fill="#F2FBF4", title_color="#275317", font_size=12)
    ml, mr = [], []
    for yy in (84, 128, 172):
        ml.append(c.add_vertex(996, yy, 22, 22, style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#BACEEF;strokeColor=#2F5597;"))
        mr.append(c.add_vertex(1114, yy, 22, 22, style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#BACEEF;strokeColor=#2F5597;"))
    for i in (0, 1):
        c.add_edge(ml[i], ml[i + 1], style="endArrow=none;html=1;strokeColor=#333333;")
        c.add_edge(mr[i], mr[i + 1], style="endArrow=none;html=1;strokeColor=#333333;")
    c.add_edge(ml[0], mr[0], style="endArrow=none;dashed=1;dashPattern=6 4;html=1;strokeColor=#C55A11;strokeWidth=2.2;")
    c.add_edge(ml[1], mr[1], style="endArrow=none;dashed=1;dashPattern=6 4;html=1;strokeColor=#C55A11;strokeWidth=2.2;", value="跨池虚拟桥")
    c.label(982, 212, 172, 20, "57 簇 → 13 簇 (-77.2%)", font_size=11.5, bold=True, color="#275317")

    c.dashed_box(986, 266, 164, 86, stroke="#7F8C8D", fill="#F8F9F9")
    ow1 = c.add_vertex(1024, 286, 20, 20, style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#EAECEE;strokeColor=#7F8C8D;")
    ow2 = c.add_vertex(1066, 286, 20, 20, style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#EAECEE;strokeColor=#7F8C8D;")
    c.add_edge(ow1, ow2, style="endArrow=none;html=1;strokeColor=#7F8C8D;")
    c.label(990, 320, 156, 20, "良性簇保持隔离 (纯度98.8%)", font_size=10.5, color="#555555")
    return c


# ==============================================================================
# Page 4-Simple (Slide 10): Academic P9-Style Simplified Dual-Branch Overview
# ==============================================================================
def build_page4_simple():
    c = DrawioCanvas("P10-双分支跨池归并精简框架", 1160, 360)

    # 1. Left Box: Stage 2 Sub-clusters
    b_left = c.dashed_box(16, 16, 256, 294, title="阶段二：局部初始子簇", title_pos="inside-top", stroke="#555555", title_color="#1F1F1F", font_size=12.5)
    c.dashed_box(32, 64, 88, 180, title="存款簇 C<sub>a</sub>", title_pos="inside-top", stroke="#2F5597", fill="#F8FBFF", title_color="#0A4C96", font_size=11.5)
    da = []
    for yy in (104, 148, 192):
        da.append(c.add_vertex(65, yy, 22, 22, style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#BACEEF;strokeColor=#595959;"))
    c.add_edge(da[0], da[1], style="endArrow=none;html=1;strokeColor=#333333;")
    c.add_edge(da[1], da[2], style="endArrow=none;html=1;strokeColor=#333333;")

    c.add_vertex(126, 140, 36, 36, value="混币<br>隔离", style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#D79B00;fontColor=#9C4100;fontSize=10.5;fontStyle=1;fontFamily=Microsoft YaHei;")

    c.dashed_box(168, 64, 88, 180, title="提款簇 C<sub>b</sub>", title_pos="inside-top", stroke="#2F5597", fill="#F8FBFF", title_color="#0A4C96", font_size=11.5)
    db = []
    for yy in (104, 148, 192):
        db.append(c.add_vertex(201, yy, 22, 22, style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#BACEEF;strokeColor=#595959;"))
    c.add_edge(db[0], db[1], style="endArrow=none;html=1;strokeColor=#333333;")
    c.add_edge(db[1], db[2], style="endArrow=none;html=1;strokeColor=#333333;")
    c.label(32, 268, 224, 20, "零知识切断边连 · 簇呈碎片化", font_size=11.5, color="#555555")

    # 2. Middle Box: Stage 3 Decoupled Dual-Branch
    b_mid = c.dashed_box(312, 16, 536, 294, title="阶段三：解耦双分支亲和度评估与归并", title_pos="inside-top", stroke="#2F5597", title_color="#0A4C96", font_size=12.5)
    c.arrow(b_left, b_mid, ex=1.0, ey=0.35, enx=0.0, eny=0.35, color="#2F5597")
    c.arrow(b_left, b_mid, ex=1.0, ey=0.70, enx=0.0, eny=0.70, color="#C55A11")

    c.label(332, 64, 190, 20, "Branch 1: 同源局部真实边", font_size=11.5, bold=True, align="left", color="#0A4C96")
    b1_in = c.cube_3d(334, 90, 134, 46, label="局部拓扑与嵌入", theme="blue", font_size=12.5, size=8)
    b1_lgb = c.cube_3d(512, 90, 126, 46, label="LightGBM", theme="blue", font_size=13.5, size=8)
    c.arrow(b1_in, b1_lgb)

    c.label(332, 168, 190, 20, "Branch 2: 跨混币虚拟桥梁", font_size=11.5, bold=True, align="left", color="#9C4100")
    b2_in = c.cube_3d(334, 194, 134, 46, label="12维跨池特征", theme="apricot", font_size=12.5, size=8)
    b2_grd = c.cube_3d(512, 194, 126, 46, label="可疑度护栏", theme="apricot", font_size=12.5, size=8)
    c.arrow(b2_in, b2_grd)
    c.label(508, 250, 136, 18, "阻断良性高频巨鲸误连", font_size=11, color="#8A4B08")

    uf = c.op_circle(768, 165, r=16, sym="⊕", label_below="并查集归并", fill="#EEF7EE", stroke="#38761D", font_size=16)
    c.arrow(b1_lgb, uf, ex=1.0, ey=0.5, enx=0.0, eny=0.3, label="<i>s</i><sub>real</sub>")
    c.arrow(b2_grd, uf, ex=1.0, ey=0.5, enx=0.0, eny=0.7, label="<i>s</i><sub>bridge</sub>")

    # 3. Right Box: Output
    b_right = c.dashed_box(888, 16, 246, 294, title="案件级团伙还原", title_pos="inside-top", stroke="#38761D", fill="#F7FBF8", title_color="#275317", font_size=12.5)
    c.arrow(uf, b_right, ex=1.0, ey=0.5, enx=0.0, eny=0.5, color="#38761D")

    c.dashed_box(910, 64, 202, 180, title="完整洗钱团伙 C*", title_pos="inside-top", stroke="#38761D", fill="#FFFFFF", title_color="#275317", font_size=12)
    ml, mr = [], []
    for yy in (104, 148, 192):
        ml.append(c.add_vertex(942, yy, 22, 22, style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#BACEEF;strokeColor=#595959;"))
        mr.append(c.add_vertex(1056, yy, 22, 22, style="ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#BACEEF;strokeColor=#595959;"))
    for i in (0, 1):
        c.add_edge(ml[i], ml[i + 1], style="endArrow=none;html=1;strokeColor=#333333;")
        c.add_edge(mr[i], mr[i + 1], style="endArrow=none;html=1;strokeColor=#333333;")
    c.add_edge(ml[0], mr[0], style="endArrow=none;dashed=1;dashPattern=6 4;html=1;strokeColor=#C55A11;strokeWidth=2.0;")
    c.add_edge(ml[1], mr[1], style="endArrow=none;dashed=1;dashPattern=6 4;html=1;strokeColor=#C55A11;strokeWidth=2.0;", value="跨池虚拟桥")
    c.label(902, 268, 218, 20, "57 → 13 簇 (-77.2%) | 纯度 98.8%", font_size=11.5, bold=True, color="#275317")
    c.label(660, 322, 474, 18, "注：12 维跨池桥梁特征、可疑度护栏阈值与详细交互流程见附录 P21–P22", font_size=11, align="right", color="#666666")
    return c


def main():
    pages = [
        ("fig1_overall_framework.drawio", "page1", build_page1),
        ("fig2_mixguard_v2_arch.drawio", "page2", build_page2),
        ("fig3_edgeresgat_gate.drawio", "page3", build_page3),
        ("fig4_virtual_bridge_simple.drawio", "page4_simple", build_page4_simple),
        ("fig4_virtual_bridge.drawio", "page4", build_page4),
    ]
    all_diagrams = []
    for fname, did, fn in pages:
        canvas = fn()
        dxml = canvas.to_diagram_xml(did)
        all_diagrams.append(dxml)
        full_xml = wrap_mxfile([dxml])
        # Validate well-formed XML immediately!
        ET.fromstring(full_xml.encode("utf-8"))
        out_path = os.path.join(OUT_DIR, fname)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(full_xml)
        print(f"Generated valid Draw.io: {out_path} ({len(canvas.cells)} editable mxCells)")

    # Also write a single combined 4-tab .drawio workbook!
    combined_xml = wrap_mxfile(all_diagrams)
    ET.fromstring(combined_xml.encode("utf-8"))
    comb_path = os.path.join(OUT_DIR, "王京汇_中期全部架构图.drawio")
    with open(comb_path, "w", encoding="utf-8") as f:
        f.write(combined_xml)
    print(f"Generated combined 4-tab Draw.io: {comb_path}")


if __name__ == "__main__":
    main()
