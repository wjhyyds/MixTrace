#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate high-DPI academic diagrams and charts for 王京汇 Midterm PPT."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

OUT_DIR = "/home/user/.gemini/antigravity/brain/dddf002a-5f26-44ca-b65f-6393b81b0834/scratch/ppt_figs"
os.makedirs(OUT_DIR, exist_ok=True)

REG_FONT = os.path.join(OUT_DIR, "NotoSansCJKsc-Regular.otf")
BOLD_FONT = os.path.join(OUT_DIR, "NotoSansCJKsc-Bold.otf")
font_manager.fontManager.addfont(REG_FONT)
font_manager.fontManager.addfont(BOLD_FONT)

FONT_NAME = font_manager.FontProperties(fname=REG_FONT).get_name()
plt.rcParams["font.sans-serif"] = [FONT_NAME, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"

# CQUPT Academic Palette
C_BLUE_DARK = "#0A4C96"
C_BLUE = "#1565C0"
C_BLUE_LIGHT = "#E8F1FB"
C_BLUE_BORDER = "#5B9BD5"

C_ORANGE_DARK = "#C05600"
C_ORANGE = "#E67E22"
C_ORANGE_LIGHT = "#FEF3E7"
C_ORANGE_BORDER = "#F0A35E"

C_TEAL_DARK = "#0E6655"
C_TEAL = "#16A085"
C_TEAL_LIGHT = "#E6F6F3"
C_TEAL_BORDER = "#58BFA8"

C_GRAY_DARK = "#2C3E50"
C_GRAY_TEXT = "#34495E"
C_GRAY_LIGHT = "#F4F6F9"
C_GRAY_BORDER = "#AAB7B8"

C_PURPLE_DARK = "#5B2C6F"
C_PURPLE_LIGHT = "#F4ECF7"
C_PURPLE_BORDER = "#AF7AC5"


def draw_box(ax, x, y, w, h, title="", body="", fc="#FFFFFF", ec="#5B9BD5",
             lw=1.6, r=0.12, title_color="#0A4C96", body_color="#2C3E50",
             title_size=10.5, body_size=8.8, header_fc=None, z=3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(box)
    if header_fc and title:
        hh = min(0.38, h * 0.30)
        hbox = FancyBboxPatch(
            (x, y + h - hh), w, hh,
            boxstyle=f"round,pad=0.02,rounding_size={r}",
            facecolor=header_fc, edgecolor=ec, linewidth=lw, zorder=z + 0.2
        )
        ax.add_patch(hbox)
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#FFFFFF", zorder=z + 0.5)
        if body:
            ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center",
                    fontsize=body_size, color=body_color, linespacing=1.35, zorder=z + 0.5)
    else:
        if title and body:
            ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=z + 0.5)
            ax.text(x + w / 2, y + h * 0.31, body, ha="center", va="center",
                    fontsize=body_size, color=body_color, linespacing=1.32, zorder=z + 0.5)
        elif title:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=z + 0.5)
        elif body:
            ax.text(x + w / 2, y + h / 2, body, ha="center", va="center",
                    fontsize=body_size, color=body_color, linespacing=1.35, zorder=z + 0.5)


def draw_arrow(ax, x1, y1, x2, y2, color="#34495E", lw=1.8, style="-|>", rad=0.0, ls="-", z=4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=13,
        linewidth=lw, color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=z
    )
    ax.add_patch(arr)


# ==============================================================================
# 1. Slide 6: Overall Two-Chapter Progressive Thesis Framework
# ==============================================================================
def make_fig_overall_thesis():
    fig, ax = plt.subplots(figsize=(9.2, 3.85), dpi=300)
    ax.set_xlim(0, 18.4)
    ax.set_ylim(0, 7.7)
    ax.axis("off")

    # Left Column: Multi-source Blockchain Data
    draw_box(ax, 0.20, 0.55, 3.25, 6.65,
             title="以太坊链上多源混币数据", body="",
             fc=C_GRAY_LIGHT, ec=C_GRAY_BORDER, header_fc="#455A64", title_size=9.5, r=0.18)

    draw_box(ax, 0.40, 4.95, 2.85, 1.55,
             title="Tornado Cash 混币合约",
             body="0.1 / 1 / 10 / 100 ETH 池\n333,784 条内外部交易",
             fc="#FFFFFF", ec=C_BLUE_BORDER, title_color=C_BLUE_DARK, title_size=8.8, body_size=7.8)
    draw_box(ax, 0.40, 3.05, 2.85, 1.55,
             title="ENS 域名关联标注数据",
             body="192,649 条真实身份记录\n构建匿名充提账户对真值",
             fc="#FFFFFF", ec=C_BLUE_BORDER, title_color=C_BLUE_DARK, title_size=8.8, body_size=7.8)
    draw_box(ax, 0.40, 0.90, 2.85, 1.80,
             title="MixLaunder 真实大案数据",
             body="27 起黑客洗钱案 ($11亿)\n30,988 种子 / 47.9万多跳边\n含跨池拆分与复杂中继子图",
             fc="#FFFFFF", ec=C_ORANGE_BORDER, title_color=C_ORANGE_DARK, title_size=8.8, body_size=7.6)

    # Center-Top: Chapter 3 (Work 1)
    draw_box(ax, 3.95, 4.35, 10.35, 2.85,
             title="第三章（研究内容一）：微观层 — 基于混合交互图与残差图神经的匿名账户对识别",
             fc=C_BLUE_LIGHT, ec=C_BLUE, header_fc=C_BLUE_DARK, title_size=9.1, r=0.18)

    draw_box(ax, 4.20, 4.60, 2.95, 1.85,
             title="混合交互图 (MIG) 构建",
             body="融合内外部交易哈希关联\n剔除混币池超级节点干扰\n提取 48 维行为/时序/Gas 特征",
             fc="#FFFFFF", ec=C_BLUE_BORDER, title_color=C_BLUE_DARK, title_size=8.8, body_size=7.6)
    draw_box(ax, 7.55, 4.60, 3.15, 1.85,
             title="SAGE-GAT 残差编码器",
             body="GraphSAGE 局部邻域聚合\n+ 多头 GAT 注意力加权\n跳跃残差拼接缓解过平滑",
             fc="#FFFFFF", ec=C_BLUE_BORDER, title_color=C_BLUE_DARK, title_size=8.8, body_size=7.6)
    draw_box(ax, 11.10, 4.60, 2.95, 1.85,
             title="账户对关联解码预测",
             body="源/目标嵌入拼接线性映射\n输出充提账户对洗钱概率\nF1: 0.866 | Recall: 0.885",
             fc="#FFFFFF", ec=C_BLUE_BORDER, title_color=C_BLUE_DARK, title_size=8.8, body_size=7.6)

    draw_arrow(ax, 7.18, 5.52, 7.52, 5.52, color=C_BLUE_DARK)
    draw_arrow(ax, 10.73, 5.52, 11.07, 5.52, color=C_BLUE_DARK)

    # Synergy banner between Chapter 3 & Chapter 4
    draw_box(ax, 4.85, 3.62, 8.55, 0.52,
             title="递进演进：点对点残差图注意力  ──▶  边感知残差多视图融合与跨混币池案件级团伙还原",
             fc="#FFF9E6", ec="#D4AC0D", lw=1.3, title_color="#7D6608", title_size=8.3, r=0.10)
    draw_arrow(ax, 9.12, 4.33, 9.12, 4.16, color="#B7950B", lw=1.6)
    draw_arrow(ax, 9.12, 3.60, 9.12, 3.42, color="#B7950B", lw=1.6)

    # Center-Bottom: Chapter 4 (Work 2)
    draw_box(ax, 3.95, 0.55, 10.35, 2.85,
             title="第四章（研究内容二）：宏观层 — 边感知残差多视图融合与跨混币桥梁洗钱团伙追踪",
             fc=C_ORANGE_LIGHT, ec=C_ORANGE, header_fc=C_ORANGE_DARK, title_size=9.1, r=0.18)

    draw_box(ax, 4.20, 0.80, 3.15, 1.85,
             title="EdgeResGAT 与门控融合",
             body="融合 5 维边特征残差注意力\n4 维角色感知门控自适应融合\n子图 / 池侧 / 资金流三视图",
             fc="#FFFFFF", ec=C_ORANGE_BORDER, title_color=C_ORANGE_DARK, title_size=8.8, body_size=7.6)
    draw_box(ax, 7.68, 0.80, 3.05, 1.85,
             title="跨角色去偏对比检测",
             body="跨充提角色正样本增强 (1.2x)\nPU 未标注负样本软降权 (0.35)\n联合优化提升洗钱地址召回",
             fc="#FFFFFF", ec=C_ORANGE_BORDER, title_color=C_ORANGE_DARK, title_size=8.8, body_size=7.6)
    draw_box(ax, 11.05, 0.80, 3.00, 1.85,
             title="双分支跨混币桥梁聚类",
             body="强连接 kNN 局部成簇 +\n12 维虚拟桥梁与可疑度护栏\n打破多混币池拓扑隔离断崖",
             fc="#FFFFFF", ec=C_ORANGE_BORDER, title_color=C_ORANGE_DARK, title_size=8.8, body_size=7.6)

    draw_arrow(ax, 7.38, 1.72, 7.65, 1.72, color=C_ORANGE_DARK)
    draw_arrow(ax, 10.76, 1.72, 11.02, 1.72, color=C_ORANGE_DARK)

    # Right Column: Outputs & Regulatory Value
    draw_box(ax, 14.80, 0.55, 3.40, 6.65,
             title="多层级反洗钱监管输出", body="",
             fc=C_TEAL_LIGHT, ec=C_TEAL, header_fc=C_TEAL_DARK, title_size=9.5, r=0.18)

    draw_box(ax, 15.00, 4.75, 3.00, 1.70,
             title="微观：匿名充提对溯源",
             body="精准识别单混币池内\n存款—提款隐蔽关联对\n首篇发明专利【已公开】",
             fc="#FFFFFF", ec=C_TEAL_BORDER, title_color=C_TEAL_DARK, title_size=8.8, body_size=7.7)
    draw_box(ax, 15.00, 2.75, 3.00, 1.70,
             title="中观：高危洗钱种子检测",
             body="27 案 9 折验证 F1 83.29%\n较基线提升 +4.57 个百分点\nRecall 提升 +6.76 个百分点",
             fc="#FFFFFF", ec=C_TEAL_BORDER, title_color=C_TEAL_DARK, title_size=8.8, body_size=7.7)
    draw_box(ax, 15.00, 0.80, 3.00, 1.68,
             title="宏观：跨池洗钱团伙还原",
             body="团伙碎片压缩 77.2%\nTop-10 覆盖率达 97.32%\n第二篇专利【初稿已完成】",
             fc="#FFFFFF", ec=C_TEAL_BORDER, title_color=C_TEAL_DARK, title_size=8.8, body_size=7.7)

    # Cross-column arrows
    draw_arrow(ax, 3.42, 5.55, 3.92, 5.55, color=C_BLUE_DARK, lw=2.0)
    draw_arrow(ax, 3.42, 3.82, 3.92, 5.05, color=C_BLUE_DARK, lw=1.6, rad=-0.12)
    draw_arrow(ax, 3.42, 1.80, 3.92, 1.80, color=C_ORANGE_DARK, lw=2.0)

    draw_arrow(ax, 14.32, 5.55, 14.82, 5.55, color=C_TEAL_DARK, lw=2.0)
    draw_arrow(ax, 14.32, 2.15, 14.82, 3.45, color=C_TEAL_DARK, lw=1.7, rad=0.10)
    draw_arrow(ax, 14.32, 1.55, 14.82, 1.55, color=C_TEAL_DARK, lw=2.0)

    fig.tight_layout(pad=0.05)
    fig.savefig(os.path.join(OUT_DIR, "fig_overall_thesis.png"), dpi=300, transparent=True)
    plt.close(fig)


# ==============================================================================
# 2. Slide 10: Work 2 Three-Stage Architecture (MixGuard-v2)
# ==============================================================================
def make_fig_work2_arch():
    fig, ax = plt.subplots(figsize=(9.2, 3.50), dpi=300)
    ax.set_xlim(0, 18.4)
    ax.set_ylim(0, 7.0)
    ax.axis("off")

    # Stage 1 Container
    draw_box(ax, 0.20, 0.35, 8.25, 6.35,
             title="阶段一：边感知残差多视图融合与去偏对比洗钱检测",
             fc=C_BLUE_LIGHT, ec=C_BLUE, header_fc=C_BLUE_DARK, title_size=10.2, r=0.16)

    # Three views
    draw_box(ax, 0.42, 4.35, 2.55, 1.55,
             title="局部多跳子图视图",
             body="EdgeResGAT 编码器\nSAGE + 4头边感知GATv2\n融合 5 维边特征 + JK残差",
             fc="#FFFFFF", ec=C_BLUE_BORDER, title_color=C_BLUE_DARK, title_size=9.0, body_size=7.8)
    draw_box(ax, 0.42, 2.50, 2.55, 1.55,
             title="混币池侧行为视图",
             body="Pool MLP 编码器\n10 维面额分布、时间窗\n充提频次与金额统计",
             fc="#FFFFFF", ec=C_BLUE_BORDER, title_color=C_BLUE_DARK, title_size=9.0, body_size=7.8)
    draw_box(ax, 0.42, 0.65, 2.55, 1.55,
             title="链上资金流统计视图",
             body="Flow MLP 编码器\n34 维出入度、Gas 统计\n生命周期与中继行为特征",
             fc="#FFFFFF", ec=C_BLUE_BORDER, title_color=C_BLUE_DARK, title_size=9.0, body_size=7.8)

    # Role-Aware Gated Fusion
    draw_box(ax, 3.35, 1.55, 2.35, 3.85,
             title="角色感知门控\n自适应融合",
             body="4维上下文特征 c_i:\n• 充提角色指示\n• 子图存在掩码\n• 池侧/流特征密度\n\nSoftmax 门控 β_i\n残差缩放:\n(0.5 + 1.5·β_i^(m))",
             fc="#FFFDF7", ec=C_ORANGE, lw=1.8, title_color=C_ORANGE_DARK, title_size=9.2, body_size=7.8)

    # Joint Loss & Outputs
    draw_box(ax, 6.05, 3.65, 2.18, 2.25,
             title="跨角色/PU去偏对比",
             body="同案跨角色加权 1.2x\n未标注软负样本 0.35x\n多视图对比投影头",
             fc="#FFFFFF", ec=C_PURPLE_BORDER, title_color=C_PURPLE_DARK, title_size=8.9, body_size=7.8)
    draw_box(ax, 6.05, 0.85, 2.18, 2.45,
             title="联合检测输出",
             body="L = L_BCE + λ·L_SupCon\n\n• 128维统一嵌入 z_i\n• 洗钱可疑概率 p_i",
             fc="#FFFFFF", ec=C_BLUE_BORDER, title_color=C_BLUE_DARK, title_size=9.0, body_size=7.9)

    draw_arrow(ax, 2.99, 5.12, 3.33, 4.35, color=C_BLUE_DARK)
    draw_arrow(ax, 2.99, 3.28, 3.33, 3.28, color=C_BLUE_DARK)
    draw_arrow(ax, 2.99, 1.42, 3.33, 2.35, color=C_BLUE_DARK)
    draw_arrow(ax, 5.72, 4.15, 6.03, 4.55, color=C_PURPLE_DARK)
    draw_arrow(ax, 5.72, 2.65, 6.03, 2.15, color=C_BLUE_DARK)
    draw_arrow(ax, 7.14, 3.62, 7.14, 3.33, color=C_PURPLE_DARK, style="<->")

    # Stage 2 Container
    draw_box(ax, 8.85, 0.35, 3.35, 6.35,
             title="阶段二：强连接局部成簇",
             fc=C_TEAL_LIGHT, ec=C_TEAL, header_fc=C_TEAL_DARK, title_size=10.0, r=0.16)

    draw_box(ax, 9.10, 3.70, 2.85, 2.15,
             title="高危种子筛选与 kNN",
             body="筛选 p_i ≥ τ_det 可疑地址\n基于余弦相似度构建\nTop-k 近邻候选边",
             fc="#FFFFFF", ec=C_TEAL_BORDER, title_color=C_TEAL_DARK, title_size=9.2, body_size=8.0)
    draw_box(ax, 9.10, 0.85, 2.85, 2.45,
             title="链上强连接约束剪枝",
             body="保留直接转账 / 共享中继 /\n同混币池紧时间窗连接\n\n生成高纯度局部初始子簇\n{C_1, C_2, ..., C_M}",
             fc="#FFFFFF", ec=C_TEAL_BORDER, title_color=C_TEAL_DARK, title_size=9.2, body_size=7.9)
    draw_arrow(ax, 10.52, 3.68, 10.52, 3.33, color=C_TEAL_DARK)

    # Stage 3 Container
    draw_box(ax, 12.60, 0.35, 5.60, 6.35,
             title="阶段三：解耦双分支跨混币虚拟桥梁归并",
             fc=C_ORANGE_LIGHT, ec=C_ORANGE, header_fc=C_ORANGE_DARK, title_size=10.0, r=0.16)

    draw_box(ax, 12.85, 3.85, 2.55, 2.00,
             title="分支 1：真实局部对打分",
             body="LightGBM 监督学习分类器\n评估共享拓扑/同池子簇对\n局部结构亲和概率 s_real",
             fc="#FFFFFF", ec=C_BLUE_BORDER, title_color=C_BLUE_DARK, title_size=8.9, body_size=7.8)
    draw_box(ax, 12.85, 1.45, 2.55, 2.15,
             title="分支 2：跨混币虚拟桥梁",
             body="12 维跨池桥梁特征:\n因果时序 + 14d/24h FIFO +\n池余弦/金额守恒 + Top3亲和\n可疑度护栏: min≥0.5, Δ≤0.35",
             fc="#FFFDF7", ec=C_ORANGE, lw=1.7, title_color=C_ORANGE_DARK, title_size=8.9, body_size=7.6)
    draw_box(ax, 15.68, 1.45, 2.30, 4.40,
             title="并查集动态\n跨池团伙归并",
             body="双分支分数融合:\ns_merge = max(\n  s_real, s_bridge)\n\n连通分量合并输出\n案件级洗钱团伙簇\n\n碎片减少 77.2%\nTop-10 达 97.32%",
             fc="#FFFFFF", ec=C_ORANGE_DARK, lw=1.7, title_color=C_ORANGE_DARK, title_size=9.2, body_size=7.9)

    draw_arrow(ax, 8.47, 2.10, 8.83, 4.65, color=C_TEAL_DARK, lw=2.0, rad=0.12)
    draw_arrow(ax, 12.22, 2.10, 12.82, 4.75, color=C_ORANGE_DARK, lw=1.8, rad=0.10)
    draw_arrow(ax, 12.22, 2.10, 12.82, 2.45, color=C_ORANGE_DARK, lw=1.8)
    draw_arrow(ax, 15.42, 4.85, 15.65, 4.25, color=C_BLUE_DARK)
    draw_arrow(ax, 15.42, 2.50, 15.65, 2.85, color=C_ORANGE_DARK)

    # Bottom summary strip inside Stage 3
    ax.text(15.40, 0.82, "无需混币池内部明文映射，安全跨越零知识混币隔离断崖",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_ORANGE_DARK)

    fig.tight_layout(pad=0.05)
    fig.savefig(os.path.join(OUT_DIR, "fig_work2_arch.png"), dpi=300)
    plt.close(fig)


# ==============================================================================
# 3. Slide 11 Right Panel: EdgeResGAT + Role-Aware Gated Fusion + Debiased SupCon
# ==============================================================================
def make_fig_work2_s1_detail():
    fig, ax = plt.subplots(figsize=(5.9, 3.45), dpi=300)
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 6.9)
    ax.axis("off")

    # Top box: EdgeResGAT
    draw_box(ax, 0.15, 3.70, 11.50, 3.00,
             title="① 边感知残差注意力子图编码器 (EdgeResGAT)",
             fc=C_BLUE_LIGHT, ec=C_BLUE, header_fc=C_BLUE_DARK, title_size=9.5, r=0.14)

    draw_box(ax, 0.38, 4.00, 2.35, 1.85,
             title="多跳子图输入",
             body="节点特征 X_G\n+\n5维边特征 e_uv\n(金额/频次/时序/方向)",
             fc="#FFFFFF", ec=C_BLUE_BORDER, title_color=C_BLUE_DARK, title_size=8.6, body_size=7.5)
    draw_box(ax, 3.12, 4.00, 2.25, 1.85,
             title="浅层拓扑聚合",
             body="SAGEConv 层\nLayerNorm + GELU\n捕获一阶邻域基元",
             fc="#FFFFFF", ec=C_BLUE_BORDER, title_color=C_BLUE_DARK, title_size=8.6, body_size=7.5)
    draw_box(ax, 5.76, 4.00, 2.65, 1.85,
             title="边感知多头注意力",
             body="4-Head GATv2Conv\n显式注入边属性 e_uv\n动态区分主干洗钱流",
             fc="#FFFDF7", ec=C_ORANGE, lw=1.6, title_color=C_ORANGE_DARK, title_size=8.6, body_size=7.5)
    draw_box(ax, 8.80, 4.00, 2.62, 1.85,
             title="JK 跳跃残差池化",
             body="Concat[h^(1), h^(2)]\n+ 软注意力池化 AttnPool\n输出子图表征 h_i^(G)",
             fc="#FFFFFF", ec=C_TEAL_BORDER, title_color=C_TEAL_DARK, title_size=8.6, body_size=7.5)

    draw_arrow(ax, 2.75, 4.92, 3.09, 4.92, color=C_BLUE_DARK)
    draw_arrow(ax, 5.39, 4.92, 5.73, 4.92, color=C_BLUE_DARK)
    draw_arrow(ax, 8.43, 4.92, 8.77, 4.92, color=C_ORANGE_DARK)
    # Residual skip arc from SAGEConv to JK Pool
    draw_arrow(ax, 4.25, 5.87, 9.95, 5.87, color=C_TEAL_DARK, lw=1.5, rad=-0.16, ls="--")
    ax.text(7.10, 6.08, "跳跃残差连接 (缓解深层过平滑)", ha="center", va="center",
            fontsize=7.4, color=C_TEAL_DARK, fontweight="bold")

    # Bottom-left: Role-Aware Gated Fusion
    draw_box(ax, 0.15, 0.20, 6.20, 3.20,
             title="② 角色感知门控三视图自适应融合",
             fc=C_ORANGE_LIGHT, ec=C_ORANGE, header_fc=C_ORANGE_DARK, title_size=9.3, r=0.14)

    draw_box(ax, 0.35, 0.45, 2.75, 2.05,
             title="4维角色上下文 c_i",
             body="[is_withdraw, has_graph,\n ρ_pool, ρ_flow]\n感知充提非对称与稀疏度",
             fc="#FFFFFF", ec=C_ORANGE_BORDER, title_color=C_ORANGE_DARK, title_size=8.4, body_size=7.5)
    draw_box(ax, 3.38, 0.45, 2.75, 2.05,
             title="门控残差缩放融合",
             body="β_i = Softmax(MLP(c_i))\n缩放因子 (0.5 + 1.5·β_i)\n防止单一模态坍缩归零",
             fc="#FFFFFF", ec=C_ORANGE_BORDER, title_color=C_ORANGE_DARK, title_size=8.4, body_size=7.5)
    draw_arrow(ax, 3.12, 1.48, 3.35, 1.48, color=C_ORANGE_DARK)

    # Bottom-right: Cross-Role + PU Debiased SupCon
    draw_box(ax, 6.60, 0.20, 5.05, 3.20,
             title="③ 跨角色增强与 PU 去偏对比",
             fc=C_PURPLE_LIGHT, ec=C_PURPLE_BORDER, header_fc=C_PURPLE_DARK, title_size=9.3, r=0.14)

    draw_box(ax, 6.82, 1.50, 4.60, 0.95,
             title="同案件跨角色正样本加权 (ω = 1.2)",
             body="拉近同团伙“存款地址 ↔ 提款地址”表征距离",
             fc="#FFFFFF", ec=C_PURPLE_BORDER, title_color=C_PURPLE_DARK, title_size=8.3, body_size=7.4)
    draw_box(ax, 6.82, 0.40, 4.60, 0.95,
             title="PU 未标注样本软负例降权 (γ = 0.35)",
             body="缓解潜在未披露洗钱地址被误作负样本排斥",
             fc="#FFFFFF", ec=C_PURPLE_BORDER, title_color=C_PURPLE_DARK, title_size=8.3, body_size=7.4)

    fig.tight_layout(pad=0.05)
    fig.savefig(os.path.join(OUT_DIR, "fig_work2_s1_detail.png"), dpi=300)
    plt.close(fig)


# ==============================================================================
# 4. Slide 12: Decoupled Dual-Branch Cross-Mixer Virtual Bridge Clustering
# ==============================================================================
def make_fig_work2_s3_bridge():
    fig, ax = plt.subplots(figsize=(9.1, 3.25), dpi=300)
    ax.set_xlim(0, 18.2)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    # Left: Topology Cliff Problem
    draw_box(ax, 0.20, 0.35, 4.85, 5.85,
             title="问题：跨池拆分导致链上拓扑断崖",
             fc=C_GRAY_LIGHT, ec=C_GRAY_BORDER, header_fc="#455A64", title_size=9.2, r=0.15)

    draw_box(ax, 0.38, 3.70, 1.92, 1.50,
             title="上游存款簇 C_a",
             body="Tornado 10/100 ETH\n黑客集中拆分注入\n簇可疑均值 0.88",
             fc="#EBF5FB", ec=C_BLUE, title_color=C_BLUE_DARK, title_size=8.3, body_size=7.2)
    draw_box(ax, 2.95, 3.70, 1.92, 1.50,
             title="下游提款簇 C_b",
             body="跨池提款/中继归集\n多地址分散提取\n簇可疑均值 0.84",
             fc="#EBF5FB", ec=C_BLUE, title_color=C_BLUE_DARK, title_size=8.3, body_size=7.2)

    # ZK barrier in middle
    draw_box(ax, 2.38, 3.75, 0.48, 1.40,
             title="", body="零\n知\n识\n断\n崖",
             fc="#FDEDEC", ec="#C0392B", lw=1.5, body_color="#C0392B", body_size=7.6, r=0.06)

    draw_box(ax, 0.38, 0.65, 4.49, 2.65,
             title="传统单分支 kNN + LightGBM 局限",
             body="• 链上无直接交易边，共享邻居数为 0\n• 强行将异构跨池对混入真实局部边训练，\n  导致分类器边界退化、良性巨鲸误连\n• 同一案件被切碎为 57 个孤立局部簇碎片",
             fc="#FFFFFF", ec="#CD6155", title_color="#A93226", title_size=8.5, body_size=7.4)

    # Center: Dual-Branch Decoupled Scoring
    draw_box(ax, 5.45, 0.35, 8.15, 5.85,
             title="本文方案：带可疑度护栏的解耦双分支跨混币虚拟桥梁机制",
             fc=C_ORANGE_LIGHT, ec=C_ORANGE, header_fc=C_ORANGE_DARK, title_size=9.2, r=0.15)

    # Branch 1 (Top)
    draw_box(ax, 5.70, 4.15, 7.65, 1.25,
             title="分支 1：LightGBM 同源局部打分器 ──▶ 局部结构亲和度 s_real",
             body="仅在具备真实链上路径或局部 kNN 候选的同源子簇对上训练推理，保障局部高纯度 (>98%)",
             fc="#FFFFFF", ec=C_BLUE_BORDER, title_color=C_BLUE_DARK, title_size=8.1, body_size=7.1)

    # Branch 2 (Bottom)
    draw_box(ax, 5.70, 0.65, 4.78, 3.25,
             title="分支 2（跨池簇对）：12维虚拟桥梁特征",
             body="① 时间因果顺序：存款簇早于提款簇比例\n② FIFO 窗口匹配：14天/24小时充提配对率\n③ 混币池规格对齐：池面额余弦与 Jaccard\n④ 资金体量守恒：总存入与总提取对数比\n⑤ 表征二分图亲和：跨簇 Top-3 余弦均值",
             fc="#FFFDF7", ec=C_ORANGE, lw=1.6, title_color=C_ORANGE_DARK, title_size=8.4, body_size=7.3)

    draw_box(ax, 10.72, 0.65, 2.63, 3.25,
             title="预测可疑度安全护栏",
             body="利用阶段一检测器输出\n簇级平均可疑概率 p_bar:\n\n• min(p_a, p_b) ≥ 0.50\n• |p_a - p_b| ≤ 0.35\n\n阻断高流量良性巨鲸\n搭桥引起的簇爆炸污染",
             fc="#FDEDEC", ec="#C0392B", lw=1.6, title_color="#A93226", title_size=8.4, body_size=7.3)

    draw_arrow(ax, 10.49, 2.25, 10.70, 2.25, color="#A93226")

    # Right: Union-Find Output
    draw_box(ax, 14.00, 0.35, 4.00, 5.85,
             title="案件级完整洗钱团伙还原",
             fc=C_TEAL_LIGHT, ec=C_TEAL, header_fc=C_TEAL_DARK, title_size=9.6, r=0.15)

    draw_box(ax, 14.25, 3.40, 3.50, 2.00,
             title="并查集 (Union-Find) 归并",
             body="当 s_real ≥ τ_1 或\n通过护栏且 s_bridge ≥ τ_2\n自动建立跨混币池虚拟桥\n连通多阶段拆分洗钱链路",
             fc="#FFFFFF", ec=C_TEAL_BORDER, title_color=C_TEAL_DARK, title_size=8.9, body_size=7.8)

    draw_box(ax, 14.25, 0.65, 3.50, 2.40,
             title="实证归并收益（留出案验证）",
             body="• 预测簇数：57 ──▶ 13 (-77.2%)\n• Top-3 覆盖：71.3% ─▶ 95.2%\n• Top-10 覆盖：92.8% ─▶ 100%\n• ARI 指数：0.195 ─▶ 0.359\n• 簇纯度保持：98.76%",
             fc="#FFFFFF", ec=C_TEAL_DARK, lw=1.6, title_color=C_TEAL_DARK, title_size=8.5, body_size=7.3)

    draw_arrow(ax, 5.07, 4.45, 5.43, 4.70, color=C_BLUE_DARK, lw=1.8)
    draw_arrow(ax, 5.07, 2.25, 5.43, 2.25, color=C_ORANGE_DARK, lw=1.8)
    draw_arrow(ax, 13.62, 4.70, 13.98, 4.45, color=C_TEAL_DARK, lw=1.8)
    draw_arrow(ax, 13.62, 2.25, 13.98, 3.95, color=C_TEAL_DARK, lw=1.8, rad=-0.10)
    draw_arrow(ax, 16.00, 3.38, 16.00, 3.08, color=C_TEAL_DARK, lw=1.8)

    fig.tight_layout(pad=0.05)
    fig.savefig(os.path.join(OUT_DIR, "fig_work2_s3_bridge.png"), dpi=300, transparent=True)
    plt.close(fig)


# ==============================================================================
# 5. Slide 16 Chart: 9-Fold 27-Case Cross-Validation Bar Comparison
# ==============================================================================
def make_fig_work2_cv9_chart():
    fig, ax = plt.subplots(figsize=(4.65, 3.30), dpi=300)

    metrics = ["Det F1", "Recall", "Det AP", "Pair-F1", "BCubed-F1", "FM", "Top-5", "Top-10"]
    base_vals = [78.72, 68.73, 84.27, 38.08, 41.22, 44.97, 88.61, 95.05]
    ours_vals = [83.29, 75.49, 86.29, 41.30, 44.75, 47.99, 91.21, 97.32]

    x = np.arange(len(metrics))
    w = 0.36

    b1 = ax.bar(x - w / 2, base_vals, width=w, label="MixGuard (复现基线)",
                color="#90CAF9", edgecolor="#1E88E5", linewidth=0.9, zorder=3)
    b2 = ax.bar(x + w / 2, ours_vals, width=w, label="MixTrace (本文)",
                color="#1565C0", edgecolor="#0A3D7A", linewidth=0.9, zorder=3)

    # Show BOTH actual MixTrace score (dark blue) and step-up gain Δ (bold red) so bar height is 100% self-explanatory!
    for rect, bv, ov in zip(b2, base_vals, ours_vals):
        diff = ov - bv
        cx = rect.get_x() + rect.get_width() / 2
        ax.text(cx, ov + 1.2, f"{ov:.1f}", ha="center", va="bottom",
                fontsize=7.2, fontweight="bold", color=C_BLUE_DARK)
        ax.text(cx - 0.10, ov + 7.2, f"↑{diff:.1f}%", ha="center", va="bottom",
                fontsize=7.2, fontweight="bold", color="#C0392B")

    ax.set_ylim(0, 126)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=24, ha="right", fontsize=8.4)
    ax.set_ylabel("9 折平均指标得分 (%)", fontsize=9.0, fontweight="bold", color=C_GRAY_DARK)
    ax.set_title("MixTrace vs MixGuard 指标得分与增幅对比", fontsize=9.8, fontweight="bold", color=C_BLUE_DARK, pad=18)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=8.4)

    # Clean vertical divider & section labels well above all bars
    ax.axvline(2.5, color="#95A5A6", linestyle=":", linewidth=1.2, zorder=2)
    ax.text(1.0, 117.0, "洗钱检测指标", ha="center", va="center", fontsize=8.3, color=C_BLUE_DARK, fontweight="bold")
    ax.text(5.1, 117.0, "案件级团伙聚类指标", ha="center", va="center", fontsize=8.3, color=C_ORANGE_DARK, fontweight="bold")

    # Legend cleanly placed ABOVE plot area so it NEVER covers any bar!
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2,
              fontsize=8.0, frameon=False, handlelength=1.4, columnspacing=1.2)

    fig.tight_layout(pad=0.22)
    fig.savefig(os.path.join(OUT_DIR, "fig_work2_cv9_chart.png"), dpi=300)
    plt.close(fig)


# ==============================================================================
# 6. Slide 17 Chart: 4-Group Module Ablation & Cluster Fragmentation Compression
# ==============================================================================
def make_fig_work2_ablation_chart():
    fig, ax1 = plt.subplots(figsize=(4.50, 3.20), dpi=300)

    groups = ["Baseline\n(MixGuard)", "+Stage1\n门控去偏", "+Stage3\n跨池归并", "MixTrace\n(完整模型)"]
    top3_cov = [71.33, 79.91, 89.00, 95.16]
    ari_x100 = [19.49, 28.86, 30.91, 35.87]
    clusters = [57, 31, 20, 13]

    x = np.arange(len(groups))
    w = 0.30

    bars1 = ax1.bar(x - w / 2, top3_cov, width=w, label="Top-3 覆盖率 (%)",
                    color="#1565C0", edgecolor="#0A3D7A", linewidth=0.9, zorder=3)
    bars2 = ax1.bar(x + w / 2, ari_x100, width=w, label="ARI × 100",
                    color="#4DB6AC", edgecolor="#00796B", linewidth=0.9, zorder=3)

    for r in bars1:
        ax1.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.2,
                 f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=6.9, color=C_BLUE_DARK, fontweight="bold")
    for r in bars2:
        ax1.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.2,
                 f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=6.9, color=C_TEAL_DARK, fontweight="bold")

    ax1.set_ylim(0, 112)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=7.8)
    ax1.set_ylabel("覆盖率 (%) / ARI×100", fontsize=8.3, fontweight="bold", color=C_BLUE_DARK)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.tick_params(axis="y", labelsize=7.8)

    ax2 = ax1.twinx()
    line = ax2.plot(x, clusters, color="#D35400", marker="o", linewidth=2.2, markersize=6.5,
                    label="预测簇碎片数 (↓)", zorder=5)
    for i, (xi, ci) in enumerate(zip(x, clusters)):
        dx = 0.24 if i == 0 else (-0.18 if i == 2 else 0.06)
        dy = -4.5 if i == 0 else (4.2 if i == 2 else 3.2)
        ax2.text(xi + dx, ci + dy, f"{ci}簇", ha="center", va="bottom",
                 fontsize=7.4, fontweight="bold", color="#C0392B")
    ax2.set_ylim(0, 78)
    ax2.set_ylabel("预测簇碎片数 (#Clusters ↓)", fontsize=8.3, fontweight="bold", color="#C0392B")
    ax2.spines["top"].set_visible(False)
    ax2.tick_params(axis="y", labelsize=7.8, colors="#C0392B")

    ax1.set_title("模块级消融：覆盖率提升与团伙碎片压缩效应", fontsize=9.3, fontweight="bold", color=C_BLUE_DARK, pad=8)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.9, framealpha=0.92)

    fig.tight_layout(pad=0.25)
    fig.savefig(os.path.join(OUT_DIR, "fig_work2_ablation_chart.png"), dpi=300)
    plt.close(fig)


# ==============================================================================
# 7. Crisp Transparent Math Formula Images (for Slide 11 & Slide 9 fix)
# ==============================================================================
def render_formula(tex_lines, filename, figsize=(3.4, 1.35), fontsize=13, transparent=True):
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    if transparent:
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)
    else:
        fig.patch.set_facecolor("#FFFFFF")
        ax.patch.set_facecolor("#FFFFFF")
    ax.axis("off")
    n = len(tex_lines)
    for i, line in enumerate(tex_lines):
        y = 1.0 - (i + 0.5) / n
        ax.text(0.50 if not transparent else 0.02, y, line,
                ha="center" if not transparent else "left", va="center", fontsize=fontsize, color="#111111")
    fig.tight_layout(pad=0.02)
    out_p = os.path.join(OUT_DIR, filename)
    fig.savefig(out_p, dpi=300, transparent=True)
    plt.close(fig)
    if not transparent:
        from PIL import Image
        im = Image.open(out_p).convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        bg.save(out_p)


# ==============================================================================
# 5b. Slide 13 Chart: Multi-Baseline 9-Fold Comparison across 8 Methods
# ==============================================================================
def make_fig_work2_multi_baseline():
    fig, ax = plt.subplots(figsize=(4.65, 3.30), dpi=300)

    methods = ["K-means", "HDBSCAN", "MLP", "LightGBM", "DenseFlow", "MixBroker", "MixGuard", "MixTrace\n(Ours)"]
    auroc   = [68.77, 92.48, 86.43, 91.53, 81.87, 73.58, 92.53, 93.40]
    top10   = [0.0,   71.67, 36.30, 27.82, 62.41, 83.39, 95.05, 97.32]

    x = np.arange(len(methods))
    w = 0.36

    b1 = ax.bar(x - w / 2, auroc, width=w, label="AUROC (%)", color="#90CAF9", edgecolor="#1E88E5", linewidth=0.8, zorder=3)
    b2 = ax.bar(x + w / 2, top10, width=w, label="Top10-Cov (%)", color="#1565C0", edgecolor="#0A3D7A", linewidth=0.9, zorder=3)

    # Highlight Ours bars
    b1[-1].set_facecolor("#2196F3")
    b1[-1].set_edgecolor("#0A3D7A")
    b2[-1].set_facecolor("#D35400")
    b2[-1].set_edgecolor("#8E3200")

    for i, rect in enumerate(b2):
        val = top10[i]
        if i == 0:
            ax.text(rect.get_x() + rect.get_width() / 2, 3.0, "N/A", ha="center", va="bottom", fontsize=7.0, color="#7F8C8D")
        else:
            col = "#C0392B" if i == 7 else "#0A4C96"
            fw = "bold" if i >= 6 else "normal"
            ax.text(rect.get_x() + rect.get_width() / 2, val + 1.4, f"{val:.1f}", ha="center", va="bottom",
                    fontsize=7.4 if i == 7 else 6.8, fontweight=fw, color=col)

    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=24, ha="right", fontsize=8.4)
    ax.set_ylabel("9 折平均指标 (%)", fontsize=9.2, fontweight="bold", color=C_GRAY_DARK)
    ax.set_title("MixLaunder 27 案多基线 AUROC 与 Top10 覆盖率对比", fontsize=9.8, fontweight="bold", color=C_BLUE_DARK, pad=7)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=8.4)
    ax.legend(loc="upper left", ncol=2, fontsize=8.0, framealpha=0.92)

    fig.tight_layout(pad=0.22)
    fig.savefig(os.path.join(OUT_DIR, "fig_work2_multi_baseline.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig_overall_thesis()
    make_fig_work2_arch()
    make_fig_work2_s1_detail()
    make_fig_work2_s3_bridge()
    make_fig_work2_cv9_chart()
    make_fig_work2_multi_baseline()
    make_fig_work2_ablation_chart()

    render_formula([
        r"$\mathbf{\beta}_i = \mathrm{Softmax}(\mathrm{MLP}(\mathbf{c}_i))$",
        r"$\tilde{\mathbf{h}}_i^{(m)} = \left(0.5 + 1.5\,\beta_i^{(m)}\right)\mathbf{h}_i^{(m)}$",
    ], "eq_s1_gate.png", figsize=(3.2, 1.05), fontsize=13.5)

    render_formula([
        r"$\mathcal{L}_{\mathrm{CR\text{-}PU}} = -\frac{1}{|P(i)|}\sum_{p\in P(i)} \omega_{ip}\log \frac{\exp(\mathbf{z}_i^\top \mathbf{z}_p / \tau)}{\sum_{a\neq i} \gamma_{ia}\exp(\mathbf{z}_i^\top \mathbf{z}_a / \tau)}$",
        r"$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{BCE}}(\hat{p}_i, y_i) + \lambda\,\mathcal{L}_{\mathrm{CR\text{-}PU}}$"
    ], "eq_s1_loss.png", figsize=(3.55, 1.25), fontsize=11.8)

    render_formula([
        r"$X \in \mathbb{R}^{N \times 48},\quad G = (V, E, X)$"
    ], "eq_s9_feat.png", figsize=(3.4, 0.52), fontsize=14.0, transparent=False)

    print("All PPT figures generated successfully in:", OUT_DIR)
