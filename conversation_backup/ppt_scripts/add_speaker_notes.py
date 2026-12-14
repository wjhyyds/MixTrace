#!/usr/bin/env python3
"""
Inject tightly timed 5-minute midterm defense speaker notes (P01-P19, ~1,180 chars = 5:00)
plus Q&A backup notes (P20-P22) directly into 王京汇_中期答辩.pptx.
"""
import os
import zipfile
import xml.etree.ElementTree as ET
from pptx import Presentation

PPTX_PATH = "/home/user/下载/MixBroker-main/王京汇_中期答辩.pptx"

NOTES = {
    1: (
        "【第 1 页 | 10s | 累计 0:10】\n"
        "各位老师好，我是 2024 级专硕王京汇，导师陈乔松副教授。\n"
        "汇报题目是《基于残差图学习与多视图聚类的以太坊混币洗钱追踪研究》。"
    ),
    2: (
        "【第 2 页 | 6s | 累计 0:16】\n"
        "汇报分四部分：背景现状、研究内容、已完成工作，以及论文框架与安排。"
    ),
    3: (
        "【第 3 页 | 12s | 累计 0:28】\n"
        "零知识混币服务切断了充提地址的链上直接关联，累计涉案超 70 亿美元。\n"
        "黑客不仅在单池隐匿账户对，更常跨多池拆分中继，给洗钱追踪带来严峻挑战。"
    ),
    4: (
        "【第 4 页 | 14s | 累计 0:42】\n"
        "现有工作分三类：启发式规则召回率低；传统图嵌入难以融合动态边属性；\n"
        "深度图神经与多视图方法（如 MixBroker、MixGuard）虽有突破，但仍受限于边特征缺失与跨池断崖。"
    ),
    5: (
        "【第 5 页 | 18s | 累计 1:00】\n"
        "据此提炼三个痛点：一是混币合约超级节点噪声大、深层 GNN 易过平滑；\n"
        "二是充提角色子图稀疏度异构，且 PU 未标注样本易引发伪负例排斥；\n"
        "三是跨池拆分造成“拓扑断崖”，局部聚类会把同一洗钱团伙切得支离破碎。"
    ),
    6: (
        "【第 6 页 | 18s | 累计 1:18】\n"
        "我们构建了由微观到宏观的双层递进追踪体系：\n"
        "第三章聚焦微观单池，做残差图神经匿名账户对识别；\n"
        "第四章在此骨架上演进，提出多视图跨池追踪网络 MixTrace，实现案件级团伙还原。"
    ),
    7: (
        "【第 7 页 | 16s | 累计 1:34】\n"
        "研究内容一采用编解码架构：编码器串联 GraphSAGE 与 GAT，并用残差连接融合浅层局部与深层全局特征，缓解过平滑；\n"
        "解码器拼接源、目标节点嵌入，预测充提匿名对概率。"
    ),
    8: (
        "【第 8 页 | 14s | 累计 1:48】\n"
        "数据上，按四个面额池融合内外部交易构建混合交互图 MIG；\n"
        "同时剥离混币合约超级节点干扰，提取 48 维账户行为与时序特征。"
    ),
    9: (
        "【第 9 页 | 32s | 累计 2:20】\n"
        "重点看研究内容二 MixTrace，它继承残差注意力骨架并做了三项核心改进：\n"
        "左侧用 4 头 Edge-GATv2 将 5 维边特征注入子图编码，与池侧、资金流视图结合；\n"
        "中间用角色感知门控按稀疏度动态调权，并结合跨角色增强与 PU 软负例降权去偏；\n"
        "右侧将 kNN 子簇送入双分支模块，融合局部真实边与 12 维跨池虚拟桥完成团伙归并。"
    ),
    10: (
        "【第 10 页 | 28s | 累计 2:48】\n"
        "这里梳理三阶段流程：阶段一做多视图门控检测，阶段二沿用 kNN 局部强连接构建初始子簇；\n"
        "核心在阶段三：分支一用 LightGBM 评估局部同源边，分支二用 12 维跨池特征跨越零知识断崖，并加可疑度护栏阻断良性巨鲸误连，最终并查集归并出完整团伙。"
    ),
    11: (
        "【第 11 页 | 14s | 累计 3:02】\n"
        "实验部分：任务一含 Tornado Cash 33 万条交易与 19 万条 ENS 标注；\n"
        "任务二采用 MixLaunder 27 起真实洗钱大案（涉案 11 亿美元），做严格 9 折交叉验证。"
    ),
    12: (
        "【第 12 页 | 18s | 累计 3:20】\n"
        "任务一结果：左图全阈值下本文 AdvanceGNN 均最优；\n"
        "表 3 中 F1 达 0.866、Recall 0.885，优于 MixBroker；表 4 消融表明 MIG 与残差分别贡献 5% 和 8%，协同提升 11.1%。"
    ),
    13: (
        "【第 13 页 | 14s | 累计 3:34】\n"
        "任务二 9 折多基线对比中，面对 5 类 10 种方法，本文 MixTrace 的 AUROC（93.40%）与 Top10 覆盖率（97.32%）双双第一。"
    ),
    14: (
        "【第 14 页 | 22s | 累计 3:56】\n"
        "与最强基线 MixGuard 细粒度对比：原版高精确率以漏报为代价，Recall 仅 68.73%；\n"
        "本文 Recall 提升 6.76%、F1 提升 4.57%、BCubed F1 提升 3.53%，且跨案标准差普降 3% 到 5%，Top-10 方差减半，泛化更稳健。"
    ),
    15: (
        "【第 15 页 | 22s | 累计 4:18】\n"
        "保持阶段二局部成簇不变，对本文改进的阶段一与阶段三做四组消融：\n"
        "单加阶段一碎片从 57 降至 31，单加阶段三降至 20；\n"
        "两者协同碎片骤降至 13（压缩 77.2%），Top-3 覆盖率飙升至 95.16%，纯度保持 98.76%。"
    ),
    16: (
        "【第 16 页 | 12s | 累计 4:30】\n"
        "阶段性成果方面，已产出 2 项发明专利，第一项已公开、第二项已完成初稿拟受理，并获校级二等奖学金。"
    ),
    17: (
        "【第 17 页 | 12s | 累计 4:42】\n"
        "大论文共五章，第三、四章分别对应两项核心工作，目前主体算法与实验均已完成。"
    ),
    18: (
        "【第 18 页 | 10s | 累计 4:52】\n"
        "后续计划今年 12 月至明年 3 月完成论文初稿，3 至 5 月修改完善，6 月完成毕业答辩。"
    ),
    19: (
        "【第 19 页 | 8s | 累计 5:00】\n"
        "以上就是我的中期汇报，恳请各位老师批评指正，谢谢！"
    ),
    20: (
        "【附录 P20 · 评委追问阶段一公式/门控机制时使用】\n"
        "门控输入 4 维角色与稀疏度上下文 c_i，用 0.5+1.5β 残差缩放防止弱视图坍缩；\n"
        "对比损失对跨角色同案正例加权 ω=1.2，对 PU 未标注样本降权 γ=0.35，消除伪负例排斥。"
    ),
    21: (
        "【附录 P21 · 评委追问 12 维跨池特征/护栏阈值时使用】\n"
        "12 维特征覆盖时间因果、14d/24h FIFO 匹配、池面额对齐、金额守恒和嵌入 Top-3 亲和五类；\n"
        "安全护栏要求候选跨池簇对满足最小可疑度 ≥0.50 且差值 ≤0.35 才允许建桥。"
    ),
    22: (
        "【附录 P22 · 评委追问良性巨鲸拦截细节时使用】\n"
        "良性高频巨鲸簇（如可疑度 0.12）即使时间窗重合也会被护栏直接拦截保持隔离；\n"
        "高可疑同案存款簇（0.88）与提款簇（0.84）则建桥归并，实现碎片压缩 77.2% 与 98.8% 高纯度。"
    ),
}


def main():
    prs = Presentation(PPTX_PATH)
    assert len(prs.slides) == 22, f"Expected 22 slides, got {len(prs.slides)}"

    total_chars_main = 0
    for idx, slide in enumerate(prs.slides, start=1):
        note_text = NOTES[idx]
        notes_slide = slide.notes_slide
        tf = notes_slide.notes_text_frame
        tf.clear()
        tf.text = note_text
        if idx <= 19:
            body = "\n".join(note_text.splitlines()[1:])
            total_chars_main += len(body.replace("\n", "").replace(" ", ""))

    prs.save(PPTX_PATH)
    print(f"Injected speaker notes for all {len(prs.slides)} slides into {PPTX_PATH}")
    print(f"Main slides (P01-P19) spoken body length: {total_chars_main} chars (~{total_chars_main/245:.2f} min at 245 chars/min)")

    # Quick OpenXML integrity check
    errs = []
    with zipfile.ZipFile(PPTX_PATH, "r") as z:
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


if __name__ == "__main__":
    main()
