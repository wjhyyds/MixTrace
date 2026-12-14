# 项目与对话交接文档（Windows 重装后无缝续接指南）

> **如何在 Windows 上复原上下文？**
> 1. 克隆本仓库：`git clone https://github.com/wjhyyds/MixTrace.git`
> 2. 在 Windows 的 Antigravity 中打开本仓库目录，新建对话并发送：
>    > “请先阅读 `conversation_backup/HANDOFF_CONTEXT.md`，必要时查阅 `conversation_backup/chat_history.md`，我们接着之前的进度继续。”

---

## 1. 课题与作者基本信息
- **作者**：王京汇（2024 级专业型硕士，重庆邮电大学）
- **导师**：陈乔松 副教授
- **当前论文题目**：《基于残差图学习与多视图聚类的以太坊混币洗钱追踪研究》（备选强化题：《基于残差图学习与跨池团伙归并的以太坊混币洗钱追踪研究》）
- **大论文六章结构**：
  - 第一章 绪论
  - 第二章 相关理论与关键技术基础
  - 第三章 基于混合交互图与残差图神经的以太坊匿名对识别（`AdvanceGNN`，公开专利 `CN120162650A`）
  - 第四章 基于边感知残差多视图融合与跨混币桥梁的洗钱追踪（**`MixTrace`**，专利二初稿见 `conversation_backup/patent2_disclosure_framework.md`）
  - 第五章 以太坊混币洗钱追踪原型系统设计与实现（专硕系统章）
  - 第六章 总结与展望

---

## 2. 核心技术路线与代码位置

### 研究内容一（微观匿名账户对识别）
- **代码**：根目录 `main.py`、`model.py`、`feature_extract.py`、`TC_data_prepare.py`、`ENS_data_prepare.py` 等
- **方法**：Tornado Cash 四池内外部交易哈希融合构建混合交互图（MIG）+ 剥离混币合约超级节点 + 48 维节点特征 + GraphSAGE-GAT 残差编码器 + 源/目标拼接解码
- **核心结果**：F1 = `0.866`，Recall = `0.885`（优于 MixBroker `0.854`）；MIG 与残差协同提升 `+11.1%`

### 研究内容二（`MixTrace` 多视图洗钱检测与跨池团伙还原）
- **核心代码**：
  - 阶段一模型与训练：`MixGuard-62A3/Code/scripts/train_v2.py`
  - 阶段三跨池虚拟桥梁：`MixGuard-62A3/Code/src/mixguard/clustering/cross_mixer_bridge.py`、`MixGuard-62A3/Code/scripts/run_stage3_merge_v2.py`
  - 9 折交叉验证：`MixGuard-62A3/Code/scripts/cross_validate_v2.py`
- **4 大核心创新（相对 MixGuard 基线）**：
  1. **`EdgeResGAT`**：SAGE + 4 头 `GATv2Conv(edge_dim=5)` 注入 `[hop, log_value, log_alloc, alloc_ratio, is_swap]` 5 维边特征 + JK 残差 + `AttnPool`
  2. **角色感知门控残差融合**：4 维上下文 `c_i = [is_wd, has_graph, rho_pool, rho_flow]`，经 `Gate MLP` + Softmax + `0.5 + 1.5β` 残差缩放动态融合三视图
  3. **跨角色增强（`ω=1.2`）与 PU 软负样本降权（`γ=0.35`）去偏对比损失**
  4. **解耦双分支跨池虚拟桥梁 + 可疑度安全护栏**：Branch 1（`LightGBM` 局部真实边）∥ Branch 2（12 维跨池特征 + `min(p̄) ≥ 0.50, |Δp̄| ≤ 0.35` 阻断良性巨鲸误连）→ 并查集归并

---

## 3. 已验证核心实验数据（MixLaunder 27 案 9 折交叉验证 `seed=17`）

数据源文件：`MixGuard-62A3/Code/outputs/cv_9fold_seed17_gpu/kfold_agg.csv`（MixGuard 复现） vs `MixGuard-62A3/Code/outputs/cv9_mixguard_v2_seed17/kfold_agg.csv`（MixTrace）

| 指标 | MixGuard (Mean ± Std) | MixTrace (Mean ± Std) | 均值变化 / Std 变化 |
| :--- | :---: | :---: | :---: |
| Det F1 | `78.72 ± 16.36%` | **`83.29 ± 12.15%`** | `+4.57% / -4.21%` |
| Det Recall | `68.73 ± 20.58%` | **`75.49 ± 16.97%`** | `+6.76% / -3.61%` |
| Det AP | `84.27 ± 12.40%` | **`86.29 ± 11.83%`** | `+2.02% / -0.57%` |
| Det AUROC | `92.53 ± 6.28%` | **`93.40 ± 5.82%`** | `+0.87% / -0.46%` |
| Pairwise F1 | `38.08 ± 16.14%` | **`41.30 ± 11.21%`** | `+3.22% / -4.93%` |
| BCubed F1 | `41.22 ± 15.44%` | **`44.75 ± 10.11%`** | `+3.53% / -5.33%` |
| Fowlkes-Mallows | `44.97 ± 13.60%` | **`47.99 ± 10.27%`** | `+3.02% / -3.33%` |
| Top-5 Cov | `88.61 ± 8.58%` | **`91.21 ± 7.04%`** | `+2.60% / -1.54%` |
| Top-10 Cov | `95.05 ± 5.65%` | **`97.32 ± 2.84%`** | `+2.27% / -2.81%` |

- **留出案件集 4 组模块消融**：预测簇碎片 `57 → 31 (S1) / 20 (S3) → 13 (完整模型, -77.2%)`，Top-3 Cov `71.33% → 95.16%`，ARI `0.1949 → 0.3587`，纯度 `98.76%`。

---

## 4. 已完成的答辩与可视化成果
- **中期答辩 PPT（Windows 兼容终版，22 页：19 正文 + 3 附录，含 5 分钟定时演讲者备注，全部 5 张架构图已转 4x 超清 PNG，0 个 OpenXML 错误）**：`王京汇_中期答辩.pptx`
- **PDF 预览版**：`王京汇_中期答辩.pdf`
- **原生可编辑 Draw.io 源文件**：`drawio_figures/王京汇_中期全部架构图.drawio`（5 页签合集）及 5 个单图 `.drawio`
- **矢量 SVG 原图**：`svg_figures/`
- **对话记录与脚本备份**：
  - `conversation_backup/chat_history.md`（完整人类可读问答记录）
  - `conversation_backup/transcript.jsonl`（原始结构化对话日志）
  - `conversation_backup/patent2_disclosure_framework.md`（专利二交底书框架）
  - `conversation_backup/ppt_scripts/`（所有图表/SVG/Draw.io/PPT 生成脚本）
