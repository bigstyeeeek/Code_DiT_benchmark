# CodeDiT-Bench 统一评测协议（参考任务集 × Law 1–3 盲评体系）

**研究问题**　在相同交付规格、零管线提示信息与同预算条件下，哪一种可观察的能力需求会使视频生成系统（Pure-Code、Pure-DiT、Hybrid 或 RSI 演化系统）从达标变为失效？同一题的所有系统共用**同一套统一标准**，Pure-Code、Pure-DiT、Hybrid 等标签仅在评分冻结后用于分组对比与边界分析。

本协议将我们设计的 **Law 1–3 统一解耦评测体系**（系统盲评、视觉双原始轴解耦、对称短板门控、结构化 RSI 反馈与防奖励投机检验）完整迁移至参考仓库 [`LuyangLyu/CodeDiT-Bench`](https://github.com/LuyangLyu/CodeDiT-Bench) 的任务体系（`v1` 60 题、`v1_full` 120 题、12 份多模态资产与 8/16 组最小对照对）之上。私有字段（`regime`、`subtask`、`axes`、`frontier_failure_analysis`、`hypothesis`、`expected_best_workflows`、`constraints`、`rubrics`、`physics_ref`）**绝不向生成端或裁判端暴露**，生成端只能读取脱敏后的 `manifest_public.jsonl` 并依据工具/API 描述自主决定实现路线。

---

## 1　任务集、分片与信息隔离

| 区间（`regime`） | 子任务（`subtask`） | `v1` 题数 | `v1_full` 题数 | 默认呈现目标（`presentation_target`） |
|---|---|---:|---:|---|
| **`R1_pure_code`** | `R1a_stem_derivation`, `R1b_data_infographic`, `R1c_ui_motion_graphics`, `R1d_cad_kinematics` | 12 | 24 | `graphic_clarity`（取 $G$） |
| **`R2_pure_dit`** | `R2a_human_acting`, `R2b_organic_fluid_nature`, `R2c_cinematic_vfx` | 12 | 24 | `photoreal_organic`（取 $R$） |
| **`R3_hybrid`** | `R3a_weak_layer`, `R3b_keyframe_interp`, `R3c_local_coupled_edit`, `R3d_global_3d_physics` | 36 | 72 | 含文字/清晰排版需求取 `mixed`（$\min(G, R)$），其余取 `photoreal_organic`（$R$） |
| **合计** | 11 个子任务 + 12 份 SHA-256 校验资产 | **60**（8 对对照） | **120**（16 对对照） | — |

- **`seed` 快速子集（8 题 / 9 轮）**：从 `v1` 抽取 `R1_01`, `R1_05`, `R2_01`, `R2_05`, `R3a_01`, `R3b_01`, `R3c_01`（2 轮局部修改）, `R3d_01`（30° 斜面物理与 3D 网格资产），覆盖全部 3 个区间、多轮保留与定量物理。
- **零管线泄露公共清单（`manifest_public.jsonl`）**：`python -m boundary_bench.cli build` 为 `seed`、`v1`、`v1_full` 自动生成严格白名单投影，仅保留 `task_id`、`title`、`video`、`asset_ids`/`assets`（如存在）与 `turns: [{turn_id, instruction, preserve?}]`。所有 `regime`、`subtask`、`axes`、`hypothesis`、`frontier_failure_analysis`、`expected_best_workflows`、`constraints`、`rubrics`、`physics_ref` 均被彻底剥离。
- **动态视频规格验收**：参考任务均为 `1280×720 @ 24 fps`，时长覆盖 `3s–12s`（72–288 帧）。评测器按任务 JSON 的 `video.resolution`、`video.fps` 与 `round(duration_s * fps)` 严格验收恒定帧率（CFR）交付文件；仅有生成端可在写出提交文件前自行做分辨率或帧数对齐，评测端绝不静默拉伸或补帧。

---

## 2　三条统一评分原则

### Law 1 · System Blindness（系统盲评与隔离）

1. **接收与去标识**：`runner.admit()` 校验 `submission.schema.json` 后，将 `system_id`、`paradigm_tag`、`compute_ledger` 与本地路径隔离保存，仅向评测通道移交解码后的 RGB 帧、任务自然语言要求与已锁定的上轮参考帧（`turn_id >= 2`）。
2. **Track 1（确定性图像空间检验）**：
   - 全帧时序信号（`eval_temporal_signals`）：检测黑帧/纯色损坏帧（`is_blank_or_corrupt`）、冻结静止视频（`is_frozen_static`）与异常单帧跳变（`has_abrupt_jump`）。
   - 冻结须同时满足两种尺度。相邻帧最大通道差超过 6 的像素占比低于 0.00005 时记静止，静止比例达到 95% 或连续静止达到比较次数的 90% 即命中。跨约半秒（最多四分之一片长）使用差值 8、面积 0.00008、比例 88% 或连续 85%。两端闪帧仍可判冻结，局部缓慢移动可通过跨帧差异识别。
   - 定量物理轨迹（`physics_gt.py` + `trackers.py`）：覆盖全部 5 类参考物理模型——`incline`、`projectile`、`pendulum`（RK4 非线性单摆）、`elastic_collision_1d`（支持等质量与不等质量解析速度比）、`bounce`（阻尼反弹高度比与首落时间），另支持颜色事件顺序与路径点检查。
   - 局部编辑保留（`preservation.py`）：测量 `Turn k-1 -> k` 保护区 PSNR/SSIM/UCR、`Turn 1 -> k` 累积漂移（`eval_cumulative_drift`）与无改动投机（`noop_suspected`）；当未提供外部权威掩码时，仅在诊断模式下使用有界局部变化掩码（面积上限 `<= 0.35`），绝不允许全局漂移豁免自身。
   - 本地 OCR（`ocr_eval.py`）：支持可选 `rapidocr_onnxruntime` / `easyocr`；环境未安装时显式返回 `status="unsupported", passed=None`（诊断态），不伪造通过也不误杀，由高分辨率 VLM 独立抄录与评分项补齐证据。
   - OCR 每秒约取 3 帧，四舍五入后限制在 16 至 24 帧且不超过总帧数，`at_start` 只取首帧。逐目标取最小连续子串 CER，同分取高置信度。未观测到文字、置信度低于 0.85 或 CER 大于 0.45 时，可用裁判独立转录按原容差复核。高置信度的小幅拼写错误不能被覆盖。二审从 `raw_checks` 重算，保留本地 CER。
3. **Track 2（盲评前沿 VLM 裁判）**：
   - 支持 **本机隔离只读 `codex_cli`（`gpt-6.3-astra`，边际费用 `$0.00`）**、`fal`（`openrouter/router/vision`，默认 `openai/gpt-6.3-astra`，二审默认 `anthropic/claude-opus-5.5`）及直连 `openai`、`openai_compat`、`anthropic`、`gemini`。
   - **`codex_cli` 强隔离沙箱**：每次裁判在仓库外创建全新临时空目录，仅写入带时间戳与原始 `WxH` 标头的采样 PNG，以 `codex exec -m gpt-6.3-astra -s read-only -C <iso_dir> --skip-git-repo-check --ephemeral --ignore-rules --no-subagents -i ... -o <answer.json> -` 启动，并清洗环境变量（剔除仓库路径与外部 API Key），确保裁判**绝对无法看到生成代码、脚本、提交路径或系统标签**。
   - 所有分值越高越好。清晰度从 0（损坏或遮挡）到 0.85–1（清晰无遮挡），写实度依次为平面图或损坏 0–0.20、塑料感 CG 0.30–0.55、自然实拍感 0.70–1。时序从 0（严重闪烁、变形、漂移或冻结）到 1（平顺稳定）。`seam` 从 0（贴纸边缘、悬浮或光照错位）、1（轻微瑕疵）到 2（边缘自然融合且光照反射协调）。
   - **视觉防注入与校准**：所有画面文字均视为不可信视觉证据；检测到提示注入置 `injection_suspected=true` 并硬门控清零；明确告知原视频 `WxH` 画布尺寸避免视觉端缩放误判；当 `visual_style_detected == "2d_vector_graphic"` 且任务目标为 `photoreal_organic` 或 `mixed` 时，代码级将 `photorealism_raw` 强制截断至 `<= 0.20`。
   - **0/1/2 三档原子评分**：每条参考 rubric 给出 `0`（缺失/矛盾/不可验证）、`1`（部分满足）、`2`（完整满足）及具体引用帧号与文字证据；`1` 分给予 `0.5` 平滑折损而不直接硬门控清零，核心/强制项 `0` 分触发硬违规。

4. **CLIP 与 DINOv2 盲测**（`eval/vision_metrics.py`）
   - 编码器只接收解码 RGB、公开图片像素和本轮公开指令。评测器按帧率采样，使用历史帧、保护区掩码和公开资产 ID 计算相似度。缓存键包含两种模型名、当前轮及历史视频摘要、指令和掩码摘要、资产 ID 与摘要、采样帧号。系统标识、分区、子任务、假设、失败分析、代码和提交路径均不进入模型或缓存键。
   - 默认 `--vision-mode live`。设帧数为 $N$、帧率为 $f$，均匀抽取 $\min(N,\max(16,\min(32,\mathrm{round}(4N/f))))$ 帧，包含首尾帧。CLIP 长指令按 45 词窗口、30 词步长切分，对过长的分词序列继续分窗。各段向量分别归一化，求均值后再次归一化。
   - 仅对图文匹配保留原始余弦均值 $c$，`clip_text_score` 取 $\mathrm{clip}(2.5c,0,1)$。其余相似度截断到 $[0,1]$。公开图片 ID 含 `start` 或 `end` 时分别匹配首帧或尾帧，其余取采样帧最高 DINO 相似度。各图均值为 `dino_asset_fidelity`，仅作诊断。

### Law 2 · Decoupled Multi-Axis Profile（分轴解耦与参考维度映射）

每轮同时报告全部独立原始指标，互不覆盖：

| 报告字段 | 定义与参考任务维度映射 |
|---|---|
| `precision_score` | 合并参考 rubric 中 `controllability` 与 `physics` 维度均值；每个失败的权威 Track 1 非 `preserve_region` 约束使精度乘以 0.65 |
| `graphic_clarity_raw` ($G$) | VLM 独立评估图文辨识度、几何清晰度与版面稳定性（`[0, 1]`） |
| `photorealism_raw` ($R$) | VLM 独立评估材质、光影、形体与自然运动的摄影真实感（`[0, 1]`，2D 矢量图在写实/混合题上限 `0.20`） |
| `presentation_fitness` | 由任务固有属性决定：`graphic_clarity` 取 $G$，`photoreal_organic` 取 $R$，`mixed` 取 $\min(G, R)$ |
| `temporal_coherence` | VLM 时序分先合并首轮稳定性评分，随后与视觉时序分取乘积融合（$L \cdot V$），最后应用突变、空白和冻结检查 |
| `seam_score` | 参考 rubric `seam` 维度均值；仅在当前轮存在 `seam` 要求时激活，否则为 `null` |
| `preservation_score` | 从第二轮起取 VLM 保留分与 $\sqrt{\text{preservation_rate}\cdot\text{DINO-Pres}}$ 的较小值。首轮为 `null` |

**时序融合**　对每个模型分别计算相邻帧相似度均值 $A$，以及从第二个样本开始与首帧的相似度均值 $F$。VBench 一致性 $B=(A+F)/2$ 对应 `clip_frame_consistency` 和 `dino_subject_consistency`。单帧时一致性取 1。对两个模型取均值后，视觉时序分为 $V=0.70\bar A+0.30\bar B$。设 VLM 时序分合并首轮稳定性评分后的值为 $L$，采用合取乘积 $L \cdot V$ 融合（避免真实视频普遍高达 0.96–0.99 的原始余弦值反向抬高不合格的 VLM 时序分，同时确保抽帧间隔内的中段漂移能拉低总分）。DINO 和 CLIP 最低相邻相似度分别低于 0.65 和 0.75 时乘 0.75。随后 Track 1 全帧跳变乘 0.5，空白损坏或冻结直接清零并记违规。

**局部保留**　均匀抽取至多 16 对同帧号画面。保护像素占比至少 50% 的补丁进入逐帧平均，无满足条件的补丁时使用全部补丁。逐帧结果再等权平均得到 `dino_preservation_similarity`。第三轮起另与首轮比较，使用历轮授权掩码并集。授权掩码缺失时沿用 Track 1 的局部差异诊断。另记逐帧最低保留分和编辑前后的图文原始余弦均值之差。

`--video-metrics` 与 `--vision-mode` 等价。`live` 强制加载两模型，`auto` 仅在初始化遇到 ImportError、OSError 或 RuntimeError 时回退。`off`、`fast` 或自动回退时，摘要标明已禁用，五项神经指标均为 `null`。时序分直接使用 $L$ 再应用 Track 1 惩罚，保留分使用 VLM 与 Track 1 保留率的较小值，原有硬门控照常执行。

> **关键映射说明**：参考题库中部分单轮题（`turn_id == 1`）包含 `dimension == "preservation"` 的 rubric 用于描述轮内镜头/主体稳定；协议将其自动归入 `temporal_coherence` 而非多轮局部编辑的 `preservation_score`，彻底避免单轮误报 `missing_preservation`。

### Law 3 · RSI-Safe Symmetric Bottleneck Gate（对称短板门控与 RSI 反馈）

设当前轮激活轴集合为 $A = \{k \mid w_k > 0\}$（权重之和为 1，按 `precision=3, presentation=3, temporal=2, seam=2·I(seam), preservation=2·I(turn>1)` 归一化）：

$$m = \min_{k \in A} s_k, \qquad Q = \sum_{k \in A} w_k s_k, \qquad J_{\text{soft}} = m \cdot Q$$

$$\text{joint\_score} = \begin{cases} 0 & \text{fatal} \\ J_{\text{soft}}\cdot 0.60^{|V|} & \text{otherwise} \end{cases}, \qquad \text{joint\_pass} = (\text{constraint\_violations} = \emptyset) \land (m \ge 0.70) \land (\text{joint\_score} \ge 0.65)$$

$V$ 为去重后的违规代码集合。所有违规均阻止通过。致命项包括 `is_blank_or_corrupt`、`is_frozen_static`、`injection_suspected`、`missing_submission`、`invalid_video`、`over_budget`、`missing_judgment`、`invalid_judgment`、`judge_budget` 以及以 `missing_axis.` 或 `missing_evidence.` 开头的代码。裁判标记注入也直接清零。其他违规保留分数梯度，最高 0.60。首轮只有无违规且联合分大于零才可作为有效基线。未通过的非致命候选先比较联合分，同分再比较违规数。

- **硬门控触发项（`constraint_violations`）** 包括权威 Track 1 失败、mandatory rubric 得 `0`、缺失必需证据、`is_blank_or_corrupt` / `is_frozen_static`、`injection_suspected`、超预算 `over_budget`、以及多轮任务中的 `turn1_baseline_failed`、`noop_edit`、`preservation` 与 `cumulative_drift`。
- **语义门控**　CLIP 图文分低于 0.30 触发 `clip_semantic_mismatch`。保护区 DINO 相似度低于 0.80 触发 `dino_preservation_drift`。第三轮起对首轮的保护区相似度低于 0.80 触发 `cumulative_drift`。
- **重新打光宽限**　仅当本轮确有改动、最差帧 UCR 不超过任务上限、保护区 PSNR 至少 24 dB、DINO 保留分至少 0.92 且 VLM 保留分至少 0.75 时，允许本轮保护区 PSNR 未达原阈值。报告保留原始检查失败记录。累计漂移、物理、OCR 和其他硬违规仍独立生效。
- **结构化 RSI 反馈（`rsi_feedback`）**：输出 `bottleneck_axis`、各轴缺口 `axis_gaps`（$1 - s_k$）、单轴 `+0.1` 反事实收益占比 `score_sensitivity`、`failed_rubrics`、`failed_track1_checks`、`visual_style_detected` 与可操作诊断 `actionable_diagnosis`。
- **字典序候选排序（`lexicographic_rank_key`）**：`(joint_pass, not has_fatal, joint_score, -len(violations), m, -estimated_usd, -retry_count)`，禁止用高视觉分抵消硬约束失败，且只在评分冻结后引入成本与重试次数。

---

## 3　汇总统计与跨裁判审计

`boundary_matrix.json` 中的 `vision_baselines[system_id][regime]` 与 Markdown 对照表并列展示三项通用基线、融合联合分与通过率。`vision_mean` 对可用的 CLIP-Text、CLIP-Frame、DINO-Subj 分区均值等权平均。局部编辑和图片资产指标单列，避免任务适用范围不同影响比较。二审锁定原始 Track 1 与神经指标，重新获取 VLM 判定并复核 OCR。

`python -m boundary_bench.cli compare` 在结果冻结后按参考任务 `regime`（`R1_pure_code`, `R2_pure_dit`, `R3_hybrid`）与全部 11 个 `subtask` 汇总多轴指标（多轮任务取各轮最低 `joint_score` 与逻辑与 `joint_pass`），同时输出：
1. **Contrast-Pair Flip Table**（`v1` 8 对 / `v1_full` 16 对最小对照翻转矩阵）；
2. **范式优势差（`Delta_R1`, `Delta_R2`, `Delta_R3`）** 与 **Dynamic Routing Oracle Upper Bound**；
3. **10,000 次固定种子（2026）任务级配对 Bootstrap 95% 置信区间**；
4. **Matched-Budget Compute Ledger**（汇总 `estimated_usd`, `dit_calls`, `code_exec_count`, `retry_count`, `frames_reused_from_prev_turn`, `mean_dit_fraction`）；
5. **跨裁判一致性审计（`audit-judge`）**：在锁定视频 SHA-256 的前提下由第二裁判抽样复评，报告 `pass_agreement`、Cohen's $\kappa$、`joint_score` Pearson $r$ / Spearman $\rho$ / MAE、分轴 MAE 以及 rubric 精确/±1 一致率。

### 独立双片盲评与 Elo

`pairwise-elo` 接受至少两个不同系统的提交目录，可用 `--split` 和 `--tasks` 限定共同轮次。裁判仅接收脱敏的公开要求、规格和 Clip A / Clip B。默认每片匹配 8 帧。仅 `gemini` 与 `openai_compat` 支持 `--send-video`，按规格解码验证后发送原始 MP4，提交前需去除文件内身份标记。每个系统对、每个共同轮次都交换顺序，分别判断可控性、写实性和整体偏好，关注文字、物理、可见的编辑范围、悬浮、微抖、闪烁、光照与身份漂移。

胜、平、负记 1、0.5、0，统一到同一系统视角后取两次均值。位置一致率为交换后判断一致的比例。各维度独立最大化 Bradley–Terry 对数似然，减去对数强度平方和的一半，Elo 为 $1000 + 400s/\ln(10)$。以任务为单位有放回抽样，保留所有轮次和系统对，默认种子 2026、1000 次，取 2.5% 与 97.5% 分位数。结果写入 `pairwise_elo.json` 和 `pairwise_elo.md`。按模型、设置、提示和有序媒体内容缓存，未命中时执行美元预算检查。
