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
   - 定量物理轨迹（`physics_gt.py` + `trackers.py`）：覆盖全部 5 类参考物理模型——`incline`、`projectile`、`pendulum`（RK4 非线性单摆）、`elastic_collision_1d`（支持等质量与不等质量解析速度比）、`bounce`（阻尼反弹高度比与首落时间），另支持颜色事件顺序与路径点检查。
   - 局部编辑保留（`preservation.py`）：测量 `Turn k-1 -> k` 保护区 PSNR/SSIM/UCR、`Turn 1 -> k` 累积漂移（`eval_cumulative_drift`）与无改动投机（`noop_suspected`）；当未提供外部权威掩码时，仅在诊断模式下使用有界局部变化掩码（面积上限 `<= 0.35`），绝不允许全局漂移豁免自身。
   - 本地 OCR（`ocr_eval.py`）：支持可选 `rapidocr_onnxruntime` / `easyocr`；环境未安装时显式返回 `status="unsupported", passed=None`（诊断态），不伪造通过也不误杀，由高分辨率 VLM 独立抄录与评分项补齐证据。
3. **Track 2（盲评前沿 VLM 裁判）**：
   - 支持 **本机隔离只读 `codex_cli`（`gpt-6.3-astra`，边际费用 `$0.00`）**、`fal`（`openrouter/router/vision`，默认 `openai/gpt-6.3-astra`，二审默认 `anthropic/claude-opus-5.5`）及直连 `openai`、`openai_compat`、`anthropic`、`gemini`。
   - **`codex_cli` 强隔离沙箱**：每次裁判在仓库外创建全新临时空目录，仅写入带时间戳与原始 `WxH` 标头的采样 PNG，以 `codex exec -m gpt-6.3-astra -s read-only -C <iso_dir> --skip-git-repo-check --ephemeral --ignore-rules --no-subagents -i ... -o <answer.json> -` 启动，并清洗环境变量（剔除仓库路径与外部 API Key），确保裁判**绝对无法看到生成代码、脚本、提交路径或系统标签**。
   - **视觉防注入与校准**：所有画面文字均视为不可信视觉证据；检测到提示注入置 `injection_suspected=true` 并硬门控清零；明确告知原视频 `WxH` 画布尺寸避免视觉端缩放误判；当 `visual_style_detected == "2d_vector_graphic"` 且任务目标为 `photoreal_organic` 或 `mixed` 时，代码级将 `photorealism_raw` 强制截断至 `<= 0.20`。
   - **0/1/2 三档原子评分**：每条参考 rubric 给出 `0`（缺失/矛盾/不可验证）、`1`（部分满足）、`2`（完整满足）及具体引用帧号与文字证据；`1` 分给予 `0.5` 平滑折损而不直接硬门控清零，核心/强制项 `0` 分触发硬违规。

### Law 2 · Decoupled Multi-Axis Profile（分轴解耦与参考维度映射）

每轮同时报告全部独立原始指标，互不覆盖：

| 报告字段 | 定义与参考任务维度映射 |
|---|---|
| `precision_score` | 合并参考 rubric 中 `controllability` 与 `physics` 维度均值；若存在权威 Track 1 非保留硬检查失败则置 `0.0` |
| `graphic_clarity_raw` ($G$) | VLM 独立评估图文辨识度、几何清晰度与版面稳定性（`[0, 1]`） |
| `photorealism_raw` ($R$) | VLM 独立评估材质、光影、形体与自然运动的摄影真实感（`[0, 1]`，2D 矢量图在写实/混合题上限 `0.20`） |
| `presentation_fitness` | 由任务固有属性决定：`graphic_clarity` 取 $G$，`photoreal_organic` 取 $R$，`mixed` 取 $\min(G, R)$ |
| `temporal_coherence` | VLM `temporal_coherence_raw`；在 **`turn_id == 1`** 时若存在 `dimension == "preservation"` 的轮内稳定性 rubric（如镜头锁定/主体不漂移），与之取均值并叠加 Track 1 全帧时序惩罚 |
| `seam_score` | 参考 rubric `seam` 维度均值；仅在当前轮存在 `seam` 要求时激活，否则为 `null` |
| `preservation_score` | 仅在 **`turn_id >= 2`** 激活：`min(VLM preservation 维度均值, Track 1 preservation_rate)`；`turn_id == 1` 恒为 `null` |

> **关键映射说明**：参考题库中部分单轮题（`turn_id == 1`）包含 `dimension == "preservation"` 的 rubric 用于描述轮内镜头/主体稳定；协议将其自动归入 `temporal_coherence` 而非多轮局部编辑的 `preservation_score`，彻底避免单轮误报 `missing_preservation`。

### Law 3 · RSI-Safe Symmetric Bottleneck Gate（对称短板门控与 RSI 反馈）

设当前轮激活轴集合为 $A = \{k \mid w_k > 0\}$（权重之和为 1，按 `precision=3, presentation=3, temporal=2, seam=2·I(seam), preservation=2·I(turn>1)` 归一化）：

$$m = \min_{k \in A} s_k, \qquad Q = \sum_{k \in A} w_k s_k, \qquad J_{\text{soft}} = m \cdot Q$$

$$\text{joint\_score} = \begin{cases} 0 & \text{if } \text{constraint\_violations} \neq \emptyset \\ J_{\text{soft}} & \text{otherwise} \end{cases}, \qquad \text{joint\_pass} = (\text{constraint\_violations} = \emptyset) \land (m \ge 0.70) \land (\text{joint\_score} \ge 0.65)$$

- **硬门控触发项（`constraint_violations`）**：权威 Track 1 失败、mandatory rubric 得 `0`、缺失必需证据、`is_blank_or_corrupt` / `is_frozen_static`、`injection_suspected`、超预算 `over_budget`、以及多轮任务中的 `turn1_baseline_failed`、`noop_edit`、`preservation` 与 `cumulative_drift`。
- **结构化 RSI 反馈（`rsi_feedback`）**：输出 `bottleneck_axis`、各轴缺口 `axis_gaps`（$1 - s_k$）、单轴 `+0.1` 反事实收益占比 `score_sensitivity`、`failed_rubrics`、`failed_track1_checks`、`visual_style_detected` 与可操作诊断 `actionable_diagnosis`。
- **字典序候选排序（`lexicographic_rank_key`）**：`(joint_pass, not blocked, -len(violations), m, joint_score, -estimated_usd, -retry_count)`，禁止用高视觉分抵消硬约束失败，且只在评分冻结后引入成本与重试次数。

---

## 3　汇总统计与跨裁判审计

`python -m boundary_bench.cli compare` 在结果冻结后按参考任务 `regime`（`R1_pure_code`, `R2_pure_dit`, `R3_hybrid`）与全部 11 个 `subtask` 汇总多轴指标（多轮任务取各轮最低 `joint_score` 与逻辑与 `joint_pass`），同时输出：
1. **Contrast-Pair Flip Table**（`v1` 8 对 / `v1_full` 16 对最小对照翻转矩阵）；
2. **范式优势差（`Delta_R1`, `Delta_R2`, `Delta_R3`）** 与 **Dynamic Routing Oracle Upper Bound**；
3. **10,000 次固定种子（2026）任务级配对 Bootstrap 95% 置信区间**；
4. **Matched-Budget Compute Ledger**（汇总 `estimated_usd`, `dit_calls`, `code_exec_count`, `retry_count`, `frames_reused_from_prev_turn`, `mean_dit_fraction`）；
5. **跨裁判一致性审计（`audit-judge`）**：在锁定视频 SHA-256 的前提下由第二裁判抽样复评，报告 `pass_agreement`、Cohen's $\kappa$、`joint_score` Pearson $r$ / Spearman $\rho$ / MAE、分轴 MAE 以及 rubric 精确/±1 一致率。
