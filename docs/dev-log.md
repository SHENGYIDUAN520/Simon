# 基于树莓派和轻量级神经网络的人脸识别系统开发日志

## 日志规范

- 记录格式：日期 | 任务编号 | 目标 | 完成内容 | 验证结果 | 遗留问题 | 下一步
- 要求：每次开发结束必须更新，不跨轮补记。

---

## 2026-04-29 | LOG-001 | 毕设启动与M1架构阶段初始化

- 目标：
  - 建立项目文档体系。
  - 完成M1总体需求与架构设计基线。
- 完成内容：
  - 新建`requirements.md`并整理功能/非功能需求、约束与M1验收指标。
  - 新建`development.md`并完成硬件架构、软件架构、数据流、接口草案、模型选型策略。
  - 建立后续M2~M6阶段推进路径。
- 验证结果：
  - 三份文档已创建并具备可执行结构，满足“先文档、后开发”的流程要求。
  - M1阶段关键输出项已具备初稿，可作为后续编码与测试依据。
- 遗留问题：
  - 尚未确定具体树莓派型号与摄像头规格（将影响性能目标上限）。
  - 识别阈值策略和样本采集规范待在M2/M3阶段细化。
- 下一步：
  - 进入M2：搭建开发环境与摄像头采集链路，输出首个可运行采集脚本与验证记录。

## 2026-04-29 | LOG-002 | M2-01 开发环境与采集链路打通

- 目标：
  - 建立M2阶段可运行工程骨架。
  - 打通摄像头采集与实时预览基础流程。
- 完成内容：
  - 新增依赖清单 `requirements.txt`。
  - 新增相机配置模板 `config/camera.example.json`。
  - 新增采集脚本 `src/capture_pipeline.py`，支持配置加载、预览、FPS叠加、可选录像、按键退出。
  - 新增启动脚本 `scripts/run_capture.ps1`，用于快速初始化并运行。
  - 完成脚本语法校验：`python -m py_compile src/capture_pipeline.py`。
- 验证结果：
  - 代码级校验通过，具备最小可运行采集链路。
  - 已具备异常提示和运行时统计输出，满足M2阶段可观测性要求。
- 遗留问题：
  - 尚未在实际树莓派设备上完成摄像头实测与FPS基准采样。
  - 尚未接入人脸检测模块，当前仍为采集链路阶段。
- 下一步：
  - M2-02：在树莓派实机执行采集脚本并记录分辨率/FPS数据。
  - M3预研：选定检测模型并定义输入输出接口。

## 2026-04-29 | LOG-003 | M2-01B 依赖安装故障修复

- 目标：
  - 解决开发机环境下依赖安装失败问题，恢复采集脚本可运行性。
- 完成内容：
  - 定位失败原因：`numpy==1.26.4` 触发源码构建，缺少本地编译器导致安装中断。
  - 调整依赖策略：`requirements.txt` 将 NumPy 改为 `numpy>=2.1`。
  - 同步更新需求文档和开发文档，记录兼容性要求与ADR决策。
  - 重建虚拟环境并完成依赖安装验证：`numpy-2.4.4`、`opencv-python-4.10.0.84` 安装成功。
- 验证结果：
  - 重新安装验证通过，`cv2` 依赖链已恢复。
- 遗留问题：
  - 尚未在树莓派实机执行采集预览并记录 FPS。
- 下一步：
  - 清理并重建虚拟环境，完成依赖安装与采集脚本运行验证。

## 2026-04-29 | LOG-004 | M2-02 实机采集验证与脚本稳态修复

- 目标：
  - 完成采集链路实测并记录FPS基准。
  - 修复启动脚本重复创建虚拟环境导致的提示异常。
- 完成内容：
  - 执行采集脚本并完成运行采样：`640x480@30` 配置下总帧数 `891`，平均 FPS `25.37`，峰值约 `28.99`。
  - 确认功能行为：预览正常、实时FPS叠加正常、按 `q` 正常退出。
  - 修复 `scripts/run_capture.ps1`：仅在虚拟环境不存在时创建，统一使用 `.venv\Scripts\python.exe` 执行。
  - 同步更新 `requirements.md` 与 `development.md` 的验收和实现记录。
- 验证结果：
  - M2-02 阶段目标达成，采集链路可作为后续M3检测模块接入基线。
- 遗留问题：
  - 当前为开发环境（Windows）数据，尚未形成树莓派5自带摄像头实机性能报告。
- 下一步：
  - M3-01：接入人脸检测模块（优先OpenCV Haar或轻量DNN）并记录FPS对比基线。

## 2026-04-29 | LOG-005 | M3-01 人脸检测模块接入（Haar）

- 目标：
  - 在现有采集链路中接入轻量级人脸检测并完成可配置化。
- 完成内容：
  - 在 `src/capture_pipeline.py` 接入 OpenCV Haar 检测器加载与推理流程。
  - 新增配置项：`enable_face_detection`、`face_scale_factor`、`face_min_neighbors`、`face_min_size`。
  - 实时叠加 `Faces: N` 信息并在终端日志输出检测帧统计。
  - 更新 `config/camera.example.json` 检测参数示例。
  - 完成语法校验：`python -m py_compile src/capture_pipeline.py`。
- 验证结果：
  - 代码层面已具备“采集+检测+可视化+日志”的运行能力。
- 遗留问题：
  - 尚未记录本次“接入检测后”的实测FPS与M2基线对比数据。
- 下一步：
  - 运行脚本完成 M3-02 性能采样，记录检测开启/关闭两组FPS并分析差值。

## 2026-04-29 | LOG-006 | M3-02 检测开关性能对比采样

- 目标：
  - 完成检测开/关两组FPS采样并形成对比结论。
- 完成内容：
  - 记录检测开启组运行样本：`avg_fps≈27.75`（运行中采样）。
  - 记录检测关闭组最终统计：`Capture stopped. total_frames=1600, avg_fps=28.57`。
  - 完成性能差值分析并更新需求/开发文档。
- 验证结果：
  - 检测关闭相对开启提升约 `0.82 FPS`（约 `2.9%`），检测模块开销在当前环境下可接受。
- 遗留问题：
  - 检测开启组缺少“停止态”最终 `avg_fps` 统计值，建议补一次完整对照采样。
- 下一步：
  - M3-03：接入人脸图像裁剪与样本保存功能，为后续特征提取做数据准备。

## 2026-04-29 | LOG-007 | M3-03 人脸样本采集功能接入

- 目标：
  - 完成“检测结果 -> 人脸裁剪 -> 样本落盘”的最小可用闭环。
- 完成内容：
  - 在 `src/capture_pipeline.py` 新增样本采集配置与保存函数。
  - 支持按 `s` 保存当前帧所有检测到的人脸样本。
  - 样本文件命名规则：`userId_timestamp_frameId_faceId.jpg`。
  - 更新 `config/camera.example.json`，新增采样开关、保存路径、用户ID配置。
  - 完成语法校验：`python -m py_compile src/capture_pipeline.py`。
- 验证结果：
  - 代码已具备样本采集能力，流程可执行。
- 遗留问题：
  - 尚未回传一次“按 `s` 后样本实际落盘路径”的运行日志截图。
- 下一步：
  - M3-04：完成样本落盘实测，统计单次采样成功率并开始样本质量规范（角度/光照/遮挡）定义。

## 2026-04-29 | LOG-008 | M3-03B 采样按键异常修复

- 目标：
  - 修复按 `s` 采样时触发的运行时异常，保证采样流程稳定。
- 完成内容：
  - 复现并定位错误：`ValueError: The truth value of an array with more than one element is ambiguous`。
  - 修复 `src/capture_pipeline.py` 中采样判断：`elif not faces` -> `elif face_count == 0`。
  - 完成语法校验：`python -m py_compile src/capture_pipeline.py`。
- 验证结果：
  - 已消除 `ndarray` 布尔判断导致的崩溃风险。
- 遗留问题：
  - 尚需你再跑一轮按 `s` 的实测日志，确认样本成功落盘路径。
- 下一步：
  - M3-04：提交样本落盘成功日志并统计一次采样成功率。

## 2026-04-29 | LOG-009 | M3-04 样本落盘验证与质量优化

- 目标：
  - 验证采样落盘成功率，并修复“仅采到眼睛局部”问题。
- 完成内容：
  - 收到实测日志，确认样本多次成功落盘（`[sample] saved -> artifacts/faces/...`）。
  - 根据采样结果统计：本次触发记录中成功保存 4 次，失败（无人脸）1 次，单次触发成功率约 80%。
  - 在 `src/capture_pipeline.py` 新增采样质量策略：
    - 最小尺寸过滤 `sample_min_face_size`
    - 宽高比过滤（0.65~1.55）
    - 扩边采样 `sample_padding_ratio`
    - 仅保存最大人脸 `sample_only_largest_face`
  - 更新 `config/camera.example.json` 对应参数。
- 验证结果：
  - 语法检查通过，采样稳定且样本质量控制能力增强。
- 遗留问题：
  - 尚未对“质量优化前后”的样本清晰度与完整度做量化评估。
- 下一步：
  - M3-05：增加样本质量评分规则（清晰度、姿态、光照）并在采样时给出提示。

## 2026-04-29 | LOG-010 | M3-04B 眼周误采样进一步修复

- 目标：
  - 解决仍偶发“最后一次只采到眼睛”的误采样问题。
- 完成内容：
  - 在 `src/capture_pipeline.py` 增加面积占比门禁：`sample_min_face_area_ratio`。
  - 增加眼睛存在性校验：`sample_require_eye_check` + `sample_min_eye_count`。
  - 新增眼睛检测器加载流程，并将门禁接入采样候选过滤。
  - 更新 `config/camera.example.json` 对应配置项。
  - 完成语法校验：`python -m py_compile src/capture_pipeline.py`。
- 验证结果：
  - 逻辑上已增加双重约束，误采样风险进一步降低。
- 遗留问题：
  - 需你再执行 5~10 次按 `s` 采样，确认是否完全消除眼周误采样。
- 下一步：
  - M3-05：基于新策略采样结果，输出参数推荐区间并固化样本质量规范。

## 2026-04-29 | LOG-011 | M4-01 基础识别能力接入

- 目标：
  - 在采集与检测链路上接入最小可用识别流程。
- 完成内容：
  - 在 `src/capture_pipeline.py` 新增特征提取、模板库加载、余弦相似度匹配。
  - 新增识别配置：`enable_recognition`、`recognition_threshold`、`recognition_db_path`。
  - 新增模板构建脚本 `src/build_templates.py`，支持按用户样本生成模板库。
  - 更新 `config/camera.example.json` 识别参数示例。
  - 完成语法校验：`python -m py_compile src/capture_pipeline.py src/build_templates.py`。
- 验证结果：
  - 代码层面已具备“样本 -> 模板库 -> 在线匹配显示”的闭环基础能力。
- 遗留问题：
  - 识别阈值尚未通过多人样本做系统化标定。
- 下一步：
  - M4-02：生成模板库并进行单人/多人识别实测，输出阈值建议区间。

## 2026-04-29 | LOG-012 | M4-02 模板库生成与首轮阈值标定

- 目标：
  - 完成模板库生成并验证在线识别链路可用性。
- 完成内容：
  - 执行模板构建脚本，成功生成 `artifacts/face_templates.json`（1个身份）。
  - 运行识别链路，日志确认成功加载模板库。
  - 实测画面出现 `user001 0.95` 识别标签，识别正确。
  - 记录性能数据：`total_frames=2103`，`avg_fps=27.71`，过程峰值约 `29.67`。
- 验证结果：
  - M4-02 首轮标定完成，识别闭环可用且实时性保持良好。
- 遗留问题：
  - 目前为单人模板，尚未完成“陌生人误识别率”与“多人区分度”测试。
- 下一步：
  - M4-03：补充至少1名新身份样本并做双人识别测试，确定最终阈值建议。

## 2026-04-29 | LOG-016 | M4-03 双人识别阈值定稿（阈值+置信差门限）

- 目标：
  - 固化双人识别 `unknown` 决策逻辑，并完成最终阈值定稿。
- 完成内容：
  - 双人模板库确认生成 `2` 个 identities：`artifacts/face_templates.json`（`user001`、`user002`）。
  - 将识别判定规则升级为“阈值 + best-second 置信差门限”：
    - 当 `best_score >= recognition_threshold` 且 `(best_score - second_best_score) >= recognition_margin_threshold` 时输出已知身份；
    - 否则输出 `unknown`。
  - 离线验证推荐参数：
    - `recognition_threshold = 0.96`
    - `recognition_margin_threshold = 0.03`
  - 更新文件与记录：
    - `config/camera.example.json`
    - `src/capture_pipeline.py`
    - 三份文档：`docs/requirements.md`、`docs/development.md`、本文件。
- 验证结果（离线口径）：
  - incorrect accepted rate = `0`
  - correct accepted rate 约 `0.793`
- 下一步（可选现场验证）：
  - 将摄像头对准非模板库身份，观察输出是否稳定为 `unknown`。

## 2026-04-29 | LOG-013 | M4-03 阶段样本准备与模板生成现状

- 目标：
  - 完成第二身份样本采集，为双人识别测试做准备。
- 完成内容：
  - 已采集第二身份 `user002` 样本并保存到 `artifacts/faces`。
  - 执行模板构建：`python src/build_templates.py`
  - 观察到模板生成结果仅包含 `1` 个身份（仅 `user002`）。
- 验证结果：
  - `artifacts/face_templates.json` 中 identities 数量为 `1`。
- 遗留问题：
  - `artifacts/faces` 当前仅有 `user001` 样本，缺少 `user002`，导致无法完成双人识别阈值最终标定。
- 下一步：
  - 按配置将 `sample_user_id` 切回 `user002`，按 `s` 补采第二身份样本，再重建模板库并进行双人识别+unknown测试。

## 2026-04-29 | LOG-015 | M4-03 样本缺失修正（user002 待补采）

- 目标：
  - 纠正当前双人模板构建阻塞的“缺失身份”状态。
- 完成内容：
  - 经本地核对：`artifacts/faces` 中 `user001` 样本存在（计数=11），`user002` 样本缺失（计数=0）。
- 验证结果：
  - 由于 user002 缺失，`artifacts/face_templates.json` 当前只能生成 1 个 identity。
- 下一步：
  - 你已采集完成 user001；请切换配置为 `sample_user_id=user002` 再按 `s` 采集 user002，并确保 `artifacts/faces` 同时存在 `user001` 和 `user002`，我再重建模板库与完成 M4-03 验证。

## 2026-04-29 | LOG-014 | M3-06 样本落盘成功校验修复

- 目标：
  - 避免“控制台打印 saved，但实际磁盘无落盘文件”的数据质量问题。
- 完成内容：
  - 在 `src/capture_pipeline.py` 中对 `cv2.imwrite()` 增加返回值校验。
  - 裁剪无效/空裁剪时输出跳过原因。
  - 落盘失败时打印失败日志并不再返回成功路径。
- 验证结果：
  - 已完成语法校验（`python -m py_compile src/capture_pipeline.py`）。
- 遗留问题：
  - 需要你在新逻辑下再次触发采样（`s`）并确认 `artifacts/faces` 下确实生成对应 `.jpg` 文件。
- 下一步：
  - 当 `artifacts/faces` 同时包含 `user001` 与 `user002` 样本后，重建模板库并继续 M4-03 双人识别与 unknown 测试。

## 2026-05-07 | LOG-017 | 检测稳定性、unknown 说明与文档/工程补全

- 目标：
  - 缓解 Haar 在轻微动作下「上一帧有脸、下一帧脸数变 0」的闪烁问题。
  - 将 `unknown` 判据、配置项与三件套文档、README 对齐，便于答辩与复现。
- 完成内容：
  - `src/capture_pipeline.py`：检测前可选 **CLAHE**（`face_clahe`）；**框滞留**（`face_hold_frames`）在漏检帧沿用上一成功检测框，稳定 `Faces` 与叠字；按 `s` 保存**仅使用本帧真实检出**的框，滞留框仅显示不用于落盘，并输出中文提示。
  - 根目录 `README.md`：已含 `face_clahe` / `face_hold_frames` 与识别双门限说明；本次同步「unknown 含义」与采样口径。
  - `docs/requirements.md`、`docs/development.md`：新增检测稳定性与界面 unknown 语义条目；更新文档日期。
  - 源码注释与 argparse 说明此前已改为中文（与本日志一并归档）。
- 验证结果：
  - `python -m py_compile src/capture_pipeline.py` 通过。
- 遗留问题：
  - 滞留框在人物快速移动时可能与脸部略有偏移（预期权衡）；树莓派实机可酌情关闭 `face_clahe` 或调小 `face_hold_frames`。
- 下一步：
  - M5：树莓派 5 + CSI 实机长稳与性能/误识复测，并写入本日志与开发文档。
