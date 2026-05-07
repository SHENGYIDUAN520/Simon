# 基于树莓派和轻量级神经网络的人脸识别系统开发文档

## 1. 文档信息

- 版本：v0.1
- 状态：初稿
- 更新时间：2026-05-07

## 2. 技术栈与环境

- 语言：Python 3.10+
- 计算机视觉：OpenCV
- 模型框架：TensorFlow / TensorFlow Lite
- 运行平台：Raspberry Pi OS
- 硬件：树莓派 5 + 自带摄像头（CSI 接口）

## 3. 总体架构设计

### 3.1 硬件架构

- 采集层：树莓派摄像头负责视频流输入。
- 计算层：树莓派CPU执行预处理、推理与匹配。
- 交互层：显示器/终端输出识别结果与运行状态。
- 扩展层（可选）：GPIO连接继电器、蜂鸣器或指示灯。

### 3.2 软件架构

- `capture`：相机初始化与帧读取。
- `preprocess`：灰度化、降噪、归一化、可选光照补偿。
- `detect`：人脸检测与裁剪。
- `infer`：轻量模型推理并输出特征向量。
- `recognize`：特征库匹配与身份判定。
- `monitor`：性能统计、异常处理与事件日志记录。

## 4. 数据流设计

1. 摄像头采集原始帧。
2. 预处理模块提升图像质量并统一输入规格。
3. 检测模块定位人脸区域。
4. 推理模块提取特征向量。
5. 识别模块对比特征库并输出身份/置信度。
6. 结果展示并写入运行日志。

## 5. 模块接口定义（M1草案）

### 5.1 `capture.get_frame()`

- 输入：无
- 输出：`frame (ndarray)`、`timestamp (float)`

### 5.2 `preprocess.run(frame)`

- 输入：`frame (ndarray)`
- 输出：`processed_frame (ndarray)`

### 5.3 `detect.run(processed_frame)`

- 输入：`processed_frame (ndarray)`
- 输出：`faces (list[BoundingBox])`

### 5.4 `infer.embed(face_crop)`

- 输入：`face_crop (ndarray)`
- 输出：`embedding (ndarray[float])`

### 5.5 `recognize.match(embedding, feature_db)`

- 输入：`embedding`、`feature_db`
- 输出：`identity (str)`、`score (float)`、`is_match (bool)`

## 6. 模型选型与部署策略

### 6.1 初选方案

- 采用 MobileNet 系列作为骨干网络，优先轻量推理性能。
- 推理格式优先 TensorFlow Lite，后续评估 INT8 量化。

### 6.2 选型依据

- 参数量和计算量可控，适配树莓派算力约束。
- 社区成熟度高，便于调试和维护。
- 在准确率与延迟之间具备较好平衡。

### 6.3 备选方案

- OpenCV DNN + 轻量人脸模型（在TF Lite性能不达标时切换评估）。

## 7. 关键技术决策记录（原因+备选+取舍）

### ADR-001：边缘离线推理

- 原因：降低网络依赖，提高隐私与可用性。
- 备选：云端推理。
- 取舍：离线方案在实时性和隐私更优，但模型规模受硬件限制。

### ADR-002：采用轻量级网络

- 原因：树莓派资源有限，需保证稳定帧率。
- 备选：大模型高精度方案。
- 取舍：优先实时可用，再通过数据与阈值优化精度。

## 8. 风险与缓解

- 光照变化导致识别下降：增加预处理增强与阈值调优。
- 遮挡/侧脸影响：扩充样本并引入多角度数据。
- 设备过热降频：增加散热与性能监控。

## 9. 后续里程碑落地

- M2：开发环境搭建与摄像头采集链路打通。
- M3：检测与预处理模块实现并验证。
- M4：特征提取与识别匹配实现并验证。
- M5：联调、性能优化、稳定性测试。
- M6：文档归档、论文与答辩演示材料整理。

## 10. M2 实现记录（开发环境与采集链路）

### 10.1 新增文件

- `requirements.txt`：定义基础依赖（OpenCV、NumPy）。
- `config/camera.example.json`：相机运行参数模板。
- `src/capture_pipeline.py`：最小可运行采集管线。
- `scripts/run_capture.ps1`：本地一键启动脚本（建虚拟环境、安装依赖、运行脚本）。

### 10.2 采集链路实现说明

- 启动后读取 JSON 配置并初始化 `cv2.VideoCapture`。
- 对采集设备设置目标分辨率和帧率。
- 主循环中持续读取帧并计算平均 FPS，实时叠加到预览画面。
- 可选将预览帧写入视频文件，便于后续调参与排查。
- 当用户按 `q` 时释放资源并输出运行统计。

### 10.3 异常与可观测性

- 摄像头打开失败时抛出明确异常（`Cannot open camera index`）。
- 单帧读取失败时记录警告并重试，避免直接崩溃。
- 每 3 秒输出一次运行统计日志（帧数与平均 FPS）。

### 10.4 验证记录

- 已完成语法检查：`python -m py_compile src/capture_pipeline.py`。
- 由于当前环境未接入树莓派摄像头，设备级联调留在M2下个子任务执行。

### 10.5 ADR 补充

#### ADR-003：M2阶段先打通采集链路后叠加算法模块

- 原因：先验证IO链路与实时性基线，降低后续检测/识别问题定位复杂度。
- 备选：直接接入检测模型并联调。
- 取舍：分阶段实现可提升可观测性与开发稳定性，代价是短期内功能不完整。

#### ADR-004：依赖版本策略从固定旧版改为兼容区间

- 原因：`numpy==1.26.4` 在部分新版本 Python 环境缺少 wheel，触发源码构建并依赖本地C/C++编译器。
- 备选：安装 Visual Studio Build Tools 后继续使用固定旧版。
- 取舍：当前阶段优先提升跨环境可安装性，采用 `numpy>=2.1` 规避编译器依赖；后续在树莓派环境再做版本收敛与冻结。

## 11. M2 问题修复记录（依赖安装失败）

- 问题现象：执行 `scripts/run_capture.ps1` 时 `numpy==1.26.4` 安装失败，最终导致 `ModuleNotFoundError: No module named 'cv2'`。
- 根因分析：pip 未命中匹配 wheel，回退源码构建；开发机缺少 `cl/gcc/clang` 编译器链导致构建失败。
- 修复动作：将 `requirements.txt` 中 NumPy 版本约束从 `==1.26.4` 调整为 `>=2.1`。
- 预期效果：在常见开发机（Windows）+ 新版 Python 环境中优先安装 wheel，减少构建失败概率。
- 验证结果：重建 `.venv` 后成功安装 `numpy-2.4.4` 与 `opencv-python-4.10.0.84`。

## 12. M2-02 实机联调记录（采集与FPS基准）

### 12.1 运行数据

- 命令：`powershell -ExecutionPolicy Bypass -File .\scripts\run_capture.ps1`
- 参数：`camera=0`，`resolution=640x480`，`fps=30`
- 日志样本：
  - `[runtime] frames=524, avg_fps=28.99`
  - `Capture stopped. total_frames=891, avg_fps=25.37`

### 12.2 结果分析

- 采集链路可持续输出，未出现卡死或读帧中断。
- 平均FPS接近目标帧率30，已具备后续接入检测模型的基础性能余量。
- 实测数据可作为M3阶段对比基线（接入检测后评估FPS下降幅度）。

### 12.3 启动脚本修复

- 问题：原脚本每次执行都 `python -m venv .venv`，在已激活环境中会触发复制提示错误。
- 修复：`scripts/run_capture.ps1` 改为“仅在 `.venv` 不存在时创建”，并统一通过 `.venv\Scripts\python.exe` 执行安装与运行。
- 效果：脚本可重复执行，行为稳定且更适合后续自动化调用。

## 13. M3-01 实现记录（人脸检测模块接入）

### 13.1 代码改动

- `src/capture_pipeline.py`
  - 新增检测配置字段：`enable_face_detection`、`face_scale_factor`、`face_min_neighbors`、`face_min_size`。
  - 新增 `load_face_detector()`，加载 OpenCV Haar 分类器（`haarcascade_frontalface_default.xml`）。
  - 主循环接入 `detectMultiScale`，绘制人脸框并叠加 `Faces: N`。
  - 运行日志扩展为 `frames + avg_fps + faces`。
- `config/camera.example.json`
  - 新增检测相关配置示例。

### 13.2 设计说明

- 当前采用 Haar 级联用于快速落地与低资源占用，便于在树莓派上先建立可用检测能力。
- 检测参数全部配置化，便于后续在不同光照和摄像头条件下调参。
- 检测模块可开关，便于做“采集基线FPS”与“检测后FPS”的性能对比。

### 13.3 验证状态

- 已完成脚本语法检查：`python -m py_compile src/capture_pipeline.py`。
- 待你下一轮运行脚本后记录“接入检测后的FPS对比数据”并沉淀为M3基线。

## 14. M3-02 检测开关性能对比记录

### 14.1 测试条件

- 分辨率：`640x480`
- 目标帧率：`30`
- 摄像头：`camera=0`
- 对比方式：仅切换 `enable_face_detection`，其余参数保持一致

### 14.2 采样结果

- 检测开启（阶段日志样本）：`avg_fps≈27.75`（运行中采样）
- 检测关闭（最终停止统计）：`Capture stopped. total_frames=1600, avg_fps=28.57`

### 14.3 对比结论

- 关闭检测后较开启检测提升约 `0.82 FPS`（约 `2.9%`）。
- 当前 Haar 检测开销可控，仍可保持接近实时的视频处理能力。
- 后续若接入更复杂检测模型，需复用同样方法重新建立性能基线。

## 15. M3-03 实现记录（人脸裁剪与样本保存）

### 15.1 功能实现

- 在 `src/capture_pipeline.py` 新增样本采集配置：
  - `enable_face_sampling`
  - `sample_save_dir`
  - `sample_user_id`
- 新增 `save_face_sample()`：
  - 根据检测框裁剪人脸区域
  - 自动创建样本目录
  - 按 `userId + timestamp + frameId + faceId` 命名并保存为 `.jpg`
- 主循环新增按键处理：
  - `s`：保存当前帧全部检测人脸
  - `q`：退出

### 15.2 运行提示与异常处理

- 启动时显示采样配置状态和快捷键说明。
- 采样时对以下场景给出明确日志：
  - 采样开关关闭
  - 检测开关关闭
  - 当前帧无人脸

### 15.3 配置文件变更

- `config/camera.example.json` 新增：
  - `enable_face_sampling`
  - `sample_save_dir`
  - `sample_user_id`

### 15.4 验证状态

- 已完成语法检查：`python -m py_compile src/capture_pipeline.py`。
- 待下一轮实测：按 `s` 触发后确认样本文件成功落盘。

## 16. M3-03B 缺陷修复记录（采样按键崩溃）

- 问题现象：按 `s` 触发采样后，程序在 `elif not faces` 处报错并退出。
- 根因：`detectMultiScale` 返回的是 `ndarray`，其布尔判断存在歧义，触发 `ValueError`。
- 修复：将判断条件由 `elif not faces` 改为 `elif face_count == 0`。
- 验证：语法检查通过（`python -m py_compile src/capture_pipeline.py`），逻辑层面消除该类型判断崩溃点。

## 17. M3-04 样本质量优化记录（局部误裁剪）

- 问题现象：个别样本只包含眼睛等局部区域，影响后续特征学习质量。
- 优化策略：
  - 新增最小人脸尺寸过滤：`sample_min_face_size`
  - 新增宽高比过滤：保留近似人脸比例（0.65 ~ 1.55）
  - 新增采样扩边：`sample_padding_ratio`，保存时扩大裁剪区域
  - 新增“仅保存最大人脸”：`sample_only_largest_face`
- 配置更新：
  - `config/camera.example.json` 新增上述4个采样质量参数。
- 当前效果：
  - 已能稳定落盘多张样本，且支持过滤异常小框；后续可按现场光照继续微调阈值。

## 18. M3-04B 样本强过滤优化（眼周误采样）

- 触发场景：在部分姿态/光照下仍出现只采集眼周区域的样本。
- 新增门禁：
  - `sample_min_face_area_ratio`：人脸框面积占整帧最小比例（默认 `0.04`）
  - `sample_require_eye_check`：是否启用眼睛存在性校验（默认 `true`）
  - `sample_min_eye_count`：最小眼睛数（默认 `1`）
- 实现细节：
  - 新增 `load_eye_detector()` 加载 `haarcascade_eye.xml`
  - 在采样过滤阶段对候选人脸执行眼睛检测与面积占比判定
- 预期效果：
  - 对偏小误检框、眼周局部框更敏感，显著降低无效样本落盘概率。

## 19. M4-01 实现记录（基础特征提取与识别）

### 19.1 新增能力

- 在 `src/capture_pipeline.py` 接入轻量特征提取与相似度识别：
  - 人脸裁剪 -> 灰度化 -> `64x64` -> 向量归一化
  - 使用余弦相似度与模板库比对
  - 达到阈值显示 `user_id score`，否则显示 `unknown score`
- 新增模板库加载：`artifacts/face_templates.json`

### 19.2 新增工具脚本

- `src/build_templates.py`
  - 扫描 `artifacts/faces` 样本目录
  - 按文件名前缀（`user_id`）聚合
  - 计算均值模板向量并写入模板库 JSON

### 19.3 配置更新

- `config/camera.example.json` 新增：
  - `enable_recognition`
  - `recognition_threshold`
  - `recognition_db_path`

### 19.4 说明

- 检测阶段出现两个框在当前流程下不构成阻塞：采样已限制为“仅最大人脸+质量过滤”。
- 后续若要进一步减少双框显示，可在检测层增加 NMS 或跟踪器合并策略。

## 20. M4-02 首轮标定记录（模板库+阈值）

### 20.1 执行结果

- 模板库构建命令：`.\.venv\Scripts\python.exe .\src\build_templates.py`
- 输出：`saved 1 identities to artifacts/face_templates.json`
- 运行时日志确认：`[recognition] loaded 1 identities from db`

### 20.2 性能与识别表现

- 本轮运行统计：`Capture stopped. total_frames=2103, avg_fps=27.71`
- 过程峰值：`avg_fps≈29.67`
- 识别显示：画面可稳定显示 `user001 0.95`（高于当前阈值 `0.72`）

### 20.3 阈值建议

- 当前单人场景建议阈值区间：`0.75 ~ 0.85`
- 当前默认值 `0.72` 偏保守，可提高到 `0.80` 以降低误识别风险。

## 21. M4-03 双人样本准备进度（user001+user002）

### 21.1 已完成

- 已按键保存第二身份样本：`user002`
- 目前 `artifacts/faces` 已包含 `user002` 的样本图片

### 21.2 模板库生成现状（当前阻塞）

- 已执行模板构建脚本：`python src/build_templates.py`
- 生成结果：`saved 1 identities to artifacts/face_templates.json`
- 推断原因：当前 `artifacts/faces` 样本目录仅包含 `user001` 样本，缺少 `user002` 样本

### 21.3 下一步

- 需要补采第一身份 `user001`（按键 `s` 保存），使 `artifacts/faces` 同时包含 `user001` 与 `user002`
- 然后重建模板库并进行双人识别与 unknown 误识别率测试

## 22. M4-03 最终阈值定稿（阈值+置信差门限）

### 22.1 离线验证方法（基于采样样本）

- 读取模板库：`artifacts/face_templates.json`（包含 `user001`、`user002`）。
- 对 `artifacts/faces` 下的样本逐一计算识别得分：
  - `best_score`：与真实身份模板的最高相似度
  - `second_best_score`：与非真实身份模板的最高相似度
  - `margin = best_score - second_best_score`
- 采用决策规则：
  - `best_score >= recognition_threshold` 且 `margin >= recognition_margin_threshold` 时输出已知身份
  - 否则输出 `unknown`

### 22.2 推荐参数（本次离线最优）

- `recognition_threshold = 0.96`
- `recognition_margin_threshold = 0.03`

### 22.3 离线验证结果

- 在当前 `user001/user002` 样本集上：
  - 误接受率（incorrect accepted）= `0`
  - 正确接受率（correct accepted）约 `0.793`
  - 接受率（accepted / total）约 `0.793`

### 22.4 配置与落盘更新

- `config/camera.example.json` 已更新为上述推荐参数。
- `src/capture_pipeline.py` 已实现 `best-second` 置信差门限判断逻辑。

## 23. Haar 检测稳定性与 `unknown` 叠字语义（2026-05-07）

### 23.1 现象与原因

- OpenCV Haar 正脸级联对**运动模糊、姿态与尺度变化**敏感，单帧上易出现「有框 / 无框」交替，运行日志中 `faces` 在 0 与 1 间跳动属常见现象。

### 23.2 工程增强（已落地）

- **灰度 CLAHE**（`face_clahe`）：在 `detectMultiScale` 前对灰度图做对比度受限自适应直方图均衡，减轻光照与轻微曝光变化带来的漏检；树莓派上若需省算力可关。
- **检测框滞留**（`face_hold_frames`）：本帧若未检出，在最多 N 帧内**沿用上一帧成功检出的框**用于画框、人数统计与识别叠字，减轻界面与终端统计闪烁。`0` 表示关闭。
- **与采样的关系**：按 `s` 保存样本时**只使用本帧检测器真实输出**；若仅存在滞留框，不保存并提示，避免人已移动仍按旧框裁剪。

### 23.3 画面 `unknown 0.93` 类提示的含义

- 叠字格式为 `unknown` 时，后面的数字为**与模板库中最高分用户的余弦相似度**（与 `user_id` 分支同一套分数）。
- 定稿规则下，需同时满足 `best_score >= recognition_threshold`（如 `0.96`）与 `best_score - second_best >= recognition_margin_threshold`（如 `0.03`）才显示注册 `user_id`；否则为 `unknown`。
- 因此**相似度 0.93 仍可能为 unknown**：未过阈值，或过了阈值但 margin 不足（两人分数接近时）。

### 23.4 配置与入口

- `config/camera.example.json` 已增加 `face_clahe`、`face_hold_frames` 示例键。
- 根目录 `README.md` 配置表与「识别说明」与上述逻辑一致。

## 22. M3-06 样本落盘成功校验实现记录

### 22.1 代码改动

- `src/capture_pipeline.py`
  - `save_face_sample()` 增加 `cv2.imwrite()` 返回值校验。
  - 若裁剪无效/裁剪为空/落盘失败：
    - 输出明确失败日志
    - 返回 `None`
    - 避免“saved 但磁盘无文件”的假象

### 22.2 对当前进度的影响

- 在进行模板库构建与双人识别验证前，需要你在新逻辑下重新确认样本文件确实落盘到 `artifacts/faces` 目录。
