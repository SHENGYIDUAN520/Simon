# Simon — 轻量人脸识别采集与演示流水线

基于 OpenCV 的实时预览、Haar 人脸检测、样本采集与模板匹配的闭环程序。论文/部署目标硬件为 **树莓派 5 + CSI 摄像头**；日常开发可在 **Windows + USB 摄像头** 上运行同一套代码。

更完整的需求与架构说明见仓库内文档：

- [docs/requirements.md](docs/requirements.md)
- [docs/development.md](docs/development.md)
- [docs/dev-log.md](docs/dev-log.md)

## 环境要求

- Python 3.10+
- 依赖见 [requirements.txt](requirements.txt)（OpenCV、NumPy；Windows 下建议使用预编译 wheel，避免从源码编译 NumPy）

## 快速开始

### 1. 虚拟环境与依赖

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\pip install -r requirements.txt
# Linux / macOS
# .venv/bin/pip install -r requirements.txt
```

### 2. 配置

复制并编辑 [config/camera.example.json](config/camera.example.json)（或直接在原文件改本地参数）。常用项：

| 字段 | 含义 |
|------|------|
| `camera_index` | 摄像头设备序号（多摄像头时调整） |
| `width` / `height` / `fps` | 请求的分辨率与帧率 |
| `face_clahe` | 检测前对灰度图做 CLAHE，减轻光照/轻微晃动导致的漏检 |
| `face_hold_frames` | 本帧未检出时沿用上一框的最多帧数，减轻 `Faces` 闪烁；`0` 关闭 |
| `enable_face_detection` | 是否做人脸检测与画框 |
| `sample_user_id` | 按 `s` 存图时的用户 ID 前缀 |
| `sample_save_dir` | 样本输出目录，默认 `artifacts/faces` |
| `enable_recognition` | 是否加载模板并在线识别 |
| `recognition_db_path` | 模板库 JSON 路径 |
| `recognition_threshold` | 余弦相似度下限（与离线评估一致） |
| `recognition_margin_threshold` | 第一名与第二名分差下限，用于抑制误识别 |

### 3. 运行采集与预览

**Windows（推荐脚本，会安装依赖并启动）：**

```powershell
.\scripts\run_capture.ps1
```

**直接调用：**

```bash
python src/capture_pipeline.py --config config/camera.example.json
```

- 按 **q** 退出  
- 按 **s** 将当前帧中通过质量策略的人脸保存到 `sample_save_dir`，命名：`{userId}_{timestamp}_f{frame}_i{faceIndex}.jpg`

### 4. 构建模板库

将 `artifacts/faces` 下各用户的样本聚合成每用户一个向量，写入 `artifacts/face_templates.json`：

```bash
python src/build_templates.py --sample-dir artifacts/faces --output artifacts/face_templates.json
```

再运行 `capture_pipeline` 并开启 `enable_recognition`，即可在画面上看到 `userId` 或 `unknown` 与分数。

## 仓库结构（摘）

| 路径 | 说明 |
|------|------|
| `src/capture_pipeline.py` | 主程序：采集、检测、采样、轻量识别 |
| `src/build_templates.py` | 从样本目录生成 `face_templates.json` |
| `config/camera.example.json` | 示例配置 |
| `scripts/run_capture.ps1` | Windows 下创建 venv、安装依赖、启动流水线 |
| `artifacts/` | 运行产生：样本、模板、可选录像等（勿提交大文件时自行忽略） |

## 识别说明（与代码一致）

- 特征为 64×64 灰度图展平后 L2 归一化，与模板的相似度为余弦（点积）。  
- 接受身份需同时满足：`best_score >= recognition_threshold` 且 `best_score - second_score >= recognition_margin_threshold`。

## 常见问题

- **为什么框上有脸，却显示 `unknown 0.93`？**  
  后面的数字是当前与模板库「最像」身份的相似度。若配置里 `recognition_threshold` 为 `0.96`，则 `0.93` 低于阈值，会判为 `unknown`；若分数够高仍为 `unknown`，还可能是与第二名的分差小于 `recognition_margin_threshold`。可多采样本重建模板，或在离线评估允许范围内微调两个门限。
- **按 `s` 有时提示不保存？**  
  保存只认**本帧检测器检出的框**；若仅靠「框滞留」在显示上一帧的框，本帧实际未检出，则不会落盘，避免人移动后裁错图。

## 许可与引用

若本项目用于课程或论文，请在文档中说明硬件与软件版本，并引用你方学校/项目的规范要求。
