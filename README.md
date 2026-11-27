# Vision Hub MVP · 工业视觉质检中枢与产线双工位检测系统

面向 LED 跑马灯 / 家电显示板产线质检场景的 **AI-Native 视觉质检平台 MVP**，包含「视觉质检中枢平台（8088）」与「产线轻量双工位检测端（8089）」，内置免训练自动建模、跨板实时抗倾斜视觉引擎、海康 RTSP/HTTP 网络流接入、7 维实时压测以及基于 **Claude Code SDK + MCP** 的质量分析与三维防漏检算法调优闭环。

## 核心架构

```text
vision-hub-mvp/
├── run_all.py                  # 一键双服务启动器（内置 2s 异常自动拉起守护）
├── core/
│   ├── vision_engine.py        # 免训练自动扣底、暗箱/非全黑抗反光建模、ROI 步进提取
│   ├── realtime_inspector.py   # 实时逐帧检测引擎（6帧稳态锁定、Homography 防畸变、RGB 色相匹配）
│   └── pack_manager.py         # 标准 .zip 算法包打包/热加载与沙箱 custom_plugin.py 执行
├── hub/
│   ├── app.py                  # 视觉质检中枢 FastAPI 服务 (http://localhost:8088)
│   ├── db.py                   # SQLite 存储（料号/视频/算法包/工位/记录/会话/AI提案/工艺记忆）
│   ├── quality_agent.py        # AI-Native 统一 Claude Code Agent（10 项 MCP/看图工具 + 流式时间线）
│   ├── agent_runner.py         # 三维防漏检守护回归引擎 + 多 SDK 适配（Claude / Codex / Gemini / 离线）
│   └── static/index.html       # 5 主干中枢前端（总览 / 料号与算法 / 检测记录 / AI助手 / 引擎配置）
└── edge/
    ├── app.py                  # 产线双工位轻量检测端 (http://localhost:8089，海康流/采集/误判反推)
    └── static/index.html       # 3 页签产线端（实时检测 / 相机与采集 / 本机记录）
```

## AI-Native 核心特性

- **统一 AI 助手（Claude Code 内核默认）**：原生挂载全厂统计、明细检索、不良聚类、参数查询、只读 SQL、**NG 抓拍图多模态视觉辨真假缺陷**、**三维防漏检守护回归提案**与**工厂工艺经验记忆库**。
- **事件驱动主动闭环**：产线 8089 一键「误判反推」后，中枢后台自动运行诊断与三维守护回归，生成带证据的待审修复提案并置顶提醒。
- **三维防漏检守护回归矩阵**：每次候选插件发布前自动并行验证「反推误判消除 + 倾斜/暗光稳健性 + 死灯/IC 串亮防漏检红线」，支持右侧 Artifact 面板人工微调参数复测与一键发布下发工位，发布后自动沉淀工厂工艺记忆。
- **7 维零预载实时压力测试**：算法包预览弹窗支持关键步骤确认、高清灯箱左右翻看，以及标准直通、倾斜 +12.5°、暗光 -14%、死灯、IC 串亮、色偏、灯序错乱 7 项边解码边注入的实时压测。

## 快速启动

```bash
pip install -r requirements.txt
python3 run_all.py
```

启动后访问：
- 视觉质检中枢平台：http://localhost:8088
- 产线轻量检测端：http://localhost:8089

## 用样图训练 MaskFlow 模型

在 GPU 主机启动 [MaskFlow](https://github.com/ZhangEmo28/maskflow#快速开始) 并加载 SAM 3 权重。启动时包含训练服务。

```bash
docker compose --profile training up -d --build
```

在 Hub 的启动环境中配置以下变量，然后启动或重启 Hub。

| 变量 | 用途 |
| --- | --- |
| `MASKFLOW_URL` | Hub 能访问的 MaskFlow 地址，例如 `http://gpu-host:3000` |
| `MASKFLOW_API_TOKEN` | MaskFlow「账户设置 → API Token」签发的令牌 |
| `MASKFLOW_WEB_URL` | 浏览器使用的 MaskFlow 地址，可选，默认使用 `MASKFLOW_URL` |

本机试验实例也可以把这些配置放入忽略目录 `.maskflow-local/hub.json`。环境变量中的服务地址与令牌优先。Apple Silicon 上可以通过原生 PyTorch MPS 运行训练服务，API 和数据库运行在 Docker 中。

本机自动预标需要把 `sam3.pt` 放到 `.maskflow-local/models/sam3.pt`。可以从 [Meta SAM 3 官方页面](https://huggingface.co/facebook/sam3) 申请下载权限，或从 [Cubert 公开镜像](https://huggingface.co/cubert-gmbh/sam3) 获取同一权重。镜像附带原版 SAM 许可。安装前可通过 Hugging Face 的文件元数据核对 SHA-256。

1. 在「料号与算法」或提案面板打开「从样图训练」。选择矩形框或轮廓，填写目标，例如 `白色接插件 = white electrical connector`，上传未标注的照片。每段视频取一张参考帧。也可以带上当前提案的原始素材。
2. Hub 上传样图并触发 SAM 3 批量标注。任务显示「待 SAM 3 权重」时，也可以在任务中同名的 MaskFlow 项目手工标注。复核时确认每张图的目标，图中确实没有目标时可标为背景。
3. Hub 自动用确认的数据做训练检查。任务显示「待补样」时可继续上传独立板件或采集批次的样图。训练、验证、测试使用 70/20/10 划分，MaskFlow 会尝试把近重复照片分在同一集合。
4. 训练检查通过后进入队列。「训练参数」可以设置轮数和图片尺寸。初始权重使用 `yolo11n.pt` 或 `yolo11n-seg.pt`。如果令牌所属账号有基础权重管理权限，Hub 会在需要时启动下载。
5. 任务卡显示训练进度和验证指标。可以下载这次实际训练用的 YOLO 数据集 ZIP、导出的 ONNX 和完整训练包。
