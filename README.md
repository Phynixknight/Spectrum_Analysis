# MCR_ALS 滴定光谱分析面板

基于 Flask + D3 的滴定反应光谱分析工具。  
支持光谱去基线、反应进度提取、关键波段识别、代表性趋势分析，以及“光谱仪参数 + 评估准确率上限”展示。

## 主要功能

- 上传滴定实验 CSV 后自动分析
- 基线校正（Percentile / ALS）
- 反应进度、热力图、PCA 轨迹、标注物质趋势
- 代表性光谱趋势异步精炼（后台任务）
- 后端真实进度轮询（不是前端假进度）
- 光谱仪参数表 + 反应评估准确率上限（保守/乐观）

## 目录结构（统一后）

```text
MCR_ALS/
├── .gitignore
├── README.md
├── src/
│   └── mcr_als_dashboard/
│       ├── __init__.py
│       ├── app.py                         # Flask 后端主实现
│       ├── analyze_titration.py           # 滴定分析主流程
│       ├── als.py                         # ALS 算法实现
│       └── algorithms/                    # 其它算法模块
│           ├── __init__.py
│           ├── algorithm_denoise.py
│           ├── mcr_als.py
│           └── sentence_bert.py
├── web/
│   └── static/
│       └── index.html                     # 前端页面（D3 可视化）
├── datasets/
│   └── raw/
│       └── 滴定实验1027.csv                # 示例数据
├── assets/
│   ├── images/
│   │   ├── figure.png
│   │   └── 光谱分析.png
│   └── models/
│       └── yolo26n.pt
├── legacy/
│   └── xpath.html
├── docs/
│   └── plans/
├── runs*/                                 # 运行输出（已在 .gitignore 忽略）
├── app.py                                 # 兼容入口（python app.py）
├── analyze_titration.py                   # 兼容入口
└── ALS.py                                 # 兼容模块入口
```

## 快速启动

1. 安装依赖（建议 Python 3.10+）
2. 启动服务（兼容入口）

```bash
python app.py
```

或直接使用主实现入口：

```bash
python src/mcr_als_dashboard/app.py
```

3. 浏览器访问：

```text
http://127.0.0.1:5050
```

## 输入数据要求

- 必须包含“光谱列”：列名可转为数值（波数）
- 可选包含：
  - `DTime`（时间列）
  - 名称含“摩尔比”的列（用于标注物质趋势）

## 输出文件说明

分析输出默认写入 `runs/`：

- `analysis_summary.json`：前端主数据源
- `material_trends.csv`：物质趋势明细
- `report.md`：中文分析报告

## 提交说明

本仓库已通过 `.gitignore` 忽略：

- 隐藏目录（如 `.idea/`、`.vscode/`、其他 `.*` 目录）
- 运行输出目录（`runs/`、`runs_*`）
- Python 缓存与临时文件

提交前建议：

```bash
git status
```

确认仅包含源码与文档变更。

## 结构约定

- 新功能代码统一放在 `src/mcr_als_dashboard/`。
- 前端静态资源统一放在 `web/static/`。
- 样例数据放在 `datasets/raw/`。
- 大文件资产放在 `assets/`（如模型、图片）。
- 根目录的 `app.py` / `analyze_titration.py` / `ALS.py` 仅做兼容入口，不再承载核心逻辑。
