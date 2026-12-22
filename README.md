# LMAlocation 论文复现包

## 1. 项目介绍

本复现包对应论文《面向最小触发单元解释的需求歧义分析方法》。LMAlocation是一种面向最小触发单元的需求歧义定位方法。在给定英文需求和歧义类型后，方法通过类型感知模式匹配和对应专家生成初始触发片段及候选解释，再结合专业语言证据和候选解释，通过充分性判断、合法子集搜索、受约束的范围扩充及不可缩小性验证确定最终触发片段。

包内提供方法实现、数据划分、正式预测、评价和统计代码，以及交互式 Web Demo。

**Demo 是展示 LMAlocation 核心方法和分析结果的研究原型，用于功能演示和方法体验，不作为面向生产的需求分析工具。** 论文正式实验结果由独立实验程序生成和评价。

## 2. 目录结构

```text
LMAlocation-Reproduction/
├── data/
│   ├── Train540/                         # 训练数据
│   ├── Dev77/                            # 开发与模型选择数据
│   └── Test154/                          # 测试数据
├── demo/
│   ├── app.py、config.yaml、start.ps1    # Web 服务、配置与启动辅助脚本
│   ├── static/                           # 网页及静态资源
│   └── archived_examples.json、end_to_end_examples.json
├── evaluation/
│   ├── localization.py                   # 统一定位评价入口
│   └── metrics/                          # 指标实现
├── experiments/
│   ├── RQ1/
│   │   ├── overall_comparison/           # 整体定位性能对比实验
│   │   ├── statistical_significance/     # 统计显著性检验
│   │   ├── ambiguity_type/               # 分歧义类型定位实验
│   │   ├── trigger_structure/            # 分触发结构（单片段、多片段）实验
│   │   └── end_to_end/                   # 检测到定位端到端实验
│   ├── RQ2/
│   │   ├── mechanism_ablation/           # 核心机制消融
│   │   └── unified_pipeline/             # 统一 LLM 对照
│   ├── RQ3/
│   │   ├── parameter_sensitivity/        # 评价参数敏感性
│   │   └── training_size/                # 训练规模敏感性
│   ├── RQ4/human_assistance/             # 人工辅助实验
│   ├── paper_table_figure_mapping.csv    # 论文表图索引
│   └── reproduction_metadata.json        # 版本、配置、命令与数据来源
├── mechanisms/m123_v4/                   # 最小触发单元验证机制实现
├── pipeline/                             # 完整定位流程实现
├── PycharmProjects/
│   ├── pythonProject-repair/             # 六类定位专家
│   └── agentscope/                       # 包内 AgentScope 安装包
├── shared/                               # Inspector、语言证据提取和公共验证组件
├── .env.example                          # 环境变量示例
├── environment.yml                       # 同一环境的 Conda 配置
├── requirements.txt                      # 根目录统一 Python 依赖
├── recompute.py                          # 论文结果离线复算入口
├── rq_replay.py                          # 实验数据加载与评价辅助模块
└── README.md
```

## 3. 环境配置

在 Windows 的独立 Python **3.11.18** 环境中验证包内依赖和 Demo。以下命令从复现包根目录执行。Conda 用来创建同版本环境，`requirements.txt` 为 Python 依赖入口。

```powershell
conda create --name lmalocation-reproduction --channel conda-forge python=3.11.18 pip -y
conda activate lmalocation-reproduction
python --version
python -m pip install -r requirements.txt
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

`requirements.txt` 会从包内 wheel 安装 **AgentScope 0.1.2.dev0**，无需另行构建。该 wheel 来自 [AgentScope 固定源码版本](https://github.com/modelscope/agentscope/tree/abf57100790c9a66d3d34385d7463ea3b87d7282)。

下载 NLTK 词法与分词资源及 benepar 英文成分句法模型。`LMA_NLTK_DATA` 应指向包含 `models/benepar_en3/` 的 NLTK 资源根目录。Windows 下若 benepar 加载遇到路径编码问题，将当前会话的 `TEMP` 和 `TMP` 指向已有、可写且路径只含 ASCII 字符的目录，再启动 Python。

```powershell
New-Item -ItemType Directory -Force .\resources\nltk_data | Out-Null
$env:LMA_NLTK_DATA = (Resolve-Path .\resources\nltk_data).Path
$env:NLTK_DATA = $env:LMA_NLTK_DATA
python -m nltk.downloader -d "$env:LMA_NLTK_DATA" wordnet omw-1.4 punkt punkt_tab averaged_perceptron_tagger_eng
python -c "import os, benepar; benepar.download('benepar_en3', download_dir=os.environ['LMA_NLTK_DATA'], raise_on_error=True)"
```

语言错误专家的 LanguageTool 检查使用 **Java 17** 和 **LanguageTool 6.4**。将 Windows 对应架构的 Java 17 JDK 或 JRE 解压到 `resources/runtime/java/`，确保其下有 `bin/java.exe`。将 LanguageTool 6.4 ZIP 解压到 `resources/runtime/languagetool/`，确保 `LanguageTool-6.4/languagetool-commandline.jar` 存在。可从 [Eclipse Temurin 17](https://github.com/adoptium/temurin17-binaries/releases/tag/jdk-17.0.21.1%2B2) 和 [LanguageTool 6.4](https://languagetool.org/download/LanguageTool-6.4.zip) 获取。只浏览案例或复算封存预测时，无需运行 LanguageTool。

```powershell
$java = Get-ChildItem .\resources\runtime\java -Filter java.exe -File -Recurse | Select-Object -First 1
if (-not $java) { throw '请先解压 Java 17' }
$env:Path = "$($java.DirectoryName);$env:Path"
$env:LTP_JAR_DIR_PATH = (Resolve-Path .\resources\runtime\languagetool\LanguageTool-6.4).Path

java -version
Test-Path "$env:LTP_JAR_DIR_PATH\languagetool-commandline.jar"
python -m pip check
python -B -c "import importlib.metadata as m; print(m.version('agentscope'))"
python -B -c "from pipeline.preprocessing import preprocess; result,_=preprocess('The display shall show a warning.'); print(result['steps']); assert all(v=='ok' for v in result['steps'].values())"
python -B -m pipeline.cli --help
```

## 4. API Key 配置

实时定位使用 DeepSeek API。Demo、六类专家、候选片段的在线联合评审和需要模型 API 的在线实验统一读取 `LMA_API_KEY`。实时 Demo 使用 `deepseek-flash`，各实验使用其配置中记录的模型和参数。密钥可在 [DeepSeek 开放平台](https://platform.deepseek.com/api_keys) 创建。

在当前 PowerShell 会话中输入密钥。需要跨会话使用时，再执行下面的用户级保存命令。

```powershell
$secret = Read-Host 'DeepSeek API Key' -AsSecureString
$env:LMA_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
Remove-Variable secret
```

```powershell
if ([string]::IsNullOrWhiteSpace($env:LMA_API_KEY)) { throw '请先在当前会话配置 LMA_API_KEY' }
[Environment]::SetEnvironmentVariable('LMA_API_KEY', $env:LMA_API_KEY, 'User')
```

仅检查是否已配置。若在已有窗口中运行，可按以下方式读取用户级配置。

```powershell
if (-not $env:LMA_API_KEY) {
    $env:LMA_API_KEY = [Environment]::GetEnvironmentVariable('LMA_API_KEY', 'User')
}
if ([string]::IsNullOrWhiteSpace($env:LMA_API_KEY)) {
    Write-Output 'LMA_API_KEY 未配置'
} else {
    Write-Output 'LMA_API_KEY 已配置'
}
```

`.env.example` 仅列出变量用途，程序不会自动加载 `.env`。密钥由后端读取。归档展示及离线复算无需密钥。实时定位和在线模型实验需要有效密钥。

## 5. Demo 启动及使用

从复现包根目录执行。下列资源路径与第 3 节的布局一致。

```powershell
conda activate lmalocation-reproduction
$env:LMA_NLTK_DATA = (Resolve-Path .\resources\nltk_data).Path
$env:NLTK_DATA = $env:LMA_NLTK_DATA
$java = Get-ChildItem .\resources\runtime\java -Filter java.exe -File -Recurse | Select-Object -First 1
if (-not $java) { throw '请先解压 Java 17' }
$env:Path = "$($java.DirectoryName);$env:Path"
$env:LTP_JAR_DIR_PATH = (Resolve-Path .\resources\runtime\languagetool\LanguageTool-6.4).Path
$env:LMA_DEMO_ENABLE_LIVE = '1'
python -B demo/app.py
```

打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)，可浏览六类指定类型归档案例及两条端到端归档案例。端到端模式展示封存的检测、类型和定位结果。实时模式适用于指定类型定位，在输入英文需求、选择类型并点击分析后运行 LMAlocation 定位流程。网页按原文字符坐标高亮最终片段，分别显示实际返回的候选解释、成因和澄清建议。

在启动窗口按 `Ctrl+C` 关闭服务。

**Demo 界面展示**

下图展示了 LMAlocation 对英文需求的歧义定位及结构化分析结果，包括触发片段高亮、歧义成因、候选解释和澄清建议。

![LMAlocation Demo 界面](demo/demo_screenshot.png)

## 6. 正式实验复现

激活第 3 节的环境后，从复现包根目录运行。每次使用新的输出目录，便于保留此前结果。`recompute.py` 使用包内预测和参考标注复算指标，`rq_replay.py` 提供数据加载与评价辅助。

```powershell
$out = Join-Path ([System.IO.Path]::GetTempPath()) ("lmalocation-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force $out | Out-Null
```

### RQ1 定位性能评价

`experiments/RQ1/` 包含六种方法的正式预测、配对比较及端到端实验结果。表19比较六类歧义的 **Exact Span F1**，表20另列 LMAlocation 各类别的 Hit-F1 等指标。端到端复算使用正式检测输出和定位预测，分别评价进入定位的 136 条需求与全部 154 条需求。

```powershell
python -B recompute.py table17 --output "$out/table17.json"
python -B recompute.py paired --output "$out/table18.json"
python -B recompute.py groups --output "$out/tables19-21.json"
python -B recompute.py end-to-end-paper --output "$out/tables22-24.json"
python -B experiments/RQ1/overall_comparison/rule_only/run.py --output "$out/rule-only.json"
python -B experiments/RQ1/overall_comparison/llm_only/run.py --run run2 --output "$out/llm-only-preflight.json"
```

`paired` 使用包内配对抽样序列重新计算表18的置信区间、随机化检验和 Holm 校正。Rule-only 命令重新生成定位预测，LLM-only 命令默认只检查输入与请求配置。

在线重跑需配置 `LMA_API_KEY` 和第 3 节的语言资源。本轮核对了在线入口和参数，未执行在线实验。LLM-only 可在对应命令上添加 `--live` 和新的输出路径。完整方法的单条运行示例如下，批量运行可用 `--input` 提供含 `sample_id`、`requirement`、`ambiguity_type` 的 CSV 或 JSON 数组。

```powershell
python -B -m pipeline.cli --text "The chicken is ready to eat." --category syntactic --live --v4-joint2-live --out "$out/v4-example"
```

监督基线重新训练需要 `weights/` 下的 `bert`、`roberta` 和 `spanbert` 正式权重及分词器。以下命令仅核对了入口和条件，未执行训练。

```powershell
$weights = (Resolve-Path .\weights).Path
python -B experiments/RQ1/overall_comparison/training/train.py --weights "$weights" --output "$out/training"
```

### RQ2 核心组成机制消融与统一推理流程对照

```powershell
python -B recompute.py table25 --output "$out/table25.json"
python -B recompute.py unified --output "$out/table26.json"
python -B experiments/RQ2/mechanism_ablation/implementation/run.py A1 --round 1 --output "$out/A1-preflight"
python -B experiments/RQ2/unified_pipeline/run.py --output "$out/unified-preflight"
```

消融入口也接受 `A2`、`A3`。两项运行入口默认进行离线检查，在线执行须添加 `--live`、提供 `LMA_API_KEY` 并使用新的输出目录。本轮未执行在线实验。

### RQ3 方法稳健性评价

`experiments/RQ3/parameter_sensitivity/` 复用正式预测计算 15 组评价参数并生成图4–5。`experiments/RQ3/training_size/` 支持表27复算、图6绘制及正式训练子集恢复。`scale` 复算逐轮定位指标，论文正文的训练规模配对比较保存在 `scale_paired_statistics.csv`。

```powershell
python -B recompute.py rq3 --output "$out/rq3-grid-audit.json"
python -B recompute.py scale --output "$out/table27.json"
python -B experiments/RQ3/parameter_sensitivity/recompute_grid.py --output "$out/grid.csv"
python -B experiments/RQ3/parameter_sensitivity/plot_grid.py --input "$out/grid.csv" --output "$out/plots"
python -B experiments/RQ3/training_size/plot_scale_sensitivity.py --output "$out/plots"
python -B experiments/RQ3/training_size/run.py --output "$out/cohorts"
```

图4固定 `δ=0.5`，图5固定 `η=0.6`。图6入口用表27汇总绘制三次训练的均值和样本标准差。重新训练需为子集入口添加 `--train --weights "$weights"` 和新的输出目录，可用 `--size` 选择 135、270、405 或 540 条训练需求。本轮验证了子集恢复，未执行训练。

### RQ4 人工辅助实验

`experiments/RQ4/human_assistance/` 使用正式参与者工作簿和参考标注复算表28–29，包括 240 个前后配对的客观指标、960 项主观评分、置信区间及 Holm 校正结果。

```powershell
python -B experiments/RQ4/human_assistance/statistical_analysis.py --output "$out/tables28-29.json"
```

入口默认读取目录内的 `participant_responses.xlsx`，也可通过 `--workbook` 指定获授权的工作簿。仅有封存汇总时可以核对论文结果，独立复算需要作答数据。

## 7. 数据集及评价说明

| 划分 | 需求数 | 用途 |
| --- | ---: | --- |
| `data/Train540/train.csv` | 540 | 模型训练 |
| `data/Dev77/dev.csv` | 77 | 开发和模型选择 |
| `data/Test154/test.csv` | 154 | 正式定位评价，含 212 个参考片段 |

六类歧义为词汇、句法、语义、语用、语法和语言错误歧义，代码依次使用 `lexical`、`syntactic`、`semantic`、`pragmatic`、`syntax` 和 `language_error`。参考坐标采用零基半开区间，多片段分别记录坐标。

定位评价默认 `η=0.6`、`δ=0.5`。Rule-only 报告单次确定性结果。监督基线使用 42、123、2026 三个种子，重复推理实验使用三轮预测。各轮独立评价后按论文表格汇总算术均值和样本标准差。

## 8. 复现注意事项

- 在线模型输出随运行和服务变化。完整方法首轮使用归档语言证据和候选计划，第二、三轮在运行时生成语言证据。去除最小触发单元验证组首轮复用了部分专家回包，LLM-only 各轮参数见 `run_profiles.json`。
- 大型语言资源和监督基线权重需另行获取。本包保留端到端实验的正式检测结果，供离线评价使用。
- 对外分发须确认参与者数据许可，并遵守数据集、模型及语言资源的使用条款。
