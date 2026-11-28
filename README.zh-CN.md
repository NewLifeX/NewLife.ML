# NewLife.ML - .NET 机器学习库

![GitHub top language](https://img.shields.io/github/languages/top/newlifex/NewLife.ML?logo=github)
![GitHub License](https://img.shields.io/github/license/NewLifeX/NewLife.ML?logo=github)
![NuGet Downloads](https://img.shields.io/nuget/dt/NewLife.ML?logo=nuget)
![NuGet](https://img.shields.io/nuget/v/NewLife.ML?logo=nuget)
![NuGet prerelease](https://img.shields.io/nuget/vpre/NewLife.ML?label=dev%20nuget&logo=nuget)
[![test](https://github.com/NewLifeX/NewLife.ML/actions/workflows/test.yml/badge.svg?branch=master)](https://github.com/NewLifeX/NewLife.ML/actions/workflows/test.yml)
[![locales](https://img.shields.io/badge/locales-11-2ea44f?logo=dotnet)](readme-languages.json)
![platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-blue)
[![contributors](https://img.shields.io/github/contributors/NewLifeX/NewLife.ML?logo=github)](https://github.com/NewLifeX/NewLife.ML/graphs/contributors)

<!-- lang:start -->
🌐 [English](README.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [日本語](README.ja.md) | [Français](README.fr.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [한국어](README.ko.md) | [العربية](README.ar.md)
<!-- lang:end -->

.NET 机器学习库：把数据库表与流水数据变成可部署的分类、回归、多标签、排序、聚类、异常检测、时序预测与生存分析模型，并通过 ONNX 复用外部训练成果，业务代码只写四步。

源码：https://github.com/NewLifeX/NewLife.ML  
NuGet：`NewLife.ML` · `NewLife.ML.LightGbm` · `NewLife.ML.Onnx`

> ℹ️ 本中文版与 [English README](README.md) 同批维护；若两者内容不一致，以英文版为对外口径。

- [快速开始](#快速开始)
- [主要功能](#主要功能)
- [生态版图](#生态版图)
- [文档与示例](#文档与示例)

## 快速开始

```bash
dotnet add package NewLife.ML.LightGbm
```

```csharp
using NewLife.ML;
using NewLife.ML.LightGbm;

// 1. 任意一张表转成特征容器：每个特征一列，标签一列
var frame = new MlFrame();
frame.AddColumn("Amount", amounts)
     .AddColumn("Visits", visits)
     .AddColumn("Churn", churn);

// 2. 训练一次，指标直接从返回的元信息里取
var trainer = new LightGbmTrainer();
var info = trainer.Train(frame, "Churn", new MlTrainerOptions
{
    Task = MlTask.BinaryClassification,
    ValidationRatio = 0.2,
});
var accuracy = info.Metrics["Accuracy"];
Console.WriteLine($"Features={String.Join(",", info.FeatureNames)} Accuracy={accuracy:F3}");

// 3. 给新数据打分，然后把模型存成一个文件
var sample = new MlFrame().AddColumn("Amount", [128.5]).AddColumn("Visits", [7]);
var prediction = trainer.Predict(sample);
Console.WriteLine($"Churn={prediction.Label} P={prediction.GetScore(1):F3}");

trainer.Model.Save("churn.model");

// 4. 换一个进程加载模型，继续预测
var model = new LightGbmModel();
model.Load("churn.model");
var predictions = new LightGbmPredictor(model).PredictBatch(sample);
```

## 为什么选择 NewLife.ML

- **九类任务一套契约**：二分类、多分类、多标签、回归、排序、聚类、异常检测、时序预测与生存分析共用同一套特征容器、训练契约、模型容器与预测入口。
- **四步出模型**：建表、训练、评分、保存，业务代码里不出现 Schema、Estimator、Tensor。
- **元信息随模型走**：特征名、标签名、版本和指标都写进模型文件，换进程加载即可读懂模型。
- **算法藏在契约后面**：`IMlTrainer` 与 `IMlPredictor` 让 LightGBM 远离业务代码，换引擎不改调用方。
- **核心零依赖**：`NewLife.ML` 只依赖 NewLife.Core，从 .NET Framework 4.6.1 到 .NET 11 都能跑；原生库只出现在适配包里。
- **结构化优先，其余走 ONNX**：表格与流水在进程内训练；文本、图像、音频与深度模型通过 ONNX 适配包复用。

## 主要功能

<details>
<summary><b>数据</b>（4 项）</summary>

| 能力 | 价值 |
| ---- | ---- |
| 列式特征容器 | `MlFrame` 每列一个 `Double[]`，与从数据库、Excel 读出来的表格一致 |
| 列校验 | 空列名、重名、长度不一致立即报错，不会悄悄错位 |
| 列访问 | `GetColumn`、`TryGetColumn`、`GetColumnIndex`、`GetRow`、`ToArray` |
| 标签即普通列 | 标签不特殊处理，训练时按列名指定 |

</details>

<details>
<summary><b>训练</b>（6 项）</summary>

| 能力 | 价值 |
| ---- | ---- |
| 单一训练契约 | `IMlTrainer.Train(frame, labelColumn, options)` 返回元信息，不是不透明的对象 |
| 二分类 | LightGBM 梯度提升树，输出校准后的正类概率 |
| 多分类 | 输出各类别概率向量，类别名由调用方给出 |
| 回归 | 与分类同一套调用方式，预测连续值 |
| 可复现切分 | 验证集按种子切分；比例设 0 时用训练集自评 |
| 标签校验 | 二分类标签必须 0/1，多分类标签必须 0 起始且不越界 |

</details>

<details>
<summary><b>评估</b>（4 项）</summary>

| 能力 | 价值 |
| ---- | ---- |
| 分类指标 | 准确率、精确率、召回率、F1 与完整混淆矩阵 |
| 二分类 AUC | 基于秩统计的 ROC 面积，支持同分样本 |
| 回归指标 | MAE、MSE、RMSE、R² |
| 指标入元信息 | 结果写进 `MlModelInfo.Metrics`，键名稳定可直接出报表 |

</details>

<details>
<summary><b>模型</b>（4 项）</summary>

| 能力 | 价值 |
| ---- | ---- |
| 单文件模型 | 魔数 + 元信息 JSON + 模型数据，复制文件即可部署 |
| 流与文件双入口 | `Save(Stream)`、`Load(Stream)` 以及路径重载 |
| 自描述元信息 | 名称、任务、版本、特征名、标签名、创建时间与指标 |
| 加载一致 | 保存再加载后预测结果与内存模型一致 |

</details>

<details>
<summary><b>预测</b>（4 项）</summary>

| 能力 | 价值 |
| ---- | ---- |
| 单条评分 | `Predict` 取容器第一行 |
| 批量评分 | `PredictBatch` 输出顺序与输入顺序一致 |
| 结构化结果 | `MlPrediction` 同时给类别得分、预测类别与回归数值 |
| 特征校验 | 预测前按模型元信息校验特征列，缺列立即失败 |

</details>

<details>
<summary><b>适配器</b>（6 项）</summary>

| 能力 | 价值 |
| ---- | ---- |
| LightGBM 包 | `NewLife.ML.LightGbm` 提供分类、回归、多标签与排序的梯度提升树训练 |
| ONNX 推理 | `NewLife.ML.Onnx` 复用外部训练的文本、图像、音频与深度模型 |
| 实体映射 | 核心 `MlEntityMapper` 把实体/POCO 列表转 `MlFrame`，预测结果写回实体 |
| 干净的公共 API | 公共签名里不出现任何 Microsoft.ML 或 ONNX 类型 |
| 运行时数据视图 | `MlFrame` 按任务转成 Boolean、Key 或 Single 标签的数据视图 |
| 原生隔离 | LightGBM 与 ONNX 原生库只由各自适配包引入 |

</details>

<details>
<summary><b>能力清单</b>（已全部交付）</summary>

| 能力 | 价值 |
| ---- | ---- |
| 多标签分类 | OvR 二分类器组合，每标签独立阈值与微/宏指标 |
| 排序 | Pointwise 排序训练，分组切分与 NDCG@K、MAP |
| 聚类与降维 | KMeans、DBSCAN（噪声标记）、PCA（解释方差比） |
| 异常检测 | 孤立森林、3σ/IQR、突增突降与漂移，PR-AUC 评估 |
| 时序预测 | 按时间切分、ARIMA(p,d,0)、指数平滑、滞后特征与预测区间 |
| 特征工程 | 缺失值、编码、缩放、分箱、WOE/IV，随模型保存并自动重放 |
| 可解释 | 置换重要性、部分依赖、遮挡法单样本贡献 |
| 生存分析 | Cox PH 处理删失样本，C-index 与 KM 曲线 |
| ONNX 推理 | 复用文本、图像、音频与深度模型，不在 .NET 内训练 |
| 实体映射 | 实体/POCO 列表转 `MlFrame` 并回写预测 |
| 数据接入与体检 | DataTable、IDataReader、CSV 导入，类型推断与自动编码，以及缺失/异常/重复/泄漏的数据体检 |
| 训练可信度 | 随机/分层/分组/时间切分、样本与类别权重、早停、基线对比、进度与取消、指纹核对、网格/随机搜索 |
| 评估与决策 | 概率校准、阈值选择、ROC/PR/Lift/校准曲线、带置信区间的分群评估、KS/Gini/Lift 与回归区间 |
| 监控与治理 | 特征与预测漂移（PSI/KS/Wasserstein）、衰减趋势、模型卡、模型对比、版本索引/对比/回滚与 SHA256 文件校验 |
| 时序与交付 | 面板预测、STL 分解、变化点、ARIMA 自动定阶、残差区间、反事实建议、评分卡导出与 LambdaRank |

</details>

## 生态版图

NewLife 生态按依赖分层，各项目独立版本、独立发版。下面的版图在所有 NewLife 仓库中逐字一致；每个项目链接到代码仓库与主 NuGet 包。

| 项目 | 一句话定位 | 下载量 |
| --- | --- | --- |
| **基础底座** | | |
| [NewLife.Core](https://github.com/NewLifeX/X) | 日志、配置、缓存、网络、序列化、定时调度与 APM 追踪。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Core?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Core) |
| [NewLife.XCode](https://github.com/NewLifeX/NewLife.XCode) | 数据中间件：单表百亿级、自动分表、读写分离，支持 10 多种数据库。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCode?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCode) |
| [NewLife.Net](https://github.com/NewLifeX/NewLife.Net) | 高性能网络库：单机 177 万 pps、14.5 Gbps（TCP 1KB，2026-10 实测），400 万 Tcp 长连接。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Net?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Net) |
| [NewLife.Remoting](https://github.com/NewLifeX/NewLife.Remoting) | 协议通信与 RPC 框架，面向 CS 应用与物联网设备。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Remoting?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Remoting) |
| [NewLife.Agent](https://github.com/NewLifeX/NewLife.Agent) | 把 .NET 应用安装为操作系统守护进程：Windows 服务与 Linux systemd。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Agent?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Agent) |
| [NewLife.Templates](https://github.com/NewLifeX/NewLife.Zero) | `dotnet new` 项目模板：控制台、Web、WebApi、服务、数据与物联网。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Templates?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Templates) |
| **数据存储与消息** | | |
| [NewLife.Redis](https://github.com/NewLifeX/NewLife.Redis) | Redis 客户端：微秒级延迟、百万级吞吐，内置消息队列。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Redis?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Redis) |
| [NewLife.RocketMQ](https://github.com/NewLifeX/NewLife.RocketMQ) | 纯托管 RocketMQ 客户端，支持 Apache RocketMQ 与阿里云消息队列。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.RocketMQ?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.RocketMQ) |
| [NewLife.MQTT](https://github.com/NewLifeX/NewLife.MQTT) | MQTT 客户端与服务端，客户端支持阿里云物联网。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MQTT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MQTT) |
| [NewLife.NovaDb](https://github.com/NewLifeX/NewLife.NovaDb) | C# 混合数据库：嵌入/网络双模，关系型、时序、消息队列与 KV 于一体。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.NovaDb?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.NovaDb) |
| [NewLife.MySql](https://github.com/NewLifeX/NewLife.MySql) | MySql 驱动与数据访问辅助层，基于 NewLife 数据栈实现。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MySql?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MySql) |
| [NewLife.TDengine](https://github.com/NewLifeX/NewLife.TDengine) | 纯托管 TDengine ADO.NET 驱动：REST、WebSocket 与原生 RPC 三种连接方式，零本机依赖。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.TDengine?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.TDengine) |
| [NewLife.Presto](https://github.com/NewLifeX/NewLife.Presto) | 纯 C# Presto/Trino ADO.NET 驱动，零第三方依赖，支持 XCode ORM 集成。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Presto?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Presto) |
| **Web 与分布式** | | |
| [NewLife.Cube](https://github.com/NewLifeX/NewLife.Cube) | 魔方快速开发平台：用户权限、SSO、OAuth 服务端与 CRUD 脚手架。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube) |
| [NewLife.Cube.React](https://github.com/NewLifeX/NewLife.Cube.React) | 魔方前后端分离示例：WebAPI 后端 + Swagger + React/Vue/Blazor 前端。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube.React?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube.React) |
| [Stardust](https://github.com/NewLifeX/Stardust) | 星尘分布式服务平台：节点管理、APM、配置中心、注册中心与发布中心。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Stardust?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Stardust) |
| [AntJob](https://github.com/NewLifeX/AntJob) | 蚂蚁调度：分布式任务与实时数据平台，支持分片、重试与回溯补算。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AntJob?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AntJob) |
| **AI 与视觉** | | |
| [NewLife.AI](https://github.com/NewLifeX/NewLife.AI) | 统一接入 46 家大模型服务商，附带开箱即用的 ChatAI Web 对话应用。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AI?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AI) |
| [NewLife.Imaging](https://github.com/NewLifeX/NewLife.Imaging) | 纯托管图像基础库：像素模型、编解码契约、绘制与元数据，零原生依赖。 | — |
| [NewLife.Vision](https://github.com/NewLifeX/NewLife.Vision) | 视觉算法库：OCR、条码、目标检测与人脸识别，构建在 NewLife.Imaging 之上。 | — |
| [NewLife.ML](https://github.com/NewLifeX/NewLife.ML) | 面向 .NET 的表格机器学习：把数据库表与 Excel 变成可部署的预测与分类模型。 | — |
| **工业与物联网** | | |
| [NewLife.IoT](https://github.com/NewLifeX/NewLife.IoT) | IoT 标准库，定义物联网通信协议契约与设备抽象。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IoT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IoT) |
| [NewLife.Modbus](https://github.com/NewLifeX/NewLife.Modbus) | Modbus TCP/RTU/ASCII，基于 NewLife.IoT 实现。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Modbus?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Modbus) |
| [NewLife.Siemens](https://github.com/NewLifeX/NewLife.Siemens) | 西门子 PLC 协议，基于 NewLife.IoT 实现。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Siemens?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Siemens) |
| [NewLife.Omron](https://github.com/NewLifeX/NewLife.Omron) | 欧姆龙 PLC 协议，基于 NewLife.IoT 实现。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Omron?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Omron) |
| [NewLife.Melsec](https://github.com/NewLifeX/NewLife.Melsec) | 三菱 Melsec PLC 协议，基于 NewLife.IoT 实现。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Melsec?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Melsec) |
| [NewLife.Schneider](https://github.com/NewLifeX/NewLife.Schneider) | 施耐德 PLC 通信驱动，基于 Modbus TCP。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Schneider?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Schneider) |
| [NewLife.OPC](https://github.com/NewLifeX/NewLife.OPC) | OPC 客户端，用于工业数据采集。 | — |
| [NewLife.BACnet](https://github.com/NewLifeX/NewLife.BACnet) | BACnet 楼宇自控协议栈。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.BACnet?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.BACnet) |
| [NewLife.LoRa](https://github.com/NewLifeX/NewLife.LoRa) | 超低功耗物联网远程通信协议 LoRaWAN。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.LoRa?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.LoRa) |
| [ZeroIoT](https://github.com/NewLifeX/ZeroIoT) | 开源轻量级 IoT 平台，含网关与设备管理。 | — |
| **车联网** | | |
| [NewLife.JT808](https://github.com/NewLifeX/NewLife.JT808) | JT/T 808 车辆定位协议：70+ 消息体，覆盖 2011/2013/2019 三个版本。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT808?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT808) |
| [NewLife.JT809](https://github.com/NewLifeX/NewLife.JT809) | JT/T 809 部标平台互联协议，面向运输管理部门。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT809?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT809) |
| [NewLife.JT1078](https://github.com/NewLifeX/NewLife.JT1078) | JT/T 1078 车载视频：RTP 解析、FLV/fMP4 转封装与直播推送。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT1078?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT1078) |
| **领域组件** | | |
| [NewLife.Office](https://github.com/NewLifeX/NewLife.Office) | 一个包覆盖 Excel、Word、PPT、PDF 等 15+ 文档格式。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Office?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Office) |
| [NewLife.Audio](https://github.com/NewLifeX/NewLife.Audio) | 跨平台音频：编解码、设备 IO、DSP、容器与流式处理。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Audio?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Audio) |
| [NewLife.Video](https://github.com/NewLifeX/NewLife.Video) | 视频编解码、封装格式、帧处理与流媒体。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Video?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Video) |
| [NewLife.Map](https://github.com/NewLifeX/NewLife.Map) | 百度/高德/腾讯/天地图统一接口，支持地理编码与坐标转换。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Map?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Map) |
| [NewLife.IP](https://github.com/NewLifeX/NewLife.IP) | IPv4 归属地：离线内存映射库 + 在线 API 双源。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IP?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IP) |
| [NewLife.Holiday](https://github.com/NewLifeX/NewLife.Holiday) | 中国假期识别库：内置每年假期与调休数据，支持农历节日，完全离线。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Holiday?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Holiday) |
| **工具与产品** | | |
| [CrazyCoder](https://github.com/NewLifeX/XCoder) | 码神工具：网络、串口、加解密、正则、Modbus 与 MQTT。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCoder?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCoder) |
| [NewLife.UnitTest](https://github.com/NewLifeX/NewLife.UnitTest) | 单元测试扩展库：测试基类、数据驱动与依赖注入辅助。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.UnitTest?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.UnitTest) |
| [GitCandy](https://github.com/NewLifeX/GitCandy) | 自托管 Git 源代码管理系统。 | — |
| [LuckyClover](https://github.com/NewLifeX/LuckyClover) | 从低版本宿主启动时，自动安装匹配的 .NET 运行时。 | — |

> 徽章取各项目主包；主题包、扩展包与卫星包见对应 NuGet 页面。未在表中列出的 30 多个包（FTP、Office 扩展、各类协议驱动等）见 [NewLifeX 组织](https://github.com/NewLifeX) 与 [newlifex.com](https://newlifex.com)。

## 文档与示例

| 文档 | 说明 |
| --- | --- |
| [需求文档](Doc/需求文档.md) | 愿景、目标与模块划分 |
| [模型全景](Doc/模型全景与选型.md) | 任务、算法、做与不做，以及文本/图像/语音/ONNX 场景 |
| [模块清单](Doc/模块清单.md) | 功能点按实现/测试/注释三维追踪 |
| [架构设计](Doc/架构设计.md) | 分层、训练与预测流程、设计决策 |
| [竞品分析](Doc/竞品分析.md) | 与 ML.NET、Accord.NET、SharpLearning、LightGBM 绑定、ONNX Runtime 及跨语言参照系对比 |
| [变更记录](Doc/ChangeLog.md) | 正式发版记录 |
| [MLDemo 示例](Samples/MLDemo) | 可运行示例：合成鸢尾花分类与线性回归 |

## 参与贡献

```bash
dotnet build -c Release
dotnet test -c Release
dotnet pack -c Release -o out
```

欢迎提交 PR。改动核心契约前请先读[架构设计](Doc/架构设计.md)，并保证第三方类型不出现在公共 API 中。

## 团队

<img src="https://newlifex.com/logo.png" width="48" align="right" alt="NewLife" />

新生命团队成立于 2002 年，二十余年深耕 .NET 与物联网生态，维护开源项目近百个，为电力、物流、医疗、工控与互联网行业提供软硬一体解决方案。

官网：https://newlifex.com · 开源组织：https://github.com/NewLifeX

## 许可证

[MIT](LICENSE) 许可证
