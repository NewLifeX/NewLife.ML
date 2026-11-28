# NewLife.ML - .NET 機器學習庫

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
🌐 [English](README.md) | [简体中文](README.zh-CN.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [日本語](README.ja.md) | [Français](README.fr.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [한국어](README.ko.md) | [العربية](README.ar.md)
<!-- lang:end -->

.NET 機器學習庫：把資料庫資料表與事件流變成可部署的分類、迴歸、多標籤、排序、聚類、異常偵測、時序預測與生存分析模型，並透過 ONNX 復用外部訓練成果，業務程式碼只寫四步。

原始碼：https://github.com/NewLifeX/NewLife.ML  
NuGet：`NewLife.ML` · `NewLife.ML.LightGbm` · `NewLife.ML.Onnx`

> ℹ️ 本繁體中文版與 [English README](README.md) 同批維護；若兩者內容不一致，以英文版為對外口徑。

- [快速開始](#快速開始)
- [主要功能](#主要功能)
- [生態版圖](#生態版圖)
- [文件與範例](#文件與範例)

## 快速開始

```bash
dotnet add package NewLife.ML.LightGbm
```

```csharp
using NewLife.ML;
using NewLife.ML.LightGbm;

// 1. 任意一張表轉成特徵容器：每個特徵一欄，標籤一欄
var frame = new MlFrame();
frame.AddColumn("Amount", amounts)
     .AddColumn("Visits", visits)
     .AddColumn("Churn", churn);

// 2. 訓練一次，指標直接從回傳的中繼資訊取得
var trainer = new LightGbmTrainer();
var info = trainer.Train(frame, "Churn", new MlTrainerOptions
{
    Task = MlTask.BinaryClassification,
    ValidationRatio = 0.2,
});
var accuracy = info.Metrics["Accuracy"];
Console.WriteLine($"Features={String.Join(",", info.FeatureNames)} Accuracy={accuracy:F3}");

// 3. 給新資料評分，接著把模型存成單一檔案
var sample = new MlFrame().AddColumn("Amount", [128.5]).AddColumn("Visits", [7]);
var prediction = trainer.Predict(sample);
Console.WriteLine($"Churn={prediction.Label} P={prediction.GetScore(1):F3}");

trainer.Model.Save("churn.model");

// 4. 換一個行程載入模型，繼續預測
var model = new LightGbmModel();
model.Load("churn.model");
var predictions = new LightGbmPredictor(model).PredictBatch(sample);
```

## 為什麼選擇 NewLife.ML

- **四步出模型**：建表、訓練、評分、儲存，業務程式碼裡不出現 Schema、Estimator、Tensor。
- **中繼資訊跟著模型走**：特徵名、標籤名、版本和指標都寫進模型檔案，換行程載入即可讀懂模型。
- **演算法藏在契約後面**：`IMlTrainer` 與 `IMlPredictor` 讓 LightGBM 遠離業務程式碼，換引擎不改呼叫方。
- **核心零依賴**：`NewLife.ML` 只依賴 NewLife.Core，從 .NET Framework 4.6.1 到 .NET 11 都能跑；LightGBM 原生庫只出現在適配套件裡。

## 主要功能

<details>
<summary><b>資料</b>（4 項）</summary>

| 能力 | 價值 |
| ---- | ---- |
| 欄式特徵容器 | `MlFrame` 每欄一個 `Double[]`，與從資料庫、Excel 讀出來的表格一致 |
| 欄位校驗 | 空欄名、重名、長度不一致立即報錯，不會悄悄錯位 |
| 欄位存取 | `GetColumn`、`TryGetColumn`、`GetColumnIndex`、`GetRow`、`ToArray` |
| 標籤即一般欄位 | 標籤不特殊處理，訓練時按欄名指定 |

</details>

<details>
<summary><b>訓練</b>（6 項）</summary>

| 能力 | 價值 |
| ---- | ---- |
| 單一訓練契約 | `IMlTrainer.Train(frame, labelColumn, options)` 回傳中繼資訊，不是不透明的物件 |
| 二分類 | LightGBM 梯度提升樹，輸出校準後的正類機率 |
| 多分類 | 輸出各類別機率向量，類別名由呼叫方給出 |
| 迴歸 | 與分類同一套呼叫方式，預測連續值 |
| 可重現切分 | 驗證集按種子切分；比例設 0 時用訓練集自評 |
| 標籤校驗 | 二分類標籤必須 0/1，多分類標籤必須 0 起始且不越界 |

</details>

<details>
<summary><b>評估</b>（4 項）</summary>

| 能力 | 價值 |
| ---- | ---- |
| 分類指標 | 準確率、精確率、召回率、F1 與完整混淆矩陣 |
| 二分類 AUC | 基於秩統計的 ROC 面積，支援同分樣本 |
| 迴歸指標 | MAE、MSE、RMSE、R² |
| 指標入中繼資訊 | 結果寫進 `MlModelInfo.Metrics`，鍵名穩定可直接出報表 |

</details>

<details>
<summary><b>模型</b>（4 項）</summary>

| 能力 | 價值 |
| ---- | ---- |
| 單檔模型 | 魔數 + 中繼資訊 JSON + 模型資料，複製檔案即可部署 |
| 串流與檔案雙入口 | `Save(Stream)`、`Load(Stream)` 以及路徑多載 |
| 自描述中繼資訊 | 名稱、任務、版本、特徵名、標籤名、建立時間與指標 |
| 載入一致 | 儲存再載入後預測結果與記憶體模型一致 |

</details>

<details>
<summary><b>預測</b>（4 項）</summary>

| 能力 | 價值 |
| ---- | ---- |
| 單筆評分 | `Predict` 取容器第一列 |
| 批次評分 | `PredictBatch` 輸出順序與輸入順序一致 |
| 結構化結果 | `MlPrediction` 同時給類別得分、預測類別與迴歸數值 |
| 特徵校驗 | 預測前按模型中繼資訊校驗特徵欄，缺欄立即失敗 |

</details>

<details>
<summary><b>適配器</b>（4 項）</summary>

| 能力 | 價值 |
| ---- | ---- |
| LightGBM 套件 | `NewLife.ML.LightGbm` 提供三種任務的梯度提升樹訓練 |
| 乾淨的公共 API | 公共簽名裡不出現任何 Microsoft.ML 型別 |
| 執行時資料視圖 | `MlFrame` 按任務轉成 Boolean、Key 或 Single 標籤的資料視圖 |
| 原生隔離 | LightGBM 原生庫只由適配套件引入 |

</details>

<details>
<summary><b>能力清單</b>（已全部交付）</summary>

| 能力 | 價值 |
| ---- | ---- |
| 多標籤分類 | OvR 二分類器組合，每標籤獨立閾值與微/巨集指標 |
| 排序 | Pointwise 排序訓練，分組切分與 NDCG@K、MAP |
| 聚類與降維 | KMeans、DBSCAN（噪聲標記）、PCA（解釋方差比） |
| 異常偵測 | 孤立森林、3σ/IQR、突增突降與漂移，PR-AUC 評估 |
| 時序預測 | 按時間切分、ARIMA(p,d,0)、指數平滑、滯後特徵與預測區間 |
| 特徵工程 | 缺失值、編碼、縮放、分箱、WOE/IV，隨模型保存並自動重放 |
| 可解釋 | 置換重要性、部分依賴、遮擋法單樣本貢獻 |
| 生存分析 | Cox PH 處理刪失樣本，C-index 與 KM 曲線 |
| ONNX 推理 | 復用文字、圖像、音訊與深度模型，不在 .NET 內訓練 |
| 實體映射 | 實體/POCO 列表轉 `MlFrame` 並回寫預測 |
| 資料接入與體檢 | DataTable、IDataReader、CSV 匯入，型別推斷與自動編碼，以及缺失/異常/重複/洩漏的資料體檢 |
| 訓練可信度 | 隨機/分層/分組/時間切分、樣本與類別權重、早停、基線對比、進度與取消、指紋核對、網格/隨機搜尋 |
| 評估與決策 | 機率校準、閾值選擇、ROC/PR/Lift/校準曲線、帶信賴區間的分群評估、KS/Gini/Lift 與回歸區間 |
| 監控與治理 | 特徵與預測漂移（PSI/KS/Wasserstein）、衰減趨勢、模型卡、模型對比、版本索引/對比/回滾與 SHA256 檔案校驗 |
| 時序與交付 | 面板預測、STL 分解、變化點、ARIMA 自動定階、殘差區間、反事實建議、評分卡匯出與 LambdaRank |

</details>

## 生態版圖

NewLife 生態系按相依分層，各專案獨立版本、獨立發行。下面的版圖在所有 NewLife 儲存庫中逐字一致；每個專案連結到程式碼儲存庫與主 NuGet 套件。

| 專案 | 一句話定位 | 下載量 |
| --- | --- | --- |
| **基礎底座** | | |
| [NewLife.Core](https://github.com/NewLifeX/X) | 日誌、設定、快取、網路、序列化、排程與 APM 追蹤。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Core?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Core) |
| [NewLife.XCode](https://github.com/NewLifeX/NewLife.XCode) | 資料中介層：單表百億級、自動分表、讀寫分離，支援 10 多種資料庫。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCode?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCode) |
| [NewLife.Net](https://github.com/NewLifeX/NewLife.Net) | 高效能網路庫：單機 177 萬 pps、14.5 Gbps（TCP 1KB，2026-10 實測），400 萬 Tcp 長連線。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Net?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Net) |
| [NewLife.Remoting](https://github.com/NewLifeX/NewLife.Remoting) | 協定通訊與 RPC 框架，面向 CS 應用程式與物聯網裝置。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Remoting?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Remoting) |
| [NewLife.Agent](https://github.com/NewLifeX/NewLife.Agent) | 將 .NET 應用程式安裝為作業系統常駐服務：Windows 服務與 Linux systemd。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Agent?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Agent) |
| [NewLife.Templates](https://github.com/NewLifeX/NewLife.Zero) | `dotnet new` 專案範本：主控台、Web、API、服務、資料與物聯網。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Templates?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Templates) |
| **資料儲存與訊息** | | |
| [NewLife.Redis](https://github.com/NewLifeX/NewLife.Redis) | Redis 用戶端：微秒級延遲、百萬級吞吐，內建訊息佇列。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Redis?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Redis) |
| [NewLife.RocketMQ](https://github.com/NewLifeX/NewLife.RocketMQ) | 純受控 RocketMQ 用戶端，支援 Apache RocketMQ 與阿里雲訊息佇列。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.RocketMQ?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.RocketMQ) |
| [NewLife.MQTT](https://github.com/NewLifeX/NewLife.MQTT) | MQTT 用戶端與服務端，含阿里雲物聯網接入。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MQTT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MQTT) |
| [NewLife.NovaDb](https://github.com/NewLifeX/NewLife.NovaDb) | C# 混合式資料庫：內嵌或網路雙模，關係型、時序、訊息佇列與 KV 於一體。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.NovaDb?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.NovaDb) |
| [NewLife.MySql](https://github.com/NewLifeX/NewLife.MySql) | 建構於 NewLife 資料堆疊之上的 MySql 驅動與輔助層。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MySql?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MySql) |
| [NewLife.TDengine](https://github.com/NewLifeX/NewLife.TDengine) | 純託管 TDengine ADO.NET 驅動：REST、WebSocket 與原生 RPC 三種連線方式，零本機依賴。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.TDengine?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.TDengine) |
| [NewLife.Presto](https://github.com/NewLifeX/NewLife.Presto) | 純 C# Presto/Trino ADO.NET 驅動，零第三方依賴，支援 XCode ORM 整合。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Presto?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Presto) |
| **Web、AI 與分散式** | | |
| [NewLife.Cube](https://github.com/NewLifeX/NewLife.Cube) | 快速後台開發框架：權限、SSO、OAuth 服務端與 CRUD 樣板。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube) |
| [NewLife.Cube.React](https://github.com/NewLifeX/NewLife.Cube.React) | 魔方前後端分離範例：WebAPI 後端 + Swagger + React/Vue/Blazor 前端。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube.React?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube.React) |
| [Stardust](https://github.com/NewLifeX/Stardust) | 分散式服務平台：節點管理、APM、設定中心、註冊中心與發佈中心。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Stardust?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Stardust) |
| [AntJob](https://github.com/NewLifeX/AntJob) | 分散式任務與即時資料排程平台，支援分片、重試與回溯補算。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AntJob?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AntJob) |
| **工業與物聯網** | | |
| [NewLife.AI](https://github.com/NewLifeX/NewLife.AI) | 統一接入 46 家大模型服務商，附帶開箱即用的 ChatAI Web 對話應用。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AI?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AI) |
| [NewLife.Imaging](https://github.com/NewLifeX/NewLife.Imaging) | 純託管影像基礎庫：像素模型、編解碼契約、繪製與中繼資料，零原生依賴。 | — |
| [NewLife.Vision](https://github.com/NewLifeX/NewLife.Vision) | 視覺演算法庫：OCR、條碼、目標偵測與人臉辨識，建構在 NewLife.Imaging 之上。 | — |
| [NewLife.ML](https://github.com/NewLifeX/NewLife.ML) | 適用於 .NET 的表格機器學習：把資料庫資料表與 Excel 變成可部署的預測與分類模型。 | — |
| **車聯網** | | |
| [NewLife.IoT](https://github.com/NewLifeX/NewLife.IoT) | 物聯網標準庫，定義通訊協定契約與裝置抽象。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IoT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IoT) |
| [NewLife.Modbus](https://github.com/NewLifeX/NewLife.Modbus) | 建構於 NewLife.IoT 之上的 Modbus TCP/RTU/ASCII 實作。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Modbus?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Modbus) |
| [NewLife.Siemens](https://github.com/NewLifeX/NewLife.Siemens) | 建構於 NewLife.IoT 之上的西門子 PLC 協定。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Siemens?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Siemens) |
| [NewLife.Omron](https://github.com/NewLifeX/NewLife.Omron) | 建構於 NewLife.IoT 之上的歐姆龍 PLC 協定。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Omron?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Omron) |
| [NewLife.Melsec](https://github.com/NewLifeX/NewLife.Melsec) | 建構於 NewLife.IoT 之上的三菱 Melsec PLC 協定。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Melsec?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Melsec) |
| [NewLife.Schneider](https://github.com/NewLifeX/NewLife.Schneider) | 施耐德 PLC 通訊驅動，基於 Modbus TCP。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Schneider?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Schneider) |
| [NewLife.OPC](https://github.com/NewLifeX/NewLife.OPC) | 工業資料存取的 OPC 用戶端。 | — |
| [NewLife.BACnet](https://github.com/NewLifeX/NewLife.BACnet) | BACnet 樓宇自動化協定堆疊。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.BACnet?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.BACnet) |
| [NewLife.LoRa](https://github.com/NewLifeX/NewLife.LoRa) | 超低功耗物聯網遠距通訊協定 LoRaWAN。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.LoRa?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.LoRa) |
| [ZeroIoT](https://github.com/NewLifeX/ZeroIoT) | 開源輕量級物聯網平台，含閘道與裝置管理。 | — |
| **領域元件** | | |
| [NewLife.JT808](https://github.com/NewLifeX/NewLife.JT808) | JT/T 808 車輛定位協定：70+ 訊息體，涵蓋 2011/2013/2019 三個版本。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT808?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT808) |
| [NewLife.JT809](https://github.com/NewLifeX/NewLife.JT809) | JT/T 809 部標平台互聯協定，面向運輸管理部門。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT809?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT809) |
| [NewLife.JT1078](https://github.com/NewLifeX/NewLife.JT1078) | JT/T 1078 車載視訊：RTP 解析、FLV/fMP4 轉封裝與直播推送。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT1078?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT1078) |
| **工具與產品** | | |
| [NewLife.Office](https://github.com/NewLifeX/NewLife.Office) | 一個套件涵蓋 Excel、Word、PPT、PDF 等 15+ 文件格式。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Office?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Office) |
| [NewLife.Audio](https://github.com/NewLifeX/NewLife.Audio) | 跨平台音訊：編解碼、裝置 IO、DSP、容器與串流處理。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Audio?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Audio) |
| [NewLife.Video](https://github.com/NewLifeX/NewLife.Video) | 視訊編解碼、封裝格式、影格處理與串流。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Video?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Video) |
| [NewLife.Map](https://github.com/NewLifeX/NewLife.Map) | 百度／高德／騰訊／天地圖統一介面，支援地理編碼與座標轉換。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Map?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Map) |
| [NewLife.IP](https://github.com/NewLifeX/NewLife.IP) | IPv4 歸屬地：離線記憶體映射資料庫 + 線上 API 雙來源。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IP?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IP) |
| [NewLife.Holiday](https://github.com/NewLifeX/NewLife.Holiday) | 中國假期辨識庫：內建每年假期與調休資料，支援農曆節日，完全離線。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Holiday?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Holiday) |
| **** | | |
| [CrazyCoder](https://github.com/NewLifeX/XCoder) | 開發者工具箱：網路、序列埠、加解密、正規表示式、Modbus 與 MQTT。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCoder?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCoder) |
| [NewLife.UnitTest](https://github.com/NewLifeX/NewLife.UnitTest) | 單元測試擴充庫：測試基類、資料驅動與依賴注入輔助。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.UnitTest?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.UnitTest) |
| [GitCandy](https://github.com/NewLifeX/GitCandy) | 自架 Git 原始碼管理系統。 | — |
| [LuckyClover](https://github.com/NewLifeX/LuckyClover) | 從較舊的宿主啟動時，自動安裝相符的 .NET 執行階段。 | — |

> 徽章取各專案主套件；主題套件、擴充套件與衛星套件見對應 NuGet 頁面。未在表中列出的 30 多個套件（FTP、LoRa、Office 擴充、各類協定驅動等）見 [NewLifeX 組織](https://github.com/NewLifeX) 與 [newlifex.com](https://newlifex.com)。
## 文件與範例

| 文件 | 說明 |
| --- | --- |
| [需求文件](Doc/需求文档.md) | 願景、目標與模組劃分 |
| [模組清單](Doc/模块清单.md) | 33 個功能點，按實作/測試/註解三維追蹤 |
| [架構設計](Doc/架构设计.md) | 分層、訓練與預測流程、設計決策 |
| [競品分析](Doc/竞品分析.md) | 與 ML.NET、LightGBM.NET、ONNX Runtime 等對比 |
| [變更記錄](Doc/ChangeLog.md) | 正式發版記錄 |
| [MLDemo 範例](Samples/MLDemo) | 可執行範例：合成鳶尾花分類與線性迴歸 |

## 參與貢獻

```bash
dotnet build -c Release
dotnet test -c Release
dotnet pack -c Release -o out
```

歡迎提交 PR。改動核心契約前請先讀[架構設計](Doc/架构设计.md)，並保證第三方型別不出現在公共 API 中。

## 團隊

<img src="https://newlifex.com/logo.png" width="48" align="right" alt="NewLife" />

新生命團隊成立於 2002 年，二十餘年深耕 .NET 與物聯網生態，維護開源專案近百個，為電力、物流、醫療、工控與網際網路行業提供軟硬一體解決方案。

官網：https://newlifex.com · 開源組織：https://github.com/NewLifeX

## 授權條款

[MIT](LICENSE) 授權條款
