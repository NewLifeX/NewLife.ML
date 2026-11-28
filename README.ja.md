# NewLife.ML - .NET 向け機械学習ライブラリ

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
🌐 [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [한국어](README.ko.md) | [العربية](README.ar.md)
<!-- lang:end -->

.NET 向け機械学習ライブラリ：データベースのテーブルやイベントストリームを、分類・回帰・マルチラベル・ランキング・クラスタリング・異常検知・時系列予測・生存分析の実運用モデルに変換し、外部モデルは ONNX 推論で再利用できます。数行のコードで始められます。

ソース: https://github.com/NewLifeX/NewLife.ML  
NuGet: `NewLife.ML` · `NewLife.ML.LightGbm` · `NewLife.ML.Onnx`

> ℹ️ この日本語版は [English README](README.md) と同時に保守しています。内容が異なる場合は英語版を正式な基準とします。

- [クイックスタート](#クイックスタート)
- [主な機能](#主な機能)
- [エコシステムマップ](#エコシステムマップ)
- [ドキュメントとサンプル](#ドキュメントとサンプル)

## クイックスタート

```bash
dotnet add package NewLife.ML.LightGbm
```

```csharp
using NewLife.ML;
using NewLife.ML.LightGbm;

// 1. 任意のテーブルからフレームを作成：特徴量ごとに 1 列、ラベルに 1 列
var frame = new MlFrame();
frame.AddColumn("Amount", amounts)
     .AddColumn("Visits", visits)
     .AddColumn("Churn", churn);

// 2. 一度トレーニングし、返されたメタデータから指標を取得
var trainer = new LightGbmTrainer();
var info = trainer.Train(frame, "Churn", new MlTrainerOptions
{
    Task = MlTask.BinaryClassification,
    ValidationRatio = 0.2,
});
var accuracy = info.Metrics["Accuracy"];
Console.WriteLine($"Features={String.Join(",", info.FeatureNames)} Accuracy={accuracy:F3}");

// 3. 新しい行をスコアリングし、モデルを 1 ファイルとして保存
var sample = new MlFrame().AddColumn("Amount", [128.5]).AddColumn("Visits", [7]);
var prediction = trainer.Predict(sample);
Console.WriteLine($"Churn={prediction.Label} P={prediction.GetScore(1):F3}");

trainer.Model.Save("churn.model");

// 4. 別プロセスでモデルを読み込み、予測を続行
var model = new LightGbmModel();
model.Load("churn.model");
var predictions = new LightGbmPredictor(model).PredictBatch(sample);
```

## NewLife.ML を選ぶ理由

- **4 ステップでモデル完成**：フレーム作成、トレーニング、スコアリング、保存。業務コードに Schema、Estimator、Tensor は登場しません。
- **メタデータがモデルと一緒に移動**：特徴量名、ラベル名、バージョン、指標がモデルファイル内に保存されるため、読み込み直したモデルは自己記述的です。
- **アルゴリズムは契約の背後に**：`IMlTrainer` と `IMlPredictor` により LightGBM が業務コードから切り離され、エンジンを交換しても呼び出し側は変わりません。
- **コアは依存ゼロ**：`NewLife.ML` は NewLife.Core のみに依存し、.NET Framework 4.6.1 から .NET 11 まで動作します。LightGBM のネイティブライブラリはアダプターパッケージにのみ含まれます。

## 主な機能

<details>
<summary><b>データ</b>（4 項目）</summary>

| 機能 | 価値 |
| ---- | ---- |
| 列指向フレーム | `MlFrame` は列ごとに `Double[]` を保持し、データベースや Excel から読み込んだテーブルと一致します |
| 列の検証 | 空の名前、重複、長さの不一致は即座に失敗し、静かなズレを防ぎます |
| 列アクセス | `GetColumn`、`TryGetColumn`、`GetColumnIndex`、`GetRow`、`ToArray` |
| ラベルも通常の列 | ラベルは特別扱いせず、トレーニング時に列名で指定します |

</details>

<details>
<summary><b>トレーニング</b>（6 項目）</summary>

| 機能 | 価値 |
| ---- | ---- |
| 単一のトレーニング契約 | `IMlTrainer.Train(frame, labelColumn, options)` は不透明なオブジェクトではなくメタデータを返します |
| 二値分類 | 較正済み確率を出力する LightGBM の勾配ブースティング決定木 |
| 多クラス分類 | クラスごとの確率ベクトルを出力し、クラス名は呼び出し側が指定します |
| 回帰 | 分類と同じ API 形式で連続値を予測します |
| 再現可能な分割 | シード付きの検証分割。比率を 0 にするとトレーニングセットで評価します |
| ラベルの検証 | 二値ラベルは 0/1、多クラスラベルは 0 始まりの範囲内の整数である必要があります |

</details>

<details>
<summary><b>評価</b>（4 項目）</summary>

| 機能 | 価値 |
| ---- | ---- |
| 分類指標 | 正解率、適合率、再現率、F1、完全な混同行列 |
| 二値 AUC | 同点を考慮した順位ベースの ROC 面積 |
| 回帰指標 | MAE、MSE、RMSE、R² |
| 指標をメタデータへ | 結果は安定したキーで `MlModelInfo.Metrics` に書き込まれ、レポートに直接使えます |

</details>

<details>
<summary><b>モデル</b>（4 項目）</summary>

| 機能 | 価値 |
| ---- | ---- |
| 単一ファイルモデル | マジックヘッダー + メタデータ JSON + モデル本体。ファイルをコピーするだけでデプロイできます |
| ストリームとファイル | `Save(Stream)`、`Load(Stream)` とパス指定のオーバーロード |
| 自己記述メタデータ | 名前、タスク、バージョン、特徴量名、ラベル名、作成時刻、指標 |
| 読み込みの一貫性 | 保存して読み込んだ後の予測はメモリ上のモデルと一致します |

</details>

<details>
<summary><b>スコアリング</b>（4 項目）</summary>

| 機能 | 価値 |
| ---- | ---- |
| 単一行スコアリング | `Predict` はフレームの最初の行を使用します |
| バッチスコアリング | `PredictBatch` は出力順を入力順と一致させます |
| 構造化された結果 | `MlPrediction` はスコア、予測ラベル、回帰値を保持します |
| 特徴量の検証 | 予測前にモデルのメタデータと特徴量列を照合します |

</details>

<details>
<summary><b>アダプター</b>（4 項目）</summary>

| 機能 | 価値 |
| ---- | ---- |
| LightGBM パッケージ | `NewLife.ML.LightGbm` が 3 種類のタスクに勾配ブースティングを追加します |
| クリーンな公開 API | 公開シグネチャに Microsoft.ML の型は登場しません |
| 実行時データビュー | `MlFrame` はタスクに応じて Boolean、Key、Single ラベルの `IDataView` に変換されます |
| ネイティブの分離 | LightGBM のネイティブバイナリはアダプターパッケージだけが取り込みます |

</details>

<details>
<summary><b>機能一覧</b>（すべて提供済み）</summary>

| 機能 | 得られるもの |
| ---- | ------------ |
| マルチラベル分類 | ラベルごとの閾値を持つ One-vs-Rest 二値モデルと micro/macro 指標 |
| ランキング | グループ分割による Pointwise 学習、NDCG@K と MAP |
| クラスタリングと PCA | KMeans、ノイズ付き DBSCAN、寄与率付き PCA |
| 異常検知 | 孤立森、3σ/IQR、急増・急減・ドリフト検知、PR-AUC |
| 時系列予測 | 時系列分割、ARIMA(p,d,0)、指数平滑、ラグ特徴、予測区間 |
| 特徴量エンジニアリング | 欠損値、エンコーディング、スケーリング、ビニング、WOE/IV をモデルと保存 |
| 説明可能性 | 置換重要度、部分依存、オクルージョンによる単一サンプル寄与 |
| 生存分析 | 打ち切り対応の Cox PH、C-index、Kaplan-Meier 曲線 |
| ONNX 推論 | テキスト・画像・音声・深層モデルを .NET 内で学習せず再利用 |
| エンティティマッピング | エンティティ/POCO リストを `MlFrame` に変換し予測を書き戻し |
| データ取り込みと診断 | DataTable・IDataReader・CSV 取り込み、型推論と自動エンコーディング、欠損・外れ値・重複・リークのデータ診断 |
| 学習の信頼性 | ランダム/層化/グループ/時系列分割、サンプル・クラス重み、早期停止、ベースライン比較、進捗とキャンセル、指紋照合、グリッド/ランダム探索 |
| 評価と意思決定 | 確率キャリブレーション、閾値選択、ROC/PR/Lift/キャリブレーション曲線、信頼区間付きグループ評価、KS/Gini/Lift、回帰区間 |
| 監視とガバナンス | 特徴量・予測ドリフト（PSI/KS/Wasserstein）、劣化トレンド、モデルカード、モデル比較、バージョン索引/比較/ロールバック、SHA256 検証 |
| 予測とデリバリー | パネル予測、STL 分解、変化点、ARIMA 自動次数選択、残差区間、反事実提案、スコアカード出力、LambdaRank |

</details>

## エコシステムマップ

NewLife は、独立したバージョン管理を行うオープンソースプロジェクトの階層型エコシステムです。以下のマップはすべての NewLife リポジトリで逐語的に同一の内容を共有しており、各プロジェクトはコードリポジトリと主要な NuGet パッケージにリンクしています。

| プロジェクト | 概要 | ダウンロード数 |
| --- | --- | --- |
| **基盤** | | |
| [NewLife.Core](https://github.com/NewLifeX/X) | ログ、構成、キャッシュ、ネットワーク、シリアライズ、スケジューリング、APM トレーシング。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Core?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Core) |
| [NewLife.XCode](https://github.com/NewLifeX/NewLife.XCode) | データミドルウェア：単一テーブルで数百億件級、自動シャーディング、読み書き分離、10 種類以上のデータベースに対応。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCode?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCode) |
| [NewLife.Net](https://github.com/NewLifeX/NewLife.Net) | 高性能ネットワークライブラリ：単一マシンで 177 万 pps、14.5 Gbps（TCP 1KB、2026-10 実測）、400 万 Tcp 長接続。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Net?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Net) |
| [NewLife.Remoting](https://github.com/NewLifeX/NewLife.Remoting) | CS アプリケーションと IoT デバイス向けのプロトコル通信と RPC フレームワーク。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Remoting?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Remoting) |
| [NewLife.Agent](https://github.com/NewLifeX/NewLife.Agent) | .NET アプリケーションを OS デーモンとしてインストール：Windows サービスと Linux systemd。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Agent?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Agent) |
| [NewLife.Templates](https://github.com/NewLifeX/NewLife.Zero) | コンソール、Web、API、サービス、データ、IoT 向けの `dotnet new` プロジェクトテンプレート。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Templates?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Templates) |
| **データとメッセージング** | | |
| [NewLife.Redis](https://github.com/NewLifeX/NewLife.Redis) | マイクロ秒級の遅延、数百万 ops/s のスループット、メッセージキュー内蔵の Redis クライアント。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Redis?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Redis) |
| [NewLife.RocketMQ](https://github.com/NewLifeX/NewLife.RocketMQ) | Apache RocketMQ と Alibaba Cloud Message Queue に対応した純マネージド RocketMQ クライアント。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.RocketMQ?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.RocketMQ) |
| [NewLife.MQTT](https://github.com/NewLifeX/NewLife.MQTT) | MQTT クライアントとサーバー。Alibaba Cloud IoT への接続を含みます。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MQTT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MQTT) |
| [NewLife.NovaDb](https://github.com/NewLifeX/NewLife.NovaDb) | C# 製ハイブリッドデータベース：組み込み/ネットワークの両モード、リレーショナル、時系列、メッセージキュー、KV を 1 つに。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.NovaDb?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.NovaDb) |
| [NewLife.MySql](https://github.com/NewLifeX/NewLife.MySql) | NewLife データスタック上に構築された MySql ドライバーとヘルパー層。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MySql?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MySql) |
| [NewLife.TDengine](https://github.com/NewLifeX/NewLife.TDengine) | 純マネージド TDengine ADO.NET ドライバー。REST、WebSocket、ネイティブ RPC に対応し、ネイティブ依存はありません。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.TDengine?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.TDengine) |
| [NewLife.Presto](https://github.com/NewLifeX/NewLife.Presto) | 純粋な C# 製 Presto/Trino ADO.NET ドライバー。サードパーティ依存ゼロで、XCode ORM と統合できます。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Presto?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Presto) |
| **Web・AI・分散** | | |
| [NewLife.Cube](https://github.com/NewLifeX/NewLife.Cube) | 高速管理プラットフォームフレームワーク：権限、SSO、OAuth サーバー、CRUD スキャフォールディング。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube) |
| [NewLife.Cube.React](https://github.com/NewLifeX/NewLife.Cube.React) | Cube のフロントエンド分離サンプル：Swagger 付き WebAPI バックエンドと React、Vue、Blazor クライアント。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube.React?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube.React) |
| [Stardust](https://github.com/NewLifeX/Stardust) | 分散サービスプラットフォーム：ノード管理、APM、構成センター、登録センター、リリースセンター。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Stardust?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Stardust) |
| [AntJob](https://github.com/NewLifeX/AntJob) | シャーディング、リトライ、バックフィルに対応した分散タスクとリアルタイムデータのスケジューリングプラットフォーム。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AntJob?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AntJob) |
| **産業と IoT** | | |
| [NewLife.AI](https://github.com/NewLifeX/NewLife.AI) | 46 社の LLM プロバイダーに統一接続するクライアントと、すぐに使える Web チャットアプリ ChatAI。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AI?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AI) |
| [NewLife.Imaging](https://github.com/NewLifeX/NewLife.Imaging) | 純マネージド画像基盤：ピクセルモデル、コーデック契約、描画、メタデータを備え、ネイティブ依存はありません。 | — |
| [NewLife.Vision](https://github.com/NewLifeX/NewLife.Vision) | 視覚アルゴリズム：OCR、バーコード、物体検出、顔認識を NewLife.Imaging 上に提供します。 | — |
| [NewLife.ML](https://github.com/NewLifeX/NewLife.ML) | .NET 向けの表形式機械学習：データベースのテーブルや Excel シートをデプロイ可能な予測・分類モデルに変換します。 | — |
| **車載テレマティクス** | | |
| [NewLife.IoT](https://github.com/NewLifeX/NewLife.IoT) | プロトコル契約とデバイス抽象を定義する IoT 標準ライブラリ。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IoT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IoT) |
| [NewLife.Modbus](https://github.com/NewLifeX/NewLife.Modbus) | NewLife.IoT 上に実装された Modbus TCP/RTU/ASCII。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Modbus?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Modbus) |
| [NewLife.Siemens](https://github.com/NewLifeX/NewLife.Siemens) | NewLife.IoT 上に実装されたシーメンス PLC プロトコル。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Siemens?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Siemens) |
| [NewLife.Omron](https://github.com/NewLifeX/NewLife.Omron) | NewLife.IoT 上に実装されたオムロン PLC プロトコル。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Omron?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Omron) |
| [NewLife.Melsec](https://github.com/NewLifeX/NewLife.Melsec) | NewLife.IoT 上に実装された三菱 Melsec PLC プロトコル。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Melsec?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Melsec) |
| [NewLife.Schneider](https://github.com/NewLifeX/NewLife.Schneider) | Modbus TCP 上に構築されたシュナイダー PLC 通信ドライバー。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Schneider?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Schneider) |
| [NewLife.OPC](https://github.com/NewLifeX/NewLife.OPC) | 産業データアクセス向けの OPC クライアント。 | — |
| [NewLife.BACnet](https://github.com/NewLifeX/NewLife.BACnet) | BACnet ビル管理プロトコルスタック。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.BACnet?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.BACnet) |
| [NewLife.LoRa](https://github.com/NewLifeX/NewLife.LoRa) | 長距離 IoT 接続向けの低消費電力広域プロトコル LoRaWAN。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.LoRa?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.LoRa) |
| [ZeroIoT](https://github.com/NewLifeX/ZeroIoT) | ゲートウェイとデバイス管理を備えた軽量なオープンソース IoT プラットフォーム。 | — |
| **ドメインコンポーネント** | | |
| [NewLife.JT808](https://github.com/NewLifeX/NewLife.JT808) | JT/T 808 車両位置情報プロトコル：70 以上のメッセージボディ、2011/2013/2019 に対応。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT808?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT808) |
| [NewLife.JT809](https://github.com/NewLifeX/NewLife.JT809) | 運輸管理部門向けの JT/T 809 プラットフォーム間プロトコル。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT809?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT809) |
| [NewLife.JT1078](https://github.com/NewLifeX/NewLife.JT1078) | JT/T 1078 車載ビデオ：RTP 解析、FLV/fMP4 リマックス、ライブ配信。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT1078?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT1078) |
| **ツールと製品** | | |
| [NewLife.Office](https://github.com/NewLifeX/NewLife.Office) | Excel、Word、PPT、PDF など 15 以上のドキュメント形式を 1 パッケージで。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Office?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Office) |
| [NewLife.Audio](https://github.com/NewLifeX/NewLife.Audio) | クロスプラットフォーム音声：コーデック、デバイス IO、DSP、コンテナ、ストリーミング。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Audio?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Audio) |
| [NewLife.Video](https://github.com/NewLifeX/NewLife.Video) | ビデオコーデック、コンテナ形式、フレーム処理、ストリーミング。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Video?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Video) |
| [NewLife.Map](https://github.com/NewLifeX/NewLife.Map) | 百度地図、高徳地図、テンセント地図、天地図を統一インターフェイス化。ジオコーディングと座標変換に対応。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Map?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Map) |
| [NewLife.IP](https://github.com/NewLifeX/NewLife.IP) | IPv4 位置情報：オフラインのメモリマップデータベースとオンライン API のフォールバック。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IP?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IP) |
| [NewLife.Holiday](https://github.com/NewLifeX/NewLife.Holiday) | 中国の祝日と振替勤務日を判定するライブラリ。年間データと旧暦の祭日を内蔵し、完全オフラインで動作します。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Holiday?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Holiday) |
| **** | | |
| [CrazyCoder](https://github.com/NewLifeX/XCoder) | 開発者向けツールボックス：ネットワーク、シリアルポート、暗号化、正規表現、Modbus、MQTT。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCoder?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCoder) |
| [NewLife.UnitTest](https://github.com/NewLifeX/NewLife.UnitTest) | 単体テスト拡張：テスト基底クラス、データ駆動テスト、依存性注入ヘルパー。 | [![NuGet](https://img.shields.io/nuget/dt/NewLife.UnitTest?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.UnitTest) |
| [GitCandy](https://github.com/NewLifeX/GitCandy) | セルフホスト型 Git ソースコード管理システム。 | — |
| [LuckyClover](https://github.com/NewLifeX/LuckyClover) | 古いホストから起動した際に対応する .NET ランタイムを自動インストールします。 | — |

> バッジは各プロジェクトの主要パッケージを示します。テーマ、拡張、サテライトパッケージは各 NuGet ページを参照してください。ここに記載していない 30 以上のパッケージ（FTP、LoRa、Office 拡張、各種プロトコルドライバーなど）は [NewLifeX 組織](https://github.com/NewLifeX) と [newlifex.com](https://newlifex.com) で公開しています。
## ドキュメントとサンプル

| ドキュメント | 説明 |
| --- | --- |
| [要件](Doc/需求文档.md) | ビジョン、目標、モジュール分割 |
| [機能リスト](Doc/模块清单.md) | 実装・テスト・コメントの 3 軸で追跡する 33 の機能 |
| [アーキテクチャ](Doc/架构设计.md) | レイヤー、トレーニングとスコアリングの流れ、設計判断 |
| [競合分析](Doc/竞品分析.md) | ML.NET、LightGBM.NET、ONNX Runtime などとの比較 |
| [変更履歴](Doc/ChangeLog.md) | リリース履歴 |
| [MLDemo](Samples/MLDemo) | 実行可能なサンプル：合成アヤメ分類と線形回帰 |

## コントリビュート

```bash
dotnet build -c Release
dotnet test -c Release
dotnet pack -c Release -o out
```

プルリクエストを歓迎します。コア契約を変更する前に[アーキテクチャ](Doc/架构设计.md)を読み、サードパーティ型を公開 API に出さないでください。

## チーム

<img src="https://newlifex.com/logo.png" width="48" align="right" alt="NewLife" />

2002 年に設立された NewLife チームは、20 年以上にわたり .NET と IoT のエコシステムに取り組み、約 100 のオープンソースプロジェクトを維持し、電力、物流、医療、産業制御、インターネット業界向けにソフトウェアとハードウェアを統合したソリューションを提供しています。

ウェブサイト: https://newlifex.com · オープンソース組織: https://github.com/NewLifeX

## ライセンス

[MIT](LICENSE) ライセンス
