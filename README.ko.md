# NewLife.ML - .NET용 머신러닝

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
🌐 [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [日本語](README.ja.md) | [Français](README.fr.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md)
<!-- lang:end -->

.NET용 머신러닝: 데이터베이스 테이블과 이벤트 스트림을 분류, 회귀, 다중 레이블, 순위 학습, 군집화, 이상 탐지, 시계열 예측, 생존 분석 모델로 배포하고, 외부 모델은 ONNX 추론으로 재사용합니다. 몇 줄의 코드면 충분합니다.

출처: https://github.com/NewLifeX/NewLife.ML  
NuGet: `NewLife.ML` · `NewLife.ML.LightGbm` · `NewLife.ML.Onnx`

> ℹ️ 이 한국어판은 [English README](README.md)와 함께 유지 관리합니다. 두 내용이 다를 경우 영어판을 공식 기준으로 삼습니다.

- [빠른 시작](#빠른-시작)
- [주요 기능](#주요-기능)
- [에코시스템 맵](#에코시스템-맵)
- [문서 및 예제](#문서-및-예제)

## 빠른 시작

```bash
dotnet add package NewLife.ML.LightGbm
```

```csharp
using NewLife.ML;
using NewLife.ML.LightGbm;

// 1. 모든 테이블에서 프레임 생성: 특성마다 열 하나, 레이블에 열 하나
var frame = new MlFrame();
frame.AddColumn("Amount", amounts)
     .AddColumn("Visits", visits)
     .AddColumn("Churn", churn);

// 2. 한 번 훈련하고 반환된 메타데이터에서 지표 읽기
var trainer = new LightGbmTrainer();
var info = trainer.Train(frame, "Churn", new MlTrainerOptions
{
    Task = MlTask.BinaryClassification,
    ValidationRatio = 0.2,
});
var accuracy = info.Metrics["Accuracy"];
Console.WriteLine($"Features={String.Join(",", info.FeatureNames)} Accuracy={accuracy:F3}");

// 3. 새 행의 점수를 계산하고 모델을 단일 파일로 저장
var sample = new MlFrame().AddColumn("Amount", [128.5]).AddColumn("Visits", [7]);
var prediction = trainer.Predict(sample);
Console.WriteLine($"Churn={prediction.Label} P={prediction.GetScore(1):F3}");

trainer.Model.Save("churn.model");

// 4. 다른 프로세스에서 모델을 다시 로드하고 계속 예측
var model = new LightGbmModel();
model.Load("churn.model");
var predictions = new LightGbmPredictor(model).PredictBatch(sample);
```

## NewLife.ML을 선택하는 이유

- **네 단계로 모델 완성**: 프레임 생성, 훈련, 스코어링, 저장. 비즈니스 코드에 Schema, Estimator, Tensor가 없습니다.
- **메타데이터가 모델과 함께 이동**: 특성 이름, 레이블 이름, 버전, 지표가 모델 파일에 저장되므로 다시 로드한 모델이 스스로를 설명합니다.
- **알고리즘은 계약 뒤에**: `IMlTrainer`와 `IMlPredictor`가 LightGBM을 비즈니스 코드 밖으로 분리하며, 엔진을 바꿔도 호출부는 그대로입니다.
- **의존성 없는 코어**: `NewLife.ML`은 NewLife.Core에만 의존하며 .NET Framework 4.6.1부터 .NET 11까지 실행됩니다. LightGBM 네이티브 라이브러리는 어댑터 패키지에만 포함됩니다.

## 주요 기능

<details>
<summary><b>데이터</b> (4개 항목)</summary>

| 기능 | 제공 가치 |
| ---- | --------- |
| 열 지향 프레임 | `MlFrame`은 열마다 `Double[]`을 저장하여 데이터베이스와 Excel에서 읽은 테이블과 일치합니다 |
| 열 검증 | 빈 이름, 중복, 길이 불일치는 조용히 어긋나지 않고 즉시 실패합니다 |
| 열 액세스 | `GetColumn`, `TryGetColumn`, `GetColumnIndex`, `GetRow`, `ToArray` |
| 레이블도 일반 열 | 레이블은 특별 취급하지 않고 훈련 시 열 이름으로 지정합니다 |

</details>

<details>
<summary><b>훈련</b> (6개 항목)</summary>

| 기능 | 제공 가치 |
| ---- | --------- |
| 단일 훈련 계약 | `IMlTrainer.Train(frame, labelColumn, options)`는 불투명한 객체가 아니라 메타데이터를 반환합니다 |
| 이진 분류 | 보정된 확률을 출력하는 LightGBM 그레이디언트 부스팅 트리 |
| 다중 분류 | 클래스별 확률 벡터를 출력하며 클래스 이름은 호출자가 지정합니다 |
| 회귀 | 분류와 동일한 API 형태로 연속값을 예측합니다 |
| 재현 가능한 분할 | 시드 기반 검증 분할. 비율을 0으로 두면 훈련 세트에서 평가합니다 |
| 레이블 검증 | 이진 레이블은 0/1, 다중 분류 레이블은 0부터 시작하는 범위 내 정수여야 합니다 |

</details>

<details>
<summary><b>평가</b> (4개 항목)</summary>

| 기능 | 제공 가치 |
| ---- | --------- |
| 분류 지표 | 정확도, 정밀도, 재현율, F1 및 전체 혼동 행렬 |
| 이진 AUC | 동점 처리를 지원하는 순위 기반 ROC 면적 |
| 회귀 지표 | MAE, MSE, RMSE, R² |
| 메타데이터 속 지표 | 결과가 안정적인 키로 `MlModelInfo.Metrics`에 기록되어 보고서에 바로 사용할 수 있습니다 |

</details>

<details>
<summary><b>모델</b> (4개 항목)</summary>

| 기능 | 제공 가치 |
| ---- | --------- |
| 단일 파일 모델 | 매직 헤더 + 메타데이터 JSON + 모델 본문. 파일을 복사하면 배포됩니다 |
| 스트림과 파일 접근 | `Save(Stream)`, `Load(Stream)` 및 경로 오버로드 |
| 자기 설명 메타데이터 | 이름, 작업, 버전, 특성 이름, 레이블 이름, 생성 시간, 지표 |
| 로드 일관성 | 저장 후 로드한 예측 결과가 메모리 모델과 일치합니다 |

</details>

<details>
<summary><b>스코어링</b> (4개 항목)</summary>

| 기능 | 제공 가치 |
| ---- | --------- |
| 단일 행 스코어링 | `Predict`는 프레임의 첫 번째 행을 사용합니다 |
| 배치 스코어링 | `PredictBatch`는 출력 순서를 입력 순서와 동일하게 유지합니다 |
| 구조화된 결과 | `MlPrediction`은 점수, 예측 레이블, 회귀 값을 함께 제공합니다 |
| 특성 검사 | 예측 전에 모델 메타데이터와 특성 열을 검증합니다 |

</details>

<details>
<summary><b>어댑터</b> (4개 항목)</summary>

| 기능 | 제공 가치 |
| ---- | --------- |
| LightGBM 패키지 | `NewLife.ML.LightGbm`이 세 가지 작업에 그레이디언트 부스팅 훈련을 추가합니다 |
| 깔끔한 공개 API | 공개 시그니처에 Microsoft.ML 형식이 나타나지 않습니다 |
| 런타임 데이터 뷰 | `MlFrame`은 작업에 따라 Boolean, Key 또는 Single 레이블의 `IDataView`로 변환됩니다 |
| 네이티브 격리 | LightGBM 네이티브 바이너리는 어댑터 패키지에서만 가져옵니다 |

</details>

<details>
<summary><b>기능 목록</b> (전체 제공)</summary>

| 기능 | 제공 내용 |
| ---- | --------- |
| 다중 레이블 분류 | 레이블별 임계값과 micro/macro 지표를 갖는 One-vs-Rest 이진 모델 |
| 순위 학습 | 그룹 분할 기반 Pointwise 학습, NDCG@K 및 MAP |
| 군집화와 PCA | KMeans, 노이즈 표시 DBSCAN, 설명 분산 PCA |
| 이상 탐지 | Isolation Forest, 3σ/IQR, 급증·급감·드리프트 탐지, PR-AUC |
| 시계열 예측 | 시간 기준 분할, ARIMA(p,d,0), 지수 평활, 시차 특징, 예측 구간 |
| 특징 공학 | 결측값, 인코딩, 스케일링, 구간화, WOE/IV를 모델과 함께 저장 |
| 설명 가능성 | 순열 중요도, 부분 의존, 가림 기반 단일 샘플 기여 |
| 생존 분석 | 중도절단을 처리하는 Cox PH, C-index, Kaplan-Meier 곡선 |
| ONNX 추론 | 텍스트·이미지·오디오·딥러닝 모델을 .NET에서 학습하지 않고 재사용 |
| 엔티티 매핑 | 엔티티/POCO 목록을 `MlFrame`으로 변환하고 예측 결과를 기록 |
| 데이터 수집과 진단 | DataTable·IDataReader·CSV 가져오기, 유형 추론과 자동 인코딩, 결측·이상치·중복·누수 데이터 진단 |
| 학습 신뢰성 | 무작위/층화/그룹/시간 분할, 샘플·클래스 가중치, 조기 종료, 기준선 비교, 진행과 취소, 지문 검증, 그리드/랜덤 탐색 |
| 평가와 의사결정 | 확률 보정, 임계값 선택, ROC/PR/Lift/보정 곡선, 신뢰구간 포함 그룹 평가, KS/Gini/Lift, 회귀 구간 |
| 모니터링과 거버넌스 | 특징·예측 드리프트(PSI/KS/Wasserstein), 성능 저하 추세, 모델 카드, 모델 비교, 버전 인덱스/비교/롤백, SHA256 검증 |
| 예측과 전달 | 패널 예측, STL 분해, 변화점, ARIMA 자동 차수, 잔차 구간, 반사실 제안, 스코어카드 내보내기, LambdaRank |

</details>

## 에코시스템 맵

NewLife는 독립적으로 버전이 관리되는 오픈소스 프로젝트의 계층형 생태계입니다. 아래 지도는 모든 NewLife 리포지토리에서 그대로 동일하게 공유되며, 각 프로젝트는 코드 리포지토리와 기본 NuGet 패키지로 연결됩니다.

| 프로젝트 | 한 줄 소개 | 다운로드 |
| --- | --- | --- |
| **기반** | | |
| [NewLife.Core](https://github.com/NewLifeX/X) | 로깅, 구성, 캐시, 네트워크, 직렬화, 스케줄링, APM 추적. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Core?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Core) |
| [NewLife.XCode](https://github.com/NewLifeX/NewLife.XCode) | 데이터 미들웨어: 단일 테이블 수백억 건, 자동 분할 테이블, 읽기/쓰기 분리, 10여 종 데이터베이스 지원. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCode?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCode) |
| [NewLife.Net](https://github.com/NewLifeX/NewLife.Net) | 고성능 네트워크 라이브러리: 단일 노드 177만 pps, 14.5 Gbps(TCP 1KB, 2026-10 실측), 400만 Tcp 장기 연결. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Net?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Net) |
| [NewLife.Remoting](https://github.com/NewLifeX/NewLife.Remoting) | CS 애플리케이션과 IoT 장치를 위한 프로토콜 통신 및 RPC 프레임워크. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Remoting?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Remoting) |
| [NewLife.Agent](https://github.com/NewLifeX/NewLife.Agent) | .NET 애플리케이션을 운영체제 데몬으로 설치: Windows 서비스와 Linux systemd. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Agent?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Agent) |
| [NewLife.Templates](https://github.com/NewLifeX/NewLife.Zero) | 콘솔, Web, API, 서비스, 데이터, IoT용 `dotnet new` 프로젝트 템플릿. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Templates?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Templates) |
| **데이터 및 메시징** | | |
| [NewLife.Redis](https://github.com/NewLifeX/NewLife.Redis) | Redis 클라이언트: 마이크로초 수준 지연, 백만 수준 처리량, 메시지 큐 내장. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Redis?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Redis) |
| [NewLife.RocketMQ](https://github.com/NewLifeX/NewLife.RocketMQ) | Apache RocketMQ와 알리바바 클라우드 메시지 큐를 지원하는 순수 관리형 RocketMQ 클라이언트. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.RocketMQ?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.RocketMQ) |
| [NewLife.MQTT](https://github.com/NewLifeX/NewLife.MQTT) | MQTT 클라이언트와 서버, 알리바바 클라우드 IoT 연결 포함. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MQTT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MQTT) |
| [NewLife.NovaDb](https://github.com/NewLifeX/NewLife.NovaDb) | C# 하이브리드 데이터베이스: 임베디드/네트워크 두 모드, 관계형, 시계열, 메시지 큐, KV를 하나로. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.NovaDb?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.NovaDb) |
| [NewLife.MySql](https://github.com/NewLifeX/NewLife.MySql) | NewLife 데이터 스택 위에 구축한 MySql 드라이버와 도우미 계층. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MySql?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MySql) |
| [NewLife.TDengine](https://github.com/NewLifeX/NewLife.TDengine) | REST, WebSocket, 네이티브 RPC 전송을 지원하는 순수 관리형 TDengine ADO.NET 드라이버이며 네이티브 의존성이 없습니다. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.TDengine?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.TDengine) |
| [NewLife.Presto](https://github.com/NewLifeX/NewLife.Presto) | 서드파티 의존성이 없는 순수 C# Presto/Trino ADO.NET 드라이버이며 XCode ORM과 통합됩니다. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Presto?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Presto) |
| **웹, AI 및 분산** | | |
| [NewLife.Cube](https://github.com/NewLifeX/NewLife.Cube) | 빠른 관리 플랫폼 프레임워크: 권한, SSO, OAuth 서버, CRUD 스캐폴딩. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube) |
| [NewLife.Cube.React](https://github.com/NewLifeX/NewLife.Cube.React) | Cube의 프런트엔드 분리 예제: Swagger가 포함된 WebAPI 백엔드와 React, Vue, Blazor 클라이언트. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube.React?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube.React) |
| [Stardust](https://github.com/NewLifeX/Stardust) | 분산 서비스 플랫폼: 노드 관리, APM, 구성 센터, 등록 센터, 배포 센터. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Stardust?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Stardust) |
| [AntJob](https://github.com/NewLifeX/AntJob) | 샤딩, 재시도, 백필을 지원하는 분산 작업 및 실시간 데이터 스케줄링 플랫폼. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AntJob?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AntJob) |
| **산업 및 IoT** | | |
| [NewLife.AI](https://github.com/NewLifeX/NewLife.AI) | 46개 LLM 공급자를 통합 연결하는 클라이언트와 바로 사용할 수 있는 ChatAI 웹 채팅 애플리케이션. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AI?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AI) |
| [NewLife.Imaging](https://github.com/NewLifeX/NewLife.Imaging) | 픽셀 모델, 코덱 계약, 그리기, 메타데이터를 갖춘 순수 관리형 이미징 기반이며 네이티브 의존성이 없습니다. | — |
| [NewLife.Vision](https://github.com/NewLifeX/NewLife.Vision) | NewLife.Imaging 위에서 OCR, 바코드, 객체 감지, 얼굴 인식을 제공하는 비전 알고리즘입니다. | — |
| [NewLife.ML](https://github.com/NewLifeX/NewLife.ML) | .NET용 정형 데이터 머신러닝: 데이터베이스 테이블과 Excel 시트를 배포 가능한 예측 및 분류 모델로 바꿉니다. | — |
| **차량 텔레매틱스** | | |
| [NewLife.IoT](https://github.com/NewLifeX/NewLife.IoT) | 프로토콜 계약과 장치 추상을 정의하는 IoT 표준 라이브러리. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IoT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IoT) |
| [NewLife.Modbus](https://github.com/NewLifeX/NewLife.Modbus) | NewLife.IoT 기반으로 구현한 Modbus TCP/RTU/ASCII. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Modbus?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Modbus) |
| [NewLife.Siemens](https://github.com/NewLifeX/NewLife.Siemens) | NewLife.IoT 기반으로 구현한 지멘스 PLC 프로토콜. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Siemens?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Siemens) |
| [NewLife.Omron](https://github.com/NewLifeX/NewLife.Omron) | NewLife.IoT 기반으로 구현한 오므론 PLC 프로토콜. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Omron?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Omron) |
| [NewLife.Melsec](https://github.com/NewLifeX/NewLife.Melsec) | NewLife.IoT 기반으로 구현한 미쓰비시 Melsec PLC 프로토콜. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Melsec?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Melsec) |
| [NewLife.Schneider](https://github.com/NewLifeX/NewLife.Schneider) | Modbus TCP 기반 슈나이더 PLC 통신 드라이버. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Schneider?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Schneider) |
| [NewLife.OPC](https://github.com/NewLifeX/NewLife.OPC) | 산업 데이터 수집용 OPC 클라이언트. | — |
| [NewLife.BACnet](https://github.com/NewLifeX/NewLife.BACnet) | BACnet 빌딩 자동화 프로토콜 스택. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.BACnet?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.BACnet) |
| [NewLife.LoRa](https://github.com/NewLifeX/NewLife.LoRa) | 장거리 IoT 연결을 위한 저전력 광역 프로토콜 LoRaWAN. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.LoRa?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.LoRa) |
| [ZeroIoT](https://github.com/NewLifeX/ZeroIoT) | 게이트웨이와 장치 관리를 갖춘 경량 오픈소스 IoT 플랫폼. | — |
| **도메인 구성 요소** | | |
| [NewLife.JT808](https://github.com/NewLifeX/NewLife.JT808) | JT/T 808 차량 위치 프로토콜: 70개 이상 메시지 본문, 2011/2013/2019 지원. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT808?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT808) |
| [NewLife.JT809](https://github.com/NewLifeX/NewLife.JT809) | 운송 관리 부서를 위한 JT/T 809 플랫폼 간 프로토콜. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT809?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT809) |
| [NewLife.JT1078](https://github.com/NewLifeX/NewLife.JT1078) | JT/T 1078 차량용 비디오: RTP 파싱, FLV/fMP4 리먹싱, 라이브 스트리밍. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT1078?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT1078) |
| **도구 및 제품** | | |
| [NewLife.Office](https://github.com/NewLifeX/NewLife.Office) | Excel, Word, PPT, PDF 등 15개 이상 문서 형식을 하나의 패키지로. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Office?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Office) |
| [NewLife.Audio](https://github.com/NewLifeX/NewLife.Audio) | 크로스 플랫폼 오디오: 코덱, 장치 IO, DSP, 컨테이너, 스트리밍. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Audio?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Audio) |
| [NewLife.Video](https://github.com/NewLifeX/NewLife.Video) | 비디오 코덱, 컨테이너 형식, 프레임 처리, 스트리밍. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Video?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Video) |
| [NewLife.Map](https://github.com/NewLifeX/NewLife.Map) | 바이두/고덕/텐센트/톈디투 지도 통합 인터페이스, 지오코딩과 좌표 변환 지원. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Map?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Map) |
| [NewLife.IP](https://github.com/NewLifeX/NewLife.IP) | IPv4 위치 정보: 오프라인 메모리 매핑 데이터베이스와 온라인 API 이중 소스. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IP?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IP) |
| [NewLife.Holiday](https://github.com/NewLifeX/NewLife.Holiday) | 중국 공휴일과 조정 근무일을 식별하는 라이브러리로, 연간 데이터와 음력 명절을 내장하며 완전 오프라인으로 동작합니다. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Holiday?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Holiday) |
| **** | | |
| [CrazyCoder](https://github.com/NewLifeX/XCoder) | 개발자 도구 모음: 네트워크, 시리얼 포트, 암호화, 정규식, Modbus, MQTT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCoder?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCoder) |
| [NewLife.UnitTest](https://github.com/NewLifeX/NewLife.UnitTest) | 단위 테스트 확장: 테스트 기본 클래스, 데이터 기반 테스트, 의존성 주입 도우미. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.UnitTest?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.UnitTest) |
| [GitCandy](https://github.com/NewLifeX/GitCandy) | 셀프 호스팅 Git 소스 코드 관리 시스템. | — |
| [LuckyClover](https://github.com/NewLifeX/LuckyClover) | 구버전 호스트에서 시작할 때 일치하는 .NET 런타임을 자동으로 설치합니다. | — |

> 배지는 각 프로젝트의 기본 패키지를 나타냅니다. 테마, 확장, 위성 패키지는 해당 NuGet 페이지에서 확인하세요. 여기에 나열하지 않은 30여 개 패키지(FTP, LoRa, Office 확장, 각종 프로토콜 드라이버 등)는 [NewLifeX 조직](https://github.com/NewLifeX)과 [newlifex.com](https://newlifex.com)에서 확인할 수 있습니다.
## 문서 및 예제

| 문서 | 설명 |
| --- | --- |
| [요구 사항](Doc/需求文档.md) | 비전, 목표, 모듈 분할 |
| [기능 목록](Doc/模块清单.md) | 구현, 테스트, 주석 세 축으로 추적하는 33개 기능 |
| [아키텍처](Doc/架构设计.md) | 계층, 훈련과 스코어링 흐름, 설계 결정 |
| [경쟁 분석](Doc/竞品分析.md) | ML.NET, LightGBM.NET, ONNX Runtime 등과 비교 |
| [변경 기록](Doc/ChangeLog.md) | 릴리스 기록 |
| [MLDemo](Samples/MLDemo) | 실행 가능한 예제: 합성 붓꽃 분류와 선형 회귀 |

## 기여

```bash
dotnet build -c Release
dotnet test -c Release
dotnet pack -c Release -o out
```

풀 리퀘스트를 환영합니다. 핵심 계약을 변경하기 전에 [아키텍처](Doc/架构设计.md)를 읽고, 서드파티 형식을 공개 API에 노출하지 마세요.

## 팀

<img src="https://newlifex.com/logo.png" width="48" align="right" alt="NewLife" />

2002년에 설립된 NewLife 팀은 20년 넘게 .NET과 IoT 에코시스템에 전념하며 약 100개의 오픈 소스 프로젝트를 유지하고, 전력, 물류, 의료, 산업 제어, 인터넷 산업을 위한 소프트웨어와 하드웨어 통합 솔루션을 제공합니다.

웹사이트: https://newlifex.com · 오픈 소스 조직: https://github.com/NewLifeX

## 라이선스

[MIT](LICENSE) 라이선스
