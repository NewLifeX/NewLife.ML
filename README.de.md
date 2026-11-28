# NewLife.ML - Machine Learning für .NET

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
🌐 [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [日本語](README.ja.md) | [Français](README.fr.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [한국어](README.ko.md) | [العربية](README.ar.md)
<!-- lang:end -->

Machine Learning für .NET: Verwandeln Sie Datenbanktabellen und Ereignisströme in einsatzbereite Modelle für Klassifikation, Regression, Multilabel, Ranking, Clustering, Anomalieerkennung, Prognose und Survival-Analyse – plus ONNX-Inferenz für externe Modelle, mit wenigen Codezeilen.

Quelle: https://github.com/NewLifeX/NewLife.ML  
NuGet: `NewLife.ML` · `NewLife.ML.LightGbm` · `NewLife.ML.Onnx`

> ℹ️ Diese deutsche Version wird zusammen mit dem [English README](README.md) gepflegt; bei Abweichungen gilt die englische Fassung.

- [Schnellstart](#schnellstart)
- [Funktionen](#funktionen)
- [Ökosystem-Karte](#ökosystem-karte)
- [Dokumentation und Beispiele](#dokumentation-und-beispiele)

## Schnellstart

```bash
dotnet add package NewLife.ML.LightGbm
```

```csharp
using NewLife.ML;
using NewLife.ML.LightGbm;

// 1. Frame aus einer beliebigen Tabelle erstellen: eine Spalte pro Merkmal, eine Spalte für das Label
var frame = new MlFrame();
frame.AddColumn("Amount", amounts)
     .AddColumn("Visits", visits)
     .AddColumn("Churn", churn);

// 2. Einmal trainieren und die Metriken aus den zurückgegebenen Metadaten lesen
var trainer = new LightGbmTrainer();
var info = trainer.Train(frame, "Churn", new MlTrainerOptions
{
    Task = MlTask.BinaryClassification,
    ValidationRatio = 0.2,
});
var accuracy = info.Metrics["Accuracy"];
Console.WriteLine($"Features={String.Join(",", info.FeatureNames)} Accuracy={accuracy:F3}");

// 3. Neue Zeilen bewerten und das Modell als eine Datei speichern
var sample = new MlFrame().AddColumn("Amount", [128.5]).AddColumn("Visits", [7]);
var prediction = trainer.Predict(sample);
Console.WriteLine($"Churn={prediction.Label} P={prediction.GetScore(1):F3}");

trainer.Model.Save("churn.model");

// 4. Das Modell in einem anderen Prozess laden und weiter vorhersagen
var model = new LightGbmModel();
model.Load("churn.model");
var predictions = new LightGbmPredictor(model).PredictBatch(sample);
```

## Warum NewLife.ML

- **Vier Schritte, keine Pipeline-Verkabelung**: Frame erstellen, trainieren, bewerten, speichern. Kein Schema, Estimator oder Tensor im Geschäftscode.
- **Metadaten reisen mit dem Modell**: Merkmalsnamen, Labelname, Version und Metriken liegen in der Modelldatei, sodass ein neu geladenes Modell sich selbst beschreibt.
- **Algorithmus hinter einem Vertrag**: `IMlTrainer` und `IMlPredictor` halten LightGBM aus Ihrem Code heraus; ein Wechsel der Engine berührt keine Aufrufer.
- **Kern ohne Abhängigkeiten**: `NewLife.ML` hängt nur von NewLife.Core ab und läuft von .NET Framework 4.6.1 bis .NET 11; die native LightGBM-Bibliothek liegt nur im Adapterpaket.

## Funktionen

<details>
<summary><b>Daten</b> (4 Punkte)</summary>

| Fähigkeit | Nutzen |
| --------- | ------ |
| Spaltenorientierter Frame | `MlFrame` speichert ein `Double[]` pro Spalte, passend zu Tabellen aus Datenbanken und Excel |
| Spaltenvalidierung | Leere Namen, Duplikate und abweichende Längen schlagen sofort fehl statt still zu verrutschen |
| Spaltenzugriff | `GetColumn`, `TryGetColumn`, `GetColumnIndex`, `GetRow`, `ToArray` |
| Label als Spalte | Das Label bleibt eine normale Spalte und wird beim Training über den Namen gewählt |

</details>

<details>
<summary><b>Training</b> (6 Punkte)</summary>

| Fähigkeit | Nutzen |
| --------- | ------ |
| Ein Trainingsvertrag | `IMlTrainer.Train(frame, labelColumn, options)` liefert Metadaten statt eines undurchsichtigen Objekts |
| Binäre Klassifikation | Boosted Trees von LightGBM mit kalibrierten Wahrscheinlichkeiten |
| Multiklassen-Klassifikation | Wahrscheinlichkeitsvektor je Klasse, Klassennamen kommen vom Aufrufer |
| Regression | Vorhersage eines kontinuierlichen Ziels mit derselben API-Form |
| Reproduzierbare Aufteilung | Validierungsaufteilung mit Seed; Verhältnis 0 bedeutet Auswertung auf dem Trainingssatz |
| Label-Prüfungen | Binäre Labels müssen 0/1 sein, Multiklassen-Labels ganzzahlig ab 0 im gültigen Bereich |

</details>

<details>
<summary><b>Bewertung</b> (4 Punkte)</summary>

| Fähigkeit | Nutzen |
| --------- | ------ |
| Klassifikationsmetriken | Accuracy, Precision, Recall, F1 und eine vollständige Konfusionsmatrix |
| Binäre AUC | Rangbasierte ROC-Fläche mit Behandlung gleicher Scores |
| Regressionsmetriken | MAE, MSE, RMSE und R² |
| Metriken in Metadaten | Ergebnisse landen mit stabilen Schlüsseln in `MlModelInfo.Metrics` für Berichte |

</details>

<details>
<summary><b>Modell</b> (4 Punkte)</summary>

| Fähigkeit | Nutzen |
| --------- | ------ |
| Ein-Datei-Modell | Magic-Header + Metadaten-JSON + Modellnutzlast; Datei kopieren und bereitstellen |
| Stream- und Dateizugriff | `Save(Stream)`, `Load(Stream)` plus Pfadüberladungen |
| Selbsterklärende Metadaten | Name, Aufgabe, Version, Merkmalsnamen, Labelname, Erstellungszeit und Metriken |
| Ladekonsistenz | Vorhersagen nach Speichern und Laden entsprechen dem In-Memory-Modell |

</details>

<details>
<summary><b>Scoring</b> (4 Punkte)</summary>

| Fähigkeit | Nutzen |
| --------- | ------ |
| Einzelzeilen-Scoring | `Predict` nimmt die erste Zeile eines Frames |
| Batch-Scoring | `PredictBatch` behält die Reihenfolge der Eingabe bei |
| Strukturierte Ergebnisse | `MlPrediction` enthält Scores, vorhergesagtes Label und Regressionswert |
| Merkmalsprüfungen | Vorhersagen prüfen die Merkmalsspalten gegen die Metadaten, bevor sie laufen |

</details>

<details>
<summary><b>Adapter</b> (4 Punkte)</summary>

| Fähigkeit | Nutzen |
| --------- | ------ |
| LightGBM-Paket | `NewLife.ML.LightGbm` ergänzt Boosted-Tree-Training für alle drei Aufgaben |
| Saubere öffentliche API | Kein Microsoft.ML-Typ erscheint in öffentlichen Signaturen |
| Laufzeit-Datenansicht | `MlFrame` wird je nach Aufgabe mit Boolean-, Key- oder Single-Labels an `IDataView` angebunden |
| Native Isolation | Die native LightGBM-Binärdatei wird nur vom Adapterpaket eingebunden |

</details>

<details>
<summary><b>Funktionsumfang</b> (vollständig geliefert)</summary>

| Fähigkeit | Nutzen |
| --------- | ------ |
| Multilabel-Klassifikation | One-vs-Rest-Binärmodelle mit Schwellenwerten je Label sowie Mikro-/Makro-Metriken |
| Ranking | Pointwise Learning-to-Rank mit gruppenweisem Split, NDCG@K und MAP |
| Clustering und PCA | KMeans, DBSCAN mit Rauschmarkierung, PCA mit erklärter Varianz |
| Anomalieerkennung | Isolation Forest, 3σ/IQR-Regeln, Spike-/Drop-/Drift-Erkennung und PR-AUC |
| Zeitreihenprognose | Zeitorientierte Splits, ARIMA(p,d,0), exponentielle Glättung, Lag-Merkmale und Intervalle |
| Feature Engineering | Fehlende Werte, Encodings, Skalierung, Binning und WOE/IV, mit dem Modell gespeichert |
| Erklärbarkeit | Permutationswichtigkeit, partielle Abhängigkeit und Okklusionsbeiträge |
| Survival-Analyse | Cox PH mit Zensierung, C-Index und Kaplan-Meier-Kurven |
| ONNX-Scoring | Text-, Bild-, Audio- und Deep-Modelle ohne Training in .NET wiederverwenden |
| Entitätszuordnung | Entitäts-/POCO-Listen zu `MlFrame` und Vorhersagen zurückgeschrieben |
| Datenzugriff und Profiling | DataTable-, IDataReader- und CSV-Import, Typinferenz mit automatischer Kodierung sowie ein Datenprofil für fehlende Werte, Ausreißer, Duplikate und Leckage |
| Trainingszuverlässigkeit | Zufällige, stratifizierte, gruppierte und zeitliche Splits; Stichproben- und Klassengewichte; Early Stopping; Baseline-Vergleich; Fortschritt und Abbruch; Fingerabdruck-Prüfung; Grid- und Zufallssuche |
| Bewertung und Entscheidungen | Wahrscheinlichkeitskalibrierung, Schwellenwertauswahl, ROC/PR/Lift/Kalibrierungskurven, gruppierte Metriken mit Konfidenzintervallen, KS/Gini/Lift und Regressionsintervalle |
| Monitoring und Governance | Merkmals- und Vorhersagedrift (PSI/KS/Wasserstein), Decay-Trends, Modellkarten, Modellvergleich, Versionsindex/-vergleich/-rollback und SHA256-Dateiprüfung |
| Prognose und Auslieferung | Panel-Prognose, STL-Zerlegung, Change Points, automatische ARIMA-Ordnung, Residuenintervalle, kontrafaktische Vorschläge, Scorecard-Export und LambdaRank |

</details>

## Ökosystem-Karte

NewLife ist ein geschichtetes Ökosystem unabhängig versionierter Open-Source-Projekte. Die folgende Karte wird wortgleich in allen NewLife-Repositories verwendet; jedes Projekt verlinkt auf sein Repository und sein primäres NuGet-Paket.

| Projekt | Funktion | Downloads |
| --- | --- | --- |
| **Fundament** | | |
| [NewLife.Core](https://github.com/NewLifeX/X) | Protokollierung, Konfiguration, Caching, Netzwerk, Serialisierung, Zeitplanung und APM-Tracing. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Core?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Core) |
| [NewLife.XCode](https://github.com/NewLifeX/NewLife.XCode) | Daten-Middleware: einzelne Tabellen in der Größenordnung von zig Milliarden Zeilen, automatisches Sharding, Lese-/Schreibtrennung, über 10 Datenbanken. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCode?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCode) |
| [NewLife.Net](https://github.com/NewLifeX/NewLife.Net) | Hochperformante Netzwerkbibliothek: 1,77 Mio. pps / 14,5 Gbps auf einer Maschine (TCP 1KB, 2026-10), 4 Mio. langlebige TCP-Verbindungen. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Net?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Net) |
| [NewLife.Remoting](https://github.com/NewLifeX/NewLife.Remoting) | Protokollkommunikation und RPC-Framework für Client/Server-Anwendungen und IoT-Geräte. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Remoting?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Remoting) |
| [NewLife.Agent](https://github.com/NewLifeX/NewLife.Agent) | Installiert .NET-Anwendungen als Betriebssystem-Dienste: Windows-Dienste und Linux-systemd. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Agent?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Agent) |
| [NewLife.Templates](https://github.com/NewLifeX/NewLife.Zero) | `dotnet new`-Projektvorlagen für Konsole, Web, API, Dienst, Daten und IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Templates?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Templates) |
| **Daten & Messaging** | | |
| [NewLife.Redis](https://github.com/NewLifeX/NewLife.Redis) | Redis-Client mit Mikrosekunden-Latenz, Millionen Operationen pro Sekunde und integrierten Nachrichtenwarteschlangen. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Redis?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Redis) |
| [NewLife.RocketMQ](https://github.com/NewLifeX/NewLife.RocketMQ) | Vollständig verwalteter RocketMQ-Client für Apache RocketMQ und Alibaba Cloud Message Queue. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.RocketMQ?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.RocketMQ) |
| [NewLife.MQTT](https://github.com/NewLifeX/NewLife.MQTT) | MQTT-Client und -Server, einschließlich Alibaba Cloud IoT-Anbindung. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MQTT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MQTT) |
| [NewLife.NovaDb](https://github.com/NewLifeX/NewLife.NovaDb) | Hybriddatenbank in C#: eingebettet oder im Netzwerk, relational, Zeitreihen, Nachrichtenwarteschlange und KV in einem. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.NovaDb?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.NovaDb) |
| [NewLife.MySql](https://github.com/NewLifeX/NewLife.MySql) | MySql-Treiber und Hilfsschicht auf Basis des NewLife-Datenstacks. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MySql?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MySql) |
| [NewLife.TDengine](https://github.com/NewLifeX/NewLife.TDengine) | Vollständig verwalteter TDengine-ADO.NET-Treiber mit REST-, WebSocket- und nativen RPC-Transporten, ohne native Abhängigkeit. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.TDengine?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.TDengine) |
| [NewLife.Presto](https://github.com/NewLifeX/NewLife.Presto) | Reiner C#-Presto/Trino-ADO.NET-Treiber ohne Drittanbieter-Abhängigkeiten, mit XCode-ORM-Integration. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Presto?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Presto) |
| **Web, KI & verteilt** | | |
| [NewLife.Cube](https://github.com/NewLifeX/NewLife.Cube) | Schnelles Framework für Administrationsplattformen: Berechtigungen, SSO, OAuth-Server und CRUD-Gerüst. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube) |
| [NewLife.Cube.React](https://github.com/NewLifeX/NewLife.Cube.React) | Entkoppeltes Frontend-Beispiel für Cube: WebAPI-Backend mit Swagger sowie React-, Vue- und Blazor-Clients. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube.React?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube.React) |
| [Stardust](https://github.com/NewLifeX/Stardust) | Verteilte Dienstplattform: Knotenverwaltung, APM, Konfigurationszentrum, Registry und Release-Center. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Stardust?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Stardust) |
| [AntJob](https://github.com/NewLifeX/AntJob) | Plattform für verteilte Aufgaben und Echtzeit-Datenplanung mit Sharding, Wiederholungen und Backfill. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AntJob?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AntJob) |
| **Industrie & IoT** | | |
| [NewLife.AI](https://github.com/NewLifeX/NewLife.AI) | Einheitlicher Client für 46 LLM-Anbieter plus ChatAI, eine sofort einsatzbereite Web-Chat-Anwendung. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AI?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AI) |
| [NewLife.Imaging](https://github.com/NewLifeX/NewLife.Imaging) | Vollständig verwaltete Imaging-Basis: Pixelmodell, Codec-Verträge, Zeichnen und Metadaten ohne native Abhängigkeiten. | — |
| [NewLife.Vision](https://github.com/NewLifeX/NewLife.Vision) | Vision-Algorithmen: OCR, Barcodes, Objekterkennung und Gesichtserkennung auf Basis von NewLife.Imaging. | — |
| [NewLife.ML](https://github.com/NewLifeX/NewLife.ML) | Tabellarisches Machine Learning für .NET: Verwandeln Sie Datenbanktabellen und Excel-Tabellen in einsatzbereite Prognose- und Klassifikationsmodelle. | — |
| **Fahrzeugtelematik** | | |
| [NewLife.IoT](https://github.com/NewLifeX/NewLife.IoT) | IoT-Standardbibliothek mit Protokollverträgen und Geräteabstraktionen. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IoT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IoT) |
| [NewLife.Modbus](https://github.com/NewLifeX/NewLife.Modbus) | Modbus-TCP/RTU/ASCII-Implementierung auf Basis von NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Modbus?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Modbus) |
| [NewLife.Siemens](https://github.com/NewLifeX/NewLife.Siemens) | Siemens-SPS-Protokoll auf Basis von NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Siemens?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Siemens) |
| [NewLife.Omron](https://github.com/NewLifeX/NewLife.Omron) | Omron-SPS-Protokoll auf Basis von NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Omron?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Omron) |
| [NewLife.Melsec](https://github.com/NewLifeX/NewLife.Melsec) | Mitsubishi-Melsec-SPS-Protokoll auf Basis von NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Melsec?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Melsec) |
| [NewLife.Schneider](https://github.com/NewLifeX/NewLife.Schneider) | Schneider-PLC-Kommunikationstreiber auf Basis von Modbus TCP. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Schneider?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Schneider) |
| [NewLife.OPC](https://github.com/NewLifeX/NewLife.OPC) | OPC-Client für industriellen Datenzugriff. | — |
| [NewLife.BACnet](https://github.com/NewLifeX/NewLife.BACnet) | BACnet-Protokollstack für die Gebäudeautomation. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.BACnet?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.BACnet) |
| [NewLife.LoRa](https://github.com/NewLifeX/NewLife.LoRa) | LoRaWAN-Protokoll für energiearme Weitbereichs-IoT-Konnektivität. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.LoRa?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.LoRa) |
| [ZeroIoT](https://github.com/NewLifeX/ZeroIoT) | Leichtgewichtige Open-Source-IoT-Plattform mit Gateway- und Geräteverwaltung. | — |
| **Domänenkomponenten** | | |
| [NewLife.JT808](https://github.com/NewLifeX/NewLife.JT808) | JT/T-808-Fahrzeugortungsprotokoll: über 70 Nachrichtenkörper, 2011/2013/2019. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT808?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT808) |
| [NewLife.JT809](https://github.com/NewLifeX/NewLife.JT809) | JT/T-809-Plattform-zu-Plattform-Protokoll für Verkehrsbehörden. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT809?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT809) |
| [NewLife.JT1078](https://github.com/NewLifeX/NewLife.JT1078) | JT/T-1078-Fahrzeugvideo: RTP-Parsing, FLV/fMP4-Remuxing und Live-Streaming. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT1078?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT1078) |
| **Werkzeuge & Produkte** | | |
| [NewLife.Office](https://github.com/NewLifeX/NewLife.Office) | Ein Paket für Excel, Word, PPT, PDF und über 15 Dokumentformate. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Office?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Office) |
| [NewLife.Audio](https://github.com/NewLifeX/NewLife.Audio) | Plattformübergreifendes Audio: Codecs, Geräte-I/O, DSP, Container und Streaming. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Audio?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Audio) |
| [NewLife.Video](https://github.com/NewLifeX/NewLife.Video) | Videocodecs, Containerformate, Frame-Verarbeitung und Streaming. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Video?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Video) |
| [NewLife.Map](https://github.com/NewLifeX/NewLife.Map) | Einheitliche Schnittstelle für Baidu, AMap, Tencent und Tianditu mit Geokodierung und Koordinatenumrechnung. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Map?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Map) |
| [NewLife.IP](https://github.com/NewLifeX/NewLife.IP) | IPv4-Geolokalisierung mit einer offline speichergemappten Datenbank und einer Online-API als Fallback. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IP?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IP) |
| [NewLife.Holiday](https://github.com/NewLifeX/NewLife.Holiday) | Bibliothek zur Erkennung chinesischer Feiertage und angepasster Arbeitstage mit integrierten Jahresdaten und Mondfest-Unterstützung, vollständig offline. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Holiday?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Holiday) |
| **** | | |
| [CrazyCoder](https://github.com/NewLifeX/XCoder) | Entwickler-Toolbox: Netzwerk, serielle Schnittstelle, Krypto, Regex, Modbus und MQTT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCoder?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCoder) |
| [NewLife.UnitTest](https://github.com/NewLifeX/NewLife.UnitTest) | Unit-Test-Erweiterungen: Testbasisklassen, datengesteuerte Tests und Dependency-Injection-Hilfen. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.UnitTest?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.UnitTest) |
| [GitCandy](https://github.com/NewLifeX/GitCandy) | Selbst gehostetes Git-Quellcode-Verwaltungssystem. | — |
| [LuckyClover](https://github.com/NewLifeX/LuckyClover) | Installiert automatisch die passende .NET-Laufzeit, wenn es von einem älteren Host gestartet wird. | — |

> Die Badges zeigen das primäre Paket jedes Projekts; Theme-, Erweiterungs- und Satellitenpakete sind auf den jeweiligen NuGet-Seiten aufgeführt. Die hier nicht aufgeführten über 30 Pakete (FTP, LoRa, Office-Erweiterungen, Protokolltreiber und mehr) sind in der [NewLifeX-Organisation](https://github.com/NewLifeX) und auf [newlifex.com](https://newlifex.com) verfügbar.
## Dokumentation und Beispiele

| Dokument | Beschreibung |
| --- | --- |
| [Anforderungen](Doc/需求文档.md) | Vision, Ziele und Modulaufteilung |
| [Funktionsliste](Doc/模块清单.md) | 33 Funktionen, verfolgt nach Implementierung, Tests und Kommentaren |
| [Architektur](Doc/架构设计.md) | Schichten, Trainings- und Scoring-Abläufe, Designentscheidungen |
| [Wettbewerbsanalyse](Doc/竞品分析.md) | Vergleich mit ML.NET, LightGBM.NET, ONNX Runtime und anderen |
| [Änderungsprotokoll](Doc/ChangeLog.md) | Versionshistorie |
| [MLDemo](Samples/MLDemo) | Lauffähiges Beispiel: synthetische Iris-Klassifikation und lineare Regression |

## Mitwirken

```bash
dotnet build -c Release
dotnet test -c Release
dotnet pack -c Release -o out
```

Pull Requests sind willkommen. Lesen Sie die [Architektur](Doc/架构设计.md), bevor Sie die Kernverträge ändern, und halten Sie Typen von Drittanbietern aus öffentlichen APIs heraus.

## Team

<img src="https://newlifex.com/logo.png" width="48" align="right" alt="NewLife" />

Das 2002 gegründete NewLife-Team arbeitet seit mehr als zwei Jahrzehnten am .NET- und IoT-Ökosystem, pflegt fast 100 Open-Source-Projekte und liefert integrierte Software- und Hardwarelösungen für Energie, Logistik, Gesundheitswesen, Industrieautomatisierung und Internet.

Website: https://newlifex.com · Open-Source-Organisation: https://github.com/NewLifeX

## Lizenz

[MIT](LICENSE) Lizenz
