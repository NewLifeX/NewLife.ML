# NewLife.ML - Apprentissage automatique pour .NET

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
🌐 [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [日本語](README.ja.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [한국어](README.ko.md) | [العربية](README.ar.md)
<!-- lang:end -->

Apprentissage automatique pour .NET : transformez des tables de base de données et des flux d'événements en modèles déployables de classification, régression, multi-étiquettes, classement, regroupement, détection d'anomalies, prévision de séries et analyse de survie — plus l'inférence ONNX pour les modèles externes, en quelques lignes de code.

Source : https://github.com/NewLifeX/NewLife.ML  
NuGet : `NewLife.ML` · `NewLife.ML.LightGbm` · `NewLife.ML.Onnx`

> ℹ️ Cette version française est maintenue avec le [English README](README.md) ; en cas de divergence, la version anglaise fait foi.

- [Démarrage rapide](#démarrage-rapide)
- [Fonctionnalités](#fonctionnalités)
- [Carte de l'écosystème](#carte-de-lécosystème)
- [Documentation et exemples](#documentation-et-exemples)

## Démarrage rapide

```bash
dotnet add package NewLife.ML.LightGbm
```

```csharp
using NewLife.ML;
using NewLife.ML.LightGbm;

// 1. Construisez un frame à partir de n'importe quelle table : une colonne par caractéristique, une colonne pour l'étiquette
var frame = new MlFrame();
frame.AddColumn("Amount", amounts)
     .AddColumn("Visits", visits)
     .AddColumn("Churn", churn);

// 2. Entraînez, puis lisez les métriques dans les métadonnées renvoyées
var trainer = new LightGbmTrainer();
var info = trainer.Train(frame, "Churn", new MlTrainerOptions
{
    Task = MlTask.BinaryClassification,
    ValidationRatio = 0.2,
});
var accuracy = info.Metrics["Accuracy"];
Console.WriteLine($"Features={String.Join(",", info.FeatureNames)} Accuracy={accuracy:F3}");

// 3. Notez de nouvelles lignes, puis enregistrez le modèle dans un seul fichier
var sample = new MlFrame().AddColumn("Amount", [128.5]).AddColumn("Visits", [7]);
var prediction = trainer.Predict(sample);
Console.WriteLine($"Churn={prediction.Label} P={prediction.GetScore(1):F3}");

trainer.Model.Save("churn.model");

// 4. Rechargez le modèle dans un autre processus et continuez à prédire
var model = new LightGbmModel();
model.Load("churn.model");
var predictions = new LightGbmPredictor(model).PredictBatch(sample);
```

## Pourquoi NewLife.ML

- **Quatre étapes, sans tuyauterie** : construire un frame, entraîner, scorer, enregistrer. Aucun Schema, Estimator ou Tensor dans le code métier.
- **Les métadonnées voyagent avec le modèle** : noms des caractéristiques, nom de l'étiquette, version et métriques sont stockés dans le fichier du modèle, si bien qu'un modèle rechargé se décrit lui-même.
- **L'algorithme derrière un contrat** : `IMlTrainer` et `IMlPredictor` gardent LightGBM hors de votre code ; changer de moteur ne touche pas les appelants.
- **Cœur sans dépendance** : `NewLife.ML` ne dépend que de NewLife.Core et fonctionne de .NET Framework 4.6.1 à .NET 11 ; la bibliothèque native LightGBM ne vit que dans le package adaptateur.

## Fonctionnalités

<details>
<summary><b>Données</b> (4 éléments)</summary>

| Capacité | Ce que vous obtenez |
| -------- | ------------------- |
| Frame orienté colonnes | `MlFrame` stocke un `Double[]` par colonne, comme les tables lues depuis les bases de données et Excel |
| Validation des colonnes | Noms vides, doublons et longueurs différentes échouent immédiatement au lieu de provoquer un décalage silencieux |
| Accès aux colonnes | `GetColumn`, `TryGetColumn`, `GetColumnIndex`, `GetRow`, `ToArray` |
| Étiquette comme colonne | L'étiquette reste une colonne normale et est sélectionnée par son nom à l'entraînement |

</details>

<details>
<summary><b>Entraînement</b> (6 éléments)</summary>

| Capacité | Ce que vous obtenez |
| -------- | ------------------- |
| Un contrat d'entraînement | `IMlTrainer.Train(frame, labelColumn, options)` renvoie des métadonnées, pas un objet opaque |
| Classification binaire | Arbres boostés LightGBM avec probabilités calibrées |
| Classification multiclasse | Vecteur de probabilité par classe, noms de classes fournis par l'appelant |
| Régression | Prédiction d'une cible continue avec la même forme d'API |
| Découpage reproductible | Découpage de validation avec graine ; mettez le ratio à 0 pour évaluer sur l'ensemble d'entraînement |
| Garde-fous d'étiquettes | Les étiquettes binaires doivent valoir 0/1, les étiquettes multiclasses des entiers à partir de 0 dans la plage |

</details>

<details>
<summary><b>Évaluation</b> (4 éléments)</summary>

| Capacité | Ce que vous obtenez |
| -------- | ------------------- |
| Métriques de classification | Exactitude, précision, rappel, F1 et matrice de confusion complète |
| AUC binaire | Aire ROC basée sur les rangs avec gestion des ex æquo |
| Métriques de régression | MAE, MSE, RMSE et R² |
| Métriques dans les métadonnées | Les résultats sont écrits dans `MlModelInfo.Metrics` avec des clés stables pour les rapports |

</details>

<details>
<summary><b>Modèle</b> (4 éléments)</summary>

| Capacité | Ce que vous obtenez |
| -------- | ------------------- |
| Modèle en un fichier | En-tête magique + JSON de métadonnées + charge utile du modèle ; copiez le fichier et déployez |
| Accès flux et fichier | `Save(Stream)`, `Load(Stream)` et surcharges par chemin |
| Métadonnées autodescriptives | Nom, tâche, version, noms des caractéristiques, nom de l'étiquette, date de création et métriques |
| Cohérence au chargement | Les prédictions après un cycle enregistrement/chargement correspondent au modèle en mémoire |

</details>

<details>
<summary><b>Scoring</b> (4 éléments)</summary>

| Capacité | Ce que vous obtenez |
| -------- | ------------------- |
| Scoring d'une ligne | `Predict` prend la première ligne d'un frame |
| Scoring par lots | `PredictBatch` conserve l'ordre de sortie identique à l'ordre d'entrée |
| Résultats structurés | `MlPrediction` transporte les scores, l'étiquette prédite et la valeur de régression |
| Vérification des caractéristiques | Les prédictions valident les colonnes de caractéristiques par rapport aux métadonnées avant de s'exécuter |

</details>

<details>
<summary><b>Adaptateurs</b> (4 éléments)</summary>

| Capacité | Ce que vous obtenez |
| -------- | ------------------- |
| Package LightGBM | `NewLife.ML.LightGbm` ajoute l'entraînement par arbres boostés pour les trois tâches |
| API publique propre | Aucun type Microsoft.ML n'apparaît dans les signatures publiques |
| Vue de données à l'exécution | `MlFrame` est adapté à `IDataView` avec des étiquettes Boolean, Key ou Single selon la tâche |
| Isolation native | Le binaire natif LightGBM n'est tiré que par le package adaptateur |

</details>

<details>
<summary><b>Capacités</b> (toutes livrées)</summary>

| Capacité | Ce que vous obtenez |
| -------- | ------------------- |
| Classification multi-étiquettes | Modèles binaires un-contre-tous avec seuils par étiquette et métriques micro/macro |
| Ranking | Apprentissage pointwise avec découpage par groupes, NDCG@K et MAP |
| Regroupement et PCA | KMeans, DBSCAN avec marquage du bruit, PCA avec variance expliquée |
| Détection d'anomalies | Isolation forest, règles 3σ/IQR, détection de pics/chutes/dérives et PR-AUC |
| Prévision de séries | Découpage temporel, ARIMA(p,d,0), lissage exponentiel, variables retardées et intervalles |
| Ingénierie des caractéristiques | Valeurs manquantes, encodages, mise à l'échelle, binning et WOE/IV, enregistrés avec le modèle |
| Explicabilité | Importance par permutation, dépendance partielle et contributions par occlusion |
| Analyse de survie | Cox PH avec censure, C-index et courbes de Kaplan-Meier |
| Scoring ONNX | Réutilise les modèles texte, image, audio et profonds sans les entraîner dans .NET |
| Mappage d'entités | Listes d'entités/POCO vers `MlFrame` et prédictions réécrites |
| Accès et profilage des données | Import DataTable, IDataReader et CSV, inférence de types avec encodage automatique, et profil de santé des données (manquants, atypiques, doublons, fuite) |
| Fiabilité de l'entraînement | Découpages aléatoire, stratifié, par groupes et temporel ; poids d'échantillons et de classes ; arrêt précoce ; comparaison à une baseline ; progression et annulation ; vérification d'empreinte ; recherche en grille et aléatoire |
| Évaluation et décisions | Calibration des probabilités, choix de seuil, courbes ROC/PR/Lift/calibration, métriques par groupe avec intervalles de confiance, KS/Gini/Lift et intervalles de régression |
| Surveillance et gouvernance | Dérive des caractéristiques et des prédictions (PSI/KS/Wasserstein), tendances de dégradation, fiches de modèle, comparaison de modèles, index/comparaison/rollback de versions et vérification SHA256 |
| Prévision et livraison | Prévision par panel, décomposition STL, points de changement, ordre ARIMA automatique, intervalles résiduels, suggestions contrefactuelles, export de scorecard et LambdaRank |

</details>

## Carte de l'écosystème

NewLife est un écosystème en couches de projets open source versionnés indépendamment. La carte ci-dessous est reprise à l'identique par tous les dépôts NewLife ; chaque projet renvoie à son dépôt et à son paquet NuGet principal.

| Projet | Rôle | Téléchargements |
| --- | --- | --- |
| **Socle** | | |
| [NewLife.Core](https://github.com/NewLifeX/X) | Journalisation, configuration, cache, réseau, sérialisation, ordonnancement et traçage APM. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Core?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Core) |
| [NewLife.XCode](https://github.com/NewLifeX/NewLife.XCode) | Intergiciel de données : tables uniques à l'échelle de dizaines de milliards, partitionnement automatique, séparation lecture/écriture et plus de 10 bases de données. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCode?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCode) |
| [NewLife.Net](https://github.com/NewLifeX/NewLife.Net) | Bibliothèque réseau hautes performances : 1,77 M pps / 14,5 Gbps sur une machine (TCP 1KB, 2026-10), 4 M connexions TCP persistantes. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Net?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Net) |
| [NewLife.Remoting](https://github.com/NewLifeX/NewLife.Remoting) | Communication protocolaire et framework RPC pour applications client/serveur et appareils IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Remoting?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Remoting) |
| [NewLife.Agent](https://github.com/NewLifeX/NewLife.Agent) | Installe des applications .NET comme démons système : services Windows et systemd Linux. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Agent?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Agent) |
| [NewLife.Templates](https://github.com/NewLifeX/NewLife.Zero) | Modèles de projet `dotnet new` pour console, web, API, service, données et IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Templates?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Templates) |
| **Données et messagerie** | | |
| [NewLife.Redis](https://github.com/NewLifeX/NewLife.Redis) | Client Redis avec une latence en microsecondes, des millions d'opérations/s et des files de messages intégrées. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Redis?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Redis) |
| [NewLife.RocketMQ](https://github.com/NewLifeX/NewLife.RocketMQ) | Client RocketMQ entièrement managé pour Apache RocketMQ et Alibaba Cloud Message Queue. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.RocketMQ?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.RocketMQ) |
| [NewLife.MQTT](https://github.com/NewLifeX/NewLife.MQTT) | Client et serveur MQTT, y compris la connectivité Alibaba Cloud IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MQTT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MQTT) |
| [NewLife.NovaDb](https://github.com/NewLifeX/NewLife.NovaDb) | Base de données hybride en C# : embarquée ou en réseau, relationnelle, séries temporelles, file de messages et KV réunis. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.NovaDb?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.NovaDb) |
| [NewLife.MySql](https://github.com/NewLifeX/NewLife.MySql) | Pilote et couche d'assistance MySql construits sur la pile de données NewLife. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MySql?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MySql) |
| [NewLife.TDengine](https://github.com/NewLifeX/NewLife.TDengine) | Pilote TDengine ADO.NET entièrement managé avec transports REST, WebSocket et RPC natif, sans dépendance native. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.TDengine?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.TDengine) |
| [NewLife.Presto](https://github.com/NewLifeX/NewLife.Presto) | Pilote Presto/Trino ADO.NET en C# pur, sans dépendance tierce et intégré à l'ORM XCode. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Presto?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Presto) |
| **Web, IA et distribué** | | |
| [NewLife.Cube](https://github.com/NewLifeX/NewLife.Cube) | Framework rapide de plateforme d'administration : permissions, SSO, serveur OAuth et échafaudage CRUD. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube) |
| [NewLife.Cube.React](https://github.com/NewLifeX/NewLife.Cube.React) | Exemple de front-end découplé pour Cube : backend WebAPI avec Swagger et clients React, Vue et Blazor. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube.React?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube.React) |
| [Stardust](https://github.com/NewLifeX/Stardust) | Plateforme de services distribués : gestion des nœuds, APM, centre de configuration, registre et centre de publication. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Stardust?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Stardust) |
| [AntJob](https://github.com/NewLifeX/AntJob) | Plateforme de tâches distribuées et d'ordonnancement de données en temps réel avec partitionnement, reprises et backfill. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AntJob?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AntJob) |
| **Industrie et IoT** | | |
| [NewLife.AI](https://github.com/NewLifeX/NewLife.AI) | Client unifié pour 46 fournisseurs de LLM, plus ChatAI, une application web de chat prête à l'emploi. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AI?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AI) |
| [NewLife.Imaging](https://github.com/NewLifeX/NewLife.Imaging) | Socle d'imagerie entièrement managé : modèle de pixels, contrats de codecs, dessin et métadonnées sans dépendance native. | — |
| [NewLife.Vision](https://github.com/NewLifeX/NewLife.Vision) | Algorithmes de vision : OCR, codes-barres, détection d'objets et reconnaissance faciale sur NewLife.Imaging. | — |
| [NewLife.ML](https://github.com/NewLifeX/NewLife.ML) | Apprentissage automatique tabulaire pour .NET : transformez des tables de base de données et des feuilles Excel en modèles de prédiction et de classification déployables. | — |
| **Télématique véhicule** | | |
| [NewLife.IoT](https://github.com/NewLifeX/NewLife.IoT) | Bibliothèque standard IoT définissant les contrats de protocole et les abstractions d'appareils. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IoT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IoT) |
| [NewLife.Modbus](https://github.com/NewLifeX/NewLife.Modbus) | Implémentation Modbus TCP/RTU/ASCII au-dessus de NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Modbus?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Modbus) |
| [NewLife.Siemens](https://github.com/NewLifeX/NewLife.Siemens) | Protocole pour automate Siemens au-dessus de NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Siemens?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Siemens) |
| [NewLife.Omron](https://github.com/NewLifeX/NewLife.Omron) | Protocole pour automate Omron au-dessus de NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Omron?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Omron) |
| [NewLife.Melsec](https://github.com/NewLifeX/NewLife.Melsec) | Protocole pour automate Mitsubishi Melsec au-dessus de NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Melsec?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Melsec) |
| [NewLife.Schneider](https://github.com/NewLifeX/NewLife.Schneider) | Pilote de communication PLC Schneider basé sur Modbus TCP. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Schneider?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Schneider) |
| [NewLife.OPC](https://github.com/NewLifeX/NewLife.OPC) | Client OPC pour l'accès aux données industrielles. | — |
| [NewLife.BACnet](https://github.com/NewLifeX/NewLife.BACnet) | Pile de protocoles BACnet pour l'automatisation des bâtiments. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.BACnet?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.BACnet) |
| [NewLife.LoRa](https://github.com/NewLifeX/NewLife.LoRa) | Protocole LoRaWAN basse consommation et longue portée pour la connectivité IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.LoRa?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.LoRa) |
| [ZeroIoT](https://github.com/NewLifeX/ZeroIoT) | Plateforme IoT open source légère avec gestion des passerelles et des appareils. | — |
| **Composants métier** | | |
| [NewLife.JT808](https://github.com/NewLifeX/NewLife.JT808) | Protocole de positionnement de véhicules JT/T 808 : plus de 70 corps de message, 2011/2013/2019. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT808?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT808) |
| [NewLife.JT809](https://github.com/NewLifeX/NewLife.JT809) | Protocole plateforme à plateforme JT/T 809 pour les autorités de transport. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT809?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT809) |
| [NewLife.JT1078](https://github.com/NewLifeX/NewLife.JT1078) | Vidéo embarquée JT/T 1078 : analyse RTP, remuxage FLV/fMP4 et diffusion en direct. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT1078?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT1078) |
| **Outils et produits** | | |
| [NewLife.Office](https://github.com/NewLifeX/NewLife.Office) | Un seul paquet pour Excel, Word, PPT, PDF et plus de 15 formats de documents. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Office?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Office) |
| [NewLife.Audio](https://github.com/NewLifeX/NewLife.Audio) | Audio multiplateforme : codecs, E/S d'appareils, DSP, conteneurs et streaming. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Audio?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Audio) |
| [NewLife.Video](https://github.com/NewLifeX/NewLife.Video) | Codecs vidéo, formats de conteneurs, traitement des images et streaming. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Video?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Video) |
| [NewLife.Map](https://github.com/NewLifeX/NewLife.Map) | Interface unifiée pour Baidu, AMap, Tencent et Tianditu avec géocodage et conversion de coordonnées. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Map?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Map) |
| [NewLife.IP](https://github.com/NewLifeX/NewLife.IP) | Géolocalisation IPv4 avec une base de données hors ligne mappée en mémoire et une API en ligne en secours. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IP?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IP) |
| [NewLife.Holiday](https://github.com/NewLifeX/NewLife.Holiday) | Bibliothèque d'identification des jours fériés chinois et des jours travaillés ajustés, avec données annuelles intégrées et prise en charge des fêtes lunaires, entièrement hors ligne. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Holiday?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Holiday) |
| **** | | |
| [CrazyCoder](https://github.com/NewLifeX/XCoder) | Boîte à outils du développeur : réseau, port série, cryptographie, regex, Modbus et MQTT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCoder?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCoder) |
| [NewLife.UnitTest](https://github.com/NewLifeX/NewLife.UnitTest) | Extensions de tests unitaires : classes de base, tests pilotés par les données et aides à l'injection de dépendances. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.UnitTest?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.UnitTest) |
| [GitCandy](https://github.com/NewLifeX/GitCandy) | Système de gestion de code source Git auto-hébergé. | — |
| [LuckyClover](https://github.com/NewLifeX/LuckyClover) | Installe automatiquement le runtime .NET correspondant lorsqu'il est lancé depuis un hôte plus ancien. | — |

> Les badges indiquent le paquet principal de chaque projet ; les paquets de thèmes, d'extensions et satellites sont répertoriés sur leurs pages NuGet. Les plus de 30 paquets non listés ici (FTP, LoRa, extensions Office, pilotes de protocoles, etc.) sont disponibles dans l'[organisation NewLifeX](https://github.com/NewLifeX) et sur [newlifex.com](https://newlifex.com).
## Documentation et exemples

| Document | Description |
| --- | --- |
| [Exigences](Doc/需求文档.md) | Vision, objectifs et découpage des modules |
| [Liste des fonctionnalités](Doc/模块清单.md) | 33 fonctionnalités suivies en implémentation, tests et commentaires |
| [Architecture](Doc/架构设计.md) | Couches, flux d'entraînement et de scoring, décisions de conception |
| [Analyse concurrentielle](Doc/竞品分析.md) | Comparaison avec ML.NET, LightGBM.NET, ONNX Runtime et autres |
| [Journal des modifications](Doc/ChangeLog.md) | Historique des versions |
| [MLDemo](Samples/MLDemo) | Exemple exécutable : classification synthétique d'iris et régression linéaire |

## Contribuer

```bash
dotnet build -c Release
dotnet test -c Release
dotnet pack -c Release -o out
```

Les pull requests sont bienvenues. Lisez l'[Architecture](Doc/架构设计.md) avant de modifier les contrats principaux et gardez les types tiers hors des API publiques.

## Équipe

<img src="https://newlifex.com/logo.png" width="48" align="right" alt="NewLife" />

Fondée en 2002, l'équipe NewLife œuvre depuis plus de deux décennies à l'écosystème .NET et IoT, maintient près de 100 projets open source et fournit des solutions intégrées matériel-logiciel pour les secteurs de l'électricité, de la logistique, de la santé, du contrôle industriel et d'Internet.

Site web : https://newlifex.com · Organisation open source : https://github.com/NewLifeX

## Licence

[MIT](LICENSE) Licence
