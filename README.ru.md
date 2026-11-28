# NewLife.ML - машинное обучение для .NET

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
🌐 [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [日本語](README.ja.md) | [Français](README.fr.md) | [Português](README.pt.md) | [한국어](README.ko.md) | [العربية](README.ar.md)
<!-- lang:end -->

Машинное обучение для .NET: превращайте таблицы баз данных и потоки событий в готовые к развёртыванию модели классификации, регрессии, мультилейбл, ранжирования, кластеризации, обнаружения аномалий, прогноза временных рядов и анализа выживаемости — плюс ONNX-инференс для внешних моделей, в несколько строк кода.

Источник: https://github.com/NewLifeX/NewLife.ML  
NuGet: `NewLife.ML` · `NewLife.ML.LightGbm` · `NewLife.ML.Onnx`

> ℹ️ Эта русская версия поддерживается вместе с [English README](README.md); при расхождениях приоритет имеет английская версия.

- [Быстрый старт](#быстрый-старт)
- [Возможности](#возможности)
- [Карта экосистемы](#карта-экосистемы)
- [Документация и примеры](#документация-и-примеры)

## Быстрый старт

```bash
dotnet add package NewLife.ML.LightGbm
```

```csharp
using NewLife.ML;
using NewLife.ML.LightGbm;

// 1. Соберите frame из любой таблицы: один столбец на признак, один столбец для метки
var frame = new MlFrame();
frame.AddColumn("Amount", amounts)
     .AddColumn("Visits", visits)
     .AddColumn("Churn", churn);

// 2. Обучите модель и прочитайте метрики из возвращённых метаданных
var trainer = new LightGbmTrainer();
var info = trainer.Train(frame, "Churn", new MlTrainerOptions
{
    Task = MlTask.BinaryClassification,
    ValidationRatio = 0.2,
});
var accuracy = info.Metrics["Accuracy"];
Console.WriteLine($"Features={String.Join(",", info.FeatureNames)} Accuracy={accuracy:F3}");

// 3. Оцените новые строки и сохраните модель в один файл
var sample = new MlFrame().AddColumn("Amount", [128.5]).AddColumn("Visits", [7]);
var prediction = trainer.Predict(sample);
Console.WriteLine($"Churn={prediction.Label} P={prediction.GetScore(1):F3}");

trainer.Model.Save("churn.model");

// 4. Загрузите модель в другом процессе и продолжайте прогнозировать
var model = new LightGbmModel();
model.Load("churn.model");
var predictions = new LightGbmPredictor(model).PredictBatch(sample);
```

## Почему NewLife.ML

- **Четыре шага без лишней обвязки**: собрать frame, обучить, оценить, сохранить. В бизнес-коде нет Schema, Estimator или Tensor.
- **Метаданные путешествуют вместе с моделью**: имена признаков, имя метки, версия и метрики хранятся в файле модели, поэтому загруженная модель сама себя описывает.
- **Алгоритм за контрактом**: `IMlTrainer` и `IMlPredictor` удерживают LightGBM вне вашего кода; смена движка не затрагивает вызывающий код.
- **Ядро без зависимостей**: `NewLife.ML` зависит только от NewLife.Core и работает от .NET Framework 4.6.1 до .NET 11; нативная библиотека LightGBM есть только в пакете-адаптере.

## Возможности

<details>
<summary><b>Данные</b> (4 пункта)</summary>

| Возможность | Что вы получаете |
| ----------- | ---------------- |
| Колоночный frame | `MlFrame` хранит по одному `Double[]` на столбец, как таблицы из баз данных и Excel |
| Проверка столбцов | Пустые имена, дубликаты и разная длина сразу дают ошибку вместо тихого смещения |
| Доступ к столбцам | `GetColumn`, `TryGetColumn`, `GetColumnIndex`, `GetRow`, `ToArray` |
| Метка как обычный столбец | Метка остаётся обычным столбцом и выбирается по имени при обучении |

</details>

<details>
<summary><b>Обучение</b> (6 пунктов)</summary>

| Возможность | Что вы получаете |
| ----------- | ---------------- |
| Единый контракт обучения | `IMlTrainer.Train(frame, labelColumn, options)` возвращает метаданные, а не непрозрачный объект |
| Бинарная классификация | Градиентный бустинг LightGBM с калиброванными вероятностями |
| Многоклассовая классификация | Вектор вероятностей по классам, имена классов задаёт вызывающий код |
| Регрессия | Прогнозирование непрерывной цели с той же формой API |
| Воспроизводимое разбиение | Разбиение валидации с seed; при доле 0 оценка идёт на обучающем наборе |
| Проверка меток | Бинарные метки должны быть 0/1, многоклассовые — целыми от 0 в допустимом диапазоне |

</details>

<details>
<summary><b>Оценка</b> (4 пункта)</summary>

| Возможность | Что вы получаете |
| ----------- | ---------------- |
| Метрики классификации | Accuracy, precision, recall, F1 и полная матрица ошибок |
| Бинарная AUC | Ранговая площадь ROC с обработкой равных оценок |
| Метрики регрессии | MAE, MSE, RMSE и R² |
| Метрики в метаданных | Результаты пишутся в `MlModelInfo.Metrics` со стабильными ключами для отчётов |

</details>

<details>
<summary><b>Модель</b> (4 пункта)</summary>

| Возможность | Что вы получаете |
| ----------- | ---------------- |
| Модель в одном файле | Магический заголовок + JSON метаданных + данные модели; скопируйте файл и разверните |
| Доступ через поток и файл | `Save(Stream)`, `Load(Stream)` и перегрузки с путём |
| Самодокументируемые метаданные | Имя, задача, версия, имена признаков, имя метки, время создания и метрики |
| Согласованность загрузки | Прогнозы после сохранения и загрузки совпадают с моделью в памяти |

</details>

<details>
<summary><b>Скоринг</b> (4 пункта)</summary>

| Возможность | Что вы получаете |
| ----------- | ---------------- |
| Скоринг одной строки | `Predict` берёт первую строку frame |
| Пакетный скоринг | `PredictBatch` сохраняет порядок вывода таким же, как порядок ввода |
| Структурированные результаты | `MlPrediction` содержит оценки, предсказанную метку и значение регрессии |
| Проверка признаков | Перед запуском прогнозы сверяют столбцы признаков с метаданными модели |

</details>

<details>
<summary><b>Адаптеры</b> (4 пункта)</summary>

| Возможность | Что вы получаете |
| ----------- | ---------------- |
| Пакет LightGBM | `NewLife.ML.LightGbm` добавляет обучение на градиентном бустинге для всех трёх задач |
| Чистый публичный API | В публичных сигнатурах нет типов Microsoft.ML |
| Представление данных во время выполнения | `MlFrame` преобразуется в `IDataView` с метками Boolean, Key или Single в зависимости от задачи |
| Изоляция нативной части | Нативный бинарник LightGBM подключается только пакетом-адаптером |

</details>

<details>
<summary><b>Возможности</b> (все реализованы)</summary>

| Возможность | Что вы получаете |
| ----------- | ---------------- |
| Мультилейбл-классификация | Бинарные модели one-vs-rest с порогами по каждому метке и micro/macro-метриками |
| Ранжирование | Pointwise-обучение с разбиением по группам, NDCG@K и MAP |
| Кластеризация и PCA | KMeans, DBSCAN с пометкой шума, PCA с долей объяснённой дисперсии |
| Обнаружение аномалий | Isolation forest, правила 3σ/IQR, поиск всплесков/падений/дрейфа и PR-AUC |
| Прогноз временных рядов | Разбиение по времени, ARIMA(p,d,0), экспоненциальное сглаживание, лаговые признаки и интервалы |
| Инженерия признаков | Пропуски, кодирование, масштабирование, биннинг и WOE/IV, сохраняются вместе с моделью |
| Объяснимость | Перестановочная важность, частичная зависимость и вклад через окклюзию |
| Анализ выживаемости | Cox PH с цензурированием, C-index и кривые Каплана—Мейера |
| ONNX-инференс | Повторное использование текстовых, графических, аудио- и глубоких моделей без обучения в .NET |
| Сопоставление сущностей | Списки сущностей/POCO в `MlFrame` и запись прогнозов обратно |
| Доступ к данным и профилирование | Импорт DataTable, IDataReader и CSV, вывод типов с авто-кодированием и профиль качества данных: пропуски, выбросы, дубликаты и утечка |
| Надёжность обучения | Случайное, стратифицированное, групповое и временное разбиение; веса образцов и классов; ранняя остановка; сравнение с базовой моделью; прогресс и отмена; проверка отпечатка; поиск по сетке и случайный поиск |
| Оценка и решения | Калибровка вероятностей, выбор порога, кривые ROC/PR/Lift/калибровки, групповые метрики с доверительными интервалами, KS/Gini/Lift и интервалы регрессии |
| Мониторинг и управление | Дрейф признаков и прогнозов (PSI/KS/Wasserstein), тренды деградации, карточки моделей, сравнение моделей, индекс/сравнение/откат версий и проверка SHA256 |
| Прогнозирование и поставка | Панельный прогноз, STL-разложение, точки изменения, авто-подбор порядка ARIMA, интервалы остатков, контрфактические рекомендации, экспорт scorecard и LambdaRank |

</details>

## Карта экосистемы

NewLife — это многоуровневая экосистема независимо версионируемых open-source проектов. Карта ниже дословно используется во всех репозиториях NewLife; каждый проект ссылается на свой репозиторий и свой основной пакет NuGet.

| Проект | Что делает | Загрузки |
| --- | --- | --- |
| **Основа** | | |
| [NewLife.Core](https://github.com/NewLifeX/X) | Логирование, конфигурация, кэширование, сеть, сериализация, планирование и APM-трассировка. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Core?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Core) |
| [NewLife.XCode](https://github.com/NewLifeX/NewLife.XCode) | Промежуточное ПО данных: отдельные таблицы масштаба десятков миллиардов строк, автоматическое секционирование, разделение чтения и записи, более 10 баз данных. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCode?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCode) |
| [NewLife.Net](https://github.com/NewLifeX/NewLife.Net) | Высокопроизводительная сетевая библиотека: 1,77M pps / 14,5 Гбит/с на машину (TCP 1KB, 2026-10), 4M долгоживущих TCP-соединений. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Net?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Net) |
| [NewLife.Remoting](https://github.com/NewLifeX/NewLife.Remoting) | Протокольная связь и RPC-фреймворк для клиент-серверных приложений и IoT-устройств. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Remoting?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Remoting) |
| [NewLife.Agent](https://github.com/NewLifeX/NewLife.Agent) | Устанавливает .NET-приложения как демоны ОС: службы Windows и systemd в Linux. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Agent?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Agent) |
| [NewLife.Templates](https://github.com/NewLifeX/NewLife.Zero) | Шаблоны проектов `dotnet new` для консоли, web, API, службы, данных и IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Templates?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Templates) |
| **Данные и обмен сообщениями** | | |
| [NewLife.Redis](https://github.com/NewLifeX/NewLife.Redis) | Клиент Redis с микросекундной задержкой, миллионами операций в секунду и встроенными очередями сообщений. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Redis?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Redis) |
| [NewLife.RocketMQ](https://github.com/NewLifeX/NewLife.RocketMQ) | Полностью управляемый клиент RocketMQ для Apache RocketMQ и Alibaba Cloud Message Queue. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.RocketMQ?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.RocketMQ) |
| [NewLife.MQTT](https://github.com/NewLifeX/NewLife.MQTT) | Клиент и сервер MQTT, включая подключение к Alibaba Cloud IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MQTT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MQTT) |
| [NewLife.NovaDb](https://github.com/NewLifeX/NewLife.NovaDb) | Гибридная база данных на C#: встроенная или сетевая, реляционная, временных рядов, очередь сообщений и KV в одном. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.NovaDb?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.NovaDb) |
| [NewLife.MySql](https://github.com/NewLifeX/NewLife.MySql) | Драйвер MySql и вспомогательный слой на основе стека данных NewLife. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MySql?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MySql) |
| [NewLife.TDengine](https://github.com/NewLifeX/NewLife.TDengine) | Полностью управляемый драйвер TDengine ADO.NET с транспортами REST, WebSocket и нативного RPC, без нативных зависимостей. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.TDengine?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.TDengine) |
| [NewLife.Presto](https://github.com/NewLifeX/NewLife.Presto) | Чистый C#-драйвер Presto/Trino ADO.NET без сторонних зависимостей с интеграцией с XCode ORM. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Presto?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Presto) |
| **Web, ИИ и распределённые системы** | | |
| [NewLife.Cube](https://github.com/NewLifeX/NewLife.Cube) | Фреймворк быстрой разработки админ-платформ: права, SSO, сервер OAuth и CRUD-скаффолдинг. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube) |
| [NewLife.Cube.React](https://github.com/NewLifeX/NewLife.Cube.React) | Пример разделённого фронтенда для Cube: сервер WebAPI со Swagger и клиенты React, Vue и Blazor. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube.React?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube.React) |
| [Stardust](https://github.com/NewLifeX/Stardust) | Распределённая сервисная платформа: управление узлами, APM, центр конфигурации, реестр и центр публикации. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Stardust?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Stardust) |
| [AntJob](https://github.com/NewLifeX/AntJob) | Распределённая платформа задач и планирования данных в реальном времени с секционированием, повторами и дозаполнением. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AntJob?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AntJob) |
| **Промышленность и IoT** | | |
| [NewLife.AI](https://github.com/NewLifeX/NewLife.AI) | Единый клиент для 46 поставщиков LLM плюс ChatAI — готовое веб-приложение для чата. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AI?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AI) |
| [NewLife.Imaging](https://github.com/NewLifeX/NewLife.Imaging) | Полностью управляемая основа обработки изображений: пиксельная модель, контракты кодеков, отрисовка и метаданные без нативных зависимостей. | — |
| [NewLife.Vision](https://github.com/NewLifeX/NewLife.Vision) | Алгоритмы компьютерного зрения: OCR, штрихкоды, обнаружение объектов и распознавание лиц на базе NewLife.Imaging. | — |
| [NewLife.ML](https://github.com/NewLifeX/NewLife.ML) | Табличное машинное обучение для .NET: превращайте таблицы баз данных и листы Excel в готовые к развёртыванию модели прогнозирования и классификации. | — |
| **Телематика транспорта** | | |
| [NewLife.IoT](https://github.com/NewLifeX/NewLife.IoT) | Стандартная библиотека IoT, определяющая контракты протоколов и абстракции устройств. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IoT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IoT) |
| [NewLife.Modbus](https://github.com/NewLifeX/NewLife.Modbus) | Реализация Modbus TCP/RTU/ASCII поверх NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Modbus?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Modbus) |
| [NewLife.Siemens](https://github.com/NewLifeX/NewLife.Siemens) | Протокол Siemens PLC поверх NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Siemens?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Siemens) |
| [NewLife.Omron](https://github.com/NewLifeX/NewLife.Omron) | Протокол Omron PLC поверх NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Omron?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Omron) |
| [NewLife.Melsec](https://github.com/NewLifeX/NewLife.Melsec) | Протокол Mitsubishi Melsec PLC поверх NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Melsec?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Melsec) |
| [NewLife.Schneider](https://github.com/NewLifeX/NewLife.Schneider) | Драйвер связи с ПЛК Schneider на основе Modbus TCP. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Schneider?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Schneider) |
| [NewLife.OPC](https://github.com/NewLifeX/NewLife.OPC) | Клиент OPC для доступа к промышленным данным. | — |
| [NewLife.BACnet](https://github.com/NewLifeX/NewLife.BACnet) | Стек протокола автоматизации зданий BACnet. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.BACnet?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.BACnet) |
| [NewLife.LoRa](https://github.com/NewLifeX/NewLife.LoRa) | Протокол LoRaWAN для энергоэффективных IoT-сетей дальнего действия. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.LoRa?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.LoRa) |
| [ZeroIoT](https://github.com/NewLifeX/ZeroIoT) | Лёгкая open-source платформа IoT с управлением шлюзами и устройствами. | — |
| **Доменные компоненты** | | |
| [NewLife.JT808](https://github.com/NewLifeX/NewLife.JT808) | Протокол позиционирования транспорта JT/T 808: более 70 типов сообщений, 2011/2013/2019. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT808?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT808) |
| [NewLife.JT809](https://github.com/NewLifeX/NewLife.JT809) | Межплатформенный протокол JT/T 809 для органов управления транспортом. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT809?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT809) |
| [NewLife.JT1078](https://github.com/NewLifeX/NewLife.JT1078) | Автомобильное видео JT/T 1078: разбор RTP, ремультиплексирование в FLV/fMP4 и прямая трансляция. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT1078?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT1078) |
| **Инструменты и продукты** | | |
| [NewLife.Office](https://github.com/NewLifeX/NewLife.Office) | Один пакет для Excel, Word, PPT, PDF и более 15 форматов документов. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Office?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Office) |
| [NewLife.Audio](https://github.com/NewLifeX/NewLife.Audio) | Кроссплатформенное аудио: кодеки, ввод-вывод устройств, DSP, контейнеры и потоковая передача. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Audio?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Audio) |
| [NewLife.Video](https://github.com/NewLifeX/NewLife.Video) | Видеокодеки, форматы контейнеров, обработка кадров и потоковая передача. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Video?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Video) |
| [NewLife.Map](https://github.com/NewLifeX/NewLife.Map) | Единый интерфейс к Baidu, AMap, Tencent и Tianditu с геокодированием и преобразованием координат. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Map?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Map) |
| [NewLife.IP](https://github.com/NewLifeX/NewLife.IP) | Геолокация IPv4 с офлайн-базой, отображаемой в память, и онлайн-API как резервом. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IP?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IP) |
| [NewLife.Holiday](https://github.com/NewLifeX/NewLife.Holiday) | Библиотека определения китайских праздников и перенесённых рабочих дней со встроенными годовыми данными и поддержкой лунных праздников, полностью офлайн. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Holiday?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Holiday) |
| **** | | |
| [CrazyCoder](https://github.com/NewLifeX/XCoder) | Инструменты разработчика: сеть, последовательный порт, шифрование, регулярные выражения, Modbus и MQTT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCoder?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCoder) |
| [NewLife.UnitTest](https://github.com/NewLifeX/NewLife.UnitTest) | Расширения модульных тестов: базовые классы, тесты на основе данных и помощники внедрения зависимостей. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.UnitTest?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.UnitTest) |
| [GitCandy](https://github.com/NewLifeX/GitCandy) | Самостоятельно размещаемая система управления исходным кодом Git. | — |
| [LuckyClover](https://github.com/NewLifeX/LuckyClover) | Автоматически устанавливает подходящую среду выполнения .NET при запуске на старом хосте. | — |

> Бейджи показывают основной пакет каждого проекта; пакеты тем, расширений и сателлитов перечислены на соответствующих страницах NuGet. Более 30 пакетов, не перечисленных здесь (FTP, LoRa, расширения Office, драйверы протоколов и другие), доступны в [организации NewLifeX](https://github.com/NewLifeX) и на [newlifex.com](https://newlifex.com).
## Документация и примеры

| Документ | Описание |
| --- | --- |
| [Требования](Doc/需求文档.md) | Видение, цели и разбиение на модули |
| [Список функций](Doc/模块清单.md) | 33 функции с отслеживанием реализации, тестов и комментариев |
| [Архитектура](Doc/架构设计.md) | Уровни, потоки обучения и скоринга, проектные решения |
| [Конкурентный анализ](Doc/竞品分析.md) | Сравнение с ML.NET, LightGBM.NET, ONNX Runtime и другими |
| [Журнал изменений](Doc/ChangeLog.md) | История версий |
| [MLDemo](Samples/MLDemo) | Запускаемый пример: синтетическая классификация ирисов и линейная регрессия |

## Участие в проекте

```bash
dotnet build -c Release
dotnet test -c Release
dotnet pack -c Release -o out
```

Мы приветствуем pull request. Перед изменением основных контрактов прочитайте [Архитектуру](Doc/架构设计.md) и не выносите сторонние типы в публичные API.

## Команда

<img src="https://newlifex.com/logo.png" width="48" align="right" alt="NewLife" />

Команда NewLife основана в 2002 году. Более двух десятилетий она развивает экосистему .NET и IoT, поддерживает около 100 открытых проектов и поставляет интегрированные программно-аппаратные решения для энергетики, логистики, здравоохранения, промышленной автоматизации и интернет-отрасли.

Сайт: https://newlifex.com · Организация с открытым кодом: https://github.com/NewLifeX

## Лицензия

[MIT](LICENSE) Лицензия
