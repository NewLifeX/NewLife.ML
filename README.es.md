# NewLife.ML - Aprendizaje automático para .NET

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
🌐 [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Deutsch](README.de.md) | [日本語](README.ja.md) | [Français](README.fr.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [한국어](README.ko.md) | [العربية](README.ar.md)
<!-- lang:end -->

Aprendizaje automático para .NET: convierta tablas de bases de datos y flujos de eventos en modelos desplegables de clasificación, regresión, multietiqueta, ranking, agrupamiento, detección de anomalías, pronóstico de series y análisis de supervivencia — además de inferencia ONNX para modelos externos, con unas pocas líneas de código.

Fuente: https://github.com/NewLifeX/NewLife.ML  
NuGet: `NewLife.ML` · `NewLife.ML.LightGbm` · `NewLife.ML.Onnx`

> ℹ️ Esta versión en español se mantiene junto al [English README](README.md); si ambas difieren, prevalece la versión en inglés.

- [Inicio rápido](#inicio-rápido)
- [Características](#características)
- [Mapa del ecosistema](#mapa-del-ecosistema)
- [Documentación y ejemplos](#documentación-y-ejemplos)

## Inicio rápido

```bash
dotnet add package NewLife.ML.LightGbm
```

```csharp
using NewLife.ML;
using NewLife.ML.LightGbm;

// 1. Cree un frame desde cualquier tabla: una columna por característica y una columna para la etiqueta
var frame = new MlFrame();
frame.AddColumn("Amount", amounts)
     .AddColumn("Visits", visits)
     .AddColumn("Churn", churn);

// 2. Entrene y lea las métricas de los metadatos devueltos
var trainer = new LightGbmTrainer();
var info = trainer.Train(frame, "Churn", new MlTrainerOptions
{
    Task = MlTask.BinaryClassification,
    ValidationRatio = 0.2,
});
var accuracy = info.Metrics["Accuracy"];
Console.WriteLine($"Features={String.Join(",", info.FeatureNames)} Accuracy={accuracy:F3}");

// 3. Puntúe nuevas filas y guarde el modelo en un solo archivo
var sample = new MlFrame().AddColumn("Amount", [128.5]).AddColumn("Visits", [7]);
var prediction = trainer.Predict(sample);
Console.WriteLine($"Churn={prediction.Label} P={prediction.GetScore(1):F3}");

trainer.Model.Save("churn.model");

// 4. Recargue el modelo en otro proceso y siga prediciendo
var model = new LightGbmModel();
model.Load("churn.model");
var predictions = new LightGbmPredictor(model).PredictBatch(sample);
```

## Por qué NewLife.ML

- **Cuatro pasos, sin tuberías**: cree un frame, entrene, puntúe y guarde. Sin Schema, Estimator ni Tensor en el código de negocio.
- **Los metadatos viajan con el modelo**: los nombres de características, el nombre de la etiqueta, la versión y las métricas se guardan dentro del archivo del modelo, por lo que un modelo recargado se describe a sí mismo.
- **El algoritmo detrás de un contrato**: `IMlTrainer` e `IMlPredictor` mantienen LightGBM fuera de su código; cambiar el motor no toca a los llamadores.
- **Núcleo sin dependencias**: `NewLife.ML` solo depende de NewLife.Core y se ejecuta desde .NET Framework 4.6.1 hasta .NET 11; la biblioteca nativa de LightGBM solo vive en el paquete adaptador.

## Características

<details>
<summary><b>Datos</b> (4 elementos)</summary>

| Capacidad | Qué aporta |
| --------- | ---------- |
| Frame orientado a columnas | `MlFrame` almacena un `Double[]` por columna, igual que las tablas leídas de bases de datos y Excel |
| Validación de columnas | Nombres vacíos, duplicados y longitudes distintas fallan de inmediato en lugar de desalinearse en silencio |
| Acceso a columnas | `GetColumn`, `TryGetColumn`, `GetColumnIndex`, `GetRow`, `ToArray` |
| Etiqueta como columna | La etiqueta sigue siendo una columna normal y se selecciona por nombre al entrenar |

</details>

<details>
<summary><b>Entrenamiento</b> (6 elementos)</summary>

| Capacidad | Qué aporta |
| --------- | ---------- |
| Un contrato de entrenamiento | `IMlTrainer.Train(frame, labelColumn, options)` devuelve metadatos, no un objeto opaco |
| Clasificación binaria | Árboles potenciados de LightGBM con probabilidades calibradas |
| Clasificación multiclase | Vector de probabilidad por clase, con nombres de clase proporcionados por el llamador |
| Regresión | Predicción de un objetivo continuo con la misma forma de API |
| División reproducible | División de validación con semilla; fije la proporción en 0 para evaluar sobre el conjunto de entrenamiento |
| Protección de etiquetas | Las etiquetas binarias deben ser 0/1; las multiclase deben ser enteros desde 0 dentro del rango |

</details>

<details>
<summary><b>Evaluación</b> (4 elementos)</summary>

| Capacidad | Qué aporta |
| --------- | ---------- |
| Métricas de clasificación | Exactitud, precisión, exhaustividad, F1 y matriz de confusión completa |
| AUC binaria | Área ROC basada en rangos con manejo de empates |
| Métricas de regresión | MAE, MSE, RMSE y R² |
| Métricas en metadatos | Los resultados se escriben en `MlModelInfo.Metrics` con claves estables para informes |

</details>

<details>
<summary><b>Modelo</b> (4 elementos)</summary>

| Capacidad | Qué aporta |
| --------- | ---------- |
| Modelo en un archivo | Cabecera mágica + JSON de metadatos + carga del modelo; copie el archivo y despliegue |
| Acceso por flujo y archivo | `Save(Stream)`, `Load(Stream)` y sobrecargas por ruta |
| Metadatos autodescriptivos | Nombre, tarea, versión, nombres de características, nombre de etiqueta, fecha de creación y métricas |
| Consistencia al cargar | Las predicciones tras guardar y cargar coinciden con el modelo en memoria |

</details>

<details>
<summary><b>Puntuación</b> (4 elementos)</summary>

| Capacidad | Qué aporta |
| --------- | ---------- |
| Puntuación de una fila | `Predict` toma la primera fila de un frame |
| Puntuación por lotes | `PredictBatch` mantiene el orden de salida idéntico al de entrada |
| Resultados estructurados | `MlPrediction` contiene puntuaciones, etiqueta predicha y valor de regresión |
| Comprobación de características | Las predicciones validan las columnas de características contra los metadatos antes de ejecutarse |

</details>

<details>
<summary><b>Adaptadores</b> (4 elementos)</summary>

| Capacidad | Qué aporta |
| --------- | ---------- |
| Paquete LightGBM | `NewLife.ML.LightGbm` añade entrenamiento con árboles potenciados para las tres tareas |
| API pública limpia | Ningún tipo de Microsoft.ML aparece en las firmas públicas |
| Vista de datos en tiempo de ejecución | `MlFrame` se adapta a `IDataView` con etiquetas Boolean, Key o Single según la tarea |
| Aislamiento nativo | El binario nativo de LightGBM solo lo incorpora el paquete adaptador |

</details>

<details>
<summary><b>Capacidades</b> (todas entregadas)</summary>

| Capacidad | Qué obtiene |
| --------- | ----------- |
| Clasificación multietiqueta | Modelos binarios uno-contra-resto con umbrales por etiqueta y métricas micro/macro |
| Ranking | Aprendizaje pointwise con división por grupos, NDCG@K y MAP |
| Agrupamiento y PCA | KMeans, DBSCAN con marca de ruido y PCA con varianza explicada |
| Detección de anomalías | Isolation forest, reglas 3σ/IQR, detección de picos/caídas/deriva y PR-AUC |
| Pronóstico de series | Divisiones temporales, ARIMA(p,d,0), suavizado exponencial, rezagos e intervalos |
| Ingeniería de características | Valores faltantes, codificaciones, escalado, binning y WOE/IV, guardados con el modelo |
| Explicabilidad | Importancia por permutación, dependencia parcial y contribuciones por oclusión |
| Análisis de supervivencia | Cox PH con censura, C-index y curvas de Kaplan-Meier |
| Puntuación ONNX | Reutiliza modelos de texto, imagen, audio y profundos sin entrenarlos en .NET |
| Mapeo de entidades | Listas de entidades/POCO a `MlFrame` con predicciones escritas de vuelta |
| Acceso y perfilado de datos | Importación de DataTable, IDataReader y CSV, inferencia de tipos con codificación automática y perfil de salud de datos para faltantes, atípicos, duplicados y fuga |
| Fiabilidad del entrenamiento | Divisiones aleatorias, estratificadas, por grupos y temporales; pesos de muestra y clase; parada temprana; comparación con línea base; progreso y cancelación; verificación de huella; búsqueda en rejilla y aleatoria |
| Evaluación y decisiones | Calibración de probabilidades, selección de umbral, curvas ROC/PR/Lift/calibración, métricas por grupo con intervalos de confianza, KS/Gini/Lift e intervalos de regresión |
| Monitoreo y gobernanza | Deriva de características y predicciones (PSI/KS/Wasserstein), tendencias de deterioro, fichas de modelo, comparación de modelos, índice/comparación/rollback de versiones y verificación SHA256 |
| Pronóstico y entrega | Pronóstico por panel, descomposición STL, puntos de cambio, orden ARIMA automático, intervalos de residuos, sugerencias contrafactuales, exportación de scorecard y LambdaRank |

</details>

## Mapa del ecosistema

NewLife es un ecosistema por capas de proyectos de código abierto con versionado independiente. El mapa siguiente se comparte literalmente en todos los repositorios de NewLife; cada proyecto enlaza a su repositorio y a su paquete principal de NuGet.

| Proyecto | Qué hace | Descargas |
| --- | --- | --- |
| **Fundamentos** | | |
| [NewLife.Core](https://github.com/NewLifeX/X) | Registro de logs, configuración, caché, red, serialización, programación de tareas y seguimiento APM. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Core?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Core) |
| [NewLife.XCode](https://github.com/NewLifeX/NewLife.XCode) | Middleware de datos: tablas únicas a escala de decenas de miles de millones, particionado automático, separación lectura/escritura y más de 10 bases de datos. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCode?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCode) |
| [NewLife.Net](https://github.com/NewLifeX/NewLife.Net) | Biblioteca de red de alto rendimiento: 1,77 M pps / 14,5 Gbps en una máquina (TCP 1KB, 2026-10), 4 M conexiones TCP persistentes. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Net?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Net) |
| [NewLife.Remoting](https://github.com/NewLifeX/NewLife.Remoting) | Framework de comunicación por protocolo y RPC para aplicaciones cliente/servidor y dispositivos IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Remoting?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Remoting) |
| [NewLife.Agent](https://github.com/NewLifeX/NewLife.Agent) | Instala aplicaciones .NET como demonios del sistema operativo: servicios de Windows y systemd de Linux. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Agent?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Agent) |
| [NewLife.Templates](https://github.com/NewLifeX/NewLife.Zero) | Plantillas de proyecto `dotnet new` para consola, web, API, servicio, datos e IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Templates?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Templates) |
| **Datos y mensajería** | | |
| [NewLife.Redis](https://github.com/NewLifeX/NewLife.Redis) | Cliente Redis con latencia de microsegundos, millones de operaciones por segundo y colas de mensajes integradas. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Redis?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Redis) |
| [NewLife.RocketMQ](https://github.com/NewLifeX/NewLife.RocketMQ) | Cliente RocketMQ totalmente administrado para Apache RocketMQ y Alibaba Cloud Message Queue. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.RocketMQ?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.RocketMQ) |
| [NewLife.MQTT](https://github.com/NewLifeX/NewLife.MQTT) | Cliente y servidor MQTT, incluida la conectividad con Alibaba Cloud IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MQTT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MQTT) |
| [NewLife.NovaDb](https://github.com/NewLifeX/NewLife.NovaDb) | Base de datos híbrida en C#: embebida o en red, relacional, series temporales, cola de mensajes y KV en una sola. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.NovaDb?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.NovaDb) |
| [NewLife.MySql](https://github.com/NewLifeX/NewLife.MySql) | Controlador y capa de ayuda de MySql construidos sobre la pila de datos de NewLife. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MySql?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MySql) |
| [NewLife.TDengine](https://github.com/NewLifeX/NewLife.TDengine) | Controlador TDengine ADO.NET totalmente gestionado con transportes REST, WebSocket y RPC nativo, sin dependencia nativa. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.TDengine?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.TDengine) |
| [NewLife.Presto](https://github.com/NewLifeX/NewLife.Presto) | Controlador Presto/Trino ADO.NET en C# puro, sin dependencias de terceros e integrado con XCode ORM. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Presto?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Presto) |
| **Web, IA y distribuido** | | |
| [NewLife.Cube](https://github.com/NewLifeX/NewLife.Cube) | Framework rápido para plataformas de administración: permisos, SSO, servidor OAuth y andamiaje CRUD. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube) |
| [NewLife.Cube.React](https://github.com/NewLifeX/NewLife.Cube.React) | Ejemplo de front-end desacoplado para Cube: backend WebAPI con Swagger y clientes React, Vue y Blazor. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube.React?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube.React) |
| [Stardust](https://github.com/NewLifeX/Stardust) | Plataforma distribuida de servicios: gestión de nodos, APM, centro de configuración, registro y centro de despliegues. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Stardust?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Stardust) |
| [AntJob](https://github.com/NewLifeX/AntJob) | Plataforma de tareas distribuidas y programación de datos en tiempo real con particionado, reintentos y relleno histórico. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AntJob?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AntJob) |
| **Industrial e IoT** | | |
| [NewLife.AI](https://github.com/NewLifeX/NewLife.AI) | Cliente unificado para 46 proveedores de LLM más ChatAI, una aplicación web de chat lista para usar. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AI?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AI) |
| [NewLife.Imaging](https://github.com/NewLifeX/NewLife.Imaging) | Base de imágenes totalmente gestionada: modelo de píxeles, contratos de códecs, dibujo y metadatos sin dependencias nativas. | — |
| [NewLife.Vision](https://github.com/NewLifeX/NewLife.Vision) | Algoritmos de visión: OCR, códigos de barras, detección de objetos y reconocimiento facial sobre NewLife.Imaging. | — |
| [NewLife.ML](https://github.com/NewLifeX/NewLife.ML) | Aprendizaje automático tabular para .NET: convierta tablas de bases de datos y hojas de Excel en modelos de predicción y clasificación desplegables. | — |
| **Telemática de vehículos** | | |
| [NewLife.IoT](https://github.com/NewLifeX/NewLife.IoT) | Biblioteca estándar de IoT que define contratos de protocolo y abstracciones de dispositivos. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IoT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IoT) |
| [NewLife.Modbus](https://github.com/NewLifeX/NewLife.Modbus) | Implementación de Modbus TCP/RTU/ASCII sobre NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Modbus?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Modbus) |
| [NewLife.Siemens](https://github.com/NewLifeX/NewLife.Siemens) | Protocolo para PLC Siemens sobre NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Siemens?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Siemens) |
| [NewLife.Omron](https://github.com/NewLifeX/NewLife.Omron) | Protocolo para PLC Omron sobre NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Omron?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Omron) |
| [NewLife.Melsec](https://github.com/NewLifeX/NewLife.Melsec) | Protocolo para PLC Mitsubishi Melsec sobre NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Melsec?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Melsec) |
| [NewLife.Schneider](https://github.com/NewLifeX/NewLife.Schneider) | Controlador de comunicación PLC Schneider basado en Modbus TCP. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Schneider?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Schneider) |
| [NewLife.OPC](https://github.com/NewLifeX/NewLife.OPC) | Cliente OPC para el acceso a datos industriales. | — |
| [NewLife.BACnet](https://github.com/NewLifeX/NewLife.BACnet) | Pila de protocolo BACnet para la automatización de edificios. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.BACnet?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.BACnet) |
| [NewLife.LoRa](https://github.com/NewLifeX/NewLife.LoRa) | Protocolo LoRaWAN de baja potencia y amplia área para conectividad IoT de largo alcance. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.LoRa?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.LoRa) |
| [ZeroIoT](https://github.com/NewLifeX/ZeroIoT) | Plataforma IoT de código abierto y ligera con gestión de pasarelas y dispositivos. | — |
| **Componentes de dominio** | | |
| [NewLife.JT808](https://github.com/NewLifeX/NewLife.JT808) | Protocolo de posicionamiento vehicular JT/T 808: más de 70 cuerpos de mensaje, 2011/2013/2019. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT808?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT808) |
| [NewLife.JT809](https://github.com/NewLifeX/NewLife.JT809) | Protocolo plataforma a plataforma JT/T 809 para autoridades de transporte. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT809?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT809) |
| [NewLife.JT1078](https://github.com/NewLifeX/NewLife.JT1078) | Vídeo a bordo JT/T 1078: análisis RTP, remultiplexado FLV/fMP4 y transmisión en directo. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT1078?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT1078) |
| **Herramientas y productos** | | |
| [NewLife.Office](https://github.com/NewLifeX/NewLife.Office) | Un solo paquete para Excel, Word, PPT, PDF y más de 15 formatos de documento. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Office?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Office) |
| [NewLife.Audio](https://github.com/NewLifeX/NewLife.Audio) | Audio multiplataforma: códecs, E/S de dispositivos, DSP, contenedores y streaming. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Audio?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Audio) |
| [NewLife.Video](https://github.com/NewLifeX/NewLife.Video) | Códecs de vídeo, formatos de contenedor, procesamiento de fotogramas y streaming. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Video?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Video) |
| [NewLife.Map](https://github.com/NewLifeX/NewLife.Map) | Interfaz unificada sobre Baidu, AMap, Tencent y Tianditu con geocodificación y conversión de coordenadas. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Map?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Map) |
| [NewLife.IP](https://github.com/NewLifeX/NewLife.IP) | Geolocalización IPv4 con una base de datos offline mapeada en memoria y una API en línea de respaldo. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IP?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IP) |
| [NewLife.Holiday](https://github.com/NewLifeX/NewLife.Holiday) | Biblioteca de identificación de festivos chinos y días laborables ajustados, con datos anuales integrados y soporte de festivos lunares, totalmente sin conexión. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Holiday?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Holiday) |
| **** | | |
| [CrazyCoder](https://github.com/NewLifeX/XCoder) | Caja de herramientas del desarrollador: red, puerto serie, criptografía, expresiones regulares, Modbus y MQTT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCoder?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCoder) |
| [NewLife.UnitTest](https://github.com/NewLifeX/NewLife.UnitTest) | Extensiones de pruebas unitarias: clases base, pruebas basadas en datos y ayudas de inyección de dependencias. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.UnitTest?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.UnitTest) |
| [GitCandy](https://github.com/NewLifeX/GitCandy) | Sistema de gestión de código fuente Git autoalojado. | — |
| [LuckyClover](https://github.com/NewLifeX/LuckyClover) | Instala automáticamente el runtime de .NET correspondiente cuando se ejecuta desde un host más antiguo. | — |

> Las insignias muestran el paquete principal de cada proyecto; los paquetes de temas, extensiones y satélites figuran en sus páginas de NuGet. Los más de 30 paquetes no listados aquí (FTP, LoRa, extensiones de Office, controladores de protocolo, etc.) están disponibles en la [organización NewLifeX](https://github.com/NewLifeX) y en [newlifex.com](https://newlifex.com).
## Documentación y ejemplos

| Documento | Descripción |
| --- | --- |
| [Requisitos](Doc/需求文档.md) | Visión, objetivos y desglose de módulos |
| [Lista de funciones](Doc/模块清单.md) | 33 funciones con seguimiento de implementación, pruebas y comentarios |
| [Arquitectura](Doc/架构设计.md) | Capas, flujos de entrenamiento y puntuación, decisiones de diseño |
| [Análisis competitivo](Doc/竞品分析.md) | Comparación con ML.NET, LightGBM.NET, ONNX Runtime y otros |
| [Registro de cambios](Doc/ChangeLog.md) | Historial de versiones |
| [MLDemo](Samples/MLDemo) | Ejemplo ejecutable: clasificación sintética de iris y regresión lineal |

## Contribuir

```bash
dotnet build -c Release
dotnet test -c Release
dotnet pack -c Release -o out
```

Las solicitudes de extracción son bienvenidas. Lea la [Arquitectura](Doc/架构设计.md) antes de cambiar los contratos principales y mantenga los tipos de terceros fuera de las API públicas.

## Equipo

<img src="https://newlifex.com/logo.png" width="48" align="right" alt="NewLife" />

Fundado en 2002, el equipo de NewLife lleva más de dos décadas en el ecosistema .NET e IoT, mantiene cerca de 100 proyectos de código abierto y ofrece soluciones integradas de software y hardware para las industrias eléctrica, logística, sanitaria, de control industrial y de internet.

Sitio web: https://newlifex.com · Organización de código abierto: https://github.com/NewLifeX

## Licencia

[MIT](LICENSE) licencia
