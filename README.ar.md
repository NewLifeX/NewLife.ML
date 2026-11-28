# NewLife.ML - التعلم الآلي لـ .NET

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
🌐 [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [日本語](README.ja.md) | [Français](README.fr.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [한국어](README.ko.md)
<!-- lang:end -->

تعلّم آلي لـ .NET: حوّل جداول قواعد البيانات وتدفقات الأحداث إلى نماذج قابلة للنشر للتصنيف والانحدار والتصنيف متعدد التسميات والترتيب والتجميع وكشف الشذوذ والتنبؤ بالسلاسل الزمنية وتحليل البقاء — مع استدلال ONNX للنماذج الخارجية، ببضعة أسطر من التعليمات البرمجية.

المصدر: https://github.com/NewLifeX/NewLife.ML  
NuGet: `NewLife.ML` · `NewLife.ML.LightGbm` · `NewLife.ML.Onnx`

> ℹ️ تُصان هذه النسخة العربية جنبًا إلى جنب مع [English README](README.md)؛ وعند الاختلاف تكون النسخة الإنجليزية هي المرجع.

- [البدء السريع](#البدء-السريع)
- [الميزات](#الميزات)
- [خريطة النظام البيئي](#خريطة-النظام-البيئي)
- [التوثيق والأمثلة](#التوثيق-والأمثلة)

## البدء السريع

```bash
dotnet add package NewLife.ML.LightGbm
```

```csharp
using NewLife.ML;
using NewLife.ML.LightGbm;

// 1. أنشئ إطارًا من أي جدول: عمود لكل ميزة وعمود للتسمية
var frame = new MlFrame();
frame.AddColumn("Amount", amounts)
     .AddColumn("Visits", visits)
     .AddColumn("Churn", churn);

// 2. درّب النموذج ثم اقرأ المقاييس من البيانات الوصفية المُعادة
var trainer = new LightGbmTrainer();
var info = trainer.Train(frame, "Churn", new MlTrainerOptions
{
    Task = MlTask.BinaryClassification,
    ValidationRatio = 0.2,
});
var accuracy = info.Metrics["Accuracy"];
Console.WriteLine($"Features={String.Join(",", info.FeatureNames)} Accuracy={accuracy:F3}");

// 3. احتسب درجات الصفوف الجديدة ثم احفظ النموذج في ملف واحد
var sample = new MlFrame().AddColumn("Amount", [128.5]).AddColumn("Visits", [7]);
var prediction = trainer.Predict(sample);
Console.WriteLine($"Churn={prediction.Label} P={prediction.GetScore(1):F3}");

trainer.Model.Save("churn.model");

// 4. أعد تحميل النموذج في عملية أخرى وواصل التنبؤ
var model = new LightGbmModel();
model.Load("churn.model");
var predictions = new LightGbmPredictor(model).PredictBatch(sample);
```

## لماذا NewLife.ML

- **أربع خطوات دون توصيلات**: أنشئ إطارًا، درّب، احتسب الدرجات، احفظ. لا Schema أو Estimator أو Tensor في كود الأعمال.
- **البيانات الوصفية ترافق النموذج**: أسماء الميزات واسم التسمية والإصدار والمقاييس محفوظة داخل ملف النموذج، لذا يصف النموذج المُعاد تحميله نفسه.
- **الخوارزمية خلف عقد**: يُبقي `IMlTrainer` و`IMlPredictor` مكتبة LightGBM خارج كودك؛ وتغيير المحرك لا يمس المستدعين.
- **نواة بلا تبعيات**: يعتمد `NewLife.ML` على NewLife.Core فقط ويعمل من .NET Framework 4.6.1 حتى .NET 11؛ أما مكتبة LightGBM الأصلية فتقيم في حزمة المحول فقط.

## الميزات

<details>
<summary><b>البيانات</b> (4 عناصر)</summary>

| القدرة | ما تحصل عليه |
| ------ | ------------ |
| إطار موجّه بالأعمدة | يخزّن `MlFrame` مصفوفة `Double[]` لكل عمود، بما يطابق الجداول المقروءة من قواعد البيانات وExcel |
| التحقق من الأعمدة | الأسماء الفارغة والتكرار واختلاف الأطوال تفشل فورًا بدل الانحراف الصامت |
| الوصول إلى الأعمدة | `GetColumn` و`TryGetColumn` و`GetColumnIndex` و`GetRow` و`ToArray` |
| التسمية كعمود عادي | تبقى التسمية عمودًا عاديًا ويُختار بالاسم عند التدريب |

</details>

<details>
<summary><b>التدريب</b> (6 عناصر)</summary>

| القدرة | ما تحصل عليه |
| ------ | ------------ |
| عقد تدريب واحد | يعيد `IMlTrainer.Train(frame, labelColumn, options)` بيانات وصفية لا كائنًا مبهمًا |
| التصنيف الثنائي | أشجار تعزيز LightGBM باحتمالات معايرة |
| التصنيف متعدد الفئات | متجه احتمالات لكل فئة، وأسماء الفئات يقدمها المستدعي |
| الانحدار | تنبؤ بهدف مستمر بنفس شكل واجهة البرمجة |
| تقسيم قابل للتكرار | تقسيم تحقق ببذرة؛ اضبط النسبة على 0 للتقييم على مجموعة التدريب |
| ضوابط التسمية | يجب أن تكون التسميات الثنائية 0/1، وتسميات الفئات المتعددة أعدادًا صحيحة تبدأ من 0 داخل النطاق |

</details>

<details>
<summary><b>التقييم</b> (4 عناصر)</summary>

| القدرة | ما تحصل عليه |
| ------ | ------------ |
| مقاييس التصنيف | الدقة والإحكام والاستدعاء وF1 ومصفوفة ارتباك كاملة |
| AUC الثنائية | مساحة ROC قائمة على الرتب مع معالجة التعادل |
| مقاييس الانحدار | MAE وMSE وRMSE وR² |
| المقاييس في البيانات الوصفية | تُكتب النتائج في `MlModelInfo.Metrics` بمفاتيح مستقرة للتقارير |

</details>

<details>
<summary><b>النموذج</b> (4 عناصر)</summary>

| القدرة | ما تحصل عليه |
| ------ | ------------ |
| نموذج في ملف واحد | رأس سحري + JSON للبيانات الوصفية + حمولة النموذج؛ انسخ الملف وانشر |
| الوصول عبر التدفق والملف | `Save(Stream)` و`Load(Stream)` مع أحمال زائدة للمسار |
| بيانات وصفية ذاتية الوصف | الاسم والمهمة والإصدار وأسماء الميزات واسم التسمية ووقت الإنشاء والمقاييس |
| اتساق التحميل | تتطابق التنبؤات بعد الحفظ والتحميل مع النموذج في الذاكرة |

</details>

<details>
<summary><b>احتساب الدرجات</b> (4 عناصر)</summary>

| القدرة | ما تحصل عليه |
| ------ | ------------ |
| احتساب صف واحد | يأخذ `Predict` الصف الأول من الإطار |
| احتساب دفعات | يحافظ `PredictBatch` على ترتيب الإخراج مطابقًا لترتيب الإدخال |
| نتائج منظمة | يحمل `MlPrediction` الدرجات والتسمية المتنبأة وقيمة الانحدار |
| فحص الميزات | تتحقق التنبؤات من أعمدة الميزات مقابل البيانات الوصفية قبل التشغيل |

</details>

<details>
<summary><b>المحولات</b> (4 عناصر)</summary>

| القدرة | ما تحصل عليه |
| ------ | ------------ |
| حزمة LightGBM | يضيف `NewLife.ML.LightGbm` تدريب أشجار التعزيز للمهام الثلاث |
| واجهة برمجة عامة نظيفة | لا يظهر أي نوع من Microsoft.ML في التوقيعات العامة |
| عرض بيانات وقت التشغيل | يُحوَّل `MlFrame` إلى `IDataView` بتسميات Boolean أو Key أو Single حسب المهمة |
| عزل الأصلي | لا تُضمَّن مكتبة LightGBM الأصلية إلا عبر حزمة المحول |

</details>

<details>
<summary><b>القدرات</b> (جميعها متاحة)</summary>

| القدرة | ما تحصل عليه |
| ------ | ------------- |
| تصنيف متعدد التسميات | نماذج ثنائية One-vs-Rest مع عتبات لكل تسمية ومقاييس micro/macro |
| الترتيب | تدريب Pointwise مع تقسيم حسب المجموعات وNDCG@K وMAP |
| التجميع وPCA | KMeans وDBSCAN مع تمييز الضوضاء وPCA مع نسبة التباين المفسر |
| كشف الشذوذ | Isolation forest وقواعد 3σ/IQR وكشف القفزات والانخفاضات والانحراف وPR-AUC |
| التنبؤ بالسلاسل الزمنية | تقسيم زمني وARIMA(p,d,0) وتمهيد أسي وسمات متأخرة وفواصل تنبؤ |
| هندسة السمات | القيم المفقودة والترميز والتحجيم والتقسيم إلى حزم وWOE/IV تُحفظ مع النموذج |
| القابلية للتفسير | أهمية التبديل والاعتماد الجزئي وإسهام العينة الواحدة بطريقة الحجب |
| تحليل البقاء | Cox PH مع البيانات الخاضعة للرقابة وC-index ومنحنيات Kaplan-Meier |
| استدلال ONNX | إعادة استخدام نماذج النص والصورة والصوت والنماذج العميقة دون تدريبها في .NET |
| تعيين الكيانات | قوائم الكيانات/POCO إلى `MlFrame` مع كتابة التنبؤات مرة أخرى |
| الوصول إلى البيانات وفحصها | استيراد DataTable وIDataReader وCSV، واستنتاج الأنواع مع الترميز التلقائي، وفحص صحة البيانات للقيم المفقودة والشاذة والمكررة والتسرب |
| موثوقية التدريب | تقسيم عشوائي وطبقي وحسب المجموعات وزمني؛ أوزان العينات والفئات؛ الإيقاف المبكر؛ المقارنة بخط الأساس؛ التقدم والإلغاء؛ التحقق من البصمة؛ البحث الشبكي والعشوائي |
| التقييم والقرارات | معايرة الاحتمالات، اختيار العتبة، منحنيات ROC/PR/Lift/المعايرة، مقاييس المجموعات مع فترات الثقة، KS/Gini/Lift وفواصل الانحدار |
| المراقبة والحوكمة | انحراف السمات والتنبؤات (PSI/KS/Wasserstein)، اتجاهات التدهور، بطاقات النماذج، مقارنة النماذج، فهرس/مقارنة/تراجع الإصدارات والتحقق من SHA256 |
| التنبؤ والتسليم | التنبؤ اللوحي، تحليل STL، نقاط التغير، الترتيب التلقائي لـARIMA، فواصل البواقي، اقتراحات مضادة للواقع، تصدير بطاقة الأداء وLambdaRank |

</details>

## خريطة النظام البيئي

NewLife منظومة متعدّدة الطبقات من مشاريع مفتوحة المصدر تُصدَر بإصدارات مستقلة. الخريطة أدناه مشتركة حرفيًا بين جميع مستودعات NewLife؛ وكل مشروع يرتبط بمستودعه وبحزمته الرئيسية على NuGet.

| المشروع | الوظيفة | التنزيلات |
| --- | --- | --- |
| **الأساس** | | |
| [NewLife.Core](https://github.com/NewLifeX/X) | التسجيل والتهيئة والتخزين المؤقت والشبكات والتسلسل والجدولة وتتبّع أداء APM. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Core?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Core) |
| [NewLife.XCode](https://github.com/NewLifeX/NewLife.XCode) | وسيط بيانات: جداول واحدة بمستوى عشرات المليارات من الصفوف، تقسيم تلقائي للجداول، فصل القراءة عن الكتابة، وأكثر من 10 قواعد بيانات. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCode?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCode) |
| [NewLife.Net](https://github.com/NewLifeX/NewLife.Net) | مكتبة شبكات عالية الأداء: 1.77 مليون pps / 14.5 Gbps على جهاز واحد (TCP 1KB، 2026-10)، و4 ملايين اتصال TCP طويل الأمد. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Net?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Net) |
| [NewLife.Remoting](https://github.com/NewLifeX/NewLife.Remoting) | إطار اتصال بروتوكولي وRPC لتطبيقات العميل/الخادم وأجهزة إنترنت الأشياء. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Remoting?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Remoting) |
| [NewLife.Agent](https://github.com/NewLifeX/NewLife.Agent) | يثبّت تطبيقات .NET كخدمات حارسة لنظام التشغيل: خدمات Windows وsystemd في Linux. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Agent?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Agent) |
| [NewLife.Templates](https://github.com/NewLifeX/NewLife.Zero) | قوالب مشاريع `dotnet new` للطرفية وweb وAPI والخدمات والبيانات وإنترنت الأشياء. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Templates?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Templates) |
| **البيانات والمراسلة** | | |
| [NewLife.Redis](https://github.com/NewLifeX/NewLife.Redis) | عميل Redis بزمن استجابة بالميكروثانية، وملايين العمليات في الثانية، وقوائم رسائل مدمجة. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Redis?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Redis) |
| [NewLife.RocketMQ](https://github.com/NewLifeX/NewLife.RocketMQ) | عميل RocketMQ مُدار بالكامل لـ Apache RocketMQ وخدمة رسائل Alibaba Cloud. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.RocketMQ?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.RocketMQ) |
| [NewLife.MQTT](https://github.com/NewLifeX/NewLife.MQTT) | عميل وخادم MQTT، بما في ذلك الاتصال بـ Alibaba Cloud IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MQTT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MQTT) |
| [NewLife.NovaDb](https://github.com/NewLifeX/NewLife.NovaDb) | قاعدة بيانات هجينة بلغة C#: مدمجة أو شبكية، وعلائقية، وسلاسل زمنية، وقائمة رسائل، وKV في واحد. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.NovaDb?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.NovaDb) |
| [NewLife.MySql](https://github.com/NewLifeX/NewLife.MySql) | برنامج تشغيل MySql وطبقة مساعدة مبنية على مكدّس بيانات NewLife. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MySql?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MySql) |
| [NewLife.TDengine](https://github.com/NewLifeX/NewLife.TDengine) | برنامج تشغيل TDengine ADO.NET مُدار بالكامل مع نقل REST وWebSocket وRPC أصلي، دون تبعيات أصلية. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.TDengine?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.TDengine) |
| [NewLife.Presto](https://github.com/NewLifeX/NewLife.Presto) | برنامج تشغيل Presto/Trino ADO.NET بلغة C# خالصة دون تبعيات طرف ثالث ومع تكامل XCode ORM. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Presto?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Presto) |
| **الويب والذكاء الاصطناعي والأنظمة الموزعة** | | |
| [NewLife.Cube](https://github.com/NewLifeX/NewLife.Cube) | إطار منصة إدارة سريعة: الصلاحيات، والدخول الموحّد SSO، وخادم OAuth، وتوليد واجهات CRUD. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube) |
| [NewLife.Cube.React](https://github.com/NewLifeX/NewLife.Cube.React) | نموذج واجهة أمامية منفصلة لـ Cube: خادم WebAPI مع Swagger وعملاء React وVue وBlazor. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube.React?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube.React) |
| [Stardust](https://github.com/NewLifeX/Stardust) | منصة خدمات موزّعة: إدارة العقد، وAPM، ومركز الإعدادات، ومركز التسجيل، ومركز النشر. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Stardust?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Stardust) |
| [AntJob](https://github.com/NewLifeX/AntJob) | منصة موزّعة للمهام وجدولة البيانات الفورية، مع التقسيم وإعادة المحاولة وإعادة التعبئة. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AntJob?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AntJob) |
| **الصناعة وإنترنت الأشياء** | | |
| [NewLife.AI](https://github.com/NewLifeX/NewLife.AI) | عميل موحّد لـ 46 مزوّد LLM بالإضافة إلى ChatAI، تطبيق ويب جاهز للمحادثة. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AI?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AI) |
| [NewLife.Imaging](https://github.com/NewLifeX/NewLife.Imaging) | أساس معالجة صور مُدار بالكامل: نموذج البكسل وعقود الترميز والرسم والبيانات الوصفية دون تبعيات أصلية. | — |
| [NewLife.Vision](https://github.com/NewLifeX/NewLife.Vision) | خوارزميات رؤية: OCR والباركود وكشف الأجسام والتعرف على الوجوه فوق NewLife.Imaging. | — |
| [NewLife.ML](https://github.com/NewLifeX/NewLife.ML) | تعلّم آلي جدولي لـ .NET: حوّل جداول قواعد البيانات وأوراق Excel إلى نماذج تنبؤ وتصنيف قابلة للنشر. | — |
| **تليماتيك المركبات** | | |
| [NewLife.IoT](https://github.com/NewLifeX/NewLife.IoT) | مكتبة معايير إنترنت الأشياء التي تعرّف عقود البروتوكولات وتجريدات الأجهزة. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IoT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IoT) |
| [NewLife.Modbus](https://github.com/NewLifeX/NewLife.Modbus) | تنفيذ Modbus TCP/RTU/ASCII فوق NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Modbus?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Modbus) |
| [NewLife.Siemens](https://github.com/NewLifeX/NewLife.Siemens) | بروتوكول Siemens PLC فوق NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Siemens?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Siemens) |
| [NewLife.Omron](https://github.com/NewLifeX/NewLife.Omron) | بروتوكول Omron PLC فوق NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Omron?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Omron) |
| [NewLife.Melsec](https://github.com/NewLifeX/NewLife.Melsec) | بروتوكول Mitsubishi Melsec PLC فوق NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Melsec?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Melsec) |
| [NewLife.Schneider](https://github.com/NewLifeX/NewLife.Schneider) | برنامج تشغيل اتصال PLC من Schneider مبني على Modbus TCP. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Schneider?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Schneider) |
| [NewLife.OPC](https://github.com/NewLifeX/NewLife.OPC) | عميل OPC للوصول إلى البيانات الصناعية. | — |
| [NewLife.BACnet](https://github.com/NewLifeX/NewLife.BACnet) | مكدّس بروتوكول BACnet لأتمتة المباني. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.BACnet?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.BACnet) |
| [NewLife.LoRa](https://github.com/NewLifeX/NewLife.LoRa) | بروتوكول LoRaWAN منخفض الطاقة وواسع النطاق لاتصال إنترنت الأشياء بعيد المدى. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.LoRa?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.LoRa) |
| [ZeroIoT](https://github.com/NewLifeX/ZeroIoT) | منصة إنترنت أشياء مفتوحة المصدر وخفيفة، مع إدارة البوابات والأجهزة. | — |
| **مكونات المجال** | | |
| [NewLife.JT808](https://github.com/NewLifeX/NewLife.JT808) | بروتوكول تحديد مواقع المركبات JT/T 808: أكثر من 70 جسم رسالة، 2011/2013/2019. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT808?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT808) |
| [NewLife.JT809](https://github.com/NewLifeX/NewLife.JT809) | بروتوكول JT/T 809 بين المنصات لجهات إدارة النقل. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT809?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT809) |
| [NewLife.JT1078](https://github.com/NewLifeX/NewLife.JT1078) | فيديو داخل المركبة JT/T 1078: تحليل RTP وإعادة التجميع إلى FLV/fMP4 والبث المباشر. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT1078?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT1078) |
| **الأدوات والمنتجات** | | |
| [NewLife.Office](https://github.com/NewLifeX/NewLife.Office) | حزمة واحدة لـ Excel وWord وPPT وPDF وأكثر من 15 صيغة مستندات. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Office?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Office) |
| [NewLife.Audio](https://github.com/NewLifeX/NewLife.Audio) | صوت عبر المنصات: مرمّزات، وإدخال/إخراج الأجهزة، وDSP، وحاويات، وبث. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Audio?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Audio) |
| [NewLife.Video](https://github.com/NewLifeX/NewLife.Video) | مرمّزات الفيديو وصيغ الحاويات ومعالجة الإطارات والبث. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Video?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Video) |
| [NewLife.Map](https://github.com/NewLifeX/NewLife.Map) | واجهة موحّدة فوق Baidu وAMap وTencent وTianditu مع الترميز الجغرافي وتحويل الإحداثيات. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Map?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Map) |
| [NewLife.IP](https://github.com/NewLifeX/NewLife.IP) | تحديد الموقع الجغرافي لعناوين IPv4 بقاعدة بيانات غير متصلة مُعيّنة في الذاكرة، وواجهة API عبر الإنترنت كبديل. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IP?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IP) |
| [NewLife.Holiday](https://github.com/NewLifeX/NewLife.Holiday) | مكتبة لتحديد الأعياد الصينية وأيام العمل المعدلة مع بيانات سنوية مدمجة ودعم للأعياد القمرية، وتعمل دون اتصال بالكامل. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Holiday?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Holiday) |
| **** | | |
| [CrazyCoder](https://github.com/NewLifeX/XCoder) | صندوق أدوات المطوّر: الشبكات والمنفذ التسلسلي والتشفير والتعبيرات النمطية وModbus وMQTT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCoder?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCoder) |
| [NewLife.UnitTest](https://github.com/NewLifeX/NewLife.UnitTest) | امتدادات اختبار الوحدة: الفئات الأساسية والاختبارات المدفوعة بالبيانات ومساعدات حقن التبعيات. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.UnitTest?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.UnitTest) |
| [GitCandy](https://github.com/NewLifeX/GitCandy) | نظام استضافة ذاتية لإدارة الشيفرة المصدرية Git. | — |
| [LuckyClover](https://github.com/NewLifeX/LuckyClover) | يثبّت بيئة تشغيل .NET المطابقة تلقائيًا عند التشغيل من مضيف أقدم. | — |

> تعرض الشارات الحزمة الرئيسية لكل مشروع؛ أما حزم السمات والإضافات والحزم التابعة فمذكورة في صفحاتها على NuGet. الحزم التي تتجاوز 30 حزمة وغير المذكورة هنا (FTP وLoRa وإضافات Office وبرامج تشغيل البروتوكولات وغيرها) متاحة في [منظمة NewLifeX](https://github.com/NewLifeX) وعلى [newlifex.com](https://newlifex.com).
## التوثيق والأمثلة

| المستند | الوصف |
| --- | --- |
| [المتطلبات](Doc/需求文档.md) | الرؤية والأهداف وتقسيم الوحدات |
| [قائمة الميزات](Doc/模块清单.md) | 33 ميزة متتبعة عبر التنفيذ والاختبار والتعليقات |
| [البنية المعمارية](Doc/架构设计.md) | الطبقات وتدفقات التدريب واحتساب الدرجات وقرارات التصميم |
| [تحليل المنافسين](Doc/竞品分析.md) | مقارنة مع ML.NET وLightGBM.NET وONNX Runtime وغيرها |
| [سجل التغييرات](Doc/ChangeLog.md) | تاريخ الإصدارات |
| [MLDemo](Samples/MLDemo) | مثال قابل للتشغيل: تصنيف زهور السوسن الاصطناعي والانحدار الخطي |

## المساهمة

```bash
dotnet build -c Release
dotnet test -c Release
dotnet pack -c Release -o out
```

نرحب بطلبات السحب. اقرأ [البنية المعمارية](Doc/架构设计.md) قبل تغيير العقود الأساسية، وأبقِ أنواع الأطراف الثالثة خارج واجهات البرمجة العامة.

## الفريق

<img src="https://newlifex.com/logo.png" width="48" align="right" alt="NewLife" />

تأسس فريق NewLife عام 2002، ويعمل منذ أكثر من عقدين على نظام .NET وإنترنت الأشياء، ويصون قرابة 100 مشروع مفتوح المصدر، ويقدم حلولًا متكاملة من البرمجيات والأجهزة لقطاعات الكهرباء والخدمات اللوجستية والرعاية الصحية والتحكم الصناعي والإنترنت.

الموقع: https://newlifex.com · منظمة المصادر المفتوحة: https://github.com/NewLifeX

## الترخيص

[MIT](LICENSE) الترخيص
