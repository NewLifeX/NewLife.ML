# NewLife.ML - Aprendizado de máquina para .NET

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
🌐 [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [日本語](README.ja.md) | [Français](README.fr.md) | [Русский](README.ru.md) | [한국어](README.ko.md) | [العربية](README.ar.md)
<!-- lang:end -->

Aprendizado de máquina para .NET: transforme tabelas de banco de dados e fluxos de eventos em modelos implantáveis de classificação, regressão, multirrótulo, ranking, agrupamento, detecção de anomalias, previsão de séries e análise de sobrevivência — além de inferência ONNX para modelos externos, com poucas linhas de código.

Fonte: https://github.com/NewLifeX/NewLife.ML  
NuGet: `NewLife.ML` · `NewLife.ML.LightGbm` · `NewLife.ML.Onnx`

> ℹ️ Esta versão em português é mantida junto com o [English README](README.md); se houver divergência, a versão em inglês prevalece.

- [Início rápido](#início-rápido)
- [Recursos](#recursos)
- [Mapa do ecossistema](#mapa-do-ecossistema)
- [Documentação e exemplos](#documentação-e-exemplos)

## Início rápido

```bash
dotnet add package NewLife.ML.LightGbm
```

```csharp
using NewLife.ML;
using NewLife.ML.LightGbm;

// 1. Crie um frame a partir de qualquer tabela: uma coluna por característica, uma coluna para o rótulo
var frame = new MlFrame();
frame.AddColumn("Amount", amounts)
     .AddColumn("Visits", visits)
     .AddColumn("Churn", churn);

// 2. Treine e leia as métricas dos metadados retornados
var trainer = new LightGbmTrainer();
var info = trainer.Train(frame, "Churn", new MlTrainerOptions
{
    Task = MlTask.BinaryClassification,
    ValidationRatio = 0.2,
});
var accuracy = info.Metrics["Accuracy"];
Console.WriteLine($"Features={String.Join(",", info.FeatureNames)} Accuracy={accuracy:F3}");

// 3. Pontue novas linhas e salve o modelo em um único arquivo
var sample = new MlFrame().AddColumn("Amount", [128.5]).AddColumn("Visits", [7]);
var prediction = trainer.Predict(sample);
Console.WriteLine($"Churn={prediction.Label} P={prediction.GetScore(1):F3}");

trainer.Model.Save("churn.model");

// 4. Recarregue em outro processo e continue prevendo
var model = new LightGbmModel();
model.Load("churn.model");
var predictions = new LightGbmPredictor(model).PredictBatch(sample);
```

## Por que NewLife.ML

- **Quatro etapas, sem encanamento**: criar um frame, treinar, pontuar e salvar. Sem Schema, Estimator ou Tensor no código de negócio.
- **Os metadados viajam com o modelo**: nomes de características, nome do rótulo, versão e métricas ficam dentro do arquivo do modelo, então um modelo recarregado se descreve sozinho.
- **O algoritmo atrás de um contrato**: `IMlTrainer` e `IMlPredictor` mantêm o LightGBM fora do seu código; trocar o motor não afeta os chamadores.
- **Núcleo sem dependências**: `NewLife.ML` depende apenas do NewLife.Core e roda do .NET Framework 4.6.1 ao .NET 11; a biblioteca nativa do LightGBM fica apenas no pacote adaptador.

## Recursos

<details>
<summary><b>Dados</b> (4 itens)</summary>

| Capacidade | O que você obtém |
| ---------- | ---------------- |
| Frame orientado a colunas | `MlFrame` armazena um `Double[]` por coluna, igual às tabelas lidas de bancos de dados e Excel |
| Validação de colunas | Nomes vazios, duplicados e comprimentos diferentes falham imediatamente em vez de desalinhar em silêncio |
| Acesso a colunas | `GetColumn`, `TryGetColumn`, `GetColumnIndex`, `GetRow`, `ToArray` |
| Rótulo como coluna | O rótulo continua sendo uma coluna normal e é selecionado pelo nome no treinamento |

</details>

<details>
<summary><b>Treinamento</b> (6 itens)</summary>

| Capacidade | O que você obtém |
| ---------- | ---------------- |
| Um contrato de treinamento | `IMlTrainer.Train(frame, labelColumn, options)` retorna metadados, não um objeto opaco |
| Classificação binária | Árvores impulsionadas do LightGBM com probabilidades calibradas |
| Classificação multiclasse | Vetor de probabilidade por classe, com nomes de classe fornecidos pelo chamador |
| Regressão | Previsão de alvo contínuo com o mesmo formato de API |
| Divisão reproduzível | Divisão de validação com semente; defina a proporção como 0 para avaliar no conjunto de treinamento |
| Proteções de rótulo | Rótulos binários devem ser 0/1; rótulos multiclasse devem ser inteiros a partir de 0 dentro do intervalo |

</details>

<details>
<summary><b>Avaliação</b> (4 itens)</summary>

| Capacidade | O que você obtém |
| ---------- | ---------------- |
| Métricas de classificação | Acurácia, precisão, recall, F1 e matriz de confusão completa |
| AUC binária | Área ROC baseada em ranking com tratamento de empates |
| Métricas de regressão | MAE, MSE, RMSE e R² |
| Métricas nos metadados | Os resultados são gravados em `MlModelInfo.Metrics` com chaves estáveis para relatórios |

</details>

<details>
<summary><b>Modelo</b> (4 itens)</summary>

| Capacidade | O que você obtém |
| ---------- | ---------------- |
| Modelo em arquivo único | Cabeçalho mágico + JSON de metadados + carga do modelo; copie o arquivo e implante |
| Acesso por stream e arquivo | `Save(Stream)`, `Load(Stream)` e sobrecargas por caminho |
| Metadados autodescritivos | Nome, tarefa, versão, nomes de características, nome do rótulo, data de criação e métricas |
| Consistência no carregamento | As previsões após salvar e carregar correspondem ao modelo em memória |

</details>

<details>
<summary><b>Pontuação</b> (4 itens)</summary>

| Capacidade | O que você obtém |
| ---------- | ---------------- |
| Pontuação de uma linha | `Predict` usa a primeira linha de um frame |
| Pontuação em lote | `PredictBatch` mantém a ordem de saída idêntica à ordem de entrada |
| Resultados estruturados | `MlPrediction` carrega pontuações, rótulo previsto e valor de regressão |
| Verificação de características | As previsões validam as colunas de características contra os metadados antes de executar |

</details>

<details>
<summary><b>Adaptadores</b> (4 itens)</summary>

| Capacidade | O que você obtém |
| ---------- | ---------------- |
| Pacote LightGBM | `NewLife.ML.LightGbm` adiciona treinamento com árvores impulsionadas para as três tarefas |
| API pública limpa | Nenhum tipo Microsoft.ML aparece nas assinaturas públicas |
| Visão de dados em tempo de execução | `MlFrame` é adaptado para `IDataView` com rótulos Boolean, Key ou Single conforme a tarefa |
| Isolamento nativo | O binário nativo do LightGBM é trazido apenas pelo pacote adaptador |

</details>

<details>
<summary><b>Recursos</b> (todos entregues)</summary>

| Recurso | O que você recebe |
| ------- | ----------------- |
| Classificação multirrótulo | Modelos binários um-contra-todos com limites por rótulo e métricas micro/macro |
| Ranking | Aprendizado pointwise com divisão por grupos, NDCG@K e MAP |
| Agrupamento e PCA | KMeans, DBSCAN com marcação de ruído e PCA com variância explicada |
| Detecção de anomalias | Isolation forest, regras 3σ/IQR, detecção de picos/quedas/deriva e PR-AUC |
| Previsão de séries | Divisões temporais, ARIMA(p,d,0), suavização exponencial, defasagens e intervalos |
| Engenharia de recursos | Valores ausentes, codificações, escala, binning e WOE/IV, salvos com o modelo |
| Explicabilidade | Importância por permutação, dependência parcial e contribuições por oclusão |
| Análise de sobrevivência | Cox PH com censura, C-index e curvas de Kaplan-Meier |
| Pontuação ONNX | Reutiliza modelos de texto, imagem, áudio e profundos sem treiná-los no .NET |
| Mapeamento de entidades | Listas de entidades/POCO para `MlFrame` e previsões gravadas de volta |
| Acesso e perfil de dados | Importação de DataTable, IDataReader e CSV, inferência de tipos com codificação automática e perfil de saúde dos dados para ausentes, atípicos, duplicados e vazamento |
| Confiabilidade do treinamento | Divisões aleatória, estratificada, por grupos e temporal; pesos de amostra e classe; parada antecipada; comparação com baseline; progresso e cancelamento; verificação de impressão digital; busca em grade e aleatória |
| Avaliação e decisões | Calibração de probabilidades, seleção de limite, curvas ROC/PR/Lift/calibração, métricas por grupo com intervalos de confiança, KS/Gini/Lift e intervalos de regressão |
| Monitoramento e governança | Deriva de características e previsões (PSI/KS/Wasserstein), tendências de degradação, cartões de modelo, comparação de modelos, índice/comparação/rollback de versões e verificação SHA256 |
| Previsão e entrega | Previsão por painel, decomposição STL, pontos de mudança, ordem ARIMA automática, intervalos de resíduos, sugestões contrafactuais, exportação de scorecard e LambdaRank |

</details>

## Mapa do ecossistema

NewLife é um ecossistema em camadas de projetos open source versionados de forma independente. O mapa abaixo é compartilhado literalmente por todos os repositórios NewLife; cada projeto tem links para o seu repositório e para o seu pacote principal no NuGet.

| Projeto | O que faz | Downloads |
| --- | --- | --- |
| **Fundação** | | |
| [NewLife.Core](https://github.com/NewLifeX/X) | Log, configuração, cache, rede, serialização, agendamento e rastreamento APM. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Core?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Core) |
| [NewLife.XCode](https://github.com/NewLifeX/NewLife.XCode) | Middleware de dados: tabelas únicas na escala de dezenas de bilhões de linhas, particionamento automático, separação de leitura e escrita, mais de 10 bancos de dados. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCode?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCode) |
| [NewLife.Net](https://github.com/NewLifeX/NewLife.Net) | Biblioteca de rede de alto desempenho: 1,77M pps / 14,5 Gbps em uma máquina (TCP 1KB, 2026-10), 4M de conexões TCP persistentes. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Net?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Net) |
| [NewLife.Remoting](https://github.com/NewLifeX/NewLife.Remoting) | Framework de comunicação por protocolo e RPC para aplicações cliente/servidor e dispositivos IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Remoting?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Remoting) |
| [NewLife.Agent](https://github.com/NewLifeX/NewLife.Agent) | Instala aplicações .NET como daemons do sistema operacional: serviços do Windows e systemd do Linux. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Agent?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Agent) |
| [NewLife.Templates](https://github.com/NewLifeX/NewLife.Zero) | Modelos de projeto `dotnet new` para console, web, API, serviço, dados e IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Templates?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Templates) |
| **Dados e mensageria** | | |
| [NewLife.Redis](https://github.com/NewLifeX/NewLife.Redis) | Cliente Redis com latência em microssegundos, milhões de operações por segundo e filas de mensagens integradas. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Redis?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Redis) |
| [NewLife.RocketMQ](https://github.com/NewLifeX/NewLife.RocketMQ) | Cliente RocketMQ totalmente gerenciado para Apache RocketMQ e Alibaba Cloud Message Queue. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.RocketMQ?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.RocketMQ) |
| [NewLife.MQTT](https://github.com/NewLifeX/NewLife.MQTT) | Cliente e servidor MQTT, incluindo conectividade com o Alibaba Cloud IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MQTT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MQTT) |
| [NewLife.NovaDb](https://github.com/NewLifeX/NewLife.NovaDb) | Banco de dados híbrido em C#: embarcado ou em rede, relacional, séries temporais, fila de mensagens e KV em um só. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.NovaDb?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.NovaDb) |
| [NewLife.MySql](https://github.com/NewLifeX/NewLife.MySql) | Driver MySql e camada auxiliar construídos sobre a pilha de dados NewLife. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.MySql?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.MySql) |
| [NewLife.TDengine](https://github.com/NewLifeX/NewLife.TDengine) | Driver TDengine ADO.NET totalmente gerenciado com transportes REST, WebSocket e RPC nativo, sem dependência nativa. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.TDengine?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.TDengine) |
| [NewLife.Presto](https://github.com/NewLifeX/NewLife.Presto) | Driver Presto/Trino ADO.NET em C# puro, sem dependências de terceiros e com integração ao XCode ORM. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Presto?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Presto) |
| **Web, IA e distribuído** | | |
| [NewLife.Cube](https://github.com/NewLifeX/NewLife.Cube) | Framework de plataforma administrativa rápida: permissões, SSO, servidor OAuth e scaffolding CRUD. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube) |
| [NewLife.Cube.React](https://github.com/NewLifeX/NewLife.Cube.React) | Exemplo de front-end desacoplado para Cube: backend WebAPI com Swagger e clientes React, Vue e Blazor. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Cube.React?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Cube.React) |
| [Stardust](https://github.com/NewLifeX/Stardust) | Plataforma de serviços distribuídos: gestão de nós, APM, centro de configuração, registro e centro de publicação. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Stardust?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Stardust) |
| [AntJob](https://github.com/NewLifeX/AntJob) | Plataforma distribuída de tarefas e agendamento de dados em tempo real, com particionamento, repetição e reprocessamento. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AntJob?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AntJob) |
| **Industrial e IoT** | | |
| [NewLife.AI](https://github.com/NewLifeX/NewLife.AI) | Cliente unificado para 46 provedores de LLM, além do ChatAI, uma aplicação web de chat pronta para uso. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.AI?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.AI) |
| [NewLife.Imaging](https://github.com/NewLifeX/NewLife.Imaging) | Base de imagem totalmente gerenciada: modelo de pixels, contratos de codecs, desenho e metadados sem dependências nativas. | — |
| [NewLife.Vision](https://github.com/NewLifeX/NewLife.Vision) | Algoritmos de visão: OCR, códigos de barras, detecção de objetos e reconhecimento facial sobre NewLife.Imaging. | — |
| [NewLife.ML](https://github.com/NewLifeX/NewLife.ML) | Aprendizado de máquina tabular para .NET: transforme tabelas de banco de dados e planilhas Excel em modelos de previsão e classificação implantáveis. | — |
| **Telemática veicular** | | |
| [NewLife.IoT](https://github.com/NewLifeX/NewLife.IoT) | Biblioteca padrão de IoT que define contratos de protocolo e abstrações de dispositivos. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IoT?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IoT) |
| [NewLife.Modbus](https://github.com/NewLifeX/NewLife.Modbus) | Implementação Modbus TCP/RTU/ASCII sobre NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Modbus?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Modbus) |
| [NewLife.Siemens](https://github.com/NewLifeX/NewLife.Siemens) | Protocolo Siemens PLC sobre NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Siemens?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Siemens) |
| [NewLife.Omron](https://github.com/NewLifeX/NewLife.Omron) | Protocolo Omron PLC sobre NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Omron?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Omron) |
| [NewLife.Melsec](https://github.com/NewLifeX/NewLife.Melsec) | Protocolo Mitsubishi Melsec PLC sobre NewLife.IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Melsec?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Melsec) |
| [NewLife.Schneider](https://github.com/NewLifeX/NewLife.Schneider) | Driver de comunicação PLC Schneider baseado em Modbus TCP. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Schneider?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Schneider) |
| [NewLife.OPC](https://github.com/NewLifeX/NewLife.OPC) | Cliente OPC para acesso a dados industriais. | — |
| [NewLife.BACnet](https://github.com/NewLifeX/NewLife.BACnet) | Pilha do protocolo de automação predial BACnet. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.BACnet?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.BACnet) |
| [NewLife.LoRa](https://github.com/NewLifeX/NewLife.LoRa) | Protocolo LoRaWAN de baixo consumo e longa distância para conectividade IoT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.LoRa?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.LoRa) |
| [ZeroIoT](https://github.com/NewLifeX/ZeroIoT) | Plataforma IoT de código aberto leve, com gestão de gateways e dispositivos. | — |
| **Componentes de domínio** | | |
| [NewLife.JT808](https://github.com/NewLifeX/NewLife.JT808) | Protocolo de posicionamento veicular JT/T 808: mais de 70 corpos de mensagem, 2011/2013/2019. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT808?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT808) |
| [NewLife.JT809](https://github.com/NewLifeX/NewLife.JT809) | Protocolo plataforma-a-plataforma JT/T 809 para autoridades de transporte. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT809?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT809) |
| [NewLife.JT1078](https://github.com/NewLifeX/NewLife.JT1078) | Vídeo veicular JT/T 1078: análise RTP, remux para FLV/fMP4 e transmissão ao vivo. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.JT1078?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.JT1078) |
| **Ferramentas e produtos** | | |
| [NewLife.Office](https://github.com/NewLifeX/NewLife.Office) | Um pacote para Excel, Word, PPT, PDF e mais de 15 formatos de documento. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Office?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Office) |
| [NewLife.Audio](https://github.com/NewLifeX/NewLife.Audio) | Áudio multiplataforma: codecs, E/S de dispositivos, DSP, contêineres e streaming. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Audio?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Audio) |
| [NewLife.Video](https://github.com/NewLifeX/NewLife.Video) | Codecs de vídeo, formatos de contêiner, processamento de frames e streaming. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Video?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Video) |
| [NewLife.Map](https://github.com/NewLifeX/NewLife.Map) | Interface unificada sobre Baidu, AMap, Tencent e Tianditu, com geocodificação e conversão de coordenadas. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Map?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Map) |
| [NewLife.IP](https://github.com/NewLifeX/NewLife.IP) | Geolocalização IPv4 com banco de dados offline mapeado em memória e API online como alternativa. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.IP?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.IP) |
| [NewLife.Holiday](https://github.com/NewLifeX/NewLife.Holiday) | Biblioteca de identificação de feriados chineses e dias úteis ajustados, com dados anuais integrados e suporte a festivais lunares, totalmente offline. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.Holiday?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.Holiday) |
| **** | | |
| [CrazyCoder](https://github.com/NewLifeX/XCoder) | Caixa de ferramentas do desenvolvedor: rede, porta serial, criptografia, regex, Modbus e MQTT. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.XCoder?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.XCoder) |
| [NewLife.UnitTest](https://github.com/NewLifeX/NewLife.UnitTest) | Extensões de testes unitários: classes base, testes orientados a dados e auxiliares de injeção de dependência. | [![NuGet](https://img.shields.io/nuget/dt/NewLife.UnitTest?style=flat-square&logo=nuget&label=downloads)](https://www.nuget.org/packages/NewLife.UnitTest) |
| [GitCandy](https://github.com/NewLifeX/GitCandy) | Sistema auto-hospedado de gerenciamento de código-fonte Git. | — |
| [LuckyClover](https://github.com/NewLifeX/LuckyClover) | Instala automaticamente o runtime .NET correspondente quando iniciado em um host mais antigo. | — |

> Os badges mostram o pacote principal de cada projeto; pacotes de tema, extensão e satélites estão listados nas respectivas páginas do NuGet. Os mais de 30 pacotes não listados aqui (FTP, LoRa, extensões do Office, drivers de protocolo e outros) estão disponíveis na [organização NewLifeX](https://github.com/NewLifeX) e em [newlifex.com](https://newlifex.com).
## Documentação e exemplos

| Documento | Descrição |
| --- | --- |
| [Requisitos](Doc/需求文档.md) | Visão, objetivos e divisão de módulos |
| [Lista de recursos](Doc/模块清单.md) | 33 recursos acompanhados em implementação, testes e comentários |
| [Arquitetura](Doc/架构设计.md) | Camadas, fluxos de treinamento e pontuação, decisões de design |
| [Análise competitiva](Doc/竞品分析.md) | Comparação com ML.NET, LightGBM.NET, ONNX Runtime e outros |
| [Registro de alterações](Doc/ChangeLog.md) | Histórico de versões |
| [MLDemo](Samples/MLDemo) | Exemplo executável: classificação sintética de íris e regressão linear |

## Contribuição

```bash
dotnet build -c Release
dotnet test -c Release
dotnet pack -c Release -o out
```

Pull requests são bem-vindos. Leia a [Arquitetura](Doc/架构设计.md) antes de alterar os contratos principais e mantenha tipos de terceiros fora das APIs públicas.

## Equipe

<img src="https://newlifex.com/logo.png" width="48" align="right" alt="NewLife" />

Fundada em 2002, a equipe NewLife atua há mais de duas décadas no ecossistema .NET e IoT, mantém cerca de 100 projetos de código aberto e fornece soluções integradas de software e hardware para as indústrias de energia, logística, saúde, controle industrial e internet.

Site: https://newlifex.com · Organização de código aberto: https://github.com/NewLifeX

## Licença

[MIT](LICENSE) Licença
