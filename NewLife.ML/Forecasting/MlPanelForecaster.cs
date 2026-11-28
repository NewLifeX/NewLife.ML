using System.Text;
using NewLife.ML.Algorithms;
using NewLife.Serialization;

namespace NewLife.ML;

/// <summary>面板预测结果</summary>
public class MlPanelPrediction
{
    /// <summary>分组值，如门店编号、设备编号</summary>
    public Double Group { get; set; }

    /// <summary>预测值</summary>
    public Double[] Forecast { get; set; } = [];

    /// <summary>预测下界</summary>
    public Double[] Lower { get; set; } = [];

    /// <summary>预测上界</summary>
    public Double[] Upper { get; set; } = [];
}

/// <summary>多序列/面板预测</summary>
/// <remarks>
/// 真实业务很少只有一条序列：门店、设备、SKU 各自成组。本类按分组列逐组训练时序模型，
/// 预测时输出每组的未来值；分组过多时可改用"滞后特征 + 表格模型"共享参数。
/// </remarks>
/// <example>
/// <code>
/// var forecaster = new MlPanelForecaster();
/// forecaster.Train(frame, "Sales", new ForecastOptions
/// {
///     GroupColumn = "Store",
///     TimeColumn = "Day",
///     Horizon = 7,
///     SeasonLength = 7,
/// });
/// foreach (var item in forecaster.Predict())
///     Console.WriteLine($"门店 {item.Group} 下周预测 {item.Forecast[0]:F1}");
/// </code>
/// </example>
public class MlPanelForecaster : IMlTrainer
{
    /// <summary>最近一次训练的元信息，指标为各组均值</summary>
    public MlModelInfo Info { get; private set; }

    /// <summary>各分组的时序模型</summary>
    public IDictionary<Double, ForecastModel> Models { get; } = new Dictionary<Double, ForecastModel>();

    /// <summary>训练面板模型</summary>
    /// <param name="frame">含时间列、数值列与分组列的样本</param>
    /// <param name="labelColumn">数值列名；<see cref="ForecastOptions.TargetColumn"/> 优先</param>
    /// <param name="options">训练参数，使用 <see cref="ForecastOptions"/> 并设置分组列</param>
    /// <returns>模型元信息</returns>
    public MlModelInfo Train(MlFrame frame, String labelColumn, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        var forecastOptions = ForecastOptions.From(options ?? new ForecastOptions());
        var groupColumn = options?.GroupColumn ?? forecastOptions.GroupColumn;
        if (groupColumn.IsNullOrEmpty()) throw new ArgumentException("面板预测必须通过 GroupColumn 指定分组列", nameof(options));

        var valueColumn = !forecastOptions.TargetColumn.IsNullOrEmpty() ? forecastOptions.TargetColumn : labelColumn;
        if (valueColumn.IsNullOrEmpty()) throw new ArgumentException("面板预测必须指定数值列", nameof(options));
        if (!frame.TryGetColumn(groupColumn, out var groups)) throw new KeyNotFoundException($"不存在分组列[{groupColumn}]");
        if (!frame.TryGetColumn(valueColumn, out _)) throw new KeyNotFoundException($"不存在数值列[{valueColumn}]");

        Models.Clear();
        var rowsByGroup = new Dictionary<Double, List<Int32>>();
        for (var i = 0; i < groups.Length; i++)
        {
            if (!rowsByGroup.TryGetValue(groups[i], out var rows))
            {
                rows = [];
                rowsByGroup[groups[i]] = rows;
            }
            rows.Add(i);
        }

        var columns = new List<String> { valueColumn };
        if (!forecastOptions.TimeColumn.IsNullOrEmpty()) columns.Insert(0, forecastOptions.TimeColumn);

        var sumMae = 0D;
        var sumRmse = 0D;
        var count = 0;
        foreach (var pair in rowsByGroup)
        {
            forecastOptions.CancellationToken.ThrowIfCancellationRequested();
            forecastOptions.Progress?.Report(new MlTrainingProgress
            {
                Stage = "train",
                Iteration = count + 1,
                TotalIterations = rowsByGroup.Count,
                Message = $"分组 {pair.Key:G6}",
            });

            var subset = frame.SelectColumns(columns).Subset(pair.Value);
            var groupOptions = CloneOptions(forecastOptions);
            groupOptions.GroupColumn = null;

            var trainer = new ForecastTrainer();
            var info = trainer.Train(subset, valueColumn, groupOptions);
            Models[pair.Key] = (ForecastModel)trainer.Model;

            sumMae += info.Metrics.TryGetValue("MAE", out var mae) ? mae : 0;
            sumRmse += info.Metrics.TryGetValue("RMSE", out var rmse) ? rmse : 0;
            count++;
        }

        Info = new MlModelInfo
        {
            Name = !forecastOptions.ModelName.IsNullOrEmpty() ? forecastOptions.ModelName : valueColumn,
            Task = MlTask.Forecasting,
            Version = !forecastOptions.ModelVersion.IsNullOrEmpty() ? forecastOptions.ModelVersion : "1.0",
            FeatureNames = [valueColumn],
            LabelNames = [],
            CreatedAt = DateTime.Now,
            Metrics = new Dictionary<String, Double>
            {
                ["Groups"] = Models.Count,
                ["MAE"] = count > 0 ? sumMae / count : 0,
                ["RMSE"] = count > 0 ? sumRmse / count : 0,
                ["Horizon"] = forecastOptions.Horizon,
            },
        };

        return Info;
    }

    /// <summary>预测所有分组的未来值</summary>
    /// <returns>每个分组一个结果</returns>
    public IList<MlPanelPrediction> Predict()
    {
        if (Models.Count == 0) throw new InvalidOperationException("尚未训练模型，请先调用 Train");

        var result = new List<MlPanelPrediction>(Models.Count);
        foreach (var pair in Models)
        {
            var prediction = new ForecastPredictor(pair.Value).Predict(new MlFrame());
            result.Add(new MlPanelPrediction
            {
                Group = pair.Key,
                Forecast = prediction.Forecast,
                Lower = prediction.ForecastLower,
                Upper = prediction.ForecastUpper,
            });
        }
        result.Sort((a, b) => a.Group.CompareTo(b.Group));

        return result;
    }

    /// <summary>保存面板模型到目录</summary>
    /// <param name="directory">模型目录</param>
    /// <param name="name">模型名称</param>
    public void Save(String directory, String name)
    {
        if (directory == null) throw new ArgumentNullException(nameof(directory));
        if (name.IsNullOrWhiteSpace()) throw new ArgumentException("模型名称不能为空", nameof(name));
        if (Models.Count == 0) throw new InvalidOperationException("尚未训练模型");

        Directory.CreateDirectory(directory);
        var index = new PanelIndex { Info = Info, Groups = [], Files = [] };
        foreach (var pair in Models)
        {
            var file = $"{Sanitize(name)}-{pair.Key.ToString("G17", System.Globalization.CultureInfo.InvariantCulture)}.model";
            pair.Value.Save(Path.Combine(directory, file));
            index.Groups.Add(pair.Key);
            index.Files.Add(file);
        }

        File.WriteAllText(Path.Combine(directory, Sanitize(name) + ".panel.json"), index.ToJson());
    }

    /// <summary>从目录加载面板模型</summary>
    /// <param name="directory">模型目录</param>
    /// <param name="name">模型名称</param>
    public void Load(String directory, String name)
    {
        if (directory == null) throw new ArgumentNullException(nameof(directory));
        if (name.IsNullOrWhiteSpace()) throw new ArgumentException("模型名称不能为空", nameof(name));

        var json = File.ReadAllText(Path.Combine(directory, Sanitize(name) + ".panel.json"));
        var index = json.ToJsonEntity<PanelIndex>() ?? throw new InvalidDataException("面板模型索引损坏");

        Models.Clear();
        for (var i = 0; i < index.Files.Count; i++)
        {
            var model = new ForecastModel();
            model.Load(Path.Combine(directory, index.Files[i]));
            Models[index.Groups[i]] = model;
        }
        Info = index.Info;
    }

    private static ForecastOptions CloneOptions(ForecastOptions options) => new()
    {
        TimeColumn = options.TimeColumn,
        TargetColumn = options.TargetColumn,
        Horizon = options.Horizon,
        SeasonLength = options.SeasonLength,
        ArOrder = options.ArOrder,
        DifferenceOrder = options.DifferenceOrder,
        Algorithm = options.Algorithm,
        AutoOrder = options.AutoOrder,
        ValidationRatio = options.ValidationRatio,
        Seed = options.Seed,
        ModelName = options.ModelName,
        ModelVersion = options.ModelVersion,
        Progress = options.Progress,
        CancellationToken = options.CancellationToken,
    };

    private static String Sanitize(String value)
    {
        var invalid = Path.GetInvalidFileNameChars();
        var builder = new StringBuilder(value.Length);
        foreach (var ch in value) builder.Append(Array.IndexOf(invalid, ch) >= 0 ? '_' : ch);

        return builder.ToString();
    }

    private sealed class PanelIndex
    {
        public MlModelInfo Info { get; set; }
        public List<Double> Groups { get; set; } = [];
        public List<String> Files { get; set; } = [];
    }
}
