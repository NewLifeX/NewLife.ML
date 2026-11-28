using System.Text;

namespace NewLife.ML;

/// <summary>模型候选</summary>
public class MlModelCandidate
{
    /// <summary>候选名称</summary>
    public String Name { get; set; }

    /// <summary>训练器工厂</summary>
    public Func<IMlTrainer> Factory { get; set; }

    /// <summary>创建候选</summary>
    /// <param name="name">名称</param>
    /// <param name="factory">训练器工厂</param>
    public MlModelCandidate(String name, Func<IMlTrainer> factory)
    {
        Name = name;
        Factory = factory;
    }
}

/// <summary>模型对比条目</summary>
public class MlComparisonEntry
{
    /// <summary>候选名称</summary>
    public String Name { get; set; }

    /// <summary>指标</summary>
    public IDictionary<String, Double> Metrics { get; set; } = new Dictionary<String, Double>();

    /// <summary>模型元信息</summary>
    public MlModelInfo Info { get; set; }

    /// <summary>失败原因，成功时为空</summary>
    public String Error { get; set; }
}

/// <summary>模型对比结果</summary>
public class MlModelComparisonResult
{
    /// <summary>主指标名称</summary>
    public String Metric { get; set; }

    /// <summary>主指标是否越小越好</summary>
    public Boolean LowerIsBetter { get; set; }

    /// <summary>对比条目，按主指标排序</summary>
    public IList<MlComparisonEntry> Entries { get; set; } = [];

    /// <summary>最优条目</summary>
    public MlComparisonEntry Best { get; set; }

    /// <summary>输出 Markdown</summary>
    /// <returns>Markdown 文本</returns>
    public String ToMarkdown()
    {
        var builder = new StringBuilder();
        builder.AppendLine("## 模型对比");
        builder.AppendLine();
        builder.AppendLine($"- 主指标：{Metric}（{(LowerIsBetter ? "越小越好" : "越大越好")}）");
        builder.AppendLine();
        builder.AppendLine("| 模型 | 主指标 | 指标明细 | 状态 |");
        builder.AppendLine("|---|---:|---|---|");
        foreach (var entry in Entries)
        {
            var score = entry.Metrics.TryGetValue(Metric, out var value) ? value.ToString("F4") : "-";
            var details = String.Join("，", entry.Metrics.Where(x => x.Key != Metric).Select(x => $"{x.Key}={x.Value:F4}"));
            builder.AppendLine($"| {entry.Name} | {score} | {details} | {(entry.Error.IsNullOrEmpty() ? "成功" : entry.Error)} |");
        }

        return builder.ToString();
    }
}

/// <summary>模型对比</summary>
/// <remarks>
/// 在同一份训练/验证切分上比较多个训练器或多组参数，避免"各自用不同切分"导致无法比较。
/// 结果按主指标排序，可直接用于选型报告。
/// </remarks>
/// <example>
/// <code>
/// var result = MlModelComparison.Run(
/// [
///     new("LightGBM", () => new LightGbmTrainer()),
///     new("线性", () => new LinearRegressionTrainer()),
/// ], frame, "Y", options);
/// Console.WriteLine(result.Best.Name);
/// </code>
/// </example>
public static class MlModelComparison
{
    /// <summary>运行模型对比</summary>
    /// <param name="candidates">候选列表</param>
    /// <param name="frame">样本容器</param>
    /// <param name="labelColumn">标签列名</param>
    /// <param name="options">训练参数</param>
    /// <param name="folds">交叉验证折数，0 或 1 表示单次训练</param>
    /// <param name="metric">主指标名，为空时按任务取默认指标</param>
    /// <returns>对比结果</returns>
    public static MlModelComparisonResult Run(IList<MlModelCandidate> candidates, MlFrame frame, String labelColumn, MlTrainerOptions options = null, Int32 folds = 0, String metric = null)
    {
        if (candidates == null) throw new ArgumentNullException(nameof(candidates));
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (labelColumn == null) throw new ArgumentNullException(nameof(labelColumn));

        options ??= new MlTrainerOptions();
        var primary = metric.IsNullOrEmpty() ? ResolveMetric(options.Task) : metric;
        var lowerIsBetter = IsLowerBetter(primary);
        var result = new MlModelComparisonResult { Metric = primary, LowerIsBetter = lowerIsBetter };

        foreach (var candidate in candidates)
        {
            var entry = new MlComparisonEntry { Name = candidate.Name };
            try
            {
                if (candidate.Factory == null) throw new ArgumentException("候选训练器工厂为空", nameof(candidates));
                if (folds >= 2)
                {
                    var cv = MlCrossValidation.Run(candidate.Factory, frame, labelColumn, options, folds, options.Seed);
                    entry.Metrics = cv.Mean;
                }
                else
                {
                    var trainer = candidate.Factory() ?? throw new InvalidOperationException("训练器工厂返回 null");
                    entry.Info = trainer.Train(frame, labelColumn, options.Clone());
                    entry.Metrics = entry.Info.Metrics;
                }
            }
            catch (Exception ex)
            {
                entry.Error = ex.Message;
            }

            result.Entries.Add(entry);
        }

        var ordered = lowerIsBetter
            ? result.Entries.OrderBy(x => x.Error.IsNullOrEmpty() && x.Metrics.ContainsKey(primary) ? x.Metrics[primary] : Double.MaxValue).ToList()
            : result.Entries.OrderByDescending(x => x.Error.IsNullOrEmpty() && x.Metrics.ContainsKey(primary) ? x.Metrics[primary] : Double.MinValue).ToList();

        result.Entries = ordered;
        result.Best = ordered.FirstOrDefault(x => x.Error.IsNullOrEmpty());

        return result;
    }

    /// <summary>解析默认主指标</summary>
    /// <param name="task">任务类型</param>
    /// <returns>指标名称</returns>
    public static String ResolveMetric(MlTask task) => task switch
    {
        MlTask.BinaryClassification => "AUC",
        MlTask.MulticlassClassification => "Accuracy",
        MlTask.MultiLabel => "SubsetAccuracy",
        MlTask.Regression => "RMSE",
        MlTask.Ranking => "NDCG@10",
        MlTask.Clustering => "Silhouette",
        MlTask.AnomalyDetection => "AUC",
        MlTask.Forecasting => "RMSE",
        MlTask.SurvivalAnalysis => "CIndex",
        _ => "Accuracy",
    };

    /// <summary>判断指标是否越小越好</summary>
    /// <param name="metric">指标名</param>
    /// <returns>越小越好时返回 true</returns>
    public static Boolean IsLowerBetter(String metric) => metric is "RMSE" or "MAE" or "MSE" or "LogLoss" or "Brier" or "MAPE" or "sMAPE";
}
