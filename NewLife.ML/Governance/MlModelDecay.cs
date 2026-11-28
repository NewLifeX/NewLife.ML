using System.Text;

namespace NewLife.ML;

/// <summary>模型衰减点</summary>
public class MlModelDecayPoint
{
    /// <summary>时间窗序号，从 1 开始</summary>
    public Int32 Window { get; set; }

    /// <summary>时间窗起始值</summary>
    public Double StartTime { get; set; }

    /// <summary>时间窗结束值</summary>
    public Double EndTime { get; set; }

    /// <summary>样本数</summary>
    public Int32 Count { get; set; }

    /// <summary>指标值</summary>
    public Double Metric { get; set; }
}

/// <summary>模型衰减报告</summary>
public class MlModelDecayReport
{
    /// <summary>指标名称</summary>
    public String Metric { get; set; }

    /// <summary>指标是否越小越好</summary>
    public Boolean LowerIsBetter { get; set; }

    /// <summary>各时间窗指标</summary>
    public IList<MlModelDecayPoint> Points { get; set; } = [];

    /// <summary>首个时间窗指标</summary>
    public Double First { get; set; }

    /// <summary>最后时间窗指标</summary>
    public Double Last { get; set; }

    /// <summary>首尾变化量</summary>
    public Double Change { get; set; }

    /// <summary>训练时记录的指标值；未提供模型元信息时为空</summary>
    public Double? TrainingMetric { get; set; }

    /// <summary>最后时间窗相对训练指标的变化量（末值 - 训练值）</summary>
    /// <remarks>指标越大越好时负值表示下降，越小越好时正值表示变差</remarks>
    public Double? ChangeFromTraining { get; set; }

    /// <summary>输出 Markdown</summary>
    /// <returns>Markdown 文本</returns>
    public String ToMarkdown()
    {
        var builder = new StringBuilder();
        builder.AppendLine("## 模型衰减");
        builder.AppendLine();
        builder.AppendLine($"- 指标：{Metric}（{(LowerIsBetter ? "越小越好" : "越大越好")}）");
        builder.AppendLine($"- 首尾变化：{Change:+0.###;-0.###;0}");
        if (TrainingMetric != null) builder.AppendLine($"- 训练指标：{TrainingMetric:F4}，末窗相对变化：{ChangeFromTraining:+0.###;-0.###;0}");
        builder.AppendLine();
        builder.AppendLine("| 窗口 | 起始 | 结束 | 样本数 | 指标 |");
        builder.AppendLine("|---:|---:|---:|---:|---:|");
        foreach (var point in Points) builder.AppendLine($"| {point.Window} | {point.StartTime:G6} | {point.EndTime:G6} | {point.Count} | {point.Metric:F4} |");

        return builder.ToString();
    }
}

/// <summary>模型衰减评估</summary>
/// <remarks>
/// 把带标签的新数据按时间切成若干窗口，分别计算指标，观察模型效果是否随时间下降。
/// 二分类看 AUC，多分类看准确率，回归看 RMSE；具体阈值由业务决定。
/// </remarks>
/// <example>
/// <code>
/// var report = MlModelDecay.Evaluate(predictor, frame, "Day", "Churn", windows: 6);
/// if (report.Change &lt; -0.05) Console.WriteLine("模型明显衰减");
/// </code>
/// </example>
public static class MlModelDecay
{
    /// <summary>评估模型衰减</summary>
    /// <param name="predictor">预测器</param>
    /// <param name="frame">带时间列与标签列的样本</param>
    /// <param name="timeColumn">时间列名</param>
    /// <param name="labelColumn">标签列名</param>
    /// <param name="windows">时间窗数量，至少 2</param>
    /// <returns>衰减报告</returns>
    public static MlModelDecayReport Evaluate(IMlPredictor predictor, MlFrame frame, String timeColumn, String labelColumn, Int32 windows = 5)
    {
        if (predictor == null) throw new ArgumentNullException(nameof(predictor));
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (windows < 2) throw new ArgumentOutOfRangeException(nameof(windows), "至少需要 2 个时间窗");
        if (!frame.TryGetColumn(timeColumn, out var times)) throw new KeyNotFoundException($"不存在时间列[{timeColumn}]");
        if (!frame.TryGetColumn(labelColumn, out var labels)) throw new KeyNotFoundException($"不存在标签列[{labelColumn}]");

        var rows = new Int32[frame.RowCount];
        for (var i = 0; i < rows.Length; i++) rows[i] = i;
        Array.Sort(rows, (a, b) =>
        {
            var compare = times[a].CompareTo(times[b]);
            return compare != 0 ? compare : a.CompareTo(b);
        });

        var probe = predictor.Predict(frame.Subset([rows[0]]));
        var kind = probe.Scores is { Length: 2 } ? 1 : probe.Scores is { Length: > 2 } ? 2 : 3;
        var report = new MlModelDecayReport
        {
            Metric = kind == 1 ? "AUC" : kind == 2 ? "Accuracy" : "RMSE",
            LowerIsBetter = kind == 3,
        };

        var size = (Int32)Math.Ceiling((Double)rows.Length / windows);
        for (var w = 0; w < windows; w++)
        {
            var start = w * size;
            var end = Math.Min(rows.Length, start + size);
            if (start >= end) break;

            var indexes = new Int32[end - start];
            Array.Copy(rows, start, indexes, 0, indexes.Length);
            var subset = frame.Subset(indexes);
            var predictions = predictor.PredictBatch(subset);
            var metric = kind switch
            {
                1 => BinaryMetric(predictions, labels, indexes),
                2 => MulticlassMetric(predictions, labels, indexes),
                _ => RegressionMetric(predictions, labels, indexes),
            };

            report.Points.Add(new MlModelDecayPoint
            {
                Window = w + 1,
                StartTime = times[indexes[0]],
                EndTime = times[indexes[indexes.Length - 1]],
                Count = indexes.Length,
                Metric = metric,
            });
        }

        if (report.Points.Count > 0)
        {
            report.First = report.Points[0].Metric;
            report.Last = report.Points[report.Points.Count - 1].Metric;
            report.Change = report.Last - report.First;
        }

        return report;
    }

    /// <summary>评估模型衰减，并对比训练时指标</summary>
    /// <param name="info">训练得到的模型元信息</param>
    /// <param name="predictor">预测器</param>
    /// <param name="frame">带时间列与标签列的样本</param>
    /// <param name="timeColumn">时间列名</param>
    /// <param name="labelColumn">标签列名</param>
    /// <param name="windows">时间窗数量，至少 2</param>
    /// <returns>衰减报告</returns>
    public static MlModelDecayReport Evaluate(MlModelInfo info, IMlPredictor predictor, MlFrame frame, String timeColumn, String labelColumn, Int32 windows = 5)
    {
        if (info == null) throw new ArgumentNullException(nameof(info));
        if (info.Task == MlTask.MultiLabel) return Evaluate(info, predictor, frame, timeColumn, windows);
        if (info.Task == MlTask.SurvivalAnalysis || info.Task == MlTask.Clustering || info.Task == MlTask.Forecasting)
            throw new NotSupportedException($"任务 {info.Task} 的衰减评估需要专用标签结构，请使用对应评估器");

        var report = Evaluate(predictor, frame, timeColumn, labelColumn, windows);
        if (info?.Metrics != null && info.Metrics.TryGetValue(report.Metric, out var training))
        {
            report.TrainingMetric = training;
            report.ChangeFromTraining = report.Last - training;
        }

        return report;
    }

    /// <summary>评估多标签模型衰减</summary>
    /// <param name="info">模型元信息，标签名来自 <see cref="MlModelInfo.LabelNames"/></param>
    /// <param name="predictor">预测器</param>
    /// <param name="frame">带时间列与多个标签列的样本</param>
    /// <param name="timeColumn">时间列名</param>
    /// <param name="windows">时间窗数量，至少 2</param>
    /// <returns>衰减报告，指标为子集准确率</returns>
    public static MlModelDecayReport Evaluate(MlModelInfo info, IMlPredictor predictor, MlFrame frame, String timeColumn, Int32 windows = 5)
    {
        if (info == null) throw new ArgumentNullException(nameof(info));
        if (info.Task != MlTask.MultiLabel) throw new ArgumentException("该重载仅用于多标签模型", nameof(info));
        if (predictor == null) throw new ArgumentNullException(nameof(predictor));
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (windows < 2) throw new ArgumentOutOfRangeException(nameof(windows), "至少需要 2 个时间窗");
        if (!frame.TryGetColumn(timeColumn, out var times)) throw new KeyNotFoundException($"不存在时间列[{timeColumn}]");

        var labelNames = info.LabelNames ?? [];
        if (labelNames.Length == 0) throw new InvalidOperationException("多标签模型缺少标签列信息");
        foreach (var name in labelNames)
        {
            if (!frame.TryGetColumn(name, out _)) throw new KeyNotFoundException($"不存在标签列[{name}]");
        }

        var rows = new Int32[frame.RowCount];
        for (var i = 0; i < rows.Length; i++) rows[i] = i;
        Array.Sort(rows, (a, b) =>
        {
            var compare = times[a].CompareTo(times[b]);
            return compare != 0 ? compare : a.CompareTo(b);
        });

        var report = new MlModelDecayReport { Metric = "SubsetAccuracy", LowerIsBetter = false };
        var size = (Int32)Math.Ceiling((Double)rows.Length / windows);
        for (var w = 0; w < windows; w++)
        {
            var start = w * size;
            var end = Math.Min(rows.Length, start + size);
            if (start >= end) break;

            var indexes = new Int32[end - start];
            Array.Copy(rows, start, indexes, 0, indexes.Length);
            var subset = frame.Subset(indexes);
            var predictions = predictor.PredictBatch(subset);

            var correct = 0;
            for (var i = 0; i < indexes.Length; i++)
            {
                var expected = new HashSet<Int32>();
                for (var k = 0; k < labelNames.Length; k++)
                {
                    if (subset.GetColumn(labelNames[k])[i] > 0.5) expected.Add(k);
                }

                var predicted = predictions[i].PositiveLabels ?? [];
                if (expected.Count != predicted.Length) continue;

                var match = true;
                foreach (var label in predicted)
                {
                    if (!expected.Contains(label))
                    {
                        match = false;
                        break;
                    }
                }
                if (match) correct++;
            }

            report.Points.Add(new MlModelDecayPoint
            {
                Window = w + 1,
                StartTime = times[indexes[0]],
                EndTime = times[indexes[indexes.Length - 1]],
                Count = indexes.Length,
                Metric = (Double)correct / indexes.Length,
            });
        }

        if (report.Points.Count > 0)
        {
            report.First = report.Points[0].Metric;
            report.Last = report.Points[report.Points.Count - 1].Metric;
            report.Change = report.Last - report.First;
        }
        if (info.Metrics != null && info.Metrics.TryGetValue("SubsetAccuracy", out var training))
        {
            report.TrainingMetric = training;
            report.ChangeFromTraining = report.Last - training;
        }

        return report;
    }

    private static Double BinaryMetric(IList<MlPrediction> predictions, Double[] labels, Int32[] rows)
    {
        var expected = new Int32[rows.Length];
        var scores = new Double[rows.Length];
        for (var i = 0; i < rows.Length; i++)
        {
            expected[i] = labels[rows[i]] > 0.5 ? 1 : 0;
            scores[i] = predictions[i].GetScore(1);
        }

        return ClassificationMetrics.ComputeAUC(expected, scores);
    }

    private static Double MulticlassMetric(IList<MlPrediction> predictions, Double[] labels, Int32[] rows)
    {
        var correct = 0;
        for (var i = 0; i < rows.Length; i++)
        {
            if (predictions[i].Label == (Int32)labels[rows[i]]) correct++;
        }

        return rows.Length > 0 ? (Double)correct / rows.Length : 0;
    }

    private static Double RegressionMetric(IList<MlPrediction> predictions, Double[] labels, Int32[] rows)
    {
        var expected = new Double[rows.Length];
        var predicted = new Double[rows.Length];
        for (var i = 0; i < rows.Length; i++)
        {
            expected[i] = labels[rows[i]];
            predicted[i] = predictions[i].Value;
        }

        return RegressionMetrics.Compute(expected, predicted).RMSE;
    }
}
