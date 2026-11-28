using NewLife.Serialization;

namespace NewLife.ML;

/// <summary>漂移等级</summary>
public enum MlDriftLevel
{
    /// <summary>无明显漂移</summary>
    None,

    /// <summary>轻度漂移，建议关注</summary>
    Warning,

    /// <summary>显著漂移，建议重训</summary>
    Alert,
}

/// <summary>漂移检测参数</summary>
public class MlDriftOptions
{
    /// <summary>数值列分箱数，默认 10</summary>
    public Int32 Bins { get; set; } = 10;

    /// <summary>类别列最大取值数，默认 50</summary>
    public Int32 MaxCategories { get; set; } = 50;

    /// <summary>PSI 预警阈值，默认 0.1</summary>
    public Double WarningThreshold { get; set; } = 0.1;

    /// <summary>PSI 告警阈值，默认 0.25</summary>
    public Double AlertThreshold { get; set; } = 0.25;
}

/// <summary>训练分布摘要中的单列</summary>
public class MlDriftColumn
{
    /// <summary>列名</summary>
    public String Name { get; set; }

    /// <summary>是否为类别列</summary>
    public Boolean Categorical { get; set; }

    /// <summary>数值列的分箱边界</summary>
    public Double[] Edges { get; set; } = [];

    /// <summary>基准频次，数值列为各分箱计数，类别列为各取值计数</summary>
    public Double[] Counts { get; set; } = [];

    /// <summary>类别取值，数值列为空</summary>
    public Double[] Values { get; set; } = [];

    /// <summary>缺失率</summary>
    public Double MissingRate { get; set; }

    /// <summary>均值，类别列为 0</summary>
    public Double Mean { get; set; }

    /// <summary>标准差，类别列为 0</summary>
    public Double StdDev { get; set; }
}

/// <summary>训练分布摘要</summary>
public class MlDriftBaseline
{
    /// <summary>基准行数</summary>
    public Int32 Rows { get; set; }

    /// <summary>各列摘要</summary>
    public IList<MlDriftColumn> Columns { get; set; } = [];

    /// <summary>序列化为 JSON</summary>
    /// <returns>JSON 文本</returns>
    public String ToJsonText() => this.ToJson();

    /// <summary>从 JSON 还原</summary>
    /// <param name="json">JSON 文本</param>
    /// <returns>摘要，解析失败时返回 null</returns>
    public static MlDriftBaseline FromJson(String json) => json.IsNullOrEmpty() ? null : json.ToJsonEntity<MlDriftBaseline>();
}

/// <summary>单列漂移结果</summary>
public class MlDriftFeature
{
    /// <summary>列名</summary>
    public String Name { get; set; }

    /// <summary>PSI</summary>
    public Double Psi { get; set; }

    /// <summary>KS 统计量，类别列为 0</summary>
    public Double Ks { get; set; }

    /// <summary>Wasserstein 距离，类别列为 0</summary>
    public Double Wasserstein { get; set; }

    /// <summary>当前缺失率</summary>
    public Double MissingRate { get; set; }

    /// <summary>漂移等级</summary>
    public MlDriftLevel Level { get; set; }
}

/// <summary>漂移报告</summary>
public class MlDriftReport
{
    /// <summary>当前样本行数</summary>
    public Int32 Rows { get; set; }

    /// <summary>各列漂移结果</summary>
    public IList<MlDriftFeature> Features { get; set; } = [];

    /// <summary>是否存在告警级漂移</summary>
    public Boolean Drifted { get; set; }

    /// <summary>PSI 预警阈值</summary>
    public Double WarningThreshold { get; set; }

    /// <summary>PSI 告警阈值</summary>
    public Double AlertThreshold { get; set; }

    /// <summary>输出 Markdown</summary>
    /// <returns>Markdown 文本</returns>
    public String ToMarkdown()
    {
        var builder = new System.Text.StringBuilder();
        builder.AppendLine("## 漂移检测");
        builder.AppendLine();
        builder.AppendLine($"- 样本行数：{Rows}");
        builder.AppendLine($"- 阈值：预警 {WarningThreshold:F4}，告警 {AlertThreshold:F4}");
        builder.AppendLine($"- 结论：{(Drifted ? "存在显著漂移" : "未发现显著漂移")}");
        builder.AppendLine();
        builder.AppendLine("| 列 | PSI | KS | Wasserstein | 缺失率 | 等级 |");
        builder.AppendLine("|---|---:|---:|---:|---:|---|");
        foreach (var feature in Features)
        {
            builder.AppendLine($"| {feature.Name} | {feature.Psi:F4} | {feature.Ks:F4} | {feature.Wasserstein:F4} | {feature.MissingRate:P1} | {feature.Level} |");
        }

        return builder.ToString();
    }

    /// <summary>输出 JSON</summary>
    /// <returns>JSON 文本</returns>
    public String ToJsonText() => this.ToJson();
}

/// <summary>漂移检测</summary>
/// <remarks>
/// 以训练分布为基准，比较新样本的特征分布：PSI 衡量整体偏移，KS 与 Wasserstein 衡量数值分布差异。
/// 基准摘要可写入模型元信息，随模型文件一起部署，不需要保留原始训练数据。
/// </remarks>
/// <example>
/// <code>
/// MlDriftDetector.Attach(info, MlDriftDetector.Fit(trainFrame));
/// var report = MlDriftDetector.Detect(info, newFrame);
/// if (report.Drifted) Console.WriteLine("模型需要重训");
/// </code>
/// </example>
public static class MlDriftDetector
{
    /// <summary>建立训练分布摘要</summary>
    /// <param name="frame">训练样本</param>
    /// <param name="options">检测参数</param>
    /// <returns>分布摘要</returns>
    public static MlDriftBaseline Fit(MlFrame frame, MlDriftOptions options = null)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        options ??= new MlDriftOptions();
        var baseline = new MlDriftBaseline { Rows = frame.RowCount };
        foreach (var name in frame.ColumnNames)
        {
            var values = frame.GetColumn(name);
            var column = new MlDriftColumn { Name = name };
            var valid = new List<Double>();
            var missing = 0;
            for (var i = 0; i < values.Length; i++)
            {
                if (Double.IsNaN(values[i])) missing++;
                else valid.Add(values[i]);
            }
            column.MissingRate = values.Length > 0 ? (Double)missing / values.Length : 0;

            var distinct = new HashSet<Double>(valid);
            column.Categorical = distinct.Count <= options.MaxCategories && distinct.Count < Math.Max(3, valid.Count / 2);
            if (column.Categorical)
            {
                var list = new List<Double>(distinct);
                list.Sort();
                column.Values = list.ToArray();
                var counts = new Double[list.Count];
                foreach (var value in valid)
                {
                    var index = list.IndexOf(value);
                    if (index >= 0) counts[index]++;
                }
                column.Counts = counts;
            }
            else
            {
                valid.Sort();
                var edges = new Double[Math.Max(1, options.Bins - 1)];
                for (var i = 1; i < options.Bins; i++) edges[i - 1] = Quantile(valid, (Double)i / options.Bins);
                column.Edges = edges;
                column.Counts = CountBins(valid, edges);

                var sum = 0D;
                var sumSquares = 0D;
                foreach (var value in valid)
                {
                    sum += value;
                    sumSquares += value * value;
                }
                if (valid.Count > 0)
                {
                    column.Mean = sum / valid.Count;
                    column.StdDev = valid.Count > 1 ? Math.Sqrt(Math.Max(0, (sumSquares - valid.Count * column.Mean * column.Mean) / (valid.Count - 1))) : 0;
                }
            }

            baseline.Columns.Add(column);
        }

        return baseline;
    }

    /// <summary>预测分列名，用于预测级漂移</summary>
    public const String PredictionColumnName = "Prediction";

    /// <summary>以预测分建立漂移基准</summary>
    /// <param name="predictor">预测器</param>
    /// <param name="frame">基准样本</param>
    /// <param name="options">检测参数</param>
    /// <returns>预测分分布摘要</returns>
    public static MlDriftBaseline Fit(IMlPredictor predictor, MlFrame frame, MlDriftOptions options = null) => Fit(null, predictor, frame, options);

    /// <summary>以预测分建立漂移基准</summary>
    /// <param name="info">模型元信息，用于判断任务类型；可为空</param>
    /// <param name="predictor">预测器</param>
    /// <param name="frame">基准样本</param>
    /// <param name="options">检测参数</param>
    /// <returns>预测分分布摘要</returns>
    public static MlDriftBaseline Fit(MlModelInfo info, IMlPredictor predictor, MlFrame frame, MlDriftOptions options = null)
    {
        if (predictor == null) throw new ArgumentNullException(nameof(predictor));
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        return Fit(BuildPredictionFrame(predictor, frame, info?.Task), options);
    }

    /// <summary>把分布摘要写入模型元信息</summary>
    /// <param name="info">模型元信息</param>
    /// <param name="baseline">分布摘要</param>
    public static void Attach(MlModelInfo info, MlDriftBaseline baseline)
    {
        if (info == null) throw new ArgumentNullException(nameof(info));
        if (baseline == null) throw new ArgumentNullException(nameof(baseline));

        info.DriftBaseline = baseline.ToJsonText();
    }

    /// <summary>用模型元信息中的基准检测漂移</summary>
    /// <param name="info">模型元信息</param>
    /// <param name="frame">新样本</param>
    /// <param name="options">检测参数</param>
    /// <returns>漂移报告</returns>
    public static MlDriftReport Detect(MlModelInfo info, MlFrame frame, MlDriftOptions options = null)
    {
        var baseline = MlDriftBaseline.FromJson(info?.DriftBaseline);
        if (baseline == null) throw new InvalidOperationException("模型元信息中没有漂移基准，请先调用 Attach");

        return Detect(baseline, frame, options);
    }

    /// <summary>用模型元信息中的基准检测预测级漂移</summary>
    /// <param name="info">模型元信息</param>
    /// <param name="predictor">预测器</param>
    /// <param name="frame">新样本</param>
    /// <param name="options">检测参数</param>
    /// <returns>漂移报告</returns>
    public static MlDriftReport Detect(MlModelInfo info, IMlPredictor predictor, MlFrame frame, MlDriftOptions options = null)
    {
        var baseline = MlDriftBaseline.FromJson(info?.DriftBaseline);
        if (baseline == null) throw new InvalidOperationException("模型元信息中没有漂移基准，请先调用 Attach");

        return Detect(baseline, predictor, frame, info.Task, options);
    }

    /// <summary>检测预测级漂移</summary>
    /// <param name="baseline">训练分布摘要</param>
    /// <param name="predictor">预测器</param>
    /// <param name="frame">新样本</param>
    /// <param name="task">任务类型，用于选择预测分；为空时按预测结果自动判断</param>
    /// <param name="options">检测参数</param>
    /// <returns>漂移报告</returns>
    public static MlDriftReport Detect(MlDriftBaseline baseline, IMlPredictor predictor, MlFrame frame, MlTask? task = null, MlDriftOptions options = null)
    {
        if (baseline == null) throw new ArgumentNullException(nameof(baseline));
        if (predictor == null) throw new ArgumentNullException(nameof(predictor));
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        return Detect(baseline, BuildPredictionFrame(predictor, frame, task), options);
    }

    /// <summary>检测漂移</summary>
    /// <param name="baseline">训练分布摘要</param>
    /// <param name="frame">新样本</param>
    /// <param name="options">检测参数</param>
    /// <returns>漂移报告</returns>
    public static MlDriftReport Detect(MlDriftBaseline baseline, MlFrame frame, MlDriftOptions options = null)
    {
        if (baseline == null) throw new ArgumentNullException(nameof(baseline));
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        options ??= new MlDriftOptions();
        var report = new MlDriftReport
        {
            Rows = frame.RowCount,
            WarningThreshold = options.WarningThreshold,
            AlertThreshold = options.AlertThreshold,
        };
        foreach (var column in baseline.Columns)
        {
            if (!frame.TryGetColumn(column.Name, out var values)) continue;

            var feature = new MlDriftFeature { Name = column.Name };
            var valid = new List<Double>();
            var missing = 0;
            for (var i = 0; i < values.Length; i++)
            {
                if (Double.IsNaN(values[i])) missing++;
                else valid.Add(values[i]);
            }
            feature.MissingRate = values.Length > 0 ? (Double)missing / values.Length : 0;

            if (column.Categorical)
            {
                var counts = new Double[column.Values.Length];
                foreach (var value in valid)
                {
                    var index = Array.IndexOf(column.Values, value);
                    if (index >= 0) counts[index]++;
                }
                feature.Psi = Psi(column.Counts, counts);
            }
            else
            {
                valid.Sort();
                var counts = CountBins(valid, column.Edges);
                feature.Psi = Psi(column.Counts, counts);
                feature.Ks = Ks(valid, baseline, column);
                feature.Wasserstein = Wasserstein(valid, column);
            }

            feature.Level = feature.Psi >= options.AlertThreshold ? MlDriftLevel.Alert : feature.Psi >= options.WarningThreshold ? MlDriftLevel.Warning : MlDriftLevel.None;
            if (feature.Level == MlDriftLevel.Alert) report.Drifted = true;

            report.Features.Add(feature);
        }

        report.Features = [.. report.Features.OrderByDescending(x => x.Psi)];

        return report;
    }

    private static MlFrame BuildPredictionFrame(IMlPredictor predictor, MlFrame frame, MlTask? task)
    {
        var predictions = predictor.PredictBatch(frame);
        var values = new Double[predictions.Count];
        for (var i = 0; i < predictions.Count; i++) values[i] = SelectScore(predictions[i], task);

        var result = new MlFrame();
        result.AddColumn(PredictionColumnName, values);
        return result;
    }

    private static Double SelectScore(MlPrediction prediction, MlTask? task)
    {
        switch (task)
        {
            case MlTask.Regression:
                return prediction.Value;
            case MlTask.Ranking:
                return prediction.RankScore;
            case MlTask.AnomalyDetection:
                return prediction.AnomalyScore;
            case MlTask.Forecasting:
                return prediction.Forecast.Length > 0 ? prediction.Forecast[0] : prediction.Value;
            case MlTask.SurvivalAnalysis:
                return prediction.RiskScore;
            case MlTask.MulticlassClassification:
                return prediction.Label;
            case MlTask.Clustering:
                return prediction.ClusterId;
            case MlTask.MultiLabel:
            {
                var max = 0D;
                for (var i = 0; i < prediction.Scores.Length; i++) if (prediction.Scores[i] > max) max = prediction.Scores[i];
                return prediction.Scores.Length > 0 ? max : prediction.PositiveLabels.Length;
            }
        }

        if (prediction.Scores.Length > 2)
        {
            var max = 0D;
            for (var i = 0; i < prediction.Scores.Length; i++) if (prediction.Scores[i] > max) max = prediction.Scores[i];
            return max;
        }

        return prediction.Scores.Length > 1 ? prediction.Scores[1] : prediction.Scores.Length == 1 ? prediction.Scores[0] : prediction.Value;
    }

    private static Double[] CountBins(List<Double> values, Double[] edges)
    {
        var counts = new Double[edges.Length + 1];
        foreach (var value in values)
        {
            var bin = 0;
            while (bin < edges.Length && value > edges[bin]) bin++;
            counts[bin]++;
        }

        return counts;
    }

    private static Double Psi(Double[] reference, Double[] current)
    {
        var refTotal = 0D;
        var curTotal = 0D;
        foreach (var value in reference) refTotal += value;
        foreach (var value in current) curTotal += value;
        if (refTotal <= 0 || curTotal <= 0) return 0;

        var psi = 0D;
        var count = Math.Max(reference.Length, current.Length);
        for (var i = 0; i < count; i++)
        {
            var expected = i < reference.Length ? reference[i] / refTotal : 0;
            var actual = i < current.Length ? current[i] / curTotal : 0;
            expected = Math.Max(expected, 1e-6);
            actual = Math.Max(actual, 1e-6);
            psi += (actual - expected) * Math.Log(actual / expected);
        }

        return Math.Max(0, psi);
    }

    private static Double Ks(List<Double> current, MlDriftBaseline baseline, MlDriftColumn column)
    {
        if (current.Count == 0 || column.Counts.Length == 0) return 0;

        // 用基准分箱的累计分布与当前样本的累计分布比较
        var currentCounts = CountBins(current, column.Edges);
        var refTotal = 0D;
        var curTotal = 0D;
        foreach (var value in column.Counts) refTotal += value;
        foreach (var value in currentCounts) curTotal += value;
        if (refTotal <= 0 || curTotal <= 0) return 0;

        var refCumulative = 0D;
        var curCumulative = 0D;
        var max = 0D;
        for (var i = 0; i < column.Counts.Length; i++)
        {
            refCumulative += column.Counts[i] / refTotal;
            curCumulative += currentCounts[i] / curTotal;
            var diff = Math.Abs(refCumulative - curCumulative);
            if (diff > max) max = diff;
        }

        return max;
    }

    private static Double Wasserstein(List<Double> current, MlDriftColumn column)
    {
        // 以基准分箱为刻度，累计分布差乘以箱宽求和
        var currentCounts = CountBins(current, column.Edges);
        var refTotal = 0D;
        var curTotal = 0D;
        foreach (var value in column.Counts) refTotal += value;
        foreach (var value in currentCounts) curTotal += value;
        if (refTotal <= 0 || curTotal <= 0) return 0;

        var refCumulative = 0D;
        var curCumulative = 0D;
        var distance = 0D;
        var previous = column.Edges.Length > 0 ? column.Edges[0] : 0;
        for (var i = 0; i < column.Counts.Length; i++)
        {
            refCumulative += column.Counts[i] / refTotal;
            curCumulative += currentCounts[i] / curTotal;
            var edge = i < column.Edges.Length ? column.Edges[i] : previous + 1;
            var width = Math.Abs(edge - previous);
            distance += Math.Abs(refCumulative - curCumulative) * width;
            previous = edge;
        }

        return distance;
    }

    private static Double Quantile(List<Double> sorted, Double percentile)
    {
        if (sorted.Count == 0) return 0;
        if (sorted.Count == 1) return sorted[0];

        var position = (sorted.Count - 1) * percentile;
        var lower = (Int32)Math.Floor(position);
        var upper = (Int32)Math.Ceiling(position);
        if (lower == upper) return sorted[lower];

        return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
    }
}
