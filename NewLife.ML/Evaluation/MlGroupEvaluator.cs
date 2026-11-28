namespace NewLife.ML;

/// <summary>分组分类指标</summary>
public class MlGroupMetrics
{
    /// <summary>分组值</summary>
    public Double Group { get; set; }

    /// <summary>样本数</summary>
    public Int32 Count { get; set; }

    /// <summary>样本量是否达到最小要求</summary>
    public Boolean Sufficient { get; set; }

    /// <summary>准确率</summary>
    public Double Accuracy { get; set; }

    /// <summary>精确率</summary>
    public Double Precision { get; set; }

    /// <summary>召回率</summary>
    public Double Recall { get; set; }

    /// <summary>F1</summary>
    public Double F1 { get; set; }

    /// <summary>准确率 95% 置信区间下界（Wilson）</summary>
    public Double AccuracyLower { get; set; }

    /// <summary>准确率 95% 置信区间上界（Wilson）</summary>
    public Double AccuracyUpper { get; set; }
}

/// <summary>分组回归指标</summary>
public class MlGroupRegressionMetrics
{
    /// <summary>分组值</summary>
    public Double Group { get; set; }

    /// <summary>样本数</summary>
    public Int32 Count { get; set; }

    /// <summary>样本量是否达到最小要求</summary>
    public Boolean Sufficient { get; set; }

    /// <summary>平均绝对误差</summary>
    public Double MAE { get; set; }

    /// <summary>均方根误差</summary>
    public Double RMSE { get; set; }

    /// <summary>MAE 95% 置信区间下界</summary>
    public Double MAELower { get; set; }

    /// <summary>MAE 95% 置信区间上界</summary>
    public Double MAEUpper { get; set; }
}

/// <summary>分群评估</summary>
/// <remarks>
/// 整体指标合格不代表每个群体都合格。按地区、渠道、设备型号等维度分组计算指标，
/// 可以及早发现"模型对某类客户整体失效"。样本量不足的组会被标记，避免过度解读。
/// </remarks>
/// <example>
/// <code>
/// var metrics = MlGroupEvaluator.Evaluate(expected, predicted, regions, minSamples: 30);
/// foreach (var item in metrics)
///     if (item.Sufficient &amp;&amp; item.Accuracy &lt; 0.7)
///         Console.WriteLine($"分组 {item.Group} 准确率仅 {item.Accuracy:P1}");
/// </code>
/// </example>
public static class MlGroupEvaluator
{
    /// <summary>按分组计算分类指标</summary>
    /// <param name="expected">真实标签</param>
    /// <param name="predicted">预测标签</param>
    /// <param name="groups">分组值，与样本一一对应</param>
    /// <param name="minSamples">最小样本数，低于该值的分组标记为样本不足</param>
    /// <returns>每个分组的指标</returns>
    public static IList<MlGroupMetrics> Evaluate(Int32[] expected, Int32[] predicted, Double[] groups, Int32 minSamples = 30)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (predicted == null) throw new ArgumentNullException(nameof(predicted));
        if (groups == null) throw new ArgumentNullException(nameof(groups));
        if (expected.Length != predicted.Length || expected.Length != groups.Length) throw new ArgumentException("标签与分组的样本数不一致");

        var classCount = 0;
        for (var i = 0; i < expected.Length; i++)
        {
            if (expected[i] > classCount) classCount = expected[i];
            if (predicted[i] > classCount) classCount = predicted[i];
        }
        classCount++;

        var buckets = new Dictionary<Double, List<Int32>>();
        for (var i = 0; i < groups.Length; i++)
        {
            if (!buckets.TryGetValue(groups[i], out var list))
            {
                list = [];
                buckets[groups[i]] = list;
            }
            list.Add(i);
        }

        var result = new List<MlGroupMetrics>();
        foreach (var pair in buckets)
        {
            var indexes = pair.Value;
            var expectedValues = new Int32[indexes.Count];
            var predictedValues = new Int32[indexes.Count];
            for (var i = 0; i < indexes.Count; i++)
            {
                expectedValues[i] = expected[indexes[i]];
                predictedValues[i] = predicted[indexes[i]];
            }

            var metrics = ClassificationMetrics.Compute(expectedValues, predictedValues, classCount);
            var (lower, upper) = Wilson(metrics.Accuracy, indexes.Count);
            result.Add(new MlGroupMetrics
            {
                Group = pair.Key,
                Count = indexes.Count,
                Sufficient = indexes.Count >= minSamples,
                Accuracy = metrics.Accuracy,
                Precision = metrics.Precision,
                Recall = metrics.Recall,
                F1 = metrics.F1,
                AccuracyLower = lower,
                AccuracyUpper = upper,
            });
        }

        result.Sort((a, b) => a.Group.CompareTo(b.Group));

        return result;
    }

    /// <summary>按分组计算回归指标</summary>
    /// <param name="expected">真实值</param>
    /// <param name="predicted">预测值</param>
    /// <param name="groups">分组值</param>
    /// <param name="minSamples">最小样本数</param>
    /// <returns>每个分组的指标</returns>
    public static IList<MlGroupRegressionMetrics> EvaluateRegression(Double[] expected, Double[] predicted, Double[] groups, Int32 minSamples = 30)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (predicted == null) throw new ArgumentNullException(nameof(predicted));
        if (groups == null) throw new ArgumentNullException(nameof(groups));
        if (expected.Length != predicted.Length || expected.Length != groups.Length) throw new ArgumentException("数值与分组的样本数不一致");

        var buckets = new Dictionary<Double, List<Int32>>();
        for (var i = 0; i < groups.Length; i++)
        {
            if (!buckets.TryGetValue(groups[i], out var list))
            {
                list = [];
                buckets[groups[i]] = list;
            }
            list.Add(i);
        }

        var result = new List<MlGroupRegressionMetrics>();
        foreach (var pair in buckets)
        {
            var indexes = pair.Value;
            var expectedValues = new Double[indexes.Count];
            var predictedValues = new Double[indexes.Count];
            for (var i = 0; i < indexes.Count; i++)
            {
                expectedValues[i] = expected[indexes[i]];
                predictedValues[i] = predicted[indexes[i]];
            }

            var metrics = RegressionMetrics.Compute(expectedValues, predictedValues);
            var (lower, upper) = MeanConfidence(expectedValues, predictedValues, metrics.MAE);
            result.Add(new MlGroupRegressionMetrics
            {
                Group = pair.Key,
                Count = indexes.Count,
                Sufficient = indexes.Count >= minSamples,
                MAE = metrics.MAE,
                RMSE = metrics.RMSE,
                MAELower = lower,
                MAEUpper = upper,
            });
        }

        result.Sort((a, b) => a.Group.CompareTo(b.Group));

        return result;
    }

    private static (Double Lower, Double Upper) Wilson(Double proportion, Int32 count, Double z = 1.96)
    {
        if (count <= 0) return (0, 0);

        var denominator = 1 + z * z / count;
        var center = (proportion + z * z / (2 * count)) / denominator;
        var margin = z * Math.Sqrt(proportion * (1 - proportion) / count + z * z / (4 * count * count)) / denominator;

        return (Math.Max(0, center - margin), Math.Min(1, center + margin));
    }

    private static (Double Lower, Double Upper) MeanConfidence(Double[] expected, Double[] predicted, Double mean)
    {
        var count = expected.Length;
        if (count <= 1) return (mean, mean);

        var variance = 0D;
        for (var i = 0; i < count; i++)
        {
            var diff = Math.Abs(expected[i] - predicted[i]) - mean;
            variance += diff * diff;
        }
        variance /= count - 1;

        var margin = 1.96 * Math.Sqrt(variance / count);
        return (Math.Max(0, mean - margin), mean + margin);
    }
}
