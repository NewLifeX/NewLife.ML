namespace NewLife.ML;

/// <summary>反事实方向</summary>
public enum MlCounterfactualDirection
{
    /// <summary>降低目标概率</summary>
    Lower,

    /// <summary>提高目标概率</summary>
    Higher,
}

/// <summary>特征调整范围</summary>
public class MlFeatureRange
{
    /// <summary>最小值</summary>
    public Double Min { get; set; }

    /// <summary>最大值</summary>
    public Double Max { get; set; }
}

/// <summary>反事实参数</summary>
public class MlCounterfactualOptions
{
    /// <summary>最多改动几个特征，默认 3</summary>
    public Int32 MaxChanges { get; set; } = 3;

    /// <summary>每个特征的搜索步数，默认 10</summary>
    public Int32 Steps { get; set; } = 10;

    /// <summary>目标概率，默认 0.3</summary>
    public Double TargetProbability { get; set; } = 0.3;

    /// <summary>调整方向</summary>
    public MlCounterfactualDirection Direction { get; set; } = MlCounterfactualDirection.Lower;

    /// <summary>不可调整的特征</summary>
    public String[] ImmutableFeatures { get; set; } = [];

    /// <summary>各特征的可调整范围，未指定的特征按当前值上下 50% 推导</summary>
    public IDictionary<String, MlFeatureRange> Ranges { get; set; } = new Dictionary<String, MlFeatureRange>();
}

/// <summary>反事实结果</summary>
public class MlCounterfactualResult
{
    /// <summary>是否达到目标概率</summary>
    public Boolean Found { get; set; }

    /// <summary>原始概率</summary>
    public Double OriginalProbability { get; set; }

    /// <summary>调整后概率</summary>
    public Double NewProbability { get; set; }

    /// <summary>特征调整建议，键为特征名，值为建议取值</summary>
    public IDictionary<String, Double> Changes { get; set; } = new Dictionary<String, Double>();

    /// <summary>可读说明</summary>
    public IList<String> Suggestions { get; set; } = [];
}

/// <summary>反事实建议</summary>
/// <remarks>
/// 解释"这一条为什么"之外，业务更常问"要改什么才能改变结果"。
/// 本类在给定范围内逐个特征搜索最小改动，使预测概率朝目标方向变化；不改动不可变特征。
/// 建议是模型视角的近似，落地前需业务确认可行性。
/// </remarks>
/// <example>
/// <code>
/// var result = MlCounterfactualExplainer.Explain(predictor, sample, new MlCounterfactualOptions
/// {
///     TargetProbability = 0.3,
///     ImmutableFeatures = ["Age"],
///     Ranges = { ["Income"] = new MlFeatureRange { Min = 0, Max = 100 } },
/// });
/// foreach (var suggestion in result.Suggestions) Console.WriteLine(suggestion);
/// </code>
/// </example>
public static class MlCounterfactualExplainer
{
    /// <summary>搜索反事实建议</summary>
    /// <param name="predictor">预测器，二分类输出正类概率，回归输出数值</param>
    /// <param name="sample">单行样本</param>
    /// <param name="options">搜索参数</param>
    /// <returns>反事实结果</returns>
    public static MlCounterfactualResult Explain(IMlPredictor predictor, MlFrame sample, MlCounterfactualOptions options = null)
    {
        if (predictor == null) throw new ArgumentNullException(nameof(predictor));
        if (sample == null) throw new ArgumentNullException(nameof(sample));
        if (sample.RowCount == 0) throw new ArgumentException("样本不能为空", nameof(sample));

        options ??= new MlCounterfactualOptions();
        var frame = sample.RowCount == 1 ? sample.Clone() : sample.Subset([0]);
        var original = Predict(predictor, frame);
        var current = original;
        var result = new MlCounterfactualResult { OriginalProbability = original, NewProbability = original };

        var immutable = new HashSet<String>(options.ImmutableFeatures ?? [], StringComparer.Ordinal);
        var mutable = new List<String>();
        foreach (var name in frame.ColumnNames)
        {
            if (!immutable.Contains(name)) mutable.Add(name);
        }
        if (mutable.Count == 0) return Finish(result, original, options);

        for (var change = 0; change < options.MaxChanges; change++)
        {
            if (Reached(current, options)) break;

            String bestFeature = null;
            var bestValue = 0D;
            var bestProbability = current;
            var bestImprovement = 0D;
            foreach (var name in mutable)
            {
                var values = frame.GetColumn(name);
                if (values.Length == 0 || Double.IsNaN(values[0])) continue;

                var originalValue = values[0];
                var range = ResolveRange(name, originalValue, options);
                for (var step = 0; step <= options.Steps; step++)
                {
                    var candidate = options.Steps > 0 ? range.Min + (range.Max - range.Min) * step / options.Steps : range.Min;
                    if (Math.Abs(candidate - originalValue) < 1e-12) continue;

                    values[0] = candidate;
                    var probability = Predict(predictor, frame);
                    values[0] = originalValue;

                    var improvement = options.Direction == MlCounterfactualDirection.Lower ? current - probability : probability - current;
                    if (improvement > bestImprovement)
                    {
                        bestImprovement = improvement;
                        bestFeature = name;
                        bestValue = candidate;
                        bestProbability = probability;
                    }
                }
            }

            if (bestFeature == null || bestImprovement < 1e-9) break;

            frame.GetColumn(bestFeature)[0] = bestValue;
            current = bestProbability;
            result.Changes[bestFeature] = bestValue;
        }

        return Finish(result, current, options);
    }

    private static MlCounterfactualResult Finish(MlCounterfactualResult result, Double probability, MlCounterfactualOptions options)
    {
        result.NewProbability = probability;
        result.Found = Reached(probability, options);
        foreach (var pair in result.Changes)
        {
            result.Suggestions.Add($"将 {pair.Key} 调整为 {pair.Value:G6}，预计概率从 {result.OriginalProbability:F4} 变为 {probability:F4}");
        }

        return result;
    }

    private static Boolean Reached(Double probability, MlCounterfactualOptions options) => options.Direction == MlCounterfactualDirection.Lower ? probability <= options.TargetProbability : probability >= options.TargetProbability;

    private static MlFeatureRange ResolveRange(String name, Double value, MlCounterfactualOptions options)
    {
        if (options.Ranges != null && options.Ranges.TryGetValue(name, out var range)) return range;

        var span = Math.Max(Math.Abs(value) * 0.5, 1);

        return new MlFeatureRange { Min = value - span, Max = value + span };
    }

    private static Double Predict(IMlPredictor predictor, MlFrame frame)
    {
        var prediction = predictor.Predict(frame);

        return prediction.Scores is { Length: 2 } ? prediction.GetScore(1) : prediction.Value;
    }
}
