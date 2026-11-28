namespace NewLife.ML;

/// <summary>回归预测区间校准</summary>
/// <remarks>
/// 点预测之外，业务往往需要"大概在什么范围"。用验证集残差的分位数构造区间，
/// 不依赖算法内部结构，任何回归预测器都适用；区间参数随模型元信息保存。
/// </remarks>
/// <example>
/// <code>
/// var quantiles = MlIntervalCalibration.Fit(expected, predicted);
/// MlIntervalCalibration.Attach(info, expected, predicted);
/// var prediction = trainer.Predict(sample);
/// Console.WriteLine($"[{prediction.ValueLower:F1}, {prediction.ValueUpper:F1}]");
/// </code>
/// </example>
public static class MlIntervalCalibration
{
    /// <summary>拟合残差分位数</summary>
    /// <param name="expected">真实值</param>
    /// <param name="predicted">预测值</param>
    /// <param name="lowerQuantile">下界分位，默认 0.05</param>
    /// <param name="upperQuantile">上界分位，默认 0.95</param>
    /// <returns>残差分位数，顺序为下界、中位、上界</returns>
    public static Double[] Fit(Double[] expected, Double[] predicted, Double lowerQuantile = 0.05, Double upperQuantile = 0.95)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (predicted == null) throw new ArgumentNullException(nameof(predicted));
        if (expected.Length != predicted.Length) throw new ArgumentException("真实值与预测值的样本数不一致", nameof(predicted));
        if (expected.Length == 0) throw new ArgumentException("样本不能为空", nameof(expected));
        if (lowerQuantile < 0 || upperQuantile > 1 || lowerQuantile >= upperQuantile) throw new ArgumentOutOfRangeException(nameof(lowerQuantile));

        var residuals = new Double[expected.Length];
        for (var i = 0; i < residuals.Length; i++) residuals[i] = expected[i] - predicted[i];
        Array.Sort(residuals);

        return
        [
            Quantile(residuals, lowerQuantile),
            Quantile(residuals, 0.5),
            Quantile(residuals, upperQuantile),
        ];
    }

    /// <summary>把残差分位数写入模型元信息</summary>
    /// <param name="info">模型元信息</param>
    /// <param name="expected">真实值</param>
    /// <param name="predicted">预测值</param>
    public static void Attach(MlModelInfo info, Double[] expected, Double[] predicted)
    {
        if (info == null) throw new ArgumentNullException(nameof(info));

        info.ResidualQuantiles = Fit(expected, predicted);
    }

    /// <summary>为预测结果填充区间</summary>
    /// <param name="info">模型元信息</param>
    /// <param name="prediction">预测结果</param>
    public static void Apply(MlModelInfo info, MlPrediction prediction)
    {
        if (info?.ResidualQuantiles is not { Length: >= 3 } || prediction == null) return;

        var lower = prediction.Value + info.ResidualQuantiles[0];
        var upper = prediction.Value + info.ResidualQuantiles[2];
        prediction.ValueLower = Math.Min(prediction.Value, lower);
        prediction.ValueUpper = Math.Max(prediction.Value, upper);
    }

    private static Double Quantile(Double[] sorted, Double percentile)
    {
        if (sorted.Length == 0) return 0;
        if (sorted.Length == 1) return sorted[0];

        var position = (sorted.Length - 1) * percentile;
        var lower = (Int32)Math.Floor(position);
        var upper = (Int32)Math.Ceiling(position);
        if (lower == upper) return sorted[lower];

        return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
    }
}
