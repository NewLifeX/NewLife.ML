namespace NewLife.ML;

/// <summary>预测区间</summary>
/// <remarks>
/// 用回测残差的分位数构造区间，比固定比例更贴近实际误差；区间随步长按 sqrt(h) 扩张。
/// 这是经验区间，不保证覆盖率，报告时应说明依据。
/// </remarks>
public static class MlForecastInterval
{
    /// <summary>从回测误差估计区间</summary>
    /// <param name="errors">回测误差，实际值减预测值</param>
    /// <param name="confidence">置信水平，默认 0.9</param>
    /// <returns>残差分位数，顺序为下界、中位、上界</returns>
    public static Double[] FromErrors(Double[] errors, Double confidence = 0.9)
    {
        if (errors == null) throw new ArgumentNullException(nameof(errors));
        if (errors.Length == 0) throw new ArgumentException("误差不能为空", nameof(errors));
        if (confidence <= 0 || confidence >= 1) throw new ArgumentOutOfRangeException(nameof(confidence));

        var sorted = (Double[])errors.Clone();
        Array.Sort(sorted);
        var tail = (1 - confidence) / 2;

        return
        [
            Quantile(sorted, tail),
            Quantile(sorted, 0.5),
            Quantile(sorted, 1 - tail),
        ];
    }

    /// <summary>按步长扩张区间</summary>
    /// <param name="forecast">预测值</param>
    /// <param name="quantiles">残差分位数</param>
    /// <param name="lower">下界</param>
    /// <param name="upper">上界</param>
    public static void Expand(Double[] forecast, Double[] quantiles, out Double[] lower, out Double[] upper)
    {
        if (forecast == null) throw new ArgumentNullException(nameof(forecast));
        if (quantiles == null || quantiles.Length < 3) throw new ArgumentException("残差分位数至少需要 3 个", nameof(quantiles));

        // 去掉回测误差的系统偏差，只保留不确定性
        var center = quantiles[1];
        lower = new Double[forecast.Length];
        upper = new Double[forecast.Length];
        for (var i = 0; i < forecast.Length; i++)
        {
            var scale = Math.Sqrt(i + 1);
            lower[i] = forecast[i] + (quantiles[0] - center) * scale;
            upper[i] = forecast[i] + (quantiles[2] - center) * scale;
        }
    }

    private static Double Quantile(Double[] sorted, Double percentile)
    {
        if (sorted.Length == 1) return sorted[0];

        var position = (sorted.Length - 1) * percentile;
        var lower = (Int32)Math.Floor(position);
        var upper = (Int32)Math.Ceiling(position);
        if (lower == upper) return sorted[lower];

        return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
    }
}
