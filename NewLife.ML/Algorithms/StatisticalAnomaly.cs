namespace NewLife.ML.Algorithms;

/// <summary>统计规则异常检测</summary>
/// <remarks>
/// 不训练模型也能用的兜底手段：3σ、IQR 与移动窗口 Z 分数。
/// 适合指标监控、数据质量检查与设备阈值告警。
/// </remarks>
/// <example>
/// <code>
/// var flags = StatisticalAnomaly.Detect3Sigma([1, 1, 1, 1, 100]);
/// var moving = StatisticalAnomaly.MovingZScore(values, 24);
/// </code>
/// </example>
public static class StatisticalAnomaly
{
    /// <summary>计算全局 Z 分数</summary>
    /// <param name="values">序列</param>
    /// <returns>每个点的标准分，标准差为 0 时全部为 0</returns>
    public static Double[] ZScore(Double[] values)
    {
        if (values == null) throw new ArgumentNullException(nameof(values));
        if (values.Length == 0) throw new ArgumentException("序列不能为空", nameof(values));

        var mean = 0D;
        for (var i = 0; i < values.Length; i++) mean += values[i];
        mean /= values.Length;

        var variance = 0D;
        for (var i = 0; i < values.Length; i++)
        {
            var diff = values[i] - mean;
            variance += diff * diff;
        }
        variance /= values.Length;
        var std = Math.Sqrt(variance);

        var result = new Double[values.Length];
        if (std <= 0) return result;
        for (var i = 0; i < values.Length; i++) result[i] = (values[i] - mean) / std;

        return result;
    }

    /// <summary>用 3σ 规则标记异常</summary>
    /// <param name="values">序列</param>
    /// <param name="threshold">标准分阈值，默认 3</param>
    /// <returns>是否异常</returns>
    public static Boolean[] Detect3Sigma(Double[] values, Double threshold = 3)
    {
        var scores = ZScore(values);
        var result = new Boolean[scores.Length];
        for (var i = 0; i < scores.Length; i++) result[i] = Math.Abs(scores[i]) > threshold;

        return result;
    }

    /// <summary>用 IQR 规则标记异常</summary>
    /// <param name="values">序列</param>
    /// <param name="multiplier">四分位距倍数，默认 1.5</param>
    /// <returns>是否异常</returns>
    public static Boolean[] DetectIqr(Double[] values, Double multiplier = 1.5)
    {
        if (values == null) throw new ArgumentNullException(nameof(values));
        if (values.Length == 0) throw new ArgumentException("序列不能为空", nameof(values));

        var sorted = (Double[])values.Clone();
        Array.Sort(sorted);
        var q1 = Quantile(sorted, 0.25);
        var q3 = Quantile(sorted, 0.75);
        var iqr = q3 - q1;
        var low = q1 - multiplier * iqr;
        var high = q3 + multiplier * iqr;

        var result = new Boolean[values.Length];
        for (var i = 0; i < values.Length; i++) result[i] = values[i] < low || values[i] > high;

        return result;
    }

    /// <summary>用前 window 个点计算移动 Z 分数，用于在线监控</summary>
    /// <param name="values">序列</param>
    /// <param name="window">回看窗口长度，至少 2</param>
    /// <returns>每个点的移动标准分，窗口不足时为 0</returns>
    public static Double[] MovingZScore(Double[] values, Int32 window)
    {
        if (values == null) throw new ArgumentNullException(nameof(values));
        if (values.Length == 0) throw new ArgumentException("序列不能为空", nameof(values));
        if (window < 2) throw new ArgumentOutOfRangeException(nameof(window), "窗口长度至少为 2");

        var result = new Double[values.Length];
        for (var i = 0; i < values.Length; i++)
        {
            var start = Math.Max(0, i - window);
            var count = i - start;
            if (count < 2) continue;

            var mean = 0D;
            for (var j = start; j < i; j++) mean += values[j];
            mean /= count;

            var variance = 0D;
            for (var j = start; j < i; j++)
            {
                var diff = values[j] - mean;
                variance += diff * diff;
            }
            variance /= count;

            // 窗口内数值完全相同时标准差为 0，用一个极小尺度避免除零：任何偏离都视为显著
            var std = Math.Sqrt(variance);
            if (std <= 0) std = Math.Abs(mean) > 0 ? Math.Abs(mean) * 1e-9 : 1e-9;
            result[i] = (values[i] - mean) / std;
        }

        return result;
    }

    private static Double Quantile(Double[] sorted, Double ratio)
    {
        var position = (sorted.Length - 1) * ratio;
        var lower = (Int32)Math.Floor(position);
        var upper = (Int32)Math.Ceiling(position);
        if (lower == upper) return sorted[lower];

        return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
    }
}
