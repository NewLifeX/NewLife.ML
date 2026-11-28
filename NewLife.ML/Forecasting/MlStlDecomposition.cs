namespace NewLife.ML;

/// <summary>STL 分解结果</summary>
public class MlStlResult
{
    /// <summary>季节长度</summary>
    public Int32 Period { get; set; }

    /// <summary>趋势项</summary>
    public Double[] Trend { get; set; } = [];

    /// <summary>季节项</summary>
    public Double[] Seasonal { get; set; } = [];

    /// <summary>残差项</summary>
    public Double[] Residual { get; set; } = [];

    /// <summary>季节强度，0~1，越大说明季节性越明显</summary>
    public Double SeasonalStrength { get; set; }
}

/// <summary>STL 分解</summary>
/// <remarks>
/// 用移动平均提取趋势，再按相位估计季节项，剩余为残差；季节强度用于判断是否值得引入季节模型。
/// 这是经典加法分解，不是 LOESS 版本，胜在简单、可解释、无第三方依赖。
/// </remarks>
/// <example>
/// <code>
/// var result = MlStlDecomposition.Decompose(values, period: 7);
/// Console.WriteLine($"季节强度 {result.SeasonalStrength:P1}");
/// </code>
/// </example>
public static class MlStlDecomposition
{
    /// <summary>分解序列</summary>
    /// <param name="values">按时间顺序排列的序列</param>
    /// <param name="period">季节长度，至少 2</param>
    /// <returns>分解结果</returns>
    public static MlStlResult Decompose(Double[] values, Int32 period)
    {
        if (values == null) throw new ArgumentNullException(nameof(values));
        if (period < 2) throw new ArgumentOutOfRangeException(nameof(period), "季节长度至少为 2");
        if (values.Length < period * 2) throw new ArgumentException($"序列长度至少为季节长度的两倍（{period * 2}）", nameof(values));

        var trend = MovingAverage(values, period);
        var detrended = new Double[values.Length];
        for (var i = 0; i < values.Length; i++) detrended[i] = values[i] - trend[i];

        var seasonalPattern = new Double[period];
        var counts = new Int32[period];
        for (var i = 0; i < values.Length; i++)
        {
            var phase = i % period;
            seasonalPattern[phase] += detrended[i];
            counts[phase]++;
        }

        var mean = 0D;
        for (var p = 0; p < period; p++)
        {
            if (counts[p] > 0) seasonalPattern[p] /= counts[p];
            mean += seasonalPattern[p];
        }
        mean /= period;
        for (var p = 0; p < period; p++) seasonalPattern[p] -= mean;

        var seasonal = new Double[values.Length];
        var residual = new Double[values.Length];
        for (var i = 0; i < values.Length; i++)
        {
            seasonal[i] = seasonalPattern[i % period];
            residual[i] = detrended[i] - seasonal[i];
        }

        var residualVariance = Variance(residual);
        var detrendedVariance = Variance(detrended);
        var strength = detrendedVariance > 1e-12 ? Math.Max(0, 1 - residualVariance / detrendedVariance) : 0;

        return new MlStlResult
        {
            Period = period,
            Trend = trend,
            Seasonal = seasonal,
            Residual = residual,
            SeasonalStrength = strength,
        };
    }

    private static Double[] MovingAverage(Double[] values, Int32 period)
    {
        var trend = new Double[values.Length];
        var half = period / 2;
        for (var i = 0; i < values.Length; i++)
        {
            var start = Math.Max(0, i - half);
            var end = Math.Min(values.Length - 1, i + half);
            var sum = 0D;
            var count = 0;
            for (var k = start; k <= end; k++)
            {
                sum += values[k];
                count++;
            }
            trend[i] = count > 0 ? sum / count : values[i];
        }

        return trend;
    }

    private static Double Variance(Double[] values)
    {
        if (values.Length < 2) return 0;

        var mean = 0D;
        foreach (var value in values) mean += value;
        mean /= values.Length;

        var sum = 0D;
        foreach (var value in values)
        {
            var diff = value - mean;
            sum += diff * diff;
        }

        return sum / (values.Length - 1);
    }
}
