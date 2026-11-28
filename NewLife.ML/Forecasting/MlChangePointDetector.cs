namespace NewLife.ML;

/// <summary>变化点类型</summary>
public enum MlChangePointKind
{
    /// <summary>均值突变</summary>
    Mean,

    /// <summary>斜率变化</summary>
    Slope,
}

/// <summary>变化点</summary>
public class MlChangePoint
{
    /// <summary>变化点下标</summary>
    public Int32 Index { get; set; }

    /// <summary>变化类型</summary>
    public MlChangePointKind Kind { get; set; }

    /// <summary>变化强度，越大越显著</summary>
    public Double Score { get; set; }

    /// <summary>变化点前的均值或斜率</summary>
    public Double Before { get; set; }

    /// <summary>变化点后的均值或斜率</summary>
    public Double After { get; set; }
}

/// <summary>变化点检测</summary>
/// <remarks>
/// 用二分割递归寻找均值或斜率突变：在每段内枚举切分点，比较两段的均值差或斜率差，
/// 用合并标准差归一化，超过阈值就记一个变化点并继续细分。适合指标转向、政策变化、设备劣化。
/// </remarks>
/// <example>
/// <code>
/// var points = MlChangePointDetector.Detect(values, minSegment: 7, threshold: 3);
/// foreach (var point in points) Console.WriteLine($"第 {point.Index} 点发生 {point.Kind} 变化");
/// </code>
/// </example>
public static class MlChangePointDetector
{
    /// <summary>检测变化点</summary>
    /// <param name="values">按时间顺序排列的序列</param>
    /// <param name="minSegment">每段最少点数，默认 5</param>
    /// <param name="threshold">显著性阈值，默认 3</param>
    /// <returns>按位置升序排列的变化点</returns>
    public static IList<MlChangePoint> Detect(Double[] values, Int32 minSegment = 5, Double threshold = 3)
    {
        if (values == null) throw new ArgumentNullException(nameof(values));
        if (minSegment < 2) throw new ArgumentOutOfRangeException(nameof(minSegment), "每段至少需要 2 个点");
        if (threshold <= 0) throw new ArgumentOutOfRangeException(nameof(threshold));

        var result = new List<MlChangePoint>();
        DetectSegment(values, 0, values.Length - 1, minSegment, threshold, result);
        result.Sort((a, b) => a.Index.CompareTo(b.Index));

        return result;
    }

    private static void DetectSegment(Double[] values, Int32 start, Int32 end, Int32 minSegment, Double threshold, List<MlChangePoint> result)
    {
        if (end - start + 1 < minSegment * 2) return;

        var bestScore = 0D;
        var bestIndex = -1;
        var bestKind = MlChangePointKind.Mean;
        var bestBefore = 0D;
        var bestAfter = 0D;
        for (var split = start + minSegment; split <= end - minSegment + 1; split++)
        {
            var (meanScore, beforeMean, afterMean) = MeanScore(values, start, split - 1, split, end);
            if (meanScore > bestScore)
            {
                bestScore = meanScore;
                bestIndex = split;
                bestKind = MlChangePointKind.Mean;
                bestBefore = beforeMean;
                bestAfter = afterMean;
            }

            var (slopeScore, slopeBefore, slopeAfter) = SlopeScore(values, start, split - 1, split, end);
            if (slopeScore > bestScore)
            {
                bestScore = slopeScore;
                bestIndex = split;
                bestKind = MlChangePointKind.Slope;
                bestBefore = slopeBefore;
                bestAfter = slopeAfter;
            }
        }

        if (bestIndex < 0 || bestScore < threshold) return;

        result.Add(new MlChangePoint
        {
            Index = bestIndex,
            Kind = bestKind,
            Score = bestScore,
            Before = bestBefore,
            After = bestAfter,
        });

        DetectSegment(values, start, bestIndex - 1, minSegment, threshold, result);
        DetectSegment(values, bestIndex, end, minSegment, threshold, result);
    }

    private static (Double Score, Double Before, Double After) MeanScore(Double[] values, Int32 start1, Int32 end1, Int32 start2, Int32 end2)
    {
        var mean1 = Mean(values, start1, end1);
        var mean2 = Mean(values, start2, end2);
        var variance1 = Variance(values, start1, end1, mean1);
        var variance2 = Variance(values, start2, end2, mean2);
        var pooled = Math.Sqrt(Math.Max(1e-12, (variance1 + variance2) / 2));

        return (Math.Abs(mean2 - mean1) / pooled, mean1, mean2);
    }

    private static (Double Score, Double Before, Double After) SlopeScore(Double[] values, Int32 start1, Int32 end1, Int32 start2, Int32 end2)
    {
        var (slope1, intercept1) = FitLine(values, start1, end1);
        var (slope2, intercept2) = FitLine(values, start2, end2);
        var difference = Math.Abs(slope2 - slope1);
        var scale = Math.Max(1D, Math.Max(Math.Abs(slope1), Math.Abs(slope2)));
        if (difference < 1e-10 * scale) return (0, slope1, slope2);

        var standardError1 = SlopeStandardError(values, start1, end1, slope1, intercept1);
        var standardError2 = SlopeStandardError(values, start2, end2, slope2, intercept2);
        var standardError = Math.Sqrt(standardError1 * standardError1 + standardError2 * standardError2);

        return (difference / Math.Max(1e-12, standardError), slope1, slope2);
    }

    private static (Double Slope, Double Intercept) FitLine(Double[] values, Int32 start, Int32 end)
    {
        var count = end - start + 1;
        if (count < 2) return (0, count > 0 ? values[start] : 0);

        var meanX = (count - 1) / 2D;
        var meanY = Mean(values, start, end);
        var covariance = 0D;
        var variance = 0D;
        for (var i = 0; i < count; i++)
        {
            var x = i - meanX;
            covariance += x * (values[start + i] - meanY);
            variance += x * x;
        }

        var slope = variance > 1e-12 ? covariance / variance : 0;
        return (slope, meanY - slope * meanX);
    }

    private static Double SlopeStandardError(Double[] values, Int32 start, Int32 end, Double slope, Double intercept)
    {
        var count = end - start + 1;
        if (count <= 2) return 0;

        var sse = 0D;
        for (var i = 0; i < count; i++)
        {
            var residual = values[start + i] - (intercept + slope * i);
            sse += residual * residual;
        }

        var sxx = count * ((Double)count * count - 1) / 12;
        if (sxx <= 1e-12) return 0;

        return Math.Sqrt(Math.Max(0, sse / (count - 2) / sxx));
    }

    private static Double Mean(Double[] values, Int32 start, Int32 end)
    {
        var sum = 0D;
        for (var i = start; i <= end; i++) sum += values[i];

        return sum / (end - start + 1);
    }

    private static Double Variance(Double[] values, Int32 start, Int32 end, Double mean)
    {
        var count = end - start + 1;
        if (count < 2) return 0;

        var sum = 0D;
        for (var i = start; i <= end; i++)
        {
            var diff = values[i] - mean;
            sum += diff * diff;
        }

        return sum / (count - 1);
    }

}
