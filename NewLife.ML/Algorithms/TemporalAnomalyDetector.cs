namespace NewLife.ML.Algorithms;

/// <summary>时序异常类型</summary>
public enum TemporalAnomalyKind
{
    /// <summary>无异常</summary>
    None,

    /// <summary>突增</summary>
    Spike,

    /// <summary>突降</summary>
    Drop,

    /// <summary>水平漂移</summary>
    Drift,
}

/// <summary>时序异常点</summary>
public class TemporalAnomalyPoint
{
    /// <summary>点序号</summary>
    public Int32 Index { get; set; }

    /// <summary>原始值</summary>
    public Double Value { get; set; }

    /// <summary>异常分，越大越异常</summary>
    public Double Score { get; set; }

    /// <summary>异常类型</summary>
    public TemporalAnomalyKind Kind { get; set; }

    /// <summary>已重载。输出序号、类型与分值</summary>
    /// <returns>描述文本</returns>
    public override String ToString() => $"#{Index} {Kind} {Score:F2}";
}

/// <summary>时序异常检测</summary>
/// <remarks>
/// 用移动窗口识别突增、突降，用前后窗口均值差异识别水平漂移。
/// 适用于设备遥测、流量与业务指标的在线巡检。
/// </remarks>
/// <example>
/// <code>
/// var anomalies = TemporalAnomalyDetector.Detect(values, threshold: 3, window: 24);
/// foreach (var item in anomalies) Console.WriteLine($"{item.Index} {item.Kind}");
/// </code>
/// </example>
public static class TemporalAnomalyDetector
{
    /// <summary>检测时序异常</summary>
    /// <param name="values">按时间排列的序列</param>
    /// <param name="threshold">标准分或 t 值阈值，默认 3</param>
    /// <param name="window">突增突降的回看窗口，小于等于 0 时使用全局均值</param>
    /// <param name="driftWindow">漂移检测的前后窗口长度，默认 10；小于 2 时不检测漂移</param>
    /// <returns>异常点列表，按序号升序</returns>
    public static IList<TemporalAnomalyPoint> Detect(Double[] values, Double threshold = 3, Int32 window = 0, Int32 driftWindow = 10)
    {
        if (values == null) throw new ArgumentNullException(nameof(values));
        if (values.Length == 0) throw new ArgumentException("序列不能为空", nameof(values));
        if (threshold <= 0) throw new ArgumentOutOfRangeException(nameof(threshold), "阈值必须大于 0");

        var z = window > 1 ? StatisticalAnomaly.MovingZScore(values, window) : StatisticalAnomaly.ZScore(values);
        var points = new List<TemporalAnomalyPoint>();
        var flagged = new Boolean[values.Length];
        for (var i = 0; i < values.Length; i++)
        {
            if (Math.Abs(z[i]) <= threshold) continue;

            points.Add(new TemporalAnomalyPoint
            {
                Index = i,
                Value = values[i],
                Score = Math.Abs(z[i]),
                Kind = z[i] > 0 ? TemporalAnomalyKind.Spike : TemporalAnomalyKind.Drop,
            });
            flagged[i] = true;
        }

        if (driftWindow >= 2 && values.Length >= driftWindow * 2)
        {
            var lastDrift = -driftWindow;
            for (var i = driftWindow; i <= values.Length - driftWindow; i++)
            {
                if (flagged[i] || i - lastDrift < driftWindow) continue;

                if (TryDrift(values, i, driftWindow, threshold, out var score))
                {
                    points.Add(new TemporalAnomalyPoint
                    {
                        Index = i,
                        Value = values[i],
                        Score = score,
                        Kind = TemporalAnomalyKind.Drift,
                    });
                    lastDrift = i;
                }
            }
        }

        points.Sort((a, b) => a.Index.CompareTo(b.Index));

        return points;
    }

    private static Boolean TryDrift(Double[] values, Int32 center, Int32 window, Double threshold, out Double score)
    {
        var beforeSum = 0D;
        var beforeSquares = 0D;
        for (var i = center - window; i < center; i++)
        {
            beforeSum += values[i];
            beforeSquares += values[i] * values[i];
        }

        var afterSum = 0D;
        var afterSquares = 0D;
        for (var i = center; i < center + window; i++)
        {
            afterSum += values[i];
            afterSquares += values[i] * values[i];
        }

        var beforeMean = beforeSum / window;
        var afterMean = afterSum / window;
        var beforeVar = Math.Max(0, beforeSquares / window - beforeMean * beforeMean);
        var afterVar = Math.Max(0, afterSquares / window - afterMean * afterMean);
        var pooled = Math.Sqrt((beforeVar + afterVar) / 2);
        if (pooled <= 0)
        {
            score = 0;

            return Math.Abs(afterMean - beforeMean) > 0;
        }

        score = Math.Abs(afterMean - beforeMean) / (pooled * Math.Sqrt(2D / window));

        return score > threshold;
    }
}
