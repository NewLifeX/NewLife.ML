namespace NewLife.ML;

/// <summary>异常阈值选择</summary>
/// <remarks>
/// 异常检测通常没有标注，只能按"预期异常比例"确定阈值；有少量标注时可按目标召回率选择。
/// 阈值写入 <see cref="MlModelInfo.DecisionThreshold"/>，便于跨版本对比。
/// </remarks>
public static class MlAnomalyThreshold
{
    /// <summary>按预期异常比例选择阈值</summary>
    /// <param name="scores">异常分，越大越异常</param>
    /// <param name="contamination">预期异常比例，0~1</param>
    /// <returns>阈值</returns>
    public static Double FromContamination(Double[] scores, Double contamination)
    {
        if (contamination <= 0 || contamination >= 1) throw new ArgumentOutOfRangeException(nameof(contamination));

        return FromQuantile(scores, 1 - contamination);
    }

    /// <summary>按分位数选择阈值</summary>
    /// <param name="scores">异常分</param>
    /// <param name="quantile">分位，0~1</param>
    /// <returns>阈值</returns>
    public static Double FromQuantile(Double[] scores, Double quantile)
    {
        if (scores == null) throw new ArgumentNullException(nameof(scores));
        if (scores.Length == 0) throw new ArgumentException("分数不能为空", nameof(scores));
        if (quantile < 0 || quantile > 1) throw new ArgumentOutOfRangeException(nameof(quantile));

        var sorted = (Double[])scores.Clone();
        Array.Sort(sorted);

        var position = (Int32)Math.Round((sorted.Length - 1) * quantile);
        if (position < 0) position = 0;
        if (position >= sorted.Length) position = sorted.Length - 1;

        return sorted[position];
    }

    /// <summary>按目标召回率选择阈值</summary>
    /// <param name="expected">是否异常的标注，1 表示异常</param>
    /// <param name="scores">异常分</param>
    /// <param name="targetRecall">目标召回率</param>
    /// <returns>阈值；无正例时返回最高分</returns>
    public static Double ForTargetRecall(Int32[] expected, Double[] scores, Double targetRecall)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (scores == null) throw new ArgumentNullException(nameof(scores));
        if (expected.Length != scores.Length) throw new ArgumentException("标注与分数的样本数不一致", nameof(scores));
        if (scores.Length == 0) throw new ArgumentException("分数不能为空", nameof(scores));

        var positives = 0;
        for (var i = 0; i < expected.Length; i++) if (expected[i] == 1) positives++;
        if (positives == 0) return FromQuantile(scores, 1);

        var rows = new Int32[scores.Length];
        for (var i = 0; i < rows.Length; i++) rows[i] = i;
        Array.Sort(rows, (a, b) => scores[b].CompareTo(scores[a]));

        var captured = 0;
        var best = scores[rows[0]];
        for (var i = 0; i < rows.Length; i++)
        {
            if (expected[rows[i]] == 1) captured++;
            if ((Double)captured / positives >= targetRecall)
            {
                best = scores[rows[i]];
                break;
            }
        }

        return best;
    }
}
