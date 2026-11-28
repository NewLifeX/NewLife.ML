namespace NewLife.ML;

/// <summary>异常检测评估指标</summary>
/// <remarks>
/// 异常样本极少，普通准确率没有意义；用 PR-AUC（精确率-召回率曲线下面积）与 Recall@K 衡量。
/// </remarks>
/// <example>
/// <code>
/// var auc = AnomalyMetrics.PrecisionRecallAUC([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]);
/// var recall = AnomalyMetrics.RecallAtK([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 2);
/// </code>
/// </example>
public static class AnomalyMetrics
{
    /// <summary>计算 PR-AUC（平均精确率）</summary>
    /// <param name="expected">真实标签，1 表示异常</param>
    /// <param name="scores">异常分，越大越异常</param>
    /// <returns>平均精确率，0~1；没有异常样本时返回 0</returns>
    public static Double PrecisionRecallAUC(Int32[] expected, Double[] scores)
    {
        Validate(expected, scores);

        var positives = 0;
        for (var i = 0; i < expected.Length; i++)
        {
            if (expected[i] == 1) positives++;
        }
        if (positives == 0) return 0;

        var orders = new Int32[expected.Length];
        for (var i = 0; i < orders.Length; i++) orders[i] = i;
        Array.Sort(orders, (a, b) => scores[b].CompareTo(scores[a]));

        var hits = 0;
        var predicted = 0;
        var sum = 0D;
        for (var i = 0; i < orders.Length; i++)
        {
            predicted++;
            if (expected[orders[i]] != 1) continue;

            hits++;
            sum += (Double)hits / predicted;
        }

        return sum / positives;
    }

    /// <summary>计算前 K 个高分中命中的异常比例</summary>
    /// <param name="expected">真实标签，1 表示异常</param>
    /// <param name="scores">异常分，越大越异常</param>
    /// <param name="k">截断位置，至少 1</param>
    /// <returns>召回率，0~1；没有异常样本时返回 0</returns>
    public static Double RecallAtK(Int32[] expected, Double[] scores, Int32 k)
    {
        Validate(expected, scores);
        if (k < 1) throw new ArgumentOutOfRangeException(nameof(k), "K 至少为 1");

        var positives = 0;
        for (var i = 0; i < expected.Length; i++)
        {
            if (expected[i] == 1) positives++;
        }
        if (positives == 0) return 0;

        var orders = new Int32[expected.Length];
        for (var i = 0; i < orders.Length; i++) orders[i] = i;
        Array.Sort(orders, (a, b) => scores[b].CompareTo(scores[a]));

        var hits = 0;
        var count = Math.Min(k, orders.Length);
        for (var i = 0; i < count; i++)
        {
            if (expected[orders[i]] == 1) hits++;
        }

        return (Double)hits / positives;
    }

    private static void Validate(Int32[] expected, Double[] scores)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (scores == null) throw new ArgumentNullException(nameof(scores));
        if (expected.Length != scores.Length) throw new ArgumentException("标签与异常分的样本数不一致", nameof(scores));
        if (expected.Length == 0) throw new ArgumentException("样本不能为空", nameof(expected));
    }
}
