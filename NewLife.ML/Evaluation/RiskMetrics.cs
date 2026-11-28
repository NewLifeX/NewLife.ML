namespace NewLife.ML;

/// <summary>风控常用指标</summary>
/// <remarks>
/// KS 衡量好坏样本累计分布的分离度，Gini 是 AUC 的线性变换，Lift/Gain 描述按分数排序后的捕获能力。
/// 国内风控验收通常同时看 KS、AUC 与 Lift@K。
/// </remarks>
/// <example>
/// <code>
/// var ks = RiskMetrics.KS(expected, probabilities);
/// var lift = RiskMetrics.LiftAt(expected, probabilities, 0.1);
/// </code>
/// </example>
public static class RiskMetrics
{
    /// <summary>计算 KS 统计量</summary>
    /// <param name="expected">真实标签，0 或 1</param>
    /// <param name="scores">正类概率或排序分</param>
    /// <returns>KS 值，0~1</returns>
    public static Double KS(Int32[] expected, Double[] scores)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (scores == null) throw new ArgumentNullException(nameof(scores));
        if (expected.Length != scores.Length) throw new ArgumentException("标签与分数的样本数不一致", nameof(scores));

        var positives = 0;
        for (var i = 0; i < expected.Length; i++) if (expected[i] == 1) positives++;
        var negatives = expected.Length - positives;
        if (positives == 0 || negatives == 0) return 0;

        var rows = SortByScore(scores);
        var tp = 0;
        var fp = 0;
        var max = 0D;
        var index = 0;
        while (index < rows.Length)
        {
            var score = scores[rows[index]];
            while (index < rows.Length && scores[rows[index]] == score)
            {
                if (expected[rows[index]] == 1) tp++;
                else fp++;
                index++;
            }

            var ks = (Double)tp / positives - (Double)fp / negatives;
            if (ks > max) max = ks;
        }

        return max;
    }

    /// <summary>计算 Gini 系数</summary>
    /// <param name="expected">真实标签，0 或 1</param>
    /// <param name="scores">正类概率或排序分</param>
    /// <returns>Gini 值，-1~1</returns>
    public static Double Gini(Int32[] expected, Double[] scores) => 2 * ClassificationMetrics.ComputeAUC(expected, scores) - 1;

    /// <summary>计算前若干比例的 Lift</summary>
    /// <param name="expected">真实标签，0 或 1</param>
    /// <param name="scores">正类概率或排序分</param>
    /// <param name="fraction">取分数最高的比例，如 0.1 表示前 10%</param>
    /// <returns>Lift，1 表示与随机相当</returns>
    public static Double LiftAt(Int32[] expected, Double[] scores, Double fraction)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (scores == null) throw new ArgumentNullException(nameof(scores));
        if (expected.Length != scores.Length) throw new ArgumentException("标签与分数的样本数不一致", nameof(scores));
        if (fraction <= 0 || fraction > 1) throw new ArgumentOutOfRangeException(nameof(fraction));

        var positives = 0;
        for (var i = 0; i < expected.Length; i++) if (expected[i] == 1) positives++;
        if (positives == 0) return 0;

        var rows = SortByScore(scores);
        var take = Math.Max(1, (Int32)Math.Round(rows.Length * fraction));
        var captured = 0;
        for (var i = 0; i < take; i++) if (expected[rows[i]] == 1) captured++;

        var precision = (Double)captured / take;
        var baseRate = (Double)positives / expected.Length;

        return baseRate > 0 ? precision / baseRate : 0;
    }

    /// <summary>计算前若干比例的 Gain</summary>
    /// <param name="expected">真实标签，0 或 1</param>
    /// <param name="scores">正类概率或排序分</param>
    /// <param name="fraction">取分数最高的比例</param>
    /// <returns>捕获的正例占比，0~1</returns>
    public static Double GainAt(Int32[] expected, Double[] scores, Double fraction)
    {
        if (fraction <= 0 || fraction > 1) throw new ArgumentOutOfRangeException(nameof(fraction));

        var positives = 0;
        for (var i = 0; i < expected.Length; i++) if (expected[i] == 1) positives++;
        if (positives == 0) return 0;

        var rows = SortByScore(scores);
        var take = Math.Max(1, (Int32)Math.Round(rows.Length * fraction));
        var captured = 0;
        for (var i = 0; i < take; i++) if (expected[rows[i]] == 1) captured++;

        return (Double)captured / positives;
    }

    private static Int32[] SortByScore(Double[] scores)
    {
        var rows = new Int32[scores.Length];
        for (var i = 0; i < rows.Length; i++) rows[i] = i;
        Array.Sort(rows, (a, b) => scores[b].CompareTo(scores[a]));

        return rows;
    }
}
