namespace NewLife.ML;

/// <summary>排序评估指标</summary>
/// <remarks>
/// 排序不是"分对类别"而是"顺序对不对"，因此用 NDCG 与 MAP：
/// <list type="bullet">
/// <item>NDCG@K：按预测分数排序后，相关性越高越靠前得分越高，并除以理想顺序做归一化。</item>
/// <item>MAP@K：把相关标签视为二值，计算前 K 个位置的平均精确率，再对多个分组取平均。</item>
/// </list>
/// </remarks>
/// <example>
/// <code>
/// var ndcg = RankingMetrics.Ndcg([3, 2, 0], [0.9, 0.8, 0.1], 10);
/// var map = RankingMetrics.MeanAveragePrecision([relevance], [scores], 10);
/// </code>
/// </example>
public static class RankingMetrics
{
    /// <summary>计算单个分组的 NDCG@K</summary>
    /// <param name="relevance">各候选的相关性等级，越大越相关</param>
    /// <param name="scores">各候选的预测分数，越大越靠前</param>
    /// <param name="k">只看前 K 个位置，至少 1</param>
    /// <returns>NDCG，0~1；理想顺序完全一致时为 1</returns>
    public static Double Ndcg(Double[] relevance, Double[] scores, Int32 k = 10)
    {
        if (relevance == null) throw new ArgumentNullException(nameof(relevance));
        if (scores == null) throw new ArgumentNullException(nameof(scores));
        if (relevance.Length != scores.Length) throw new ArgumentException("相关性数组与分数数组长度不一致", nameof(scores));
        if (relevance.Length == 0) throw new ArgumentException("候选不能为空", nameof(relevance));
        if (k < 1) throw new ArgumentOutOfRangeException(nameof(k), "K 至少为 1");

        var orders = new Int32[relevance.Length];
        for (var i = 0; i < orders.Length; i++) orders[i] = i;
        Array.Sort(orders, (a, b) => scores[b].CompareTo(scores[a]));

        var count = Math.Min(k, relevance.Length);
        var dcg = 0D;
        for (var i = 0; i < count; i++) dcg += (Math.Pow(2, relevance[orders[i]]) - 1) / Math.Log(i + 2, 2);

        var ideal = (Double[])relevance.Clone();
        Array.Sort(ideal, (a, b) => b.CompareTo(a));
        var idcg = 0D;
        for (var i = 0; i < count; i++) idcg += (Math.Pow(2, ideal[i]) - 1) / Math.Log(i + 2, 2);

        return idcg > 0 ? dcg / idcg : 0;
    }

    /// <summary>计算单个分组的平均精确率 AP@K</summary>
    /// <param name="relevance">各候选的相关性，大于 0 视为相关</param>
    /// <param name="scores">各候选的预测分数</param>
    /// <param name="k">只看前 K 个位置，至少 1</param>
    /// <returns>平均精确率，0~1；分组内没有相关候选时返回 0</returns>
    public static Double AveragePrecision(Double[] relevance, Double[] scores, Int32 k = 10)
    {
        if (relevance == null) throw new ArgumentNullException(nameof(relevance));
        if (scores == null) throw new ArgumentNullException(nameof(scores));
        if (relevance.Length != scores.Length) throw new ArgumentException("相关性数组与分数数组长度不一致", nameof(scores));
        if (relevance.Length == 0) throw new ArgumentException("候选不能为空", nameof(relevance));
        if (k < 1) throw new ArgumentOutOfRangeException(nameof(k), "K 至少为 1");

        var orders = new Int32[relevance.Length];
        for (var i = 0; i < orders.Length; i++) orders[i] = i;
        Array.Sort(orders, (a, b) => scores[b].CompareTo(scores[a]));

        var totalRelevant = 0;
        for (var i = 0; i < relevance.Length; i++)
        {
            if (relevance[i] > 0) totalRelevant++;
        }
        if (totalRelevant == 0) return 0;

        var count = Math.Min(k, relevance.Length);
        var hits = 0;
        var sum = 0D;
        for (var i = 0; i < count; i++)
        {
            if (relevance[orders[i]] <= 0) continue;

            hits++;
            sum += (Double)hits / (i + 1);
        }

        return sum / Math.Min(totalRelevant, k);
    }

    /// <summary>计算多个分组的 MAP@K</summary>
    /// <param name="relevances">每个分组的相关性数组</param>
    /// <param name="scores">每个分组的预测分数数组</param>
    /// <param name="k">只看前 K 个位置</param>
    /// <returns>各分组 AP 的平均值；分组为空时返回 0</returns>
    public static Double MeanAveragePrecision(IList<Double[]> relevances, IList<Double[]> scores, Int32 k = 10)
    {
        if (relevances == null) throw new ArgumentNullException(nameof(relevances));
        if (scores == null) throw new ArgumentNullException(nameof(scores));
        if (relevances.Count != scores.Count) throw new ArgumentException("相关性分组数与分数分组数不一致", nameof(scores));

        if (relevances.Count == 0) return 0;

        var sum = 0D;
        for (var i = 0; i < relevances.Count; i++) sum += AveragePrecision(relevances[i], scores[i], k);

        return sum / relevances.Count;
    }
}
