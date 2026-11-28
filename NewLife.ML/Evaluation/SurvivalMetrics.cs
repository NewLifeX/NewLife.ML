namespace NewLife.ML;

/// <summary>生存分析评估指标</summary>
/// <remarks>
/// 生存数据包含"还没发生"的删失样本，不能直接用回归指标：
/// <list type="bullet">
/// <item>C-index（一致性指数）：风险分与"谁先发生"的一致程度，0.5 相当于随机，1 为完美。</item>
/// <item>KM 曲线：Kaplan-Meier 生存曲线，展示随时间推移仍未发生的比例。</item>
/// </list>
/// </remarks>
/// <example>
/// <code>
/// var c = SurvivalMetrics.CIndex(durations, events, riskScores);
/// var curve = SurvivalMetrics.KaplanMeier(durations, events);
/// </code>
/// </example>
public static class SurvivalMetrics
{
    /// <summary>计算 C-index</summary>
    /// <param name="durations">持续时长</param>
    /// <param name="events">是否发生，1 表示已发生，0 表示删失</param>
    /// <param name="riskScores">风险分，越大表示越早发生</param>
    /// <returns>C-index，0~1；没有可比样本对时返回 0</returns>
    public static Double CIndex(Double[] durations, Int32[] events, Double[] riskScores)
    {
        Validate(durations, events, riskScores);

        var concordant = 0L;
        var comparable = 0L;
        var tied = 0L;
        for (var i = 0; i < durations.Length; i++)
        {
            if (events[i] != 1) continue;

            for (var j = 0; j < durations.Length; j++)
            {
                if (i == j || durations[i] >= durations[j]) continue;

                comparable++;
                if (riskScores[i] > riskScores[j]) concordant++;
                else if (Math.Abs(riskScores[i] - riskScores[j]) < 1e-12) tied++;
            }
        }

        return comparable > 0 ? (concordant + 0.5 * tied) / comparable : 0;
    }

    /// <summary>计算 Kaplan-Meier 生存曲线</summary>
    /// <param name="durations">持续时长</param>
    /// <param name="events">是否发生，1 表示已发生，0 表示删失</param>
    /// <returns>时间点与生存概率，时间升序；首个点为 (0, 1)</returns>
    public static SurvivalCurve KaplanMeier(Double[] durations, Int32[] events)
    {
        Validate(durations, events, durations);

        var order = new Int32[durations.Length];
        for (var i = 0; i < order.Length; i++) order[i] = i;
        Array.Sort(order, (a, b) => durations[a].CompareTo(durations[b]));

        var times = new List<Double> { 0 };
        var probabilities = new List<Double> { 1 };
        var survival = 1D;
        var atRisk = durations.Length;
        var index = 0;
        while (index < order.Length)
        {
            var time = durations[order[index]];
            var censored = 0;
            var observed = 0;
            while (index < order.Length && durations[order[index]] == time)
            {
                if (events[order[index]] == 1) observed++;
                else censored++;
                index++;
            }

            if (observed > 0)
            {
                survival *= 1 - (Double)observed / atRisk;
                times.Add(time);
                probabilities.Add(survival);
            }
            atRisk -= observed + censored;
        }

        return new SurvivalCurve { Times = times.ToArray(), Probabilities = probabilities.ToArray() };
    }

    private static void Validate(Double[] durations, Int32[] events, Double[] riskScores)
    {
        if (durations == null) throw new ArgumentNullException(nameof(durations));
        if (events == null) throw new ArgumentNullException(nameof(events));
        if (riskScores == null) throw new ArgumentNullException(nameof(riskScores));
        if (durations.Length != events.Length || durations.Length != riskScores.Length)
            throw new ArgumentException("持续时长、事件标记与风险分的样本数不一致", nameof(riskScores));
        if (durations.Length == 0) throw new ArgumentException("样本不能为空", nameof(durations));

        for (var i = 0; i < durations.Length; i++)
        {
            if (!(durations[i] > 0)) throw new ArgumentException($"持续时长必须大于 0，第 {i + 1} 行为 {durations[i]}", nameof(durations));
            if (events[i] != 0 && events[i] != 1) throw new ArgumentException($"事件标记必须为 0 或 1，第 {i + 1} 行为 {events[i]}", nameof(events));
        }
    }
}

/// <summary>生存曲线</summary>
public class SurvivalCurve
{
    /// <summary>时间点，升序，首个点为 0</summary>
    public Double[] Times { get; set; } = [];

    /// <summary>生存概率，与时间点一一对应</summary>
    public Double[] Probabilities { get; set; } = [];
}
