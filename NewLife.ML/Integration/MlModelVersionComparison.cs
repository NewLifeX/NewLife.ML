namespace NewLife.ML;

/// <summary>模型版本对比结果</summary>
/// <remarks>
/// 对比同一模型两个版本的评估指标，指标差值按"新版本 - 旧版本"计算。
/// 仅对两个版本都存在的指标计算差值，便于判断升级是否带来提升。
/// </remarks>
/// <example>
/// <code>
/// var comparison = MlModelStore.Compare("models", "Churn", "1.0", "1.1");
/// Console.WriteLine(comparison.ToMarkdown());
/// </code>
/// </example>
public class MlModelVersionComparison
{
    /// <summary>模型名称</summary>
    public String Name { get; set; }

    /// <summary>旧版本号</summary>
    public String VersionA { get; set; }

    /// <summary>新版本号</summary>
    public String VersionB { get; set; }

    /// <summary>旧版本创建时间</summary>
    public DateTime CreatedAtA { get; set; }

    /// <summary>新版本创建时间</summary>
    public DateTime CreatedAtB { get; set; }

    /// <summary>旧版本指标</summary>
    public IDictionary<String, Double> MetricsA { get; set; } = new Dictionary<String, Double>();

    /// <summary>新版本指标</summary>
    public IDictionary<String, Double> MetricsB { get; set; } = new Dictionary<String, Double>();

    /// <summary>指标差值（新版本 - 旧版本），仅包含两边都有的指标</summary>
    public IDictionary<String, Double> Deltas { get; set; } = new Dictionary<String, Double>();

    /// <summary>主指标名称</summary>
    public String PrimaryMetricName { get; set; }

    /// <summary>主指标差值（新版本 - 旧版本）；无共同主指标时为 0</summary>
    public Double PrimaryDelta { get; set; }

    /// <summary>输出 Markdown 对比表</summary>
    /// <returns>Markdown 文本</returns>
    public String ToMarkdown()
    {
        var builder = new System.Text.StringBuilder();
        builder.AppendLine($"## 模型版本对比：{Name}");
        builder.AppendLine();
        builder.AppendLine($"- 旧版本：{VersionA}（{CreatedAtA:yyyy-MM-dd HH:mm:ss}）");
        builder.AppendLine($"- 新版本：{VersionB}（{CreatedAtB:yyyy-MM-dd HH:mm:ss}）");
        builder.AppendLine($"- 主指标：{PrimaryMetricName ?? "-"}，差值 {PrimaryDelta:F4}");
        builder.AppendLine();
        builder.AppendLine("| 指标 | 旧版本 | 新版本 | 差值 |");
        builder.AppendLine("|---|---:|---:|---:|");
        foreach (var pair in Deltas)
        {
            var name = pair.Key;
            MetricsA.TryGetValue(name, out var valueA);
            MetricsB.TryGetValue(name, out var valueB);
            builder.AppendLine($"| {name} | {valueA:F4} | {valueB:F4} | {pair.Value:+0.0000;-0.0000;0.0000} |");
        }

        return builder.ToString();
    }
}
