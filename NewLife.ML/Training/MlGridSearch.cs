using System.Globalization;
using System.Reflection;
using System.Text;

namespace NewLife.ML;

/// <summary>参数范围</summary>
public class MlParameterRange
{
    /// <summary>最小值</summary>
    public Double Min { get; set; }

    /// <summary>最大值</summary>
    public Double Max { get; set; }

    /// <summary>是否整数参数</summary>
    public Boolean Integer { get; set; }
}

/// <summary>搜索条目</summary>
public class MlSearchEntry
{
    /// <summary>训练参数</summary>
    public MlTrainerOptions Options { get; set; }

    /// <summary>指标</summary>
    public IDictionary<String, Double> Metrics { get; set; } = new Dictionary<String, Double>();

    /// <summary>主指标得分</summary>
    public Double Score { get; set; }

    /// <summary>失败原因，成功时为空</summary>
    public String Error { get; set; }
}

/// <summary>搜索结果</summary>
public class MlSearchResult
{
    /// <summary>主指标名称</summary>
    public String Metric { get; set; }

    /// <summary>主指标是否越小越好</summary>
    public Boolean LowerIsBetter { get; set; }

    /// <summary>按主指标排序的条目</summary>
    public IList<MlSearchEntry> Entries { get; set; } = [];

    /// <summary>最优参数</summary>
    public MlTrainerOptions BestOptions { get; set; }

    /// <summary>最优得分</summary>
    public Double BestScore { get; set; }

    /// <summary>输出 Markdown</summary>
    /// <returns>Markdown 文本</returns>
    public String ToMarkdown()
    {
        var builder = new StringBuilder();
        builder.AppendLine("## 超参搜索");
        builder.AppendLine();
        builder.AppendLine($"- 主指标：{Metric}（{(LowerIsBetter ? "越小越好" : "越大越好")}）");
        builder.AppendLine($"- 最优得分：{BestScore:F4}");
        builder.AppendLine();
        builder.AppendLine("| 轮次 | 主指标 | 参数 | 状态 |");
        builder.AppendLine("|---:|---:|---|---|");
        for (var i = 0; i < Entries.Count; i++)
        {
            var entry = Entries[i];
            var summary = entry.Options == null ? "" : $"迭代={entry.Options.MaximumIterations}，学习率={entry.Options.LearningRate:G4}，叶子={entry.Options.NumberOfLeaves}";
            builder.AppendLine($"| {i + 1} | {entry.Score:F4} | {summary} | {(entry.Error.IsNullOrEmpty() ? "成功" : entry.Error)} |");
        }

        return builder.ToString();
    }
}

/// <summary>网格与随机搜索</summary>
/// <remarks>
/// 只做最小可用实现：给一组候选参数或范围，按交叉验证或单次验证集评估并排序。
/// 不做贝叶斯优化，也不做自动特征工程；调参成为效果瓶颈时再考虑更强的方案。
/// </remarks>
/// <example>
/// <code>
/// var candidates = MlGridSearch.Sample(options, new Dictionary&lt;String, MlParameterRange&gt;
/// {
///     ["LearningRate"] = new() { Min = 0.05, Max = 0.3 },
///     ["NumberOfLeaves"] = new() { Min = 7, Max = 63, Integer = true },
/// }, 10);
/// var result = MlGridSearch.Run(o =&gt; new LightGbmTrainer(), frame, "Churn", candidates);
/// </code>
/// </example>
public static class MlGridSearch
{
    /// <summary>运行搜索</summary>
    /// <param name="factory">按参数创建训练器</param>
    /// <param name="frame">样本容器</param>
    /// <param name="labelColumn">标签列名</param>
    /// <param name="candidates">候选参数</param>
    /// <param name="folds">交叉验证折数，0 或 1 表示单次训练</param>
    /// <param name="metric">主指标名，为空时按任务取默认指标</param>
    /// <returns>搜索结果</returns>
    public static MlSearchResult Run(Func<MlTrainerOptions, IMlTrainer> factory, MlFrame frame, String labelColumn, IList<MlTrainerOptions> candidates, Int32 folds = 5, String metric = null)
    {
        if (factory == null) throw new ArgumentNullException(nameof(factory));
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (labelColumn == null) throw new ArgumentNullException(nameof(labelColumn));
        if (candidates == null) throw new ArgumentNullException(nameof(candidates));
        if (candidates.Count == 0) throw new ArgumentException("至少需要一个候选参数", nameof(candidates));

        var task = candidates[0].Task;
        var primary = metric.IsNullOrEmpty() ? MlModelComparison.ResolveMetric(task) : metric;
        var lowerIsBetter = MlModelComparison.IsLowerBetter(primary);
        var result = new MlSearchResult { Metric = primary, LowerIsBetter = lowerIsBetter };

        foreach (var options in candidates)
        {
            var entry = new MlSearchEntry { Options = options };
            try
            {
                if (folds >= 2)
                {
                    var cv = MlCrossValidation.Run(() => factory(options), frame, labelColumn, options, folds, options.Seed);
                    entry.Metrics = cv.Mean;
                }
                else
                {
                    var trainer = factory(options) ?? throw new InvalidOperationException("训练器工厂返回 null");
                    var info = trainer.Train(frame, labelColumn, options.Clone());
                    entry.Metrics = info.Metrics;
                }

                if (entry.Metrics.TryGetValue(primary, out var score)) entry.Score = score;
                else entry.Error = $"指标[{primary}]不存在";
            }
            catch (Exception ex)
            {
                entry.Error = ex.Message;
            }

            result.Entries.Add(entry);
        }

        var ordered = lowerIsBetter
            ? result.Entries.OrderBy(x => x.Error.IsNullOrEmpty() ? x.Score : Double.MaxValue).ToList()
            : result.Entries.OrderByDescending(x => x.Error.IsNullOrEmpty() ? x.Score : Double.MinValue).ToList();

        result.Entries = ordered;
        var best = ordered.FirstOrDefault(x => x.Error.IsNullOrEmpty());
        if (best != null)
        {
            result.BestOptions = best.Options;
            result.BestScore = best.Score;
        }

        return result;
    }

    /// <summary>生成网格候选</summary>
    /// <param name="baseOptions">基础参数，每个候选都会复制它</param>
    /// <param name="axes">参数名到候选值的映射</param>
    /// <returns>候选参数列表</returns>
    public static IList<MlTrainerOptions> Grid(MlTrainerOptions baseOptions, IDictionary<String, Object[]> axes)
    {
        if (baseOptions == null) throw new ArgumentNullException(nameof(baseOptions));
        if (axes == null) throw new ArgumentNullException(nameof(axes));

        var result = new List<MlTrainerOptions> { baseOptions.Clone() };
        foreach (var axis in axes)
        {
            var next = new List<MlTrainerOptions>();
            foreach (var options in result)
            {
                foreach (var value in axis.Value)
                {
                    var clone = options.Clone();
                    SetValue(clone, axis.Key, value);
                    next.Add(clone);
                }
            }
            result = next;
        }

        return result;
    }

    /// <summary>随机采样候选</summary>
    /// <param name="baseOptions">基础参数</param>
    /// <param name="ranges">参数范围</param>
    /// <param name="count">采样数量</param>
    /// <param name="seed">随机种子</param>
    /// <returns>候选参数列表</returns>
    public static IList<MlTrainerOptions> Sample(MlTrainerOptions baseOptions, IDictionary<String, MlParameterRange> ranges, Int32 count, Int32 seed = 42)
    {
        if (baseOptions == null) throw new ArgumentNullException(nameof(baseOptions));
        if (ranges == null) throw new ArgumentNullException(nameof(ranges));
        if (count < 1) throw new ArgumentOutOfRangeException(nameof(count));

        var rand = new Random(seed);
        var result = new List<MlTrainerOptions>(count);
        for (var i = 0; i < count; i++)
        {
            var options = baseOptions.Clone();
            foreach (var range in ranges)
            {
                var value = range.Value.Min + rand.NextDouble() * (range.Value.Max - range.Value.Min);
                if (range.Value.Integer) value = Math.Round(value);
                SetValue(options, range.Key, value);
            }
            result.Add(options);
        }

        return result;
    }

    private static void SetValue(MlTrainerOptions options, String name, Object value)
    {
        var property = typeof(MlTrainerOptions).GetProperty(name, BindingFlags.Public | BindingFlags.Instance | BindingFlags.IgnoreCase);
        if (property == null) throw new ArgumentException($"不存在的训练参数[{name}]", nameof(name));
        if (!property.CanWrite) throw new ArgumentException($"训练参数[{name}]不可写", nameof(name));

        if (property.PropertyType == typeof(Int32)) property.SetValue(options, Convert.ToInt32(value, CultureInfo.InvariantCulture));
        else if (property.PropertyType == typeof(Double)) property.SetValue(options, Convert.ToDouble(value, CultureInfo.InvariantCulture));
        else if (property.PropertyType == typeof(Boolean)) property.SetValue(options, Convert.ToBoolean(value, CultureInfo.InvariantCulture));
        else throw new NotSupportedException($"训练参数[{name}]类型 {property.PropertyType.Name} 不支持自动搜索");
    }
}
