using System.Globalization;
using System.Text;
using NewLife.ML.Algorithms;

namespace NewLife.ML;

/// <summary>评分卡刻度参数</summary>
public class MlScorecardOptions
{
    /// <summary>基础分，默认 600</summary>
    public Double BaseScore { get; set; } = 600;

    /// <summary>基础赔率（好坏比），默认 1/50</summary>
    public Double BaseOdds { get; set; } = 1D / 50;

    /// <summary>PDO（odds 翻倍所需分数），默认 20</summary>
    public Double Pdo { get; set; } = 20;
}

/// <summary>评分卡分箱条目</summary>
public class MlScorecardItem
{
    /// <summary>特征名</summary>
    public String Feature { get; set; }

    /// <summary>分箱描述</summary>
    public String Bin { get; set; }

    /// <summary>WOE 值</summary>
    public Double Woe { get; set; }

    /// <summary>该箱得分</summary>
    public Double Points { get; set; }
}

/// <summary>评分卡</summary>
/// <remarks>
/// 把 WOE 分箱与逻辑回归系数换算成"基础分 + 各箱得分"的评分卡。
/// 只支持 WOE + 逻辑回归：其它算法没有稳定的分箱口径，强行导出会误导业务。
/// </remarks>
/// <example>
/// <code>
/// var card = MlScorecard.Create(info, logisticModel, pipeline);
/// File.WriteAllText("scorecard.csv", card.ToCsv());
/// </code>
/// </example>
public class MlScorecard
{
    /// <summary>基础分</summary>
    public Double BasePoints { get; set; }

    /// <summary>刻度因子</summary>
    public Double Factor { get; set; }

    /// <summary>刻度偏移</summary>
    public Double Offset { get; set; }

    /// <summary>分箱条目</summary>
    public IList<MlScorecardItem> Items { get; set; } = [];

    /// <summary>创建评分卡</summary>
    /// <param name="info">模型元信息</param>
    /// <param name="model">逻辑回归模型</param>
    /// <param name="pipeline">特征变换链，必须包含 WOE 步骤</param>
    /// <param name="options">刻度参数</param>
    /// <returns>评分卡</returns>
    public static MlScorecard Create(MlModelInfo info, LogisticRegressionModel model, MlFeaturePipeline pipeline, MlScorecardOptions options = null)
    {
        if (info == null) throw new ArgumentNullException(nameof(info));
        if (model == null) throw new ArgumentNullException(nameof(model));
        if (pipeline == null) throw new ArgumentNullException(nameof(pipeline));

        options ??= new MlScorecardOptions();
        if (options.Pdo <= 0) throw new ArgumentOutOfRangeException(nameof(options), "PDO 必须大于 0");
        if (options.BaseOdds <= 0) throw new ArgumentOutOfRangeException(nameof(options), "基础赔率必须大于 0");

        var factor = options.Pdo / Math.Log(2);
        var offset = options.BaseScore - factor * Math.Log(options.BaseOdds);

        // 还原原始量纲的系数与截距
        var coefficients = new Double[model.Weights.Length];
        var intercept = model.Intercept;
        for (var i = 0; i < coefficients.Length; i++)
        {
            var deviation = model.Deviations.Length > i && Math.Abs(model.Deviations[i]) > 1e-12 ? model.Deviations[i] : 1;
            coefficients[i] = model.Weights[i] / deviation;
            intercept -= coefficients[i] * (model.Means.Length > i ? model.Means[i] : 0);
        }

        var card = new MlScorecard
        {
            Factor = factor,
            Offset = offset,
            BasePoints = offset - factor * intercept,
        };

        foreach (var step in pipeline.Steps)
        {
            if (step.Kind != MlFeatureStepKind.Woe || step.Columns == null) continue;

            for (var c = 0; c < step.Columns.Length; c++)
            {
                var name = step.Columns[c];
                var index = Array.IndexOf(info.FeatureNames, name);
                if (index < 0 || index >= coefficients.Length) continue;

                var edges = step.BinEdges != null && c < step.BinEdges.Length ? step.BinEdges[c] : [];
                var woes = step.WoeValues != null && c < step.WoeValues.Length ? step.WoeValues[c] : [];
                for (var b = 0; b < woes.Length; b++)
                {
                    card.Items.Add(new MlScorecardItem
                    {
                        Feature = name,
                        Bin = DescribeBin(edges, b),
                        Woe = woes[b],
                        Points = -factor * coefficients[index] * woes[b],
                    });
                }
            }
        }

        if (card.Items.Count == 0) throw new InvalidOperationException("特征变换链中没有可导出评分卡的 WOE 步骤");

        return card;
    }

    /// <summary>输出 Markdown</summary>
    /// <returns>Markdown 文本</returns>
    public String ToMarkdown()
    {
        var builder = new StringBuilder();
        builder.AppendLine("## 评分卡");
        builder.AppendLine();
        builder.AppendLine($"- 基础分：{BasePoints:F2}");
        builder.AppendLine($"- 刻度因子：{Factor:F4}");
        builder.AppendLine($"- 刻度偏移：{Offset:F4}");
        builder.AppendLine();
        builder.AppendLine("| 特征 | 分箱 | WOE | 得分 |");
        builder.AppendLine("|---|---|---:|---:|");
        foreach (var item in Items) builder.AppendLine($"| {item.Feature} | {item.Bin} | {item.Woe:F4} | {item.Points:F2} |");

        return builder.ToString();
    }

    /// <summary>输出 CSV</summary>
    /// <returns>CSV 文本</returns>
    public String ToCsv()
    {
        var builder = new StringBuilder();
        builder.AppendLine("Feature,Bin,WOE,Points");
        foreach (var item in Items)
        {
            builder.Append(item.Feature).Append(',')
                .Append('"').Append(item.Bin).Append('"').Append(',')
                .Append(item.Woe.ToString("F6", CultureInfo.InvariantCulture)).Append(',')
                .Append(item.Points.ToString("F4", CultureInfo.InvariantCulture)).AppendLine();
        }

        return builder.ToString();
    }

    private static String DescribeBin(Double[] edges, Int32 index)
    {
        if (edges.Length == 0) return "全部";

        if (index == 0) return $"< {edges[0]:G6}";
        if (index >= edges.Length) return $">= {edges[edges.Length - 1]:G6}";

        return $"[{edges[index - 1]:G6}, {edges[index]:G6})";
    }
}
