using System.Text;
using NewLife.Serialization;

namespace NewLife.ML;

/// <summary>模型卡</summary>
/// <remarks>
/// 模型卡回答"这个模型是做什么的、用什么数据训的、效果如何、有什么局限"。
/// 内容来自模型元信息与可选的体检、分群结果，输出 Markdown 供评审归档，JSON 供系统集成。
/// </remarks>
/// <example>
/// <code>
/// var card = MlModelCard.Create(info, profile, groups);
/// File.WriteAllText("model-card.md", card.ToMarkdown());
/// </code>
/// </example>
public class MlModelCard
{
    /// <summary>模型名称</summary>
    public String Name { get; set; }

    /// <summary>模型版本</summary>
    public String Version { get; set; }

    /// <summary>任务类型</summary>
    public String Task { get; set; }

    /// <summary>模型用途</summary>
    public String Purpose { get; set; }

    /// <summary>创建时间</summary>
    public DateTime CreatedAt { get; set; }

    /// <summary>特征名</summary>
    public String[] Features { get; set; } = [];

    /// <summary>训练行数</summary>
    public Int32 TrainingRows { get; set; }

    /// <summary>评估指标</summary>
    public IDictionary<String, Double> Metrics { get; set; } = new Dictionary<String, Double>();

    /// <summary>决策阈值</summary>
    public Double? DecisionThreshold { get; set; }

    /// <summary>校准信息</summary>
    public String Calibration { get; set; }

    /// <summary>分类分群表现</summary>
    public IList<MlGroupMetrics> Groups { get; set; } = [];

    /// <summary>回归分群表现</summary>
    public IList<MlGroupRegressionMetrics> RegressionGroups { get; set; } = [];

    /// <summary>数据体检摘要</summary>
    public String DataProfile { get; set; }

    /// <summary>已知局限</summary>
    public String[] Limitations { get; set; } =
    [
        "仅适用于训练数据覆盖的业务范围与时间区间，分布变化后需要重新评估或重训",
        "模型输出是统计判断，不替代人工决策与合规审查",
        "分群指标样本不足时不应单独解读",
    ];

    /// <summary>创建模型卡</summary>
    /// <param name="info">模型元信息</param>
    /// <param name="profile">数据体检报告，可为空</param>
    /// <param name="groups">分群指标，可为空</param>
    /// <returns>模型卡</returns>
    public static MlModelCard Create(MlModelInfo info, MlDataProfile profile = null, IList<MlGroupMetrics> groups = null)
    {
        if (info == null) throw new ArgumentNullException(nameof(info));

        return new MlModelCard
        {
            Name = info.Name,
            Version = info.Version,
            Task = info.Task.ToString(),
            Purpose = BuildPurpose(info),
            CreatedAt = info.CreatedAt,
            Features = info.FeatureNames ?? [],
            TrainingRows = info.TrainingRows > 0 ? info.TrainingRows : 0,
            Metrics = info.Metrics ?? new Dictionary<String, Double>(),
            DecisionThreshold = info.DecisionThreshold,
            Calibration = info.Calibration.IsNullOrEmpty() ? null : info.Calibration,
            Groups = groups ?? [],
            DataProfile = profile?.ToMarkdown(),
        };
    }

    /// <summary>创建回归模型卡</summary>
    /// <param name="info">模型元信息</param>
    /// <param name="profile">数据体检报告，可为空</param>
    /// <param name="groups">回归分群指标，可为空</param>
    /// <returns>模型卡</returns>
    public static MlModelCard CreateRegression(MlModelInfo info, MlDataProfile profile = null, IList<MlGroupRegressionMetrics> groups = null)
    {
        var card = Create(info, profile);
        card.RegressionGroups = groups ?? [];

        return card;
    }

    /// <summary>输出 Markdown</summary>
    /// <returns>Markdown 文本</returns>
    public String ToMarkdown()
    {
        var builder = new StringBuilder();
        builder.AppendLine($"# 模型卡：{Name}");
        builder.AppendLine();
        builder.AppendLine("## 用途");
        builder.AppendLine();
        builder.AppendLine(Purpose);
        builder.AppendLine();
        builder.AppendLine("## 版本");
        builder.AppendLine();
        builder.AppendLine($"- 版本：{Version}");
        builder.AppendLine($"- 任务：{Task}");
        builder.AppendLine($"- 创建时间：{CreatedAt:yyyy-MM-dd HH:mm}");
        builder.AppendLine($"- 训练行数：{TrainingRows}");
        builder.AppendLine($"- 特征数：{Features.Length}");
        builder.AppendLine();
        builder.AppendLine("## 特征");
        builder.AppendLine();
        builder.AppendLine($"- {String.Join("、", Features)}");
        builder.AppendLine();
        builder.AppendLine("## 指标");
        builder.AppendLine();
        builder.AppendLine("| 指标 | 值 |");
        builder.AppendLine("|---|---:|");
        foreach (var pair in Metrics) builder.AppendLine($"| {pair.Key} | {pair.Value:F4} |");
        builder.AppendLine();
        builder.AppendLine("## 决策与校准");
        builder.AppendLine();
        builder.AppendLine($"- 决策阈值：{(DecisionThreshold.HasValue ? DecisionThreshold.Value.ToString("F4") : "0.5（默认）")}");
        builder.AppendLine($"- 概率校准：{(Calibration.IsNullOrEmpty() ? "未校准" : "已校准")}");

        if (Groups.Count > 0 || RegressionGroups.Count > 0)
        {
            builder.AppendLine();
            builder.AppendLine("## 分群表现");
            builder.AppendLine();
            if (Groups.Count > 0)
            {
                builder.AppendLine("| 分组 | 样本数 | 样本充足 | 准确率 | F1 |");
                builder.AppendLine("|---:|---:|---|---:|---:|");
                foreach (var group in Groups) builder.AppendLine($"| {group.Group:G6} | {group.Count} | {(group.Sufficient ? "是" : "否")} | {group.Accuracy:F4} | {group.F1:F4} |");
            }
            if (RegressionGroups.Count > 0)
            {
                if (Groups.Count > 0) builder.AppendLine();
                builder.AppendLine("| 分组 | 样本数 | 样本充足 | MAE | RMSE |");
                builder.AppendLine("|---:|---:|---|---:|---:|");
                foreach (var group in RegressionGroups) builder.AppendLine($"| {group.Group:G6} | {group.Count} | {(group.Sufficient ? "是" : "否")} | {group.MAE:F4} | {group.RMSE:F4} |");
            }
        }

        if (!DataProfile.IsNullOrEmpty())
        {
            builder.AppendLine();
            builder.AppendLine("## 数据体检");
            builder.AppendLine();
            builder.AppendLine(DataProfile);
        }

        builder.AppendLine();
        builder.AppendLine("## 局限");
        builder.AppendLine();
        foreach (var limitation in Limitations) builder.AppendLine($"- {limitation}");

        return builder.ToString();
    }

    /// <summary>输出 JSON</summary>
    /// <returns>JSON 文本</returns>
    public String ToJsonText() => this.ToJson();

    private static String BuildPurpose(MlModelInfo info) => info.Task switch
    {
        MlTask.BinaryClassification => $"二分类模型，用于判断样本是否属于「{info.Name}」对应的正类，输出正类概率。",
        MlTask.MulticlassClassification => $"多分类模型，用于判断样本属于哪一个类别，输出各类别概率。",
        MlTask.MultiLabel => "多标签模型，一条样本可同时命中多个标签，输出每个标签的概率与判定。",
        MlTask.Regression => "回归模型，用于预测连续数值。",
        MlTask.Ranking => "排序模型，用于对候选集排序，分数越高越应优先处理。",
        MlTask.Clustering => "聚类模型，用于把相似样本分到同一组。",
        MlTask.AnomalyDetection => "异常检测模型，用于识别偏离正常模式的样本。",
        MlTask.Forecasting => "时序预测模型，用于预测未来若干步的数值。",
        MlTask.SurvivalAnalysis => "生存分析模型，用于估计事件发生时间与风险。",
        _ => "机器学习模型。",
    };
}
