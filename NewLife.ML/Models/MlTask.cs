namespace NewLife.ML;

/// <summary>机器学习任务类型</summary>
/// <example>
/// <code>
/// var options = new MlTrainerOptions
/// {
///     Task = MlTask.MultiLabel,
///     LabelColumns = ["FaultA", "FaultB"],
/// };
/// </code>
/// </example>
public enum MlTask
{
    /// <summary>二分类。标签取值为 0 或 1，1 为正类</summary>
    BinaryClassification,

    /// <summary>多分类。标签取值为从 0 开始的类别序号</summary>
    MulticlassClassification,

    /// <summary>回归。标签为连续数值</summary>
    Regression,

    /// <summary>排序。标签为相关性等级，预测结果为排序分，同一分组内按分数排序</summary>
    Ranking,

    /// <summary>多标签。一条样本可同时命中多个标签，标签列为多个 0/1 列</summary>
    MultiLabel,

    /// <summary>聚类。无标签，输出簇编号</summary>
    Clustering,

    /// <summary>异常检测。输出异常分与是否异常</summary>
    AnomalyDetection,

    /// <summary>时序预测。按时间顺序预测未来若干步</summary>
    Forecasting,

    /// <summary>生存分析。输入持续时长与删失标记，输出风险分与生存曲线</summary>
    SurvivalAnalysis,
}
