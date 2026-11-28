namespace NewLife.ML;

/// <summary>数据体检阈值</summary>
/// <remarks>默认值面向常规业务表：缺失超过三成、类别唯一值过多、单列与标签几乎完全相关时给出预警。</remarks>
public class MlDataProfileOptions
{
    /// <summary>缺失率预警阈值，默认 0.3</summary>
    public Double HighMissingRate { get; set; } = 0.3;

    /// <summary>类别列唯一值占比预警阈值，默认 0.5</summary>
    public Double HighCardinalityRate { get; set; } = 0.5;

    /// <summary>疑似 ID 列的唯一值占比阈值，默认 0.98</summary>
    public Double IdentifierUniqueness { get; set; } = 0.98;

    /// <summary>疑似泄漏的单列区分度阈值，默认 0.98。二分类用 AUC，回归用相关系数绝对值</summary>
    public Double LeakageThreshold { get; set; } = 0.98;

    /// <summary>类别列最多输出的高频值数量，默认 5</summary>
    public Int32 TopValueCount { get; set; } = 5;

    /// <summary>判定为类别列的最大唯一值数量，默认 50</summary>
    public Int32 MaxCategoryCount { get; set; } = 50;

    /// <summary>类别不平衡预警阈值，默认 0.1。少数类占比低于该值时预警</summary>
    public Double ClassImbalanceRate { get; set; } = 0.1;
}
