namespace NewLife.ML;

/// <summary>机器学习任务类型</summary>
public enum MlTask
{
    /// <summary>二分类。标签取值为 0 或 1，1 为正类</summary>
    BinaryClassification,

    /// <summary>多分类。标签取值为从 0 开始的类别序号</summary>
    MulticlassClassification,

    /// <summary>回归。标签为连续数值</summary>
    Regression,
}
