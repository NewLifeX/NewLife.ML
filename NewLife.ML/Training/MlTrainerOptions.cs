namespace NewLife.ML;

/// <summary>训练参数</summary>
/// <remarks>
/// 只暴露跨算法通用的参数，算法私有参数由各适配包的扩展选项提供。
/// 默认值面向中小规模表格数据（万行级、百列以内）。
/// </remarks>
public class MlTrainerOptions
{
    /// <summary>任务类型。默认二分类</summary>
    public MlTask Task { get; set; } = MlTask.BinaryClassification;

    /// <summary>标签名称。分类任务按类别序号排列，未指定时自动生成 C0/C1…</summary>
    public String[] LabelNames { get; set; } = [];

    /// <summary>验证集比例。0 表示不切分，直接用训练集评估</summary>
    public Double ValidationRatio { get; set; } = 0.2;

    /// <summary>随机种子，用于切分数据与训练</summary>
    public Int32 Seed { get; set; } = 42;

    /// <summary>最大迭代轮数</summary>
    public Int32 MaximumIterations { get; set; } = 100;

    /// <summary>学习率</summary>
    public Double LearningRate { get; set; } = 0.1;

    /// <summary>叶子节点数</summary>
    public Int32 NumberOfLeaves { get; set; } = 31;

    /// <summary>叶子节点最少样本数</summary>
    public Int32 MinimumExampleCountPerLeaf { get; set; } = 10;

    /// <summary>模型名称。为空时取标签列名</summary>
    public String ModelName { get; set; }

    /// <summary>模型版本</summary>
    public String ModelVersion { get; set; } = "1.0";
}
