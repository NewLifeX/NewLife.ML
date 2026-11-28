namespace NewLife.ML;

/// <summary>训练参数</summary>
/// <remarks>
/// 只暴露跨算法通用的参数，算法私有参数由各适配包的扩展选项提供。
/// 默认值面向中小规模表格数据（万行级、百列以内）。
/// </remarks>
/// <example>
/// <code>
/// var options = new MlTrainerOptions
/// {
///     Task = MlTask.BinaryClassification,
///     ValidationRatio = 0.2,
///     MaximumIterations = 100,
///     LearningRate = 0.1,
/// };
/// </code>
/// </example>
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

    /// <summary>数据切分策略。默认随机；类别不平衡用分层，同一对象多条记录用分组，时序用时间</summary>
    public MlSplitStrategy SplitStrategy { get; set; } = MlSplitStrategy.Random;

    /// <summary>时间列名。切分策略为时间或时序训练时使用</summary>
    public String TimeColumn { get; set; }

    /// <summary>样本权重列名。为空时按类别权重或等权处理</summary>
    public String WeightColumn { get; set; }

    /// <summary>类别权重策略</summary>
    public MlClassWeight ClassWeight { get; set; } = MlClassWeight.None;

    /// <summary>自定义类别权重，键为类别序号。仅 <see cref="ClassWeight"/> 为 Custom 时生效</summary>
    public IDictionary<Int32, Double> ClassWeights { get; set; }

    /// <summary>连续多少轮验证指标无提升即停止，0 表示不早停</summary>
    public Int32 EarlyStoppingRounds { get; set; }

    /// <summary>早停监控指标名，为空时按任务取默认指标</summary>
    public String EarlyStoppingMetric { get; set; }

    /// <summary>训练进度回调</summary>
    public IProgress<MlTrainingProgress> Progress { get; set; }

    /// <summary>取消令牌，迭代训练器会在轮次之间检查</summary>
    public CancellationToken CancellationToken { get; set; }

    /// <summary>是否在训练后自动对比基线模型，并把结果写入指标</summary>
    public Boolean CompareBaseline { get; set; }

    /// <summary>是否计算训练指纹并写入元信息</summary>
    public Boolean ComputeFingerprint { get; set; } = true;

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

    /// <summary>多标签任务的标签列名集合。任务为 <see cref="MlTask.MultiLabel"/> 时必填</summary>
    public String[] LabelColumns { get; set; } = [];

    /// <summary>多标签任务的判定阈值，所有标签默认 0.5</summary>
    public Double MultiLabelThreshold { get; set; } = 0.5;

    /// <summary>排序任务的分组列名。任务为 <see cref="MlTask.Ranking"/> 时必填</summary>
    public String GroupColumn { get; set; }

    /// <summary>L2 正则化系数，用于线性模型与逻辑回归，0 表示不正则</summary>
    public Double L2Regularization { get; set; } = 0.001;

    /// <summary>复制一份训练参数，避免交叉验证等流程修改调用方实例</summary>
    /// <returns>参数副本</returns>
    public MlTrainerOptions Clone() => new()
    {
        Task = Task,
        LabelNames = LabelNames == null ? [] : (String[])LabelNames.Clone(),
        ValidationRatio = ValidationRatio,
        Seed = Seed,
        SplitStrategy = SplitStrategy,
        TimeColumn = TimeColumn,
        WeightColumn = WeightColumn,
        ClassWeight = ClassWeight,
        ClassWeights = ClassWeights == null ? null : new Dictionary<Int32, Double>(ClassWeights),
        EarlyStoppingRounds = EarlyStoppingRounds,
        EarlyStoppingMetric = EarlyStoppingMetric,
        Progress = Progress,
        CancellationToken = CancellationToken,
        CompareBaseline = CompareBaseline,
        ComputeFingerprint = ComputeFingerprint,
        MaximumIterations = MaximumIterations,
        LearningRate = LearningRate,
        NumberOfLeaves = NumberOfLeaves,
        MinimumExampleCountPerLeaf = MinimumExampleCountPerLeaf,
        ModelName = ModelName,
        ModelVersion = ModelVersion,
        LabelColumns = LabelColumns == null ? [] : (String[])LabelColumns.Clone(),
        MultiLabelThreshold = MultiLabelThreshold,
        GroupColumn = GroupColumn,
        L2Regularization = L2Regularization,
    };
}
