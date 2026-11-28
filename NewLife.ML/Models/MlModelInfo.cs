namespace NewLife.ML;

/// <summary>模型元信息</summary>
/// <remarks>
/// 元信息与模型二进制分离保存：特征名、标签名、指标等用于展示与校验，模型文件用于预测。
/// 加载模型时先校验特征列，避免训练与预测的列顺序不一致导致预测结果错位。
/// </remarks>
/// <example>
/// <code>
/// var info = trainer.Train(frame, "Churn", options);
/// foreach (var metric in info.Metrics) Console.WriteLine($"{metric.Key}={metric.Value:F3}");
/// </code>
/// </example>
public class MlModelInfo
{
    /// <summary>模型名称，默认取标签列名</summary>
    public String Name { get; set; }

    /// <summary>任务类型</summary>
    public MlTask Task { get; set; }

    /// <summary>模型版本，用于灰度与回滚</summary>
    public String Version { get; set; } = "1.0";

    /// <summary>参与训练的特征列名，顺序即模型输入顺序</summary>
    public String[] FeatureNames { get; set; } = [];

    /// <summary>标签名称。分类任务按类别序号排列，回归任务为空</summary>
    public String[] LabelNames { get; set; } = [];

    /// <summary>创建时间</summary>
    public DateTime CreatedAt { get; set; } = DateTime.Now;

    /// <summary>评估指标，键为指标名，值为此如 0.95</summary>
    public IDictionary<String, Double> Metrics { get; set; } = new Dictionary<String, Double>();

    /// <summary>多标签任务的每个标签判定阈值，顺序与 <see cref="LabelNames"/> 一致</summary>
    public Double[] LabelThresholds { get; set; } = [];

    /// <summary>排序任务的分组列名，用于按组切分与评估</summary>
    public String GroupColumn { get; set; }

    /// <summary>特征变换链 JSON，预测前由适配包自动重放</summary>
    public String FeaturePipeline { get; set; }

    /// <summary>训练指纹 JSON，记录数据规模、特征哈希、标签分布与关键参数</summary>
    public String Fingerprint { get; set; }

    /// <summary>训练样本行数</summary>
    public Int32 TrainingRows { get; set; }

    /// <summary>决策阈值。为空时分类按 0.5 判定；时序异常按模型默认阈值</summary>
    public Double? DecisionThreshold { get; set; }

    /// <summary>概率校准参数 JSON，预测时自动应用</summary>
    public String Calibration { get; set; }

    /// <summary>回归残差分位数，用于给出预测区间；顺序为下界、中位、上界</summary>
    public Double[] ResidualQuantiles { get; set; } = [];

    /// <summary>漂移检测基准 JSON，保存训练时各列分布摘要</summary>
    public String DriftBaseline { get; set; }

    /// <summary>已重载。输出模型名与主要指标</summary>
    /// <returns>描述文本</returns>
    public override String ToString() => $"{Name}[{Task}] {Metrics.Count}项指标";
}
