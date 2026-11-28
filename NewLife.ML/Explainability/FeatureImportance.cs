namespace NewLife.ML;

/// <summary>特征重要性条目</summary>
/// <remarks>
/// 采用置换重要性：把某一列随机打乱后重新评估模型，指标下降越多说明该特征越重要。
/// 该方法与算法无关，对树模型、线性模型与 ONNX 模型都适用。
/// </remarks>
public class FeatureImportance
{
    /// <summary>特征名</summary>
    public String FeatureName { get; set; }

    /// <summary>重要性，等于基线指标减去打乱该特征后的平均指标，越大越重要</summary>
    public Double Importance { get; set; }

    /// <summary>基线指标，未打乱任何特征时的模型表现</summary>
    public Double Baseline { get; set; }

    /// <summary>打乱后指标的标准差，反映该特征影响的稳定性</summary>
    public Double StandardDeviation { get; set; }

    /// <summary>已重载。输出特征名与重要性</summary>
    /// <returns>描述文本</returns>
    public override String ToString() => $"{FeatureName}={Importance:F4}";
}
