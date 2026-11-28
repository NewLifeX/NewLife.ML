namespace NewLife.ML;

/// <summary>单样本特征贡献</summary>
/// <remarks>
/// 用遮挡法近似：把样本的某个特征替换成训练样本中的随机值，观察预测变化。
/// 贡献为正表示该特征把预测推高，为负表示压低，用于回答"这一条为什么被判成这样"。
/// </remarks>
public class FeatureContribution
{
    /// <summary>特征名</summary>
    public String FeatureName { get; set; }

    /// <summary>贡献值，等于原样本预测减去遮挡该特征后的平均预测</summary>
    public Double Contribution { get; set; }

    /// <summary>遮挡后的预测标准差</summary>
    public Double StandardDeviation { get; set; }

    /// <summary>已重载。输出特征名与贡献</summary>
    /// <returns>描述文本</returns>
    public override String ToString() => $"{FeatureName}={Contribution:+0.0000;-0.0000}";
}
