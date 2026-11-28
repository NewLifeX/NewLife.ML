namespace NewLife.ML;

/// <summary>部分依赖曲线上的一个点</summary>
public class PartialDependencePoint
{
    /// <summary>特征取值</summary>
    public Double Value { get; set; }

    /// <summary>该取值下的平均预测</summary>
    public Double Prediction { get; set; }

    /// <summary>已重载。输出特征值与平均预测</summary>
    /// <returns>描述文本</returns>
    public override String ToString() => $"x={Value:F4}, y={Prediction:F4}";
}
