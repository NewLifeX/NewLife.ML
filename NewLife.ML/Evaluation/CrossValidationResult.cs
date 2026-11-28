namespace NewLife.ML;

/// <summary>交叉验证结果</summary>
/// <remarks>
/// <see cref="FoldMetrics"/> 保存每一折的指标，<see cref="Mean"/> 与 <see cref="StandardDeviation"/> 汇总所有折。
/// 标准差越大，说明模型对数据切分越敏感，上线前应补充更多样本。
/// </remarks>
public class CrossValidationResult
{
    /// <summary>折数</summary>
    public Int32 Folds { get; set; }

    /// <summary>每一折的指标，按键名与训练任务对应</summary>
    public IList<IDictionary<String, Double>> FoldMetrics { get; } = new List<IDictionary<String, Double>>();

    /// <summary>各指标在全部折上的平均值</summary>
    public IDictionary<String, Double> Mean { get; } = new Dictionary<String, Double>();

    /// <summary>各指标在全部折上的标准差（样本标准差）</summary>
    public IDictionary<String, Double> StandardDeviation { get; } = new Dictionary<String, Double>();

    /// <summary>已重载。输出折数与主要指标</summary>
    /// <returns>描述文本</returns>
    public override String ToString() => $"CrossValidation[{Folds}折] {Mean.Count}项指标";
}
