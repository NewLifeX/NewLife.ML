namespace NewLife.ML;

/// <summary>单条预测结果</summary>
/// <remarks>分类任务填充 <see cref="Scores"/> 与 <see cref="Label"/>，回归任务填充 <see cref="Value"/></remarks>
/// <example>
/// <code>
/// var prediction = predictor.Predict(frame);
/// var probability = prediction.GetScore(1);
/// </code>
/// </example>
public class MlPrediction
{
    /// <summary>各类别得分。二分类为两个元素，多分类按类别序号排列，回归任务为空</summary>
    /// <remarks>二分类的得分为正类概率，多分类的得分为各类别概率</remarks>
    public Double[] Scores { get; set; } = [];

    /// <summary>预测类别序号。回归任务固定为 0</summary>
    public Int32 Label { get; set; }

    /// <summary>预测数值。仅回归任务有效</summary>
    public Double Value { get; set; }

    /// <summary>回归预测下界。模型带有残差分位数时有效</summary>
    public Double? ValueLower { get; set; }

    /// <summary>回归预测上界。模型带有残差分位数时有效</summary>
    public Double? ValueUpper { get; set; }

    /// <summary>多标签命中列表，元素为标签序号。仅多标签任务有效</summary>
    public Int32[] PositiveLabels { get; set; } = [];

    /// <summary>排序分，越大越靠前。仅排序任务有效</summary>
    public Double RankScore { get; set; }

    /// <summary>簇编号，从 0 开始。仅聚类任务有效，非聚类任务为 -1</summary>
    public Int32 ClusterId { get; set; } = -1;

    /// <summary>异常分，越大越异常。仅异常检测任务有效</summary>
    public Double AnomalyScore { get; set; }

    /// <summary>是否异常。仅异常检测任务有效</summary>
    public Boolean IsAnomaly { get; set; }

    /// <summary>多步预测值，按时间顺序排列。仅时序预测任务有效</summary>
    public Double[] Forecast { get; set; } = [];

    /// <summary>多步预测下界，与 <see cref="Forecast"/> 一一对应</summary>
    public Double[] ForecastLower { get; set; } = [];

    /// <summary>多步预测上界，与 <see cref="Forecast"/> 一一对应</summary>
    public Double[] ForecastUpper { get; set; } = [];

    /// <summary>风险分，越大风险越高。仅生存分析任务有效</summary>
    public Double RiskScore { get; set; }

    /// <summary>生存曲线时间点，按升序排列，首个点通常为 0</summary>
    public Double[] SurvivalTimes { get; set; } = [];

    /// <summary>生存曲线概率，与 <see cref="SurvivalTimes"/> 一一对应</summary>
    public Double[] SurvivalProbabilities { get; set; } = [];

    /// <summary>获取指定类别的得分</summary>
    /// <param name="label">类别序号</param>
    /// <returns>该类别得分，越界时返回 0</returns>
    public Double GetScore(Int32 label)
    {
        if (Scores == null || label < 0 || label >= Scores.Length) return 0;

        return Scores[label];
    }

    /// <summary>已重载。输出预测类别与数值</summary>
    /// <returns>描述文本</returns>
    public override String ToString() => $"{nameof(MlPrediction)}[Label={Label}, Value={Value}]";
}
