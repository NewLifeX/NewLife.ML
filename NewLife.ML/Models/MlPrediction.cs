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
