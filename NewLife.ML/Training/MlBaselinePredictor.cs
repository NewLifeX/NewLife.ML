namespace NewLife.ML;

/// <summary>基线模型预测器</summary>
/// <remarks>分类返回类别先验概率，回归返回训练集均值或中位数。</remarks>
public class MlBaselinePredictor : IMlPredictor
{
    private readonly MlBaselineModel _model;

    /// <summary>使用模型实例化预测器</summary>
    /// <param name="model">已训练或已加载的基线模型</param>
    public MlBaselinePredictor(MlBaselineModel model) => _model = model ?? throw new ArgumentNullException(nameof(model));

    /// <summary>预测单条样本，取样本容器第一行</summary>
    /// <param name="frame">特征容器</param>
    /// <returns>预测结果</returns>
    public MlPrediction Predict(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (frame.RowCount == 0) throw new ArgumentException("样本不能为空", nameof(frame));

        return CreatePrediction();
    }

    /// <summary>批量预测，逐行输出结果，顺序与输入一致</summary>
    /// <param name="frame">特征容器</param>
    /// <returns>预测结果列表</returns>
    public IList<MlPrediction> PredictBatch(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        var list = new List<MlPrediction>(frame.RowCount);
        for (var i = 0; i < frame.RowCount; i++) list.Add(CreatePrediction());

        return list;
    }

    private MlPrediction CreatePrediction()
    {
        if (_model.Task == MlTask.Regression) return new MlPrediction { Value = _model.Value };

        var probabilities = _model.ClassProbabilities ?? [];
        var scores = new Double[probabilities.Length];
        Array.Copy(probabilities, scores, probabilities.Length);

        return new MlPrediction
        {
            Scores = scores,
            Label = _model.Label,
            Value = scores.Length > 1 ? scores[1] : 0,
        };
    }
}
