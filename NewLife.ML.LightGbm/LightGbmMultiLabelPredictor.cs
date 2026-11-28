namespace NewLife.ML.LightGbm;

/// <summary>多标签 LightGBM 预测器</summary>
/// <remarks>
/// 每个标签由一个二分类子模型输出正类概率，按标签阈值判定是否命中，结果写入 <see cref="MlPrediction.Scores"/> 与 <see cref="MlPrediction.PositiveLabels"/>。
/// </remarks>
public class LightGbmMultiLabelPredictor : IMlPredictor
{
    private readonly LightGbmMultiLabelModel _model;
    private readonly LightGbmPredictor[] _predictors;

    /// <summary>使用模型实例化预测器</summary>
    /// <param name="model">已训练或已加载的多标签模型</param>
    public LightGbmMultiLabelPredictor(LightGbmMultiLabelModel model)
    {
        if (model == null) throw new ArgumentNullException(nameof(model));
        if (model.Models.Count == 0) throw new InvalidOperationException("模型尚未训练或加载");

        _model = model;
        _predictors = new LightGbmPredictor[model.Models.Count];
        for (var i = 0; i < _predictors.Length; i++) _predictors[i] = new LightGbmPredictor(model.Models[i]);
    }

    /// <summary>预测单条样本，取样本容器第一行</summary>
    /// <param name="frame">含一行样本的特征容器</param>
    /// <returns>预测结果</returns>
    public MlPrediction Predict(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (frame.RowCount == 0) throw new ArgumentException("样本不能为空", nameof(frame));

        return PredictBatch(frame)[0];
    }

    /// <summary>批量预测，逐行输出结果，顺序与输入一致</summary>
    /// <param name="frame">特征容器</param>
    /// <returns>预测结果列表</returns>
    public IList<MlPrediction> PredictBatch(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        var info = _model.Info ?? throw new InvalidOperationException("模型缺少元信息");
        var thresholds = info.LabelThresholds;
        if (thresholds == null || thresholds.Length != _predictors.Length)
        {
            thresholds = new Double[_predictors.Length];
            for (var i = 0; i < thresholds.Length; i++) thresholds[i] = 0.5;
        }

        var labelScores = new Double[_predictors.Length][];
        for (var k = 0; k < _predictors.Length; k++)
        {
            var predictions = _predictors[k].PredictBatch(frame);
            var scores = new Double[predictions.Count];
            for (var i = 0; i < scores.Length; i++) scores[i] = predictions[i].GetScore(1);
            labelScores[k] = scores;
        }

        var list = new List<MlPrediction>(frame.RowCount);
        for (var row = 0; row < frame.RowCount; row++)
        {
            var scores = new Double[_predictors.Length];
            var positive = new List<Int32>();
            for (var k = 0; k < scores.Length; k++)
            {
                scores[k] = labelScores[k][row];
                if (scores[k] >= thresholds[k]) positive.Add(k);
            }

            list.Add(new MlPrediction
            {
                Scores = scores,
                Label = positive.Count > 0 ? positive[0] : -1,
                PositiveLabels = positive.ToArray(),
            });
        }

        return list;
    }
}
