namespace NewLife.ML.LightGbm;

/// <summary>排序分数预测器</summary>
/// <remarks>内部复用回归预测器，把回归输出映射为排序分 <see cref="MlPrediction.RankScore"/></remarks>
public class LightGbmRankerPredictor : IMlPredictor
{
    private readonly LightGbmPredictor _predictor;

    /// <summary>使用模型实例化预测器</summary>
    /// <param name="model">已训练或已加载的排序模型</param>
    public LightGbmRankerPredictor(LightGbmModel model)
    {
        if (model == null) throw new ArgumentNullException(nameof(model));

        _predictor = new LightGbmPredictor(model);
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
    /// <returns>预测结果列表，<see cref="MlPrediction.RankScore"/> 为排序分</returns>
    public IList<MlPrediction> PredictBatch(MlFrame frame)
    {
        var predictions = _predictor.PredictBatch(frame);
        for (var i = 0; i < predictions.Count; i++) predictions[i].RankScore = predictions[i].Value;

        return predictions;
    }
}
