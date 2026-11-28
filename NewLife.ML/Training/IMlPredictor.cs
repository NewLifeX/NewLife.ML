namespace NewLife.ML;

/// <summary>预测器契约</summary>
/// <remarks>
/// 预测器只依赖模型与元信息，不依赖具体算法实现。
/// 预测器构造完成后不持有可变状态，同一实例可以被多个线程并发调用 <see cref="Predict"/> 与 <see cref="PredictBatch"/>；
/// 模型实例可被多个预测器共享，但预测期间不得同时调用 Save/Load 修改模型。
/// </remarks>
/// <example>
/// <code>
/// IMlPredictor predictor = new LightGbmPredictor(model);
/// var one = predictor.Predict(frame);
/// var all = predictor.PredictBatch(frame);
/// </code>
/// </example>
public interface IMlPredictor
{
    /// <summary>预测单条样本，取样本容器第一行</summary>
    /// <param name="frame">含一行样本的特征容器</param>
    /// <returns>预测结果</returns>
    MlPrediction Predict(MlFrame frame);

    /// <summary>批量预测，逐行输出结果，顺序与输入一致</summary>
    /// <param name="frame">特征容器</param>
    /// <returns>预测结果列表，长度等于 <see cref="MlFrame.RowCount"/></returns>
    IList<MlPrediction> PredictBatch(MlFrame frame);
}
