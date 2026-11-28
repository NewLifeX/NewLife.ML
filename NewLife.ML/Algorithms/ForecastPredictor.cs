namespace NewLife.ML.Algorithms;

/// <summary>时序预测器</summary>
/// <remarks>优先使用传入样本中的目标列作为最新历史，未提供时使用模型内置历史</remarks>
public class ForecastPredictor : IMlPredictor
{
    private readonly ForecastModel _model;

    /// <summary>使用模型实例化预测器</summary>
    /// <param name="model">已训练或已加载的模型</param>
    public ForecastPredictor(ForecastModel model) => _model = model ?? throw new ArgumentNullException(nameof(model));

    /// <summary>预测未来若干步</summary>
    /// <param name="frame">含目标列的样本容器，可为空容器</param>
    /// <returns>预测结果</returns>
    public MlPrediction Predict(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        return PredictBatch(frame)[0];
    }

    /// <summary>预测未来若干步，只产生一组结果</summary>
    /// <param name="frame">含目标列的样本容器，可为空容器</param>
    /// <returns>只含一个元素的预测结果列表</returns>
    public IList<MlPrediction> PredictBatch(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        var history = ResolveHistory(frame);
        var forecast = ForecastEngine.Forecast(history, _model.Algorithm, _model.Horizon, _model.SeasonLength, _model.ArOrder, _model.DifferenceOrder, out var residualStd);
        Double[] lower;
        Double[] upper;
        if (_model.Info?.ResidualQuantiles is { Length: >= 3 } quantiles)
        {
            MlForecastInterval.Expand(forecast, quantiles, out lower, out upper);
        }
        else
        {
            lower = new Double[forecast.Length];
            upper = new Double[forecast.Length];
            for (var i = 0; i < forecast.Length; i++)
            {
                // 近似 95% 区间：误差随步长按 sqrt(h) 扩张
                var width = 1.96 * residualStd * Math.Sqrt(i + 1);
                lower[i] = forecast[i] - width;
                upper[i] = forecast[i] + width;
            }
        }

        return
        [
            new MlPrediction
            {
                Forecast = forecast,
                ForecastLower = lower,
                ForecastUpper = upper,
                Label = 0,
            },
        ];
    }

    private Double[] ResolveHistory(MlFrame frame)
    {
        if (!_model.TargetColumn.IsNullOrEmpty() && frame.TryGetColumn(_model.TargetColumn, out var values) && values.Length >= 2)
        {
            if (_model.TimeColumn.IsNullOrEmpty() || !frame.TryGetColumn(_model.TimeColumn, out var times)) return values;

            var order = new Int32[times.Length];
            for (var i = 0; i < order.Length; i++) order[i] = i;
            Array.Sort(order, (a, b) => times[a].CompareTo(times[b]));

            var ordered = new Double[values.Length];
            for (var i = 0; i < ordered.Length; i++) ordered[i] = values[order[i]];

            return ordered;
        }

        if (_model.History.Length < 2) throw new InvalidOperationException("模型没有可用的历史序列");

        return _model.History;
    }
}
