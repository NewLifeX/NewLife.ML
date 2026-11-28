namespace NewLife.ML.Algorithms;

/// <summary>时序预测训练器与预测器</summary>
/// <remarks>
/// 按时间顺序切分训练与验证，用最后若干点做回测，再在全量历史上重新拟合。
/// 时间列只用于排序与校验，模型本身是单指标时序模型；多因素预测可先用
/// <see cref="LagFeatureBuilder"/> 构造滞后特征，再用 LightGBM 等表格模型训练。
/// </remarks>
/// <example>
/// <code>
/// var trainer = new ForecastTrainer();
/// var info = trainer.Train(frame, "Sales", new ForecastOptions
/// {
///     TimeColumn = "Day",
///     Horizon = 7,
///     SeasonLength = 7,
/// });
/// var forecast = trainer.Predict(new MlFrame()).Forecast;
/// </code>
/// </example>
public class ForecastTrainer : IMlTrainer, IMlPredictor
{
    /// <summary>训练得到的模型，训练前为 null</summary>
    public MlModel Model { get; private set; }

    /// <summary>最近一次训练的模型元信息</summary>
    public MlModelInfo Info { get; private set; }

    /// <summary>使用样本训练时序模型</summary>
    /// <param name="frame">样本容器，含时间列（可选）与目标列</param>
    /// <param name="labelColumn">目标列名；<see cref="ForecastOptions.TargetColumn"/> 优先</param>
    /// <param name="options">训练参数，使用 <see cref="ForecastOptions"/></param>
    /// <returns>模型元信息，含回测指标</returns>
    public MlModelInfo Train(MlFrame frame, String labelColumn, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        var forecastOptions = ForecastOptions.From(options);
        var targetColumn = !forecastOptions.TargetColumn.IsNullOrEmpty() ? forecastOptions.TargetColumn : labelColumn;
        if (targetColumn.IsNullOrEmpty()) throw new ArgumentException("时序预测必须指定目标列", nameof(options));
        if (!frame.TryGetColumn(targetColumn, out var target)) throw new KeyNotFoundException($"不存在目标列[{targetColumn}]");
        if (forecastOptions.Horizon < 1) throw new ArgumentOutOfRangeException(nameof(options), "预测步数至少为 1");

        var values = OrderValues(frame, forecastOptions.TimeColumn, target);
        if (values.Length < 10) throw new InvalidOperationException($"历史序列至少需要 10 个点，当前 {values.Length}");
        forecastOptions.CancellationToken.ThrowIfCancellationRequested();
        forecastOptions.Progress?.Report(new MlTrainingProgress { Stage = "prepare", Message = $"历史 {values.Length} 点" });

        var arOrder = forecastOptions.ArOrder;
        var differenceOrder = forecastOptions.DifferenceOrder;
        if (forecastOptions.AutoOrder && forecastOptions.Algorithm == ForecastAlgorithm.Arima)
        {
            var order = MlArimaOrderSelector.Select(values);
            arOrder = order.P;
            differenceOrder = order.D;
        }

        var validationLength = Math.Max(forecastOptions.Horizon, (Int32)Math.Round(values.Length * Math.Max(0.05, forecastOptions.ValidationRatio)));
        if (validationLength >= values.Length - 5) validationLength = values.Length - 5;
        var trainLength = values.Length - validationLength;
        if (trainLength < 5) throw new InvalidOperationException("训练序列太短，无法回测");

        var trainValues = new Double[trainLength];
        Array.Copy(values, trainValues, trainLength);
        forecastOptions.CancellationToken.ThrowIfCancellationRequested();
        var forecast = ForecastEngine.Forecast(trainValues, forecastOptions.Algorithm, forecastOptions.Horizon, forecastOptions.SeasonLength, arOrder, differenceOrder, out _);

        var expectedLength = Math.Min(validationLength, forecastOptions.Horizon);
        var expected = new Double[expectedLength];
        Array.Copy(values, trainLength, expected, 0, expectedLength);
        var predicted = new Double[expectedLength];
        Array.Copy(forecast, predicted, expectedLength);
        var metrics = TimeSeriesMetrics.Compute(expected, predicted, trainValues, Math.Max(1, forecastOptions.SeasonLength));

        // 全量历史重新拟合，作为上线模型
        forecastOptions.CancellationToken.ThrowIfCancellationRequested();
        forecastOptions.Progress?.Report(new MlTrainingProgress { Stage = "train", Message = "全量历史重新拟合" });
        ForecastEngine.Forecast(values, forecastOptions.Algorithm, forecastOptions.Horizon, forecastOptions.SeasonLength, arOrder, differenceOrder, out var residualStd);
        var keep = Math.Min(values.Length, Math.Max(100, Math.Max(forecastOptions.SeasonLength * 3, Math.Max(forecastOptions.Horizon * 3, arOrder * 10))));
        var history = new Double[keep];
        Array.Copy(values, values.Length - keep, history, 0, keep);

        var errors = new Double[expectedLength];
        for (var i = 0; i < errors.Length; i++) errors[i] = expected[i] - predicted[i];

        var info = new MlModelInfo
        {
            Name = !forecastOptions.ModelName.IsNullOrEmpty() ? forecastOptions.ModelName : targetColumn,
            Task = MlTask.Forecasting,
            Version = !forecastOptions.ModelVersion.IsNullOrEmpty() ? forecastOptions.ModelVersion : "1.0",
            FeatureNames = [targetColumn],
            LabelNames = [],
            CreatedAt = DateTime.Now,
            Metrics = new Dictionary<String, Double>
            {
                ["Horizon"] = forecastOptions.Horizon,
                ["MAE"] = metrics.MAE,
                ["RMSE"] = metrics.RMSE,
                ["MAPE"] = metrics.MAPE,
                ["SMAPE"] = metrics.SMAPE,
                ["MASE"] = metrics.MASE,
            },
            ResidualQuantiles = MlForecastInterval.FromErrors(errors),
        };

        var model = new ForecastModel
        {
            Algorithm = forecastOptions.Algorithm,
            Horizon = forecastOptions.Horizon,
            SeasonLength = forecastOptions.SeasonLength,
            ArOrder = arOrder,
            DifferenceOrder = differenceOrder,
            ResidualStd = residualStd,
            TimeColumn = forecastOptions.TimeColumn,
            TargetColumn = targetColumn,
            History = history,
            Info = info,
        };
        Info = info;
        Model = model;

        return info;
    }

    /// <summary>预测未来若干步。样本为空时使用模型内置历史</summary>
    /// <param name="frame">含目标列（可含时间列）的样本容器，可为空容器</param>
    /// <returns>预测结果，<see cref="MlPrediction.Forecast"/> 为未来各步</returns>
    public MlPrediction Predict(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        return PredictBatch(frame)[0];
    }

    /// <summary>预测未来若干步。时序预测只产生一组结果，与输入行数无关</summary>
    /// <param name="frame">含目标列（可含时间列）的样本容器，可为空容器</param>
    /// <returns>只含一个元素的预测结果列表</returns>
    public IList<MlPrediction> PredictBatch(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        var model = Model as ForecastModel ?? throw new InvalidOperationException("尚未训练模型，请先调用 Train");

        return new ForecastPredictor(model).PredictBatch(frame);
    }

    private static Double[] OrderValues(MlFrame frame, String timeColumn, Double[] target)
    {
        if (timeColumn.IsNullOrEmpty()) return (Double[])target.Clone();
        if (!frame.TryGetColumn(timeColumn, out var times)) throw new KeyNotFoundException($"不存在时间列[{timeColumn}]");

        var order = new Int32[times.Length];
        for (var i = 0; i < order.Length; i++) order[i] = i;
        Array.Sort(order, (a, b) => times[a].CompareTo(times[b]));

        var values = new Double[order.Length];
        for (var i = 0; i < order.Length; i++)
        {
            if (i > 0 && times[order[i]] <= times[order[i - 1]])
                throw new ArgumentException($"时间列[{timeColumn}]必须严格递增，第 {i + 1} 个点重复或倒退", nameof(timeColumn));

            values[i] = target[order[i]];
        }

        return values;
    }
}
