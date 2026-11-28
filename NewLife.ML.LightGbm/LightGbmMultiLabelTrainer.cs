namespace NewLife.ML.LightGbm;

/// <summary>多标签 LightGBM 训练器</summary>
/// <remarks>
/// 多标签不是新算法：每个标签训练一个二分类器（OvR），共用特征，预测时输出每个标签的概率并按阈值判定。
/// 标签列由 <see cref="MlTrainerOptions.LabelColumns"/> 指定，任务必须为 <see cref="MlTask.MultiLabel"/>。
/// </remarks>
/// <example>
/// <code>
/// var trainer = new LightGbmMultiLabelTrainer();
/// var info = trainer.Train(frame, null, new MlTrainerOptions
/// {
///     Task = MlTask.MultiLabel,
///     LabelColumns = ["FaultA", "FaultB"],
/// });
/// var prediction = trainer.Predict(sample);
/// Console.WriteLine(String.Join(",", prediction.PositiveLabels));
/// </code>
/// </example>
public class LightGbmMultiLabelTrainer : IMlTrainer, IMlPredictor
{
    /// <summary>训练得到的模型，训练前为 null</summary>
    public MlModel Model { get; private set; }

    /// <summary>最近一次训练的模型元信息</summary>
    public MlModelInfo Info { get; private set; }

    /// <summary>使用样本训练多标签模型</summary>
    /// <param name="frame">样本容器，含特征列与多个标签列</param>
    /// <param name="labelColumn">标签列名，多标签任务忽略该参数，使用 <see cref="MlTrainerOptions.LabelColumns"/></param>
    /// <param name="options">训练参数，任务必须为多标签</param>
    /// <returns>模型元信息，含标签名、阈值与多标签指标</returns>
    public MlModelInfo Train(MlFrame frame, String labelColumn, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (frame.RowCount < 2) throw new InvalidOperationException("训练样本至少需要 2 行");

        options ??= new MlTrainerOptions();
        if (options.Task != MlTask.MultiLabel) throw new ArgumentException($"多标签训练器的任务必须为 MultiLabel，当前为 {options.Task}", nameof(options));

        var labelColumns = options.LabelColumns;
        if (labelColumns == null || labelColumns.Length == 0)
        {
            if (labelColumn.IsNullOrEmpty()) throw new ArgumentException("多标签训练必须通过 LabelColumns 指定至少一个标签列", nameof(options));

            labelColumns = [labelColumn];
        }

        var labels = new Double[labelColumns.Length][];
        for (var k = 0; k < labelColumns.Length; k++)
        {
            var name = labelColumns[k];
            if (!frame.TryGetColumn(name, out var values)) throw new KeyNotFoundException($"不存在标签列[{name}]");

            ValidateBinary(values, name);
            labels[k] = values;
        }

        var labelSet = new HashSet<String>(labelColumns, StringComparer.Ordinal);
        var featureNames = new List<String>();
        foreach (var name in frame.ColumnNames)
        {
            if (!labelSet.Contains(name) && name != options.WeightColumn) featureNames.Add(name);
        }
        if (featureNames.Count == 0) throw new InvalidOperationException("至少需要一个特征列");

        MlSplitter.TrainValidation(frame, labelColumns[0], options.ValidationRatio, options, out var trainRows, out var validationRows);

        var models = new List<LightGbmModel>(labelColumns.Length);
        var expected = new Int32[validationRows.Length][];
        var predicted = new Int32[validationRows.Length][];
        var scores = new Double[validationRows.Length][];
        for (var i = 0; i < validationRows.Length; i++)
        {
            expected[i] = new Int32[labelColumns.Length];
            predicted[i] = new Int32[labelColumns.Length];
            scores[i] = new Double[labelColumns.Length];
        }

        for (var k = 0; k < labelColumns.Length; k++)
        {
            options.CancellationToken.ThrowIfCancellationRequested();
            var label = labelColumns[k];
            options.Progress?.Report(new MlTrainingProgress
            {
                Stage = "train",
                Iteration = k + 1,
                TotalIterations = labelColumns.Length,
                Message = label,
            });
            var columns = new List<String>(featureNames) { label };
            var subFrame = frame.SelectColumns(columns);
            var trainFrame = subFrame.Subset(trainRows);
            var validationFrame = subFrame.Subset(validationRows);

            var subOptions = options.Clone();
            subOptions.Task = MlTask.BinaryClassification;
            subOptions.ValidationRatio = 0;
            subOptions.ModelName = label;
            subOptions.LabelNames = ["0", "1"];

            var trainer = new LightGbmTrainer();
            trainer.Train(trainFrame, label, subOptions);
            models.Add((LightGbmModel)trainer.Model);

            var predictions = trainer.PredictBatch(validationFrame);
            if (predictions.Count != validationRows.Length) throw new InvalidOperationException($"标签[{label}]的预测结果数与验证集不一致");

            var values = labels[k];
            for (var i = 0; i < validationRows.Length; i++)
            {
                var row = validationRows[i];
                expected[i][k] = values[row] > 0.5 ? 1 : 0;
                scores[i][k] = predictions[i].GetScore(1);
                predicted[i][k] = scores[i][k] >= options.MultiLabelThreshold ? 1 : 0;
            }
        }

        // 有独立验证集时逐标签优化阈值，否则沿用统一阈值
        var thresholds = new Double[labelColumns.Length];
        for (var i = 0; i < thresholds.Length; i++) thresholds[i] = options.MultiLabelThreshold;
        if (validationRows.Length > 0 && validationRows.Length < frame.RowCount)
        {
            for (var k = 0; k < labelColumns.Length; k++)
            {
                var expectedLabel = new Int32[validationRows.Length];
                var scoresLabel = new Double[validationRows.Length];
                for (var i = 0; i < validationRows.Length; i++)
                {
                    expectedLabel[i] = expected[i][k];
                    scoresLabel[i] = scores[i][k];
                }

                var result = MlThresholdSelector.ForMaxF1(expectedLabel, scoresLabel);
                thresholds[k] = result.Threshold;
                for (var i = 0; i < validationRows.Length; i++) predicted[i][k] = scores[i][k] >= thresholds[k] ? 1 : 0;
            }
        }

        var metrics = MultiLabelMetrics.Compute(expected, predicted, scores);

        var info = new MlModelInfo
        {
            Name = !options.ModelName.IsNullOrEmpty() ? options.ModelName : labelColumns[0],
            Task = MlTask.MultiLabel,
            Version = !options.ModelVersion.IsNullOrEmpty() ? options.ModelVersion : "1.0",
            FeatureNames = featureNames.ToArray(),
            LabelNames = (String[])labelColumns.Clone(),
            LabelThresholds = thresholds,
            CreatedAt = DateTime.Now,
            Metrics = BuildMetrics(metrics, labelColumns),
        };

        var model = new LightGbmMultiLabelModel { Info = info };
        foreach (var item in models) model.Models.Add(item);

        Info = info;
        Model = model;

        return info;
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
        var model = Model as LightGbmMultiLabelModel ?? throw new InvalidOperationException("尚未训练模型，请先调用 Train");

        return new LightGbmMultiLabelPredictor(model).PredictBatch(frame);
    }

    private static IDictionary<String, Double> BuildMetrics(MultiLabelMetrics metrics, String[] labelNames)
    {
        var result = new Dictionary<String, Double>
        {
            ["SubsetAccuracy"] = metrics.SubsetAccuracy,
            ["HammingLoss"] = metrics.HammingLoss,
            ["MicroPrecision"] = metrics.MicroPrecision,
            ["MicroRecall"] = metrics.MicroRecall,
            ["MicroF1"] = metrics.MicroF1,
            ["MacroPrecision"] = metrics.MacroPrecision,
            ["MacroRecall"] = metrics.MacroRecall,
            ["MacroF1"] = metrics.MacroF1,
        };

        var sumAuc = 0D;
        for (var i = 0; i < labelNames.Length; i++)
        {
            result[$"{labelNames[i]}.F1"] = metrics.LabelF1[i];
            result[$"{labelNames[i]}.AUC"] = metrics.LabelAUC[i];
            sumAuc += metrics.LabelAUC[i];
        }
        result["AUC"] = labelNames.Length > 0 ? sumAuc / labelNames.Length : 0;

        return result;
    }

    private static void ValidateBinary(Double[] labels, String name)
    {
        for (var i = 0; i < labels.Length; i++)
        {
            if (Math.Abs(labels[i]) > 1e-6 && Math.Abs(labels[i] - 1) > 1e-6)
                throw new ArgumentException($"多标签列[{name}]必须为 0 或 1，第 {i + 1} 行为 {labels[i]}", nameof(labels));
        }
    }
}
