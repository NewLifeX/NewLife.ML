namespace NewLife.ML;

/// <summary>基线策略</summary>
public enum MlBaselineStrategy
{
    /// <summary>分类取训练集多数类</summary>
    Majority,

    /// <summary>回归取训练集均值</summary>
    Mean,

    /// <summary>回归取训练集中位数</summary>
    Median,
}

/// <summary>基线训练器</summary>
/// <remarks>
/// 用"全猜多数类"或"全填均值"作为对照，判断真实模型是否比什么都不做更好。
/// 基线不读取特征，只保存类别先验或回归中心值；权重列会被忽略。
/// </remarks>
/// <example>
/// <code>
/// var baseline = new MlBaselineTrainer();
/// var info = baseline.Train(frame, "Churn", new MlTrainerOptions { Task = MlTask.BinaryClassification });
/// Console.WriteLine($"基线准确率 {info.Metrics["Accuracy"]:F3}");
/// </code>
/// </example>
public class MlBaselineTrainer : IMlTrainer, IMlPredictor
{
    /// <summary>训练得到的模型，训练前为 null</summary>
    public MlModel Model { get; private set; }

    /// <summary>最近一次训练的模型元信息</summary>
    public MlModelInfo Info { get; private set; }

    /// <summary>基线策略。分类固定使用多数类，回归可选均值或中位数</summary>
    public MlBaselineStrategy Strategy { get; set; } = MlBaselineStrategy.Mean;

    /// <summary>使用样本训练基线模型</summary>
    /// <param name="frame">样本容器，含标签列；特征列会被忽略</param>
    /// <param name="labelColumn">标签列名</param>
    /// <param name="options">训练参数</param>
    /// <returns>模型元信息</returns>
    public MlModelInfo Train(MlFrame frame, String labelColumn, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (labelColumn == null) throw new ArgumentNullException(nameof(labelColumn));
        if (frame.RowCount < 1) throw new InvalidOperationException("训练样本不能为空");

        options ??= new MlTrainerOptions();
        var task = options.Task;
        if (task != MlTask.BinaryClassification && task != MlTask.MulticlassClassification && task != MlTask.Regression)
            throw new ArgumentException($"基线训练器只支持二分类、多分类与回归，当前任务为 {task}", nameof(options));

        var labels = frame.GetColumn(labelColumn);
        MlSplitter.TrainValidation(frame, labelColumn, options.ValidationRatio, options, out var trainRows, out var validationRows);

        options.Progress?.Report(new MlTrainingProgress { Stage = "train", TotalIterations = 1 });
        options.CancellationToken.ThrowIfCancellationRequested();

        var model = new MlBaselineModel { Task = task };
        IDictionary<String, Double> metrics;
        if (task == MlTask.Regression)
        {
            var values = new Double[trainRows.Length];
            for (var i = 0; i < trainRows.Length; i++) values[i] = labels[trainRows[i]];
            Array.Sort(values);

            model.Value = Strategy == MlBaselineStrategy.Median ? Median(values) : Mean(values);

            var expected = new Double[validationRows.Length];
            var predicted = new Double[validationRows.Length];
            for (var i = 0; i < validationRows.Length; i++)
            {
                expected[i] = labels[validationRows[i]];
                predicted[i] = model.Value;
            }

            var regression = RegressionMetrics.Compute(expected, predicted);
            metrics = new Dictionary<String, Double>
            {
                ["MAE"] = regression.MAE,
                ["MSE"] = regression.MSE,
                ["RMSE"] = regression.RMSE,
                ["R2"] = regression.R2,
            };
        }
        else
        {
            var classCount = ResolveClassCount(labels, options);
            var counts = new Int32[classCount];
            for (var i = 0; i < trainRows.Length; i++)
            {
                var value = (Int32)labels[trainRows[i]];
                if (value < 0 || value >= classCount) throw new ArgumentException($"标签 {value} 超出类别数 {classCount}", nameof(labelColumn));
                counts[value]++;
            }

            var probabilities = new Double[classCount];
            var label = 0;
            for (var c = 0; c < classCount; c++)
            {
                probabilities[c] = trainRows.Length > 0 ? (Double)counts[c] / trainRows.Length : 0;
                if (counts[c] > counts[label]) label = c;
            }

            model.ClassProbabilities = probabilities;
            model.Label = label;

            var expected = new Int32[validationRows.Length];
            var predicted = new Int32[validationRows.Length];
            for (var i = 0; i < validationRows.Length; i++)
            {
                expected[i] = (Int32)labels[validationRows[i]];
                predicted[i] = label;
            }

            var classification = ClassificationMetrics.Compute(expected, predicted, classCount);
            metrics = new Dictionary<String, Double>
            {
                ["Accuracy"] = classification.Accuracy,
                ["Precision"] = classification.Precision,
                ["Recall"] = classification.Recall,
                ["F1"] = classification.F1,
            };
        }

        var info = new MlModelInfo
        {
            Name = !options.ModelName.IsNullOrEmpty() ? options.ModelName : labelColumn,
            Task = task,
            Version = !options.ModelVersion.IsNullOrEmpty() ? options.ModelVersion : "1.0",
            FeatureNames = BuildFeatureNames(frame, labelColumn, options.WeightColumn),
            LabelNames = BuildLabelNames(options, task, model.ClassProbabilities.Length),
            CreatedAt = DateTime.Now,
            Metrics = metrics,
            TrainingRows = frame.RowCount,
        };

        if (options.ComputeFingerprint)
        {
            var fingerprint = MlTrainingFingerprint.Compute(frame, info.FeatureNames, labelColumn, options);
            info.Fingerprint = fingerprint.ToJsonText();
        }

        model.Info = info;
        Info = info;
        Model = model;
        options.Progress?.Report(new MlTrainingProgress { Stage = "evaluate", TotalIterations = 1, Metrics = metrics });

        return info;
    }

    /// <summary>预测单条样本，取样本容器第一行</summary>
    /// <param name="frame">特征容器</param>
    /// <returns>预测结果</returns>
    public MlPrediction Predict(MlFrame frame) => GetPredictor().Predict(frame);

    /// <summary>批量预测，逐行输出结果，顺序与输入一致</summary>
    /// <param name="frame">特征容器</param>
    /// <returns>预测结果列表</returns>
    public IList<MlPrediction> PredictBatch(MlFrame frame) => GetPredictor().PredictBatch(frame);

    private MlBaselinePredictor GetPredictor()
    {
        var model = Model as MlBaselineModel ?? throw new InvalidOperationException("尚未训练模型，请先调用 Train");

        return new MlBaselinePredictor(model);
    }

    private static Double Mean(Double[] values)
    {
        if (values.Length == 0) return 0;

        var sum = 0D;
        foreach (var value in values) sum += value;

        return sum / values.Length;
    }

    private static Double Median(Double[] values)
    {
        if (values.Length == 0) return 0;

        var middle = values.Length / 2;

        return values.Length % 2 == 0 ? (values[middle - 1] + values[middle]) / 2 : values[middle];
    }

    private static Int32 ResolveClassCount(Double[] labels, MlTrainerOptions options)
    {
        if (options.LabelNames is { Length: > 0 }) return options.LabelNames.Length;

        var max = 0;
        for (var i = 0; i < labels.Length; i++)
        {
            var value = (Int32)labels[i];
            if (value > max) max = value;
        }

        return max + 1;
    }

    private static String[] BuildFeatureNames(MlFrame frame, String labelColumn, String weightColumn)
    {
        var names = new List<String>();
        foreach (var name in frame.ColumnNames)
        {
            if (name != labelColumn && name != weightColumn) names.Add(name);
        }

        return names.ToArray();
    }

    private static String[] BuildLabelNames(MlTrainerOptions options, MlTask task, Int32 classCount)
    {
        if (options.LabelNames is { Length: > 0 }) return options.LabelNames;
        if (task == MlTask.Regression) return [];

        var names = new String[classCount];
        for (var i = 0; i < classCount; i++) names[i] = $"C{i}";

        return names;
    }
}
