namespace NewLife.ML.Algorithms;

/// <summary>逻辑回归训练器与预测器</summary>
/// <remarks>
/// 用牛顿法（IRLS）拟合二分类逻辑回归，并加入 L2 正则化避免完全可分数据导致权重发散。
/// 线性决策边界加上可读的系数，是风控评分卡与审批规则的标准做法。
/// </remarks>
/// <example>
/// <code>
/// var trainer = new LogisticRegressionTrainer();
/// var info = trainer.Train(frame, "Churn", new MlTrainerOptions { Task = MlTask.BinaryClassification });
/// var probability = trainer.Predict(sample).GetScore(1);
/// </code>
/// </example>
public class LogisticRegressionTrainer : IMlTrainer, IMlPredictor
{
    /// <summary>训练得到的模型，训练前为 null</summary>
    public MlModel Model { get; private set; }

    /// <summary>最近一次训练的模型元信息</summary>
    public MlModelInfo Info { get; private set; }

    /// <summary>使用样本训练逻辑回归模型</summary>
    /// <param name="frame">样本容器，含特征列与标签列</param>
    /// <param name="labelColumn">标签列名，该列不参与特征</param>
    /// <param name="options">训练参数，任务必须为二分类</param>
    /// <returns>模型元信息，含特征名与验证指标</returns>
    public MlModelInfo Train(MlFrame frame, String labelColumn, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (labelColumn == null) throw new ArgumentNullException(nameof(labelColumn));
        if (frame.RowCount < 2) throw new InvalidOperationException("训练样本至少需要 2 行");

        options ??= new MlTrainerOptions();
        if (options.Task != MlTask.BinaryClassification) throw new ArgumentException($"逻辑回归只支持二分类任务，当前任务为 {options.Task}", nameof(options));
        if (options.L2Regularization < 0) throw new ArgumentOutOfRangeException(nameof(options), "L2 正则化系数不能为负数");

        var labels = frame.GetColumn(labelColumn);
        ValidateLabels(labels);
        var featureNames = GetFeatureNames(frame, labelColumn, options.WeightColumn);
        if (featureNames.Length == 0) throw new InvalidOperationException("至少需要一个特征列");

        MlSplitter.TrainValidation(frame, labelColumn, options.ValidationRatio, options, out var trainRows, out var validationRows);
        options.CancellationToken.ThrowIfCancellationRequested();

        var weights = MlSampleWeights.Compute(frame, labelColumn, options);
        var trainX = BuildMatrix(frame, featureNames, trainRows);
        var trainY = BuildVector(labels, trainRows);
        var trainWeights = weights != null ? BuildVector(weights, trainRows) : null;
        var validationX = BuildMatrix(frame, featureNames, validationRows);
        var validationY = BuildVector(labels, validationRows);
        var model = Fit(trainX, trainY, validationX, validationY, options, trainWeights);
        var expected = new Int32[validationRows.Length];
        var predicted = new Int32[validationRows.Length];
        var scores = new Double[validationRows.Length];
        for (var i = 0; i < expected.Length; i++)
        {
            expected[i] = validationY[i] > 0.5 ? 1 : 0;
            var probability = model.PredictProbability(validationX[i]);
            scores[i] = probability;
            predicted[i] = probability >= 0.5 ? 1 : 0;
        }

        var metrics = ClassificationMetrics.Compute(expected, predicted, 2);
        var info = new MlModelInfo
        {
            Name = !options.ModelName.IsNullOrEmpty() ? options.ModelName : labelColumn,
            Task = MlTask.BinaryClassification,
            Version = !options.ModelVersion.IsNullOrEmpty() ? options.ModelVersion : "1.0",
            FeatureNames = featureNames,
            LabelNames = BuildLabelNames(options),
            CreatedAt = DateTime.Now,
            Metrics = new Dictionary<String, Double>
            {
                ["Accuracy"] = metrics.Accuracy,
                ["Precision"] = metrics.Precision,
                ["Recall"] = metrics.Recall,
                ["F1"] = metrics.F1,
                ["AUC"] = ClassificationMetrics.ComputeAUC(expected, scores),
            },
            TrainingRows = frame.RowCount,
        };

        if (options.ComputeFingerprint)
        {
            var fingerprint = MlTrainingFingerprint.Compute(frame, featureNames, labelColumn, options);
            info.Fingerprint = fingerprint.ToJsonText();
        }
        if (options.CompareBaseline) MlBaselineComparison.Attach(info, frame, labelColumn, trainRows, validationRows, MlTask.BinaryClassification);
        options.Progress?.Report(new MlTrainingProgress { Stage = "evaluate", TotalIterations = options.MaximumIterations, Metrics = info.Metrics });

        model.Info = info;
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
        var model = Model as LogisticRegressionModel ?? throw new InvalidOperationException("尚未训练模型，请先调用 Train");

        return new LogisticRegressionPredictor(model).PredictBatch(frame);
    }

    /// <summary>用牛顿法拟合逻辑回归</summary>
    private static LogisticRegressionModel Fit(Double[][] rows, Double[] y, Double[][] validationRows, Double[] validationY, MlTrainerOptions options, Double[] sampleWeights = null)
    {
        var count = rows.Length;
        var featureCount = count > 0 ? rows[0].Length : 0;
        LinearAlgebra.Standardize(rows, featureCount, out var means, out var deviations);

        var z = new Double[count][];
        for (var i = 0; i < count; i++)
        {
            var row = new Double[featureCount + 1];
            for (var j = 0; j < featureCount; j++) row[j] = (rows[i][j] - means[j]) / deviations[j];
            row[featureCount] = 1;
            z[i] = row;
        }

        var size = featureCount + 1;
        var weights = new Double[size];
        var lambda = options.L2Regularization;
        var maxIterations = options.MaximumIterations > 0 ? options.MaximumIterations : 100;
        var checkInterval = Math.Max(1, maxIterations / 10);
        var bestLoss = Double.MaxValue;
        var stale = 0;
        for (var iteration = 0; iteration < maxIterations; iteration++)
        {
            options.CancellationToken.ThrowIfCancellationRequested();

            var gradient = new Double[size];
            var hessian = new Double[size][];
            for (var i = 0; i < size; i++) hessian[i] = new Double[size];

            for (var i = 0; i < count; i++)
            {
                var probability = LogisticRegressionModel.Sigmoid(LinearAlgebra.Dot(z[i], weights));
                probability = Math.Min(1 - 1e-12, Math.Max(1e-12, probability));
                var diff = probability - y[i];
                var weight = probability * (1 - probability);
                var sampleWeight = sampleWeights != null ? sampleWeights[i] : 1;
                for (var j = 0; j < size; j++)
                {
                    gradient[j] += sampleWeight * diff * z[i][j];
                    for (var k = 0; k < size; k++) hessian[j][k] += sampleWeight * weight * z[i][j] * z[i][k];
                }
            }

            // 不惩罚偏置项
            for (var j = 0; j < featureCount; j++)
            {
                gradient[j] += lambda * weights[j];
                hessian[j][j] += lambda;
            }
            hessian[featureCount][featureCount] += 1e-9;

            var step = LinearAlgebra.Solve(hessian, gradient);
            var maxStep = 0D;
            for (var j = 0; j < size; j++)
            {
                weights[j] -= step[j];
                var abs = Math.Abs(step[j]);
                if (abs > maxStep) maxStep = abs;
            }

            if ((iteration + 1) % checkInterval == 0 || iteration == maxIterations - 1)
            {
                var loss = ComputeLogLoss(z, y, weights);
                options.Progress?.Report(new MlTrainingProgress
                {
                    Stage = "train",
                    Iteration = iteration + 1,
                    TotalIterations = maxIterations,
                    Metrics = new Dictionary<String, Double> { ["LogLoss"] = loss },
                });

                if (options.EarlyStoppingRounds > 0 && validationRows is { Length: > 0 })
                {
                    var validationLoss = ComputeValidationLogLoss(validationRows, validationY, means, deviations, weights, size);
                    if (validationLoss < bestLoss - 1e-9)
                    {
                        bestLoss = validationLoss;
                        stale = 0;
                    }
                    else if (++stale >= options.EarlyStoppingRounds)
                    {
                        break;
                    }
                }
            }

            if (maxStep < 1e-8) break;
        }

        var coefficients = new Double[featureCount];
        Array.Copy(weights, coefficients, featureCount);

        return new LogisticRegressionModel
        {
            Weights = coefficients,
            Means = means,
            Deviations = deviations,
            Intercept = weights[featureCount],
        };
    }

    private static Double ComputeLogLoss(Double[][] z, Double[] y, Double[] weights)
    {
        var loss = 0D;
        for (var i = 0; i < z.Length; i++)
        {
            var probability = LogisticRegressionModel.Sigmoid(LinearAlgebra.Dot(z[i], weights));
            probability = Math.Min(1 - 1e-12, Math.Max(1e-12, probability));
            loss += -(y[i] * Math.Log(probability) + (1 - y[i]) * Math.Log(1 - probability));
        }

        return z.Length > 0 ? loss / z.Length : 0;
    }

    private static Double ComputeValidationLogLoss(Double[][] rows, Double[] y, Double[] means, Double[] deviations, Double[] weights, Int32 size)
    {
        var loss = 0D;
        for (var i = 0; i < rows.Length; i++)
        {
            var dot = weights[size - 1];
            for (var j = 0; j < rows[i].Length; j++) dot += weights[j] * (rows[i][j] - means[j]) / deviations[j];

            var probability = LogisticRegressionModel.Sigmoid(dot);
            probability = Math.Min(1 - 1e-12, Math.Max(1e-12, probability));
            loss += -(y[i] * Math.Log(probability) + (1 - y[i]) * Math.Log(1 - probability));
        }

        return rows.Length > 0 ? loss / rows.Length : 0;
    }

    private static void ValidateLabels(Double[] labels)
    {
        for (var i = 0; i < labels.Length; i++)
        {
            if (Math.Abs(labels[i]) > 1e-6 && Math.Abs(labels[i] - 1) > 1e-6)
                throw new ArgumentException($"二分类标签必须为 0 或 1，第 {i + 1} 行为 {labels[i]}", nameof(labels));
        }
    }

    private static String[] GetFeatureNames(MlFrame frame, String labelColumn, String weightColumn = null)
    {
        var names = new List<String>();
        foreach (var name in frame.ColumnNames)
        {
            if (name != labelColumn && name != weightColumn) names.Add(name);
        }

        return names.ToArray();
    }

    private static String[] BuildLabelNames(MlTrainerOptions options)
    {
        if (options.LabelNames is { Length: 2 }) return options.LabelNames;

        return ["C0", "C1"];
    }

    private static Double[][] BuildMatrix(MlFrame frame, String[] featureNames, Int32[] rows)
    {
        var matrix = new Double[rows.Length][];
        var columns = new Double[featureNames.Length][];
        for (var j = 0; j < featureNames.Length; j++) columns[j] = frame.GetColumn(featureNames[j]);

        for (var i = 0; i < rows.Length; i++)
        {
            var values = new Double[featureNames.Length];
            for (var j = 0; j < values.Length; j++) values[j] = columns[j][rows[i]];
            matrix[i] = values;
        }

        return matrix;
    }

    private static Double[] BuildVector(Double[] source, Int32[] rows)
    {
        var values = new Double[rows.Length];
        for (var i = 0; i < rows.Length; i++) values[i] = source[rows[i]];

        return values;
    }
}
