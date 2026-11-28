namespace NewLife.ML.Algorithms;

/// <summary>线性回归训练器与预测器</summary>
/// <remarks>
/// 用最小二乘拟合线性关系，并加入 L2 正则化（岭回归）保证数值稳定。
/// 训练前对特征做标准化，训练后换算回原始量纲，预测时无需再标准化。
/// 线性模型速度快、可解释，是风控评分与所有复杂模型的可解释基线。
/// </remarks>
/// <example>
/// <code>
/// var trainer = new LinearRegressionTrainer();
/// var info = trainer.Train(frame, "Y", new MlTrainerOptions { Task = MlTask.Regression });
/// var prediction = trainer.Predict(sample);
/// trainer.Model.Save("linear.model");
/// </code>
/// </example>
public class LinearRegressionTrainer : IMlTrainer, IMlPredictor
{
    /// <summary>训练得到的模型，训练前为 null</summary>
    public MlModel Model { get; private set; }

    /// <summary>最近一次训练的模型元信息</summary>
    public MlModelInfo Info { get; private set; }

    /// <summary>使用样本训练线性回归模型</summary>
    /// <param name="frame">样本容器，含特征列与标签列</param>
    /// <param name="labelColumn">标签列名，该列不参与特征</param>
    /// <param name="options">训练参数，任务必须为回归</param>
    /// <returns>模型元信息，含特征名与验证指标</returns>
    public MlModelInfo Train(MlFrame frame, String labelColumn, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (labelColumn == null) throw new ArgumentNullException(nameof(labelColumn));
        if (frame.RowCount < 2) throw new InvalidOperationException("训练样本至少需要 2 行");

        options ??= new MlTrainerOptions();
        if (options.Task != MlTask.Regression) throw new ArgumentException($"线性回归只支持回归任务，当前任务为 {options.Task}", nameof(options));
        if (options.L2Regularization < 0) throw new ArgumentOutOfRangeException(nameof(options), "L2 正则化系数不能为负数");

        var labels = frame.GetColumn(labelColumn);
        var featureNames = GetFeatureNames(frame, labelColumn, options.WeightColumn);
        if (featureNames.Length == 0) throw new InvalidOperationException("至少需要一个特征列");

        MlSplitter.TrainValidation(frame, labelColumn, options.ValidationRatio, options, out var trainRows, out var validationRows);
        options.CancellationToken.ThrowIfCancellationRequested();

        var weights = MlSampleWeights.Compute(frame, labelColumn, options);
        var trainX = BuildMatrix(frame, featureNames, trainRows);
        var trainY = BuildVector(labels, trainRows);
        var trainWeights = weights != null ? BuildVector(weights, trainRows) : null;
        options.Progress?.Report(new MlTrainingProgress { Stage = "train", TotalIterations = 1 });
        var (coefficients, intercept) = Fit(trainX, trainY, options.L2Regularization, trainWeights);

        var model = new LinearRegressionModel { Coefficients = coefficients, Intercept = intercept };
        var validationX = BuildMatrix(frame, featureNames, validationRows);
        var validationY = BuildVector(labels, validationRows);
        var predicted = new Double[validationRows.Length];
        for (var i = 0; i < predicted.Length; i++) predicted[i] = model.Predict(validationX[i]);
        var metrics = RegressionMetrics.Compute(validationY, predicted);

        var info = new MlModelInfo
        {
            Name = !options.ModelName.IsNullOrEmpty() ? options.ModelName : labelColumn,
            Task = MlTask.Regression,
            Version = !options.ModelVersion.IsNullOrEmpty() ? options.ModelVersion : "1.0",
            FeatureNames = featureNames,
            LabelNames = [],
            CreatedAt = DateTime.Now,
            Metrics = new Dictionary<String, Double>
            {
                ["MAE"] = metrics.MAE,
                ["MSE"] = metrics.MSE,
                ["RMSE"] = metrics.RMSE,
                ["R2"] = metrics.R2,
            },
            TrainingRows = frame.RowCount,
        };

        if (options.ComputeFingerprint)
        {
            var fingerprint = MlTrainingFingerprint.Compute(frame, featureNames, labelColumn, options);
            info.Fingerprint = fingerprint.ToJsonText();
        }
        if (options.CompareBaseline) MlBaselineComparison.Attach(info, frame, labelColumn, trainRows, validationRows, MlTask.Regression);
        MlIntervalCalibration.Attach(info, validationY, predicted);
        options.Progress?.Report(new MlTrainingProgress { Stage = "evaluate", TotalIterations = 1, Metrics = info.Metrics });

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
        var model = Model as LinearRegressionModel ?? throw new InvalidOperationException("尚未训练模型，请先调用 Train");

        return new LinearRegressionPredictor(model).PredictBatch(frame);
    }

    /// <summary>拟合岭回归，返回原始量纲的系数与截距</summary>
    private static (Double[] Coefficients, Double Intercept) Fit(Double[][] rows, Double[] y, Double lambda, Double[] weights = null)
    {
        var count = rows.Length;
        var featureCount = count > 0 ? rows[0].Length : 0;
        LinearAlgebra.Standardize(rows, featureCount, out var means, out var deviations);

        // 标准化特征，并在末尾追加偏置列 1
        var z = new Double[count][];
        for (var i = 0; i < count; i++)
        {
            var row = new Double[featureCount + 1];
            for (var j = 0; j < featureCount; j++) row[j] = (rows[i][j] - means[j]) / deviations[j];
            row[featureCount] = 1;
            z[i] = row;
        }

        var size = featureCount + 1;
        var a = new Double[size][];
        var b = new Double[size];
        for (var i = 0; i < size; i++) a[i] = new Double[size];

        for (var i = 0; i < count; i++)
        {
            var weight = weights != null ? weights[i] : 1;
            for (var j = 0; j < size; j++)
            {
                b[j] += weight * z[i][j] * y[i];
                for (var k = 0; k < size; k++) a[j][k] += weight * z[i][j] * z[i][k];
            }
        }

        // 不惩罚偏置项，其余特征加 L2 正则
        for (var j = 0; j < featureCount; j++) a[j][j] += lambda;

        var solution = LinearAlgebra.Solve(a, b);

        // 换算回原始量纲：pred = intercept + Σ coef_j * x_j
        var coefficients = new Double[featureCount];
        var intercept = solution[featureCount];
        for (var j = 0; j < featureCount; j++)
        {
            coefficients[j] = solution[j] / deviations[j];
            intercept -= coefficients[j] * means[j];
        }

        return (coefficients, intercept);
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
