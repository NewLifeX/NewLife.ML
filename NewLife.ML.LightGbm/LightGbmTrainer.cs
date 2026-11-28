using System.Collections.Generic;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers.LightGbm;

namespace NewLife.ML.LightGbm;

/// <summary>基于 LightGBM 的训练器</summary>
/// <remarks>
/// 一次训练同时产出模型与元信息，训练完成后可直接用当前实例预测，也可取出 <see cref="Model"/> 持久化。
/// 公共 API 不出现任何 Microsoft.ML 类型，便于后续替换底层算法而不影响调用方。
/// </remarks>
/// <example>
/// <code>
/// var trainer = new LightGbmTrainer();
/// var info = trainer.Train(frame, "Churn", new MlTrainerOptions { Task = MlTask.BinaryClassification });
/// var prediction = trainer.Predict(sample);
/// trainer.Model.Save("churn.model");
/// </code>
/// </example>
public class LightGbmTrainer : IMlTrainer, IMlPredictor
{
    /// <summary>训练得到的模型，训练前为 null</summary>
    public MlModel Model { get; private set; }

    /// <summary>最近一次训练的模型元信息</summary>
    public MlModelInfo Info { get; private set; }

    /// <summary>使用样本训练模型</summary>
    /// <param name="frame">样本容器，含特征列与标签列</param>
    /// <param name="labelColumn">标签列名，该列不参与特征</param>
    /// <param name="options">训练参数</param>
    /// <returns>模型元信息，含特征名、标签名与验证指标</returns>
    public MlModelInfo Train(MlFrame frame, String labelColumn, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (labelColumn == null) throw new ArgumentNullException(nameof(labelColumn));
        if (frame.RowCount < 2) throw new InvalidOperationException("训练样本至少需要 2 行");

        options ??= new MlTrainerOptions();
        var labels = frame.GetColumn(labelColumn);

        var names = new List<String>();
        foreach (var name in frame.ColumnNames)
        {
            if (name != labelColumn && name != options.WeightColumn) names.Add(name);
        }
        if (names.Count == 0) throw new InvalidOperationException("至少需要一个特征列");

        var featureNames = names.ToArray();
        var task = options.Task;
        var classCount = 2;
        if (task == MlTask.BinaryClassification)
        {
            ValidateBinary(labels);
        }
        else if (task == MlTask.MulticlassClassification)
        {
            classCount = ResolveClassCount(labels, options);
            ValidateMulticlass(labels, classCount);
        }

        var weights = MlSampleWeights.Compute(frame, labelColumn, options);
        var weightName = weights != null ? "Weight" : null;

        MlSplitter.TrainValidation(frame, labelColumn, options.ValidationRatio, options, out var trainRows, out var evalRows);

        options.CancellationToken.ThrowIfCancellationRequested();
        options.Progress?.Report(new MlTrainingProgress { Stage = "train", TotalIterations = options.MaximumIterations });

        var ml = new MLContext(options.Seed);
        var trainView = FrameDataView.Create(frame, featureNames, labels, task, classCount, trainRows, weights);
        var evalView = FrameDataView.Create(frame, featureNames, labels, task, classCount, evalRows, weights);
        var hasValidation = evalRows.Length > 0 && evalRows.Length < frame.RowCount;

        ITransformer transformer;
        IDictionary<String, Double> metrics;
        Double[] expectedValues = null;
        Double[] predictedValues = null;
        if (task == MlTask.BinaryClassification)
        {
            var trainer = ml.BinaryClassification.Trainers.LightGbm(CreateBinaryOptions(options, weightName));
            transformer = hasValidation ? trainer.Fit(trainView, evalView) : trainer.Fit(trainView);
            metrics = EvaluateBinary(transformer, evalView, labels, evalRows);
        }
        else if (task == MlTask.MulticlassClassification)
        {
            var trainer = ml.MulticlassClassification.Trainers.LightGbm(CreateMulticlassOptions(options, weightName));
            transformer = hasValidation ? trainer.Fit(trainView, evalView) : trainer.Fit(trainView);
            metrics = EvaluateMulticlass(transformer, evalView, labels, evalRows, classCount);
        }
        else
        {
            var trainer = ml.Regression.Trainers.LightGbm(CreateRegressionOptions(options, weightName));
            transformer = hasValidation ? trainer.Fit(trainView, evalView) : trainer.Fit(trainView);
            metrics = EvaluateRegression(transformer, evalView, labels, evalRows, out expectedValues, out predictedValues);
        }

        var treesPerIteration = task == MlTask.MulticlassClassification ? Math.Max(1, classCount) : 1;
        var bestIteration = ResolveBestIteration(transformer, treesPerIteration);
        if (bestIteration > 0) metrics["BestIteration"] = bestIteration;

        options.Progress?.Report(new MlTrainingProgress { Stage = "evaluate", TotalIterations = options.MaximumIterations, Metrics = metrics });

        var info = new MlModelInfo
        {
            Name = !options.ModelName.IsNullOrEmpty() ? options.ModelName : labelColumn,
            Task = task,
            Version = !options.ModelVersion.IsNullOrEmpty() ? options.ModelVersion : "1.0",
            FeatureNames = featureNames,
            LabelNames = BuildLabelNames(options, task, classCount),
            CreatedAt = DateTime.Now,
            Metrics = metrics,
            TrainingRows = frame.RowCount,
        };

        if (options.ComputeFingerprint)
        {
            var fingerprint = MlTrainingFingerprint.Compute(frame, featureNames, labelColumn, options);
            info.Fingerprint = fingerprint.ToJsonText();
        }
        if (options.CompareBaseline) MlBaselineComparison.Attach(info, frame, labelColumn, trainRows, evalRows, task);
        if (task == MlTask.Regression && expectedValues != null) MlIntervalCalibration.Attach(info, expectedValues, predictedValues);

        Info = info;
        Model = LightGbmModel.Create(transformer, trainView.Schema, info);

        return info;
    }

    /// <summary>预测单条样本，取样本容器第一行</summary>
    /// <param name="frame">含一行样本的特征容器</param>
    /// <returns>预测结果</returns>
    public MlPrediction Predict(MlFrame frame) => GetPredictor().Predict(frame);

    /// <summary>批量预测，逐行输出结果，顺序与输入一致</summary>
    /// <param name="frame">特征容器</param>
    /// <returns>预测结果列表</returns>
    public IList<MlPrediction> PredictBatch(MlFrame frame) => GetPredictor().PredictBatch(frame);

    private LightGbmPredictor GetPredictor()
    {
        var model = Model as LightGbmModel ?? throw new InvalidOperationException("尚未训练模型，请先调用 Train");

        return new LightGbmPredictor(model);
    }

    #region 训练参数
    private static LightGbmBinaryTrainer.Options CreateBinaryOptions(MlTrainerOptions options, String weightColumn) => new()
    {
        LabelColumnName = "Label",
        FeatureColumnName = "Features",
        ExampleWeightColumnName = weightColumn,
        NumberOfIterations = options.MaximumIterations,
        LearningRate = options.LearningRate,
        NumberOfLeaves = options.NumberOfLeaves,
        MinimumExampleCountPerLeaf = options.MinimumExampleCountPerLeaf,
        EarlyStoppingRound = options.EarlyStoppingRounds,
        Seed = options.Seed,
        Silent = true,
    };

    private static LightGbmMulticlassTrainer.Options CreateMulticlassOptions(MlTrainerOptions options, String weightColumn) => new()
    {
        LabelColumnName = "Label",
        FeatureColumnName = "Features",
        ExampleWeightColumnName = weightColumn,
        NumberOfIterations = options.MaximumIterations,
        LearningRate = options.LearningRate,
        NumberOfLeaves = options.NumberOfLeaves,
        MinimumExampleCountPerLeaf = options.MinimumExampleCountPerLeaf,
        EarlyStoppingRound = options.EarlyStoppingRounds,
        Seed = options.Seed,
        Silent = true,
    };

    private static LightGbmRegressionTrainer.Options CreateRegressionOptions(MlTrainerOptions options, String weightColumn) => new()
    {
        LabelColumnName = "Label",
        FeatureColumnName = "Features",
        ExampleWeightColumnName = weightColumn,
        NumberOfIterations = options.MaximumIterations,
        LearningRate = options.LearningRate,
        NumberOfLeaves = options.NumberOfLeaves,
        MinimumExampleCountPerLeaf = options.MinimumExampleCountPerLeaf,
        EarlyStoppingRound = options.EarlyStoppingRounds,
        Seed = options.Seed,
        Silent = true,
    };
    #endregion

    #region 标签校验
    private static void ValidateBinary(Double[] labels)
    {
        for (var i = 0; i < labels.Length; i++)
        {
            if (Math.Abs(labels[i]) > 1e-6 && Math.Abs(labels[i] - 1) > 1e-6)
                throw new ArgumentException($"二分类标签必须为 0 或 1，第 {i + 1} 行为 {labels[i]}", nameof(labels));
        }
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

    private static void ValidateMulticlass(Double[] labels, Int32 classCount)
    {
        for (var i = 0; i < labels.Length; i++)
        {
            var value = (Int32)labels[i];
            if (Math.Abs(labels[i] - value) > 1e-6)
                throw new ArgumentException($"多分类标签必须为整数，第 {i + 1} 行为 {labels[i]}", nameof(labels));
            if (value < 0 || value >= classCount)
                throw new ArgumentException($"多分类标签 {value} 超出类别数 {classCount}", nameof(labels));
        }
    }

    private static String[] BuildLabelNames(MlTrainerOptions options, MlTask task, Int32 classCount)
    {
        if (options.LabelNames is { Length: > 0 }) return options.LabelNames;
        if (task == MlTask.Regression) return [];

        var names = new String[classCount];
        for (var i = 0; i < classCount; i++) names[i] = $"C{i}";

        return names;
    }
    #endregion

    #region 指标评估
    private static Int32 ResolveBestIteration(ITransformer transformer, Int32 treesPerIteration)
    {
        try
        {
            const System.Reflection.BindingFlags flags = System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance;
            var model = transformer?.GetType().GetProperty("Model", flags)?.GetValue(transformer);

            // 二分类模型外面包了一层概率校准器，真正的树模型在 SubModel；
            // 显式接口实现会让同名属性出现多个，优先取强类型的那一个
            if (model != null)
            {
                foreach (var property in model.GetType().GetProperties(flags))
                {
                    if (property.Name != "SubModel" || property.PropertyType == typeof(Object)) continue;

                    model = property.GetValue(model);
                    break;
                }
            }

            var ensemble = model?.GetType().GetProperty("TrainedTreeEnsemble", flags)?.GetValue(model);
            var trees = ensemble?.GetType().GetProperty("Trees", flags)?.GetValue(ensemble) as System.Collections.ICollection;
            if (trees == null) return 0;

            return treesPerIteration > 0 ? trees.Count / treesPerIteration : trees.Count;
        }
        catch
        {
            // 不同 ML.NET 版本的模型参数结构可能变化，取不到时不影响训练
            return 0;
        }
    }

    private static IDictionary<String, Double> EvaluateBinary(ITransformer model, IDataView view, Double[] labels, Int32[] rows)
    {
        var scored = model.Transform(view);
        var scores = DataViewHelper.ReadColumn<Single>(scored, "Score");
        var predictedLabels = DataViewHelper.ReadColumn<Boolean>(scored, "PredictedLabel");
        var count = scores.Length;
        var expected = new Int32[count];
        var predicted = new Int32[count];
        var positiveScores = new Double[count];
        for (var i = 0; i < count; i++)
        {
            var row = rows[i];
            expected[i] = labels[row] > 0.5 ? 1 : 0;
            predicted[i] = predictedLabels[i] ? 1 : 0;
            positiveScores[i] = scores[i];
        }

        var metrics = ClassificationMetrics.Compute(expected, predicted, 2);
        metrics.AUC = ClassificationMetrics.ComputeAUC(expected, positiveScores);

        return new Dictionary<String, Double>
        {
            ["Accuracy"] = metrics.Accuracy,
            ["Precision"] = metrics.Precision,
            ["Recall"] = metrics.Recall,
            ["F1"] = metrics.F1,
            ["AUC"] = metrics.AUC,
        };
    }

    private static IDictionary<String, Double> EvaluateMulticlass(ITransformer model, IDataView view, Double[] labels, Int32[] rows, Int32 classCount)
    {
        var scored = model.Transform(view);
        var scores = DataViewHelper.ReadVector(scored, "Score");
        _ = scores;

        var keys = DataViewHelper.ReadColumn<UInt32>(scored, "PredictedLabel");
        var count = keys.Length;
        var expected = new Int32[count];
        var predicted = new Int32[count];
        for (var i = 0; i < count; i++)
        {
            expected[i] = (Int32)labels[rows[i]];
            predicted[i] = (Int32)keys[i] - 1;
        }

        var metrics = ClassificationMetrics.Compute(expected, predicted, classCount);

        return new Dictionary<String, Double>
        {
            ["Accuracy"] = metrics.Accuracy,
            ["Precision"] = metrics.Precision,
            ["Recall"] = metrics.Recall,
            ["F1"] = metrics.F1,
        };
    }

    private static IDictionary<String, Double> EvaluateRegression(ITransformer model, IDataView view, Double[] labels, Int32[] rows, out Double[] expectedValues, out Double[] predictedValues)
    {
        var scored = model.Transform(view);
        var scores = DataViewHelper.ReadColumn<Single>(scored, "Score");
        var count = scores.Length;
        var expected = new Double[count];
        var predicted = new Double[count];
        for (var i = 0; i < count; i++)
        {
            expected[i] = labels[rows[i]];
            predicted[i] = scores[i];
        }

        var metrics = RegressionMetrics.Compute(expected, predicted);
        expectedValues = expected;
        predictedValues = predicted;

        return new Dictionary<String, Double>
        {
            ["MAE"] = metrics.MAE,
            ["MSE"] = metrics.MSE,
            ["RMSE"] = metrics.RMSE,
            ["R2"] = metrics.R2,
        };
    }
    #endregion

}
