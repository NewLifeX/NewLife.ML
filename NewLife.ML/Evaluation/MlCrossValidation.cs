namespace NewLife.ML;

/// <summary>K 折交叉验证</summary>
/// <remarks>
/// 单次训练/验证切分的结果可能只是运气，交叉验证把数据轮流切成 K 折，
/// 每一折都做一次"训练集训练、验证集评估"，用指标均值与标准差判断模型是否稳定。
/// 训练器必须同时实现 <see cref="IMlPredictor"/>，否则无法在验证集上评估。
/// </remarks>
/// <example>
/// <code>
/// var result = MlCrossValidation.Run(() => new LightGbmTrainer(), frame, "Churn", options, folds: 5);
/// Console.WriteLine($"AUC 均值 {result.Mean["AUC"]:F3}，标准差 {result.StandardDeviation["AUC"]:F3}");
/// </code>
/// </example>
public static class MlCrossValidation
{
    /// <summary>执行 K 折交叉验证</summary>
    /// <param name="trainerFactory">训练器工厂，每折创建一个新实例</param>
    /// <param name="frame">样本容器，含特征列与标签列</param>
    /// <param name="labelColumn">标签列名</param>
    /// <param name="options">训练参数，内部会复制并关闭二次切分</param>
    /// <param name="folds">折数，至少 2，默认 5</param>
    /// <param name="seed">洗牌种子</param>
    /// <returns>交叉验证结果</returns>
    public static CrossValidationResult Run(Func<IMlTrainer> trainerFactory, MlFrame frame, String labelColumn, MlTrainerOptions options = null, Int32 folds = 5, Int32 seed = 42)
    {
        if (trainerFactory == null) throw new ArgumentNullException(nameof(trainerFactory));
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (labelColumn == null) throw new ArgumentNullException(nameof(labelColumn));
        if (!frame.TryGetColumn(labelColumn, out var labels)) throw new KeyNotFoundException($"不存在标签列[{labelColumn}]");

        options ??= new MlTrainerOptions();
        if (options.Task == MlTask.MultiLabel || options.Task == MlTask.Ranking)
            throw new NotSupportedException($"任务 {options.Task} 暂不支持交叉验证，请使用各自的评估入口");
        if (options.Task == MlTask.Clustering || options.Task == MlTask.AnomalyDetection || options.Task == MlTask.Forecasting || options.Task == MlTask.SurvivalAnalysis)
            throw new NotSupportedException($"任务 {options.Task} 暂不支持交叉验证");

        var splitOptions = options.Clone();
        splitOptions.Seed = seed;
        var foldRows = MlSplitter.Fold(frame, labelColumn, folds, splitOptions);
        var result = new CrossValidationResult { Folds = folds };
        var allRows = new Int32[frame.RowCount];
        for (var i = 0; i < allRows.Length; i++) allRows[i] = i;

        for (var f = 0; f < folds; f++)
        {
            var validationRows = foldRows[f];
            var validationSet = new HashSet<Int32>(validationRows);
            var trainRows = new List<Int32>(frame.RowCount - validationRows.Length);
            for (var i = 0; i < allRows.Length; i++)
            {
                if (!validationSet.Contains(i)) trainRows.Add(i);
            }

            var trainFrame = frame.Subset(trainRows);
            var validationFrame = frame.Subset(validationRows);

            var trainer = trainerFactory() ?? throw new InvalidOperationException("训练器工厂返回 null");
            if (trainer is not IMlPredictor predictor) throw new InvalidOperationException("交叉验证要求训练器同时实现 IMlPredictor，以便在验证集上评估");

            var foldOptions = options.Clone();
            foldOptions.ValidationRatio = 0;
            trainer.Train(trainFrame, labelColumn, foldOptions);

            var predictions = predictor.PredictBatch(validationFrame);
            var metrics = Evaluate(predictions, labels, validationRows, options.Task);
            result.FoldMetrics.Add(metrics);
        }

        Summarize(result);

        return result;
    }

    /// <summary>按任务计算验证集指标</summary>
    private static IDictionary<String, Double> Evaluate(IList<MlPrediction> predictions, Double[] labels, Int32[] rows, MlTask task)
    {
        var count = rows.Length;
        if (predictions.Count != count) throw new InvalidOperationException($"预测结果数 {predictions.Count} 与验证集样本数 {count} 不一致");

        if (task == MlTask.BinaryClassification)
        {
            var expected = new Int32[count];
            var predicted = new Int32[count];
            var scores = new Double[count];
            for (var i = 0; i < count; i++)
            {
                expected[i] = labels[rows[i]] > 0.5 ? 1 : 0;
                predicted[i] = predictions[i].Label;
                scores[i] = predictions[i].GetScore(1);
            }

            var metrics = ClassificationMetrics.Compute(expected, predicted, 2);

            return new Dictionary<String, Double>
            {
                ["Accuracy"] = metrics.Accuracy,
                ["F1"] = metrics.F1,
                ["AUC"] = ClassificationMetrics.ComputeAUC(expected, scores),
            };
        }

        if (task == MlTask.MulticlassClassification)
        {
            var expected = new Int32[count];
            var predicted = new Int32[count];
            for (var i = 0; i < count; i++)
            {
                expected[i] = (Int32)labels[rows[i]];
                predicted[i] = predictions[i].Label;
            }

            var metrics = ClassificationMetrics.Compute(expected, predicted);

            return new Dictionary<String, Double>
            {
                ["Accuracy"] = metrics.Accuracy,
                ["F1"] = metrics.F1,
            };
        }

        if (task == MlTask.Regression)
        {
            var expected = new Double[count];
            var predicted = new Double[count];
            for (var i = 0; i < count; i++)
            {
                expected[i] = labels[rows[i]];
                predicted[i] = predictions[i].Value;
            }

            var metrics = RegressionMetrics.Compute(expected, predicted);

            return new Dictionary<String, Double>
            {
                ["MAE"] = metrics.MAE,
                ["RMSE"] = metrics.RMSE,
                ["R2"] = metrics.R2,
            };
        }

        throw new NotSupportedException($"任务 {task} 暂不支持交叉验证评估");
    }

    /// <summary>汇总均值与标准差</summary>
    private static void Summarize(CrossValidationResult result)
    {
        if (result.FoldMetrics.Count == 0) return;

        foreach (var pair in result.FoldMetrics[0])
        {
            var sum = 0D;
            for (var f = 0; f < result.FoldMetrics.Count; f++) sum += result.FoldMetrics[f][pair.Key];
            var mean = sum / result.FoldMetrics.Count;
            result.Mean[pair.Key] = mean;

            if (result.FoldMetrics.Count > 1)
            {
                var sumSquares = 0D;
                for (var f = 0; f < result.FoldMetrics.Count; f++)
                {
                    var diff = result.FoldMetrics[f][pair.Key] - mean;
                    sumSquares += diff * diff;
                }
                result.StandardDeviation[pair.Key] = Math.Sqrt(sumSquares / (result.FoldMetrics.Count - 1));
            }
            else
            {
                result.StandardDeviation[pair.Key] = 0;
            }
        }
    }
}
