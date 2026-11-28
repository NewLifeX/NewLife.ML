namespace NewLife.ML;

/// <summary>模型解释器</summary>
/// <remarks>
/// 只依赖 <see cref="IMlPredictor"/>，因此对 LightGBM、线性模型与 ONNX 模型通用：
/// <list type="bullet">
/// <item>置换重要性：打乱某列后指标下降多少，回答"哪些因素影响最大"。</item>
/// <item>部分依赖：固定某列的取值，观察平均预测如何变化，回答"这个因素高了会怎样"。</item>
/// <item>单样本贡献：遮挡某个特征后预测变化多少，回答"这一条为什么被判成这样"。</item>
/// </list>
/// 置换与遮挡都会引入随机性，通过多次重复取均值降低方差；固定种子可复现。
/// </remarks>
/// <example>
/// <code>
/// var importance = MlExplainer.PermutationImportance(predictor, frame, "Churn", MlTask.BinaryClassification);
/// var curve = MlExplainer.PartialDependence(predictor, frame, "Age", MlTask.BinaryClassification);
/// var contributions = MlExplainer.ExplainSample(predictor, frame, sample, MlTask.BinaryClassification, "Churn");
/// </code>
/// </example>
public static class MlExplainer
{
    /// <summary>计算置换特征重要性，按重要性从大到小排列</summary>
    /// <param name="predictor">预测器，需与训练时的特征顺序一致</param>
    /// <param name="frame">带标签列的样本，用于计算指标</param>
    /// <param name="labelColumn">标签列名，该列不参与特征</param>
    /// <param name="task">任务类型，支持二分类、多分类与回归</param>
    /// <param name="repeats">每个特征的重复打乱次数，至少 1</param>
    /// <param name="seed">随机种子</param>
    /// <returns>特征重要性列表，按重要性降序</returns>
    public static IList<FeatureImportance> PermutationImportance(IMlPredictor predictor, MlFrame frame, String labelColumn, MlTask task, Int32 repeats = 3, Int32 seed = 42)
    {
        if (predictor == null) throw new ArgumentNullException(nameof(predictor));
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (labelColumn == null) throw new ArgumentNullException(nameof(labelColumn));
        if (repeats < 1) throw new ArgumentOutOfRangeException(nameof(repeats), "重复次数至少为 1");
        if (!frame.TryGetColumn(labelColumn, out var labels)) throw new KeyNotFoundException($"不存在标签列[{labelColumn}]");
        EnsureSupportedTask(task);

        var featureNames = GetFeatureNames(frame, labelColumn);
        if (featureNames.Length == 0) throw new InvalidOperationException("至少需要一个特征列");

        var baseline = Score(predictor, frame, task, labels);

        var result = new List<FeatureImportance>(featureNames.Length);
        for (var f = 0; f < featureNames.Length; f++)
        {
            var name = featureNames[f];
            var scores = new Double[repeats];
            var rand = new Random(seed + f * 1009);
            for (var r = 0; r < repeats; r++)
            {
                var clone = frame.Clone();
                Shuffle(clone.GetColumn(name), rand);
                scores[r] = Score(predictor, clone, task, labels);
            }

            var mean = 0D;
            for (var r = 0; r < scores.Length; r++) mean += scores[r];
            mean /= scores.Length;

            var sumSquares = 0D;
            for (var r = 0; r < scores.Length; r++)
            {
                var diff = scores[r] - mean;
                sumSquares += diff * diff;
            }

            result.Add(new FeatureImportance
            {
                FeatureName = name,
                Importance = baseline - mean,
                Baseline = baseline,
                StandardDeviation = scores.Length > 1 ? Math.Sqrt(sumSquares / (scores.Length - 1)) : 0,
            });
        }

        result.Sort((a, b) => b.Importance.CompareTo(a.Importance));

        return result;
    }

    /// <summary>计算部分依赖曲线</summary>
    /// <param name="predictor">预测器</param>
    /// <param name="frame">样本容器，用于取特征取值范围</param>
    /// <param name="featureName">特征列名</param>
    /// <param name="task">任务类型，支持二分类、多分类与回归</param>
    /// <param name="gridPoints">网格点数，至少 2</param>
    /// <param name="classIndex">多分类的类别序号，其他任务忽略</param>
    /// <returns>按特征取值升序排列的曲线点</returns>
    public static IList<PartialDependencePoint> PartialDependence(IMlPredictor predictor, MlFrame frame, String featureName, MlTask task, Int32 gridPoints = 10, Int32 classIndex = -1)
    {
        if (predictor == null) throw new ArgumentNullException(nameof(predictor));
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (featureName == null) throw new ArgumentNullException(nameof(featureName));
        if (gridPoints < 2) throw new ArgumentOutOfRangeException(nameof(gridPoints), "网格点数至少为 2");
        if (!frame.TryGetColumn(featureName, out var values)) throw new KeyNotFoundException($"不存在特征列[{featureName}]");
        EnsureSupportedTask(task);

        var min = values[0];
        var max = values[0];
        for (var i = 1; i < values.Length; i++)
        {
            if (values[i] < min) min = values[i];
            if (values[i] > max) max = values[i];
        }

        var points = new List<PartialDependencePoint>(gridPoints);
        var step = (max - min) / (gridPoints - 1);
        for (var g = 0; g < gridPoints; g++)
        {
            var value = min + step * g;
            var clone = frame.Clone();
            var column = clone.GetColumn(featureName);
            for (var i = 0; i < column.Length; i++) column[i] = value;

            var predictions = predictor.PredictBatch(clone);
            var sum = 0D;
            for (var i = 0; i < predictions.Count; i++) sum += Output(predictions[i], task, classIndex);

            points.Add(new PartialDependencePoint { Value = value, Prediction = sum / predictions.Count });
        }

        return points;
    }

    /// <summary>计算单条样本的特征贡献（遮挡法近似）</summary>
    /// <param name="predictor">预测器</param>
    /// <param name="baseline">基线样本，用于提供特征的随机替换值</param>
    /// <param name="sample">待解释样本，取第一行</param>
    /// <param name="task">任务类型，支持二分类、多分类与回归</param>
    /// <param name="labelColumn">基线中的标签列名，可为空；指定后该列不参与特征</param>
    /// <param name="samples">每个特征的遮挡次数，至少 1</param>
    /// <param name="seed">随机种子</param>
    /// <param name="classIndex">多分类的类别序号，其他任务忽略</param>
    /// <returns>特征贡献列表，顺序与特征列一致</returns>
    public static IList<FeatureContribution> ExplainSample(IMlPredictor predictor, MlFrame baseline, MlFrame sample, MlTask task, String labelColumn = null, Int32 samples = 50, Int32 seed = 42, Int32 classIndex = -1)
    {
        if (predictor == null) throw new ArgumentNullException(nameof(predictor));
        if (baseline == null) throw new ArgumentNullException(nameof(baseline));
        if (sample == null) throw new ArgumentNullException(nameof(sample));
        if (sample.RowCount == 0) throw new ArgumentException("样本不能为空", nameof(sample));
        if (baseline.RowCount == 0) throw new ArgumentException("基线样本不能为空", nameof(baseline));
        if (samples < 1) throw new ArgumentOutOfRangeException(nameof(samples), "遮挡次数至少为 1");
        EnsureSupportedTask(task);

        String[] featureNames = labelColumn == null ? [.. baseline.ColumnNames] : GetFeatureNames(baseline, labelColumn);
        if (featureNames.Length == 0) throw new InvalidOperationException("至少需要一个特征列");

        var basePrediction = predictor.Predict(sample);
        var baseValue = Output(basePrediction, task, classIndex);
        var rand = new Random(seed);
        var result = new List<FeatureContribution>(featureNames.Length);
        for (var f = 0; f < featureNames.Length; f++)
        {
            var name = featureNames[f];
            var source = baseline.GetColumn(name);
            var values = new Double[samples];
            for (var s = 0; s < samples; s++)
            {
                var clone = sample.Clone();
                var column = clone.GetColumn(name);
                for (var i = 0; i < column.Length; i++) column[i] = source[rand.Next(source.Length)];

                values[s] = Output(predictor.Predict(clone), task, classIndex);
            }

            var mean = 0D;
            for (var s = 0; s < values.Length; s++) mean += values[s];
            mean /= values.Length;

            var sumSquares = 0D;
            for (var s = 0; s < values.Length; s++)
            {
                var diff = values[s] - mean;
                sumSquares += diff * diff;
            }

            result.Add(new FeatureContribution
            {
                FeatureName = name,
                Contribution = baseValue - mean,
                StandardDeviation = values.Length > 1 ? Math.Sqrt(sumSquares / (values.Length - 1)) : 0,
            });
        }

        return result;
    }

    /// <summary>生成模型解释结果，包含全局特征重要性与模型版本信息</summary>
    /// <param name="info">模型元信息，用于记录名称与版本</param>
    /// <param name="predictor">预测器</param>
    /// <param name="frame">带标签列的样本</param>
    /// <param name="labelColumn">标签列名</param>
    /// <param name="task">任务类型</param>
    /// <param name="repeats">每个特征的重复打乱次数</param>
    /// <param name="seed">随机种子</param>
    /// <returns>解释结果</returns>
    public static MlExplanation Explain(MlModelInfo info, IMlPredictor predictor, MlFrame frame, String labelColumn, MlTask task, Int32 repeats = 3, Int32 seed = 42)
    {
        if (info == null) throw new ArgumentNullException(nameof(info));

        var explanation = new MlExplanation
        {
            ModelName = info.Name,
            ModelVersion = info.Version,
            Task = task,
        };
        explanation.FeatureImportance.AddRange(PermutationImportance(predictor, frame, labelColumn, task, repeats, seed));

        return explanation;
    }

    private static void EnsureSupportedTask(MlTask task)
    {
        if (task != MlTask.BinaryClassification && task != MlTask.MulticlassClassification && task != MlTask.Regression)
            throw new NotSupportedException($"任务 {task} 暂不支持可解释分析");
    }

    private static String[] GetFeatureNames(MlFrame frame, String labelColumn)
    {
        var names = new List<String>();
        foreach (var name in frame.ColumnNames)
        {
            if (name != labelColumn) names.Add(name);
        }

        return names.ToArray();
    }

    private static Double Score(IMlPredictor predictor, MlFrame frame, MlTask task, Double[] labels)
    {
        var predictions = predictor.PredictBatch(frame);
        if (predictions.Count != frame.RowCount) throw new InvalidOperationException("预测结果数与样本数不一致");

        if (task == MlTask.BinaryClassification)
        {
            var expected = new Int32[frame.RowCount];
            var scores = new Double[frame.RowCount];
            for (var i = 0; i < expected.Length; i++)
            {
                expected[i] = labels[i] > 0.5 ? 1 : 0;
                scores[i] = predictions[i].GetScore(1);
            }

            return ClassificationMetrics.ComputeAUC(expected, scores);
        }

        if (task == MlTask.MulticlassClassification)
        {
            var correct = 0;
            for (var i = 0; i < frame.RowCount; i++)
            {
                if (predictions[i].Label == (Int32)labels[i]) correct++;
            }

            return (Double)correct / frame.RowCount;
        }

        var expectedValues = new Double[frame.RowCount];
        var predictedValues = new Double[frame.RowCount];
        for (var i = 0; i < frame.RowCount; i++)
        {
            expectedValues[i] = labels[i];
            predictedValues[i] = predictions[i].Value;
        }

        return RegressionMetrics.Compute(expectedValues, predictedValues).R2;
    }

    private static Double Output(MlPrediction prediction, MlTask task, Int32 classIndex)
    {
        if (task == MlTask.BinaryClassification) return prediction.GetScore(1);
        if (task == MlTask.Regression) return prediction.Value;
        if (classIndex < 0) throw new ArgumentOutOfRangeException(nameof(classIndex), "多分类必须指定类别序号");

        return prediction.GetScore(classIndex);
    }

    private static void Shuffle(Double[] values, Random rand)
    {
        for (var i = values.Length - 1; i > 0; i--)
        {
            var j = rand.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }
}
