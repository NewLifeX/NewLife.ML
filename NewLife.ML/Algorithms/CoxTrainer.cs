namespace NewLife.ML.Algorithms;

/// <summary>Cox 比例风险训练器</summary>
/// <remarks>
/// 用部分似然（Breslow 处理同时间事件）拟合 Cox 模型，能正确处理"观察到期末仍未发生"的删失样本。
/// 输出风险分与生存曲线，适合设备寿命、客户流失与车辆维修时点预测。
/// 没有删失数据时，也可以直接用回归预测天数。
/// </remarks>
/// <example>
/// <code>
/// var trainer = new CoxTrainer();
/// var info = trainer.Train(frame, "Days", new SurvivalOptions { EventColumn = "Failed" });
/// var prediction = trainer.Predict(sample);
/// Console.WriteLine($"风险 {prediction.RiskScore:F3}");
/// </code>
/// </example>
public class CoxTrainer : IMlTrainer, IMlPredictor
{
    /// <summary>训练得到的模型，训练前为 null</summary>
    public MlModel Model { get; private set; }

    /// <summary>最近一次训练的模型元信息</summary>
    public MlModelInfo Info { get; private set; }

    /// <summary>使用样本训练 Cox 模型</summary>
    /// <param name="frame">样本容器，含特征列、持续时长列与事件标记列</param>
    /// <param name="labelColumn">持续时长列名；<see cref="SurvivalOptions.TimeColumn"/> 优先</param>
    /// <param name="options">训练参数，使用 <see cref="SurvivalOptions"/></param>
    /// <returns>模型元信息，含 C-index</returns>
    public MlModelInfo Train(MlFrame frame, String labelColumn, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        var survivalOptions = SurvivalOptions.From(options);
        if (survivalOptions.EventColumn.IsNullOrEmpty()) throw new ArgumentException("生存分析必须指定事件标记列", nameof(options));
        if (!frame.TryGetColumn(survivalOptions.EventColumn, out var eventValues)) throw new KeyNotFoundException($"不存在事件标记列[{survivalOptions.EventColumn}]");

        var timeColumn = !survivalOptions.TimeColumn.IsNullOrEmpty() ? survivalOptions.TimeColumn : labelColumn;
        if (timeColumn.IsNullOrEmpty()) throw new ArgumentException("生存分析必须指定持续时长列", nameof(options));
        if (!frame.TryGetColumn(timeColumn, out var durations)) throw new KeyNotFoundException($"不存在持续时长列[{timeColumn}]");
        if (frame.RowCount < 3) throw new InvalidOperationException("训练样本至少需要 3 行");

        var events = new Int32[durations.Length];
        for (var i = 0; i < events.Length; i++)
        {
            if (eventValues[i] != 0 && eventValues[i] != 1) throw new ArgumentException($"事件标记必须为 0 或 1，第 {i + 1} 行为 {eventValues[i]}", nameof(eventValues));
            if (!(durations[i] > 0)) throw new ArgumentException($"持续时长必须大于 0，第 {i + 1} 行为 {durations[i]}", nameof(durations));

            events[i] = (Int32)eventValues[i];
        }

        var featureNames = new List<String>();
        foreach (var name in frame.ColumnNames)
        {
            if (name != timeColumn && name != survivalOptions.EventColumn) featureNames.Add(name);
        }
        if (featureNames.Count == 0) throw new InvalidOperationException("至少需要一个特征列");

        var points = BuildMatrix(frame, featureNames);
        LinearAlgebra.Standardize(points, featureNames.Count, out var means, out var deviations);
        var z = new Double[points.Length][];
        for (var i = 0; i < points.Length; i++)
        {
            var row = new Double[featureNames.Count];
            for (var j = 0; j < row.Length; j++) row[j] = (points[i][j] - means[j]) / deviations[j];
            z[i] = row;
        }

        var coefficients = Fit(z, durations, events, survivalOptions);
        var model = new CoxModel
        {
            Coefficients = coefficients,
            Means = means,
            Deviations = deviations,
        };
        BuildBaseline(model, z, durations, events);

        var riskScores = new Double[z.Length];
        for (var i = 0; i < z.Length; i++)
        {
            var linear = 0D;
            for (var j = 0; j < coefficients.Length; j++) linear += coefficients[j] * z[i][j];
            riskScores[i] = Math.Exp(linear);
        }

        var info = new MlModelInfo
        {
            Name = !survivalOptions.ModelName.IsNullOrEmpty() ? survivalOptions.ModelName : timeColumn,
            Task = MlTask.SurvivalAnalysis,
            Version = !survivalOptions.ModelVersion.IsNullOrEmpty() ? survivalOptions.ModelVersion : "1.0",
            FeatureNames = featureNames.ToArray(),
            LabelNames = [],
            CreatedAt = DateTime.Now,
            Metrics = new Dictionary<String, Double>
            {
                ["CIndex"] = SurvivalMetrics.CIndex(durations, events, riskScores),
                ["Samples"] = durations.Length,
                ["Events"] = events.Sum(),
            },
        };

        model.Info = info;
        Info = info;
        Model = model;

        return info;
    }

    /// <summary>预测单条样本，取样本容器第一行</summary>
    /// <param name="frame">含一行样本的特征容器</param>
    /// <returns>预测结果，含风险分与生存曲线</returns>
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
        var model = Model as CoxModel ?? throw new InvalidOperationException("尚未训练模型，请先调用 Train");

        return new CoxPredictor(model).PredictBatch(frame);
    }

    private static Double[] Fit(Double[][] z, Double[] durations, Int32[] events, SurvivalOptions options)
    {
        var dimension = z[0].Length;
        var beta = new Double[dimension];
        var maxIterations = options.MaximumIterations > 0 ? options.MaximumIterations : 100;
        var lambda = Math.Max(options.L2Regularization, 1e-8);
        options.CancellationToken.ThrowIfCancellationRequested();
        for (var iteration = 0; iteration < maxIterations; iteration++)
        {
            options.CancellationToken.ThrowIfCancellationRequested();
            var gradient = new Double[dimension];
            var information = new Double[dimension][];
            for (var i = 0; i < dimension; i++) information[i] = new Double[dimension];

            for (var i = 0; i < z.Length; i++)
            {
                if (events[i] != 1) continue;

                var time = durations[i];
                var weights = new List<(Double[] Row, Double Weight)>();
                var maxScore = Double.MinValue;
                for (var j = 0; j < z.Length; j++)
                {
                    if (durations[j] < time) continue;

                    var score = 0D;
                    for (var k = 0; k < dimension; k++) score += beta[k] * z[j][k];
                    if (score > maxScore) maxScore = score;
                    weights.Add((z[j], score));
                }

                var denominator = 0D;
                for (var j = 0; j < weights.Count; j++) denominator += Math.Exp(weights[j].Weight - maxScore);
                if (denominator <= 0) continue;

                var means = new Double[dimension];
                for (var j = 0; j < weights.Count; j++)
                {
                    var weight = Math.Exp(weights[j].Weight - maxScore) / denominator;
                    for (var k = 0; k < dimension; k++) means[k] += weights[j].Row[k] * weight;
                }

                for (var k = 0; k < dimension; k++) gradient[k] += z[i][k] - means[k];

                for (var a = 0; a < dimension; a++)
                {
                    for (var b = 0; b < dimension; b++)
                    {
                        var second = 0D;
                        for (var j = 0; j < weights.Count; j++)
                        {
                            var weight = Math.Exp(weights[j].Weight - maxScore) / denominator;
                            second += weights[j].Row[a] * weights[j].Row[b] * weight;
                        }
                        information[a][b] += second - means[a] * means[b];
                    }
                }
            }

            // 信息矩阵 I = Σ(E[xxᵀ] - μμᵀ)，牛顿步长解 I·Δ = g，再 β += Δ
            for (var a = 0; a < dimension; a++) information[a][a] += lambda;

            var step = LinearAlgebra.Solve(information, gradient);
            var maxStep = 0D;
            var betaNorm = 0D;
            for (var k = 0; k < dimension; k++)
            {
                beta[k] += step[k];
                var abs = Math.Abs(step[k]);
                if (abs > maxStep) maxStep = abs;
                betaNorm += beta[k] * beta[k];
            }
            if (maxStep < 1e-8) break;

            options.Progress?.Report(new MlTrainingProgress
            {
                Stage = "train",
                Iteration = iteration + 1,
                TotalIterations = maxIterations,
                Metrics = new Dictionary<String, Double>
                {
                    ["Step"] = maxStep,
                    ["BetaNorm"] = Math.Sqrt(betaNorm),
                },
            });
        }

        return beta;
    }

    private static void BuildBaseline(CoxModel model, Double[][] z, Double[] durations, Int32[] events)
    {
        var times = new List<Double>();
        var hazards = new List<Double>();
        var order = new Int32[durations.Length];
        for (var i = 0; i < order.Length; i++) order[i] = i;
        Array.Sort(order, (a, b) => durations[a].CompareTo(durations[b]));

        var cumulative = 0D;
        var index = 0;
        while (index < order.Length)
        {
            var time = durations[order[index]];
            var eventCount = 0;
            while (index < order.Length && durations[order[index]] == time)
            {
                if (events[order[index]] == 1) eventCount++;
                index++;
            }
            if (eventCount == 0) continue;

            var maxScore = Double.MinValue;
            var scores = new Double[z.Length];
            for (var j = 0; j < z.Length; j++)
            {
                if (durations[j] < time)
                {
                    scores[j] = Double.NaN;
                    continue;
                }

                var score = 0D;
                for (var k = 0; k < model.Coefficients.Length; k++) score += model.Coefficients[k] * z[j][k];
                scores[j] = score;
                if (score > maxScore) maxScore = score;
            }

            var denominator = 0D;
            for (var j = 0; j < scores.Length; j++)
            {
                if (Double.IsNaN(scores[j])) continue;

                denominator += Math.Exp(scores[j] - maxScore);
            }
            if (denominator <= 0) continue;

            cumulative += eventCount * Math.Exp(-maxScore) / denominator;
            times.Add(time);
            hazards.Add(cumulative);
        }

        model.BaselineTimes = times.ToArray();
        model.BaselineHazards = hazards.ToArray();
    }

    private static Double[][] BuildMatrix(MlFrame frame, List<String> featureNames)
    {
        var matrix = new Double[frame.RowCount][];
        var columns = new Double[featureNames.Count][];
        for (var j = 0; j < featureNames.Count; j++) columns[j] = frame.GetColumn(featureNames[j]);

        for (var i = 0; i < matrix.Length; i++)
        {
            var values = new Double[featureNames.Count];
            for (var j = 0; j < values.Length; j++) values[j] = columns[j][i];
            matrix[i] = values;
        }

        return matrix;
    }
}
