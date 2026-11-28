namespace NewLife.ML.Algorithms;

/// <summary>KMeans 聚类训练器与预测器</summary>
/// <remarks>
/// 用 k-means++ 选择初始中心，再反复"分配样本、更新中心"直到收敛。
/// 结果可复现（固定随机种子），适合客户分群、工况识别与告警聚合。
/// </remarks>
/// <example>
/// <code>
/// var trainer = new KMeansTrainer();
/// var info = trainer.Train(frame, null, new KMeansOptions { ClusterCount = 4 });
/// var cluster = trainer.Predict(sample).ClusterId;
/// </code>
/// </example>
public class KMeansTrainer : IMlTrainer, IMlPredictor
{
    /// <summary>训练得到的模型，训练前为 null</summary>
    public MlModel Model { get; private set; }

    /// <summary>最近一次训练的模型元信息</summary>
    public MlModelInfo Info { get; private set; }

    /// <summary>训练得到的簇中心</summary>
    public Double[][] Centers => (Model as KMeansModel)?.Centers ?? [];

    /// <summary>使用样本训练 KMeans 模型</summary>
    /// <param name="frame">样本容器，标签列可为空</param>
    /// <param name="labelColumn">标签列名，聚类任务忽略，可为空</param>
    /// <param name="options">训练参数，使用 <see cref="KMeansOptions"/> 指定簇数</param>
    /// <returns>模型元信息，含惯性与轮廓系数</returns>
    public MlModelInfo Train(MlFrame frame, String labelColumn, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (frame.RowCount == 0) throw new InvalidOperationException("训练样本不能为空");

        var kOptions = KMeansOptions.From(options);
        if (kOptions.ClusterCount < 1) throw new ArgumentOutOfRangeException(nameof(options), "簇数至少为 1");

        var featureNames = GetFeatureNames(frame, labelColumn);
        if (featureNames.Length == 0) throw new InvalidOperationException("至少需要一个特征列");
        if (kOptions.ClusterCount > frame.RowCount) throw new ArgumentOutOfRangeException(nameof(options), $"簇数 {kOptions.ClusterCount} 不能大于样本数 {frame.RowCount}");

        var points = BuildMatrix(frame, featureNames);
        var centers = Initialize(points, kOptions.ClusterCount, kOptions.Seed);
        var labels = new Int32[points.Length];
        var iterations = 0;
        var maxIterations = kOptions.MaximumIterations > 0 ? kOptions.MaximumIterations : 100;
        kOptions.CancellationToken.ThrowIfCancellationRequested();
        kOptions.Progress?.Report(new MlTrainingProgress { Stage = "train", TotalIterations = maxIterations, Message = $"KMeans {kOptions.ClusterCount} 簇" });
        for (var iteration = 0; iteration < maxIterations; iteration++)
        {
            kOptions.CancellationToken.ThrowIfCancellationRequested();
            iterations = iteration + 1;
            for (var i = 0; i < points.Length; i++) labels[i] = Nearest(centers, points[i]);

            var sums = new Double[centers.Length][];
            var counts = new Int32[centers.Length];
            for (var i = 0; i < centers.Length; i++) sums[i] = new Double[featureNames.Length];
            for (var i = 0; i < points.Length; i++)
            {
                var label = labels[i];
                counts[label]++;
                for (var j = 0; j < featureNames.Length; j++) sums[label][j] += points[i][j];
            }

            var shift = 0D;
            for (var i = 0; i < centers.Length; i++)
            {
                if (counts[i] == 0)
                {
                    // 空簇用离自身中心最远的样本重新初始化，避免簇消失
                    var farthest = 0;
                    var maxDistance = -1D;
                    for (var p = 0; p < points.Length; p++)
                    {
                        var distance = SquaredDistance(centers[labels[p]], points[p]);
                        if (distance > maxDistance)
                        {
                            maxDistance = distance;
                            farthest = p;
                        }
                    }
                    centers[i] = (Double[])points[farthest].Clone();
                    shift = Double.MaxValue;
                    continue;
                }

                for (var j = 0; j < featureNames.Length; j++)
                {
                    var value = sums[i][j] / counts[i];
                    var diff = value - centers[i][j];
                    shift = Math.Max(shift, Math.Abs(diff));
                    centers[i][j] = value;
                }
            }

            kOptions.Progress?.Report(new MlTrainingProgress
            {
                Stage = "train",
                Iteration = iterations,
                TotalIterations = maxIterations,
                Metrics = new Dictionary<String, Double> { ["Shift"] = shift },
            });

            if (shift < kOptions.Tolerance) break;
        }

        var inertia = 0D;
        for (var i = 0; i < points.Length; i++) inertia += SquaredDistance(centers[labels[i]], points[i]);

        var info = new MlModelInfo
        {
            Name = !kOptions.ModelName.IsNullOrEmpty() ? kOptions.ModelName : "KMeans",
            Task = MlTask.Clustering,
            Version = !kOptions.ModelVersion.IsNullOrEmpty() ? kOptions.ModelVersion : "1.0",
            FeatureNames = featureNames,
            LabelNames = [],
            CreatedAt = DateTime.Now,
            Metrics = new Dictionary<String, Double>
            {
                ["ClusterCount"] = centers.Length,
                ["Inertia"] = inertia,
                ["Silhouette"] = ClusterMetrics.Silhouette(points, labels),
                ["Iterations"] = iterations,
            },
        };

        var model = new KMeansModel { Centers = centers, Info = info };
        Info = info;
        Model = model;

        return info;
    }

    /// <summary>预测单条样本，取样本容器第一行</summary>
    /// <param name="frame">含一行样本的特征容器</param>
    /// <returns>预测结果，<see cref="MlPrediction.ClusterId"/> 为簇编号</returns>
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
        var model = Model as KMeansModel ?? throw new InvalidOperationException("尚未训练模型，请先调用 Train");

        return new KMeansPredictor(model).PredictBatch(frame);
    }

    private static String[] GetFeatureNames(MlFrame frame, String labelColumn)
    {
        var names = new List<String>();
        foreach (var name in frame.ColumnNames)
        {
            if (labelColumn == null || name != labelColumn) names.Add(name);
        }

        return names.ToArray();
    }

    private static Double[][] BuildMatrix(MlFrame frame, String[] featureNames)
    {
        var matrix = new Double[frame.RowCount][];
        var columns = new Double[featureNames.Length][];
        for (var j = 0; j < featureNames.Length; j++) columns[j] = frame.GetColumn(featureNames[j]);

        for (var i = 0; i < matrix.Length; i++)
        {
            var values = new Double[featureNames.Length];
            for (var j = 0; j < values.Length; j++) values[j] = columns[j][i];
            matrix[i] = values;
        }

        return matrix;
    }

    /// <summary>k-means++ 初始化，让初始中心尽量分散</summary>
    private static Double[][] Initialize(Double[][] points, Int32 k, Int32 seed)
    {
        var rand = new Random(seed);
        var centers = new Double[k][];
        centers[0] = (Double[])points[rand.Next(points.Length)].Clone();

        var distances = new Double[points.Length];
        for (var i = 0; i < distances.Length; i++) distances[i] = Double.MaxValue;
        for (var c = 1; c < k; c++)
        {
            var total = 0D;
            for (var i = 0; i < points.Length; i++)
            {
                var distance = SquaredDistance(centers[c - 1], points[i]);
                if (distance < distances[i]) distances[i] = distance;
                total += distances[i];
            }

            if (total <= 0)
            {
                centers[c] = (Double[])points[rand.Next(points.Length)].Clone();
                continue;
            }

            var target = rand.NextDouble() * total;
            var sum = 0D;
            var index = points.Length - 1;
            for (var i = 0; i < points.Length; i++)
            {
                sum += distances[i];
                if (sum >= target)
                {
                    index = i;
                    break;
                }
            }
            centers[c] = (Double[])points[index].Clone();
        }

        return centers;
    }

    private static Int32 Nearest(Double[][] centers, Double[] point)
    {
        var best = 0;
        var bestDistance = Double.MaxValue;
        for (var i = 0; i < centers.Length; i++)
        {
            var distance = SquaredDistance(centers[i], point);
            if (distance < bestDistance)
            {
                bestDistance = distance;
                best = i;
            }
        }

        return best;
    }

    private static Double SquaredDistance(Double[] a, Double[] b)
    {
        var sum = 0D;
        for (var i = 0; i < a.Length; i++)
        {
            var diff = a[i] - b[i];
            sum += diff * diff;
        }

        return sum;
    }
}
