namespace NewLife.ML.Algorithms;

/// <summary>DBSCAN 密度聚类训练器</summary>
/// <remarks>
/// 按"密度"把样本连成簇，能识别形状不规则的群，并自动把稀疏区域的点标记为噪声。
/// 适合地理位置聚集、设备工况分组与离群点初步筛查。
/// </remarks>
/// <example>
/// <code>
/// var trainer = new DbscanTrainer();
/// var info = trainer.Train(frame, null, new DbscanOptions { Epsilon = 0.8, MinimumPoints = 4 });
/// var cluster = trainer.Predict(sample).ClusterId;
/// </code>
/// </example>
public class DbscanTrainer : IMlTrainer, IMlPredictor
{
    /// <summary>训练得到的模型，训练前为 null</summary>
    public MlModel Model { get; private set; }

    /// <summary>最近一次训练的模型元信息</summary>
    public MlModelInfo Info { get; private set; }

    /// <summary>使用样本训练 DBSCAN 模型</summary>
    /// <param name="frame">样本容器</param>
    /// <param name="labelColumn">标签列名，聚类任务忽略，可为空</param>
    /// <param name="options">训练参数，使用 <see cref="DbscanOptions"/></param>
    /// <returns>模型元信息，含簇数与噪声比例</returns>
    public MlModelInfo Train(MlFrame frame, String labelColumn, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (frame.RowCount == 0) throw new InvalidOperationException("训练样本不能为空");

        var dbOptions = DbscanOptions.From(options);
        if (dbOptions.Epsilon <= 0) throw new ArgumentOutOfRangeException(nameof(options), "邻域半径必须大于 0");
        if (dbOptions.MinimumPoints < 1) throw new ArgumentOutOfRangeException(nameof(options), "最小邻居数至少为 1");

        var featureNames = GetFeatureNames(frame, labelColumn);
        if (featureNames.Length == 0) throw new InvalidOperationException("至少需要一个特征列");

        var points = BuildMatrix(frame, featureNames);
        dbOptions.CancellationToken.ThrowIfCancellationRequested();
        dbOptions.Progress?.Report(new MlTrainingProgress { Stage = "train", Message = "构建邻域" });
        var neighbors = BuildNeighbors(points, dbOptions.Epsilon, dbOptions.CancellationToken);
        var core = new Boolean[points.Length];
        for (var i = 0; i < points.Length; i++) core[i] = neighbors[i].Count >= dbOptions.MinimumPoints;

        var labels = new Int32[points.Length];
        for (var i = 0; i < labels.Length; i++) labels[i] = -1;
        var visited = new Boolean[points.Length];
        var cluster = 0;
        for (var i = 0; i < points.Length; i++)
        {
            dbOptions.CancellationToken.ThrowIfCancellationRequested();
            if (visited[i] || !core[i]) continue;

            visited[i] = true;
            labels[i] = cluster;
            var queue = new Queue<Int32>(neighbors[i]);
            while (queue.Count > 0)
            {
                var index = queue.Dequeue();
                if (!visited[index])
                {
                    visited[index] = true;
                    if (core[index])
                    {
                        foreach (var item in neighbors[index]) queue.Enqueue(item);
                    }
                }
                if (labels[index] == -1) labels[index] = cluster;
            }
            cluster++;
        }

        var labeled = new List<Int32>();
        var noise = 0;
        for (var i = 0; i < labels.Length; i++)
        {
            if (labels[i] >= 0) labeled.Add(i);
            else noise++;
        }

        var samples = new Double[labeled.Count][];
        var sampleLabels = new Int32[labeled.Count];
        for (var i = 0; i < labeled.Count; i++)
        {
            samples[i] = points[labeled[i]];
            sampleLabels[i] = labels[labeled[i]];
        }

        var info = new MlModelInfo
        {
            Name = !dbOptions.ModelName.IsNullOrEmpty() ? dbOptions.ModelName : "DBSCAN",
            Task = MlTask.Clustering,
            Version = !dbOptions.ModelVersion.IsNullOrEmpty() ? dbOptions.ModelVersion : "1.0",
            FeatureNames = featureNames,
            LabelNames = [],
            CreatedAt = DateTime.Now,
            Metrics = new Dictionary<String, Double>
            {
                ["ClusterCount"] = cluster,
                ["NoiseRatio"] = (Double)noise / points.Length,
                ["Silhouette"] = ClusterMetrics.Silhouette(points, labels),
            },
        };

        var model = new DbscanModel
        {
            Points = samples,
            Labels = sampleLabels,
            Epsilon = dbOptions.Epsilon,
            Info = info,
        };
        Info = info;
        Model = model;

        return info;
    }

    /// <summary>预测单条样本，取样本容器第一行</summary>
    /// <param name="frame">含一行样本的特征容器</param>
    /// <returns>预测结果，噪声点为 -1</returns>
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
        var model = Model as DbscanModel ?? throw new InvalidOperationException("尚未训练模型，请先调用 Train");

        return new DbscanPredictor(model).PredictBatch(frame);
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

    private static List<Int32>[] BuildNeighbors(Double[][] points, Double epsilon, CancellationToken cancellationToken)
    {
        var limit = epsilon * epsilon;
        var result = new List<Int32>[points.Length];
        for (var i = 0; i < points.Length; i++) result[i] = [];
        for (var i = 0; i < points.Length; i++)
        {
            if ((i & 63) == 0) cancellationToken.ThrowIfCancellationRequested();
            for (var j = i + 1; j < points.Length; j++)
            {
                var distance = 0D;
                for (var k = 0; k < points[i].Length; k++)
                {
                    var diff = points[i][k] - points[j][k];
                    distance += diff * diff;
                }
                if (distance > limit) continue;

                result[i].Add(j);
                result[j].Add(i);
            }
        }

        return result;
    }
}
