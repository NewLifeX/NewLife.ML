namespace NewLife.ML.Algorithms;

/// <summary>孤立森林训练器与预测器</summary>
/// <remarks>
/// 异常样本几乎没有标注，孤立森林用无监督方式给每个样本一个异常分：
/// 随机切分特征空间，异常点通常几步就被单独切出来，路径越短分越高。
/// 阈值按训练集异常分分位数确定，可通过 <see cref="IsolationForestOptions.Contamination"/> 调整。
/// </remarks>
/// <example>
/// <code>
/// var trainer = new IsolationForestTrainer();
/// var info = trainer.Train(frame, null, new IsolationForestOptions { Contamination = 0.02 });
/// var anomaly = trainer.Predict(sample).IsAnomaly;
/// </code>
/// </example>
public class IsolationForestTrainer : IMlTrainer, IMlPredictor
{
    /// <summary>训练得到的模型，训练前为 null</summary>
    public MlModel Model { get; private set; }

    /// <summary>最近一次训练的模型元信息</summary>
    public MlModelInfo Info { get; private set; }

    /// <summary>使用样本训练孤立森林</summary>
    /// <param name="frame">样本容器，标签列可为空</param>
    /// <param name="labelColumn">标签列名，异常检测忽略，可为空</param>
    /// <param name="options">训练参数，使用 <see cref="IsolationForestOptions"/></param>
    /// <returns>模型元信息，含阈值与异常比例</returns>
    public MlModelInfo Train(MlFrame frame, String labelColumn, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (frame.RowCount < 2) throw new InvalidOperationException("训练样本至少需要 2 行");

        var forestOptions = IsolationForestOptions.From(options);
        if (forestOptions.TreeCount < 1) throw new ArgumentOutOfRangeException(nameof(options), "树数量至少为 1");
        if (forestOptions.Contamination < 0 || forestOptions.Contamination >= 1) throw new ArgumentOutOfRangeException(nameof(options), "异常比例必须在 0~1 之间");

        var featureNames = GetFeatureNames(frame, labelColumn);
        if (featureNames.Length == 0) throw new InvalidOperationException("至少需要一个特征列");

        var points = BuildMatrix(frame, featureNames);
        var sampleSize = Math.Min(forestOptions.SampleSize, points.Length);
        if (sampleSize < 2) sampleSize = points.Length;
        var depthLimit = (Int32)Math.Ceiling(Math.Log(sampleSize, 2));

        var model = new IsolationForestModel { SampleSize = sampleSize };
        forestOptions.CancellationToken.ThrowIfCancellationRequested();
        for (var t = 0; t < forestOptions.TreeCount; t++)
        {
            forestOptions.CancellationToken.ThrowIfCancellationRequested();
            var indices = MlDataSplit.Shuffle(points.Length, forestOptions.Seed + t * 7919);
            var sample = new Double[sampleSize][];
            for (var i = 0; i < sampleSize; i++) sample[i] = points[indices[i]];
            model.Trees.Add(BuildTree(sample, depthLimit, new Random(forestOptions.Seed + t * 104729)));

            forestOptions.Progress?.Report(new MlTrainingProgress
            {
                Stage = "train",
                Iteration = t + 1,
                TotalIterations = forestOptions.TreeCount,
            });
        }

        var scores = new Double[points.Length];
        for (var i = 0; i < points.Length; i++) scores[i] = model.Score(points[i]);

        var sorted = (Double[])scores.Clone();
        Array.Sort(sorted);
        var position = (Int32)Math.Round((1 - forestOptions.Contamination) * (sorted.Length - 1));
        if (position < 0) position = 0;
        if (position >= sorted.Length) position = sorted.Length - 1;
        model.Threshold = sorted[position];

        var anomalyCount = 0;
        var sum = 0D;
        for (var i = 0; i < scores.Length; i++)
        {
            sum += scores[i];
            if (scores[i] >= model.Threshold) anomalyCount++;
        }

        var info = new MlModelInfo
        {
            Name = !forestOptions.ModelName.IsNullOrEmpty() ? forestOptions.ModelName : "IsolationForest",
            Task = MlTask.AnomalyDetection,
            Version = !forestOptions.ModelVersion.IsNullOrEmpty() ? forestOptions.ModelVersion : "1.0",
            FeatureNames = featureNames,
            LabelNames = [],
            CreatedAt = DateTime.Now,
            DecisionThreshold = model.Threshold,
            Metrics = new Dictionary<String, Double>
            {
                ["Threshold"] = model.Threshold,
                ["AnomalyRatio"] = (Double)anomalyCount / points.Length,
                ["ScoreMean"] = sum / points.Length,
            },
        };

        model.Info = info;
        Info = info;
        Model = model;

        return info;
    }

    /// <summary>预测单条样本，取样本容器第一行</summary>
    /// <param name="frame">含一行样本的特征容器</param>
    /// <returns>预测结果，含异常分与是否异常</returns>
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
        var model = Model as IsolationForestModel ?? throw new InvalidOperationException("尚未训练模型，请先调用 Train");

        return new IsolationForestPredictor(model).PredictBatch(frame);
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

    private static IsolationTree BuildTree(Double[][] sample, Int32 depthLimit, Random random)
    {
        var nodes = new List<Node>();
        BuildNode(sample, sample.Length, 0, depthLimit, random, nodes);

        var tree = new IsolationTree(nodes.Count);
        for (var i = 0; i < nodes.Count; i++)
        {
            tree.Feature[i] = nodes[i].Feature;
            tree.Threshold[i] = nodes[i].Threshold;
            tree.Left[i] = nodes[i].Left;
            tree.Right[i] = nodes[i].Right;
            tree.Size[i] = nodes[i].Size;
        }

        return tree;
    }

    private static Int32 BuildNode(Double[][] sample, Int32 size, Int32 depth, Int32 depthLimit, Random random, List<Node> nodes)
    {
        var node = new Node { Size = size };
        var index = nodes.Count;
        nodes.Add(node);
        if (size <= 1 || depth >= depthLimit) return index;

        var dimension = sample[0].Length;
        var feature = -1;
        var min = 0D;
        var max = 0D;
        for (var attempt = 0; attempt < dimension * 2; attempt++)
        {
            var candidate = random.Next(dimension);
            min = Double.MaxValue;
            max = Double.MinValue;
            for (var i = 0; i < size; i++)
            {
                var value = sample[i][candidate];
                if (value < min) min = value;
                if (value > max) max = value;
            }
            if (max > min)
            {
                feature = candidate;
                break;
            }
        }
        if (feature < 0) return index;

        var threshold = min + random.NextDouble() * (max - min);
        var left = new List<Double[]>();
        var right = new List<Double[]>();
        for (var i = 0; i < size; i++)
        {
            if (sample[i][feature] <= threshold) left.Add(sample[i]);
            else right.Add(sample[i]);
        }

        node.Feature = feature;
        node.Threshold = threshold;
        node.Left = BuildNode(left.ToArray(), left.Count, depth + 1, depthLimit, random, nodes);
        node.Right = BuildNode(right.ToArray(), right.Count, depth + 1, depthLimit, random, nodes);

        return index;
    }

    private sealed class Node
    {
        public Int32 Feature = -1;
        public Double Threshold;
        public Int32 Left = -1;
        public Int32 Right = -1;
        public Int32 Size;
    }
}
