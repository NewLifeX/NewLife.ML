using Microsoft.ML;
using Microsoft.ML.Trainers.LightGbm;

namespace NewLife.ML.LightGbm;

/// <summary>LightGBM 排序训练器</summary>
/// <remarks>
/// 采用 Pointwise 方式实现 Learning-to-Rank：把相关性等级当作回归标签训练梯度提升树，
/// 同一分组内按预测分数从高到低排序。分组列只用于切分与评估，不进入模型特征。
/// 数据必须提供分组列（如查询编号、门店编号），并保证同一分组内才有可比性。
/// </remarks>
/// <example>
/// <code>
/// var trainer = new LightGbmRanker();
/// var info = trainer.Train(frame, "Relevance", new MlTrainerOptions
/// {
///     Task = MlTask.Ranking,
///     GroupColumn = "QueryId",
/// });
/// var scores = trainer.PredictBatch(candidates);
/// </code>
/// </example>
public class LightGbmRanker : IMlTrainer, IMlPredictor
{
    /// <summary>训练得到的模型，训练前为 null</summary>
    public MlModel Model { get; private set; }

    /// <summary>最近一次训练的模型元信息</summary>
    public MlModelInfo Info { get; private set; }

    /// <summary>评估时使用的截断位置</summary>
    private const Int32 _topK = 10;

    /// <summary>使用样本训练排序模型</summary>
    /// <param name="frame">样本容器，含特征列、相关性标签列与分组列</param>
    /// <param name="labelColumn">相关性标签列名，数值越大越相关</param>
    /// <param name="options">训练参数，任务必须为排序，且必须指定 <see cref="MlTrainerOptions.GroupColumn"/></param>
    /// <returns>模型元信息，含 NDCG@10 与 MAP@10 指标</returns>
    public MlModelInfo Train(MlFrame frame, String labelColumn, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (labelColumn == null) throw new ArgumentNullException(nameof(labelColumn));
        if (frame.RowCount < 2) throw new InvalidOperationException("训练样本至少需要 2 行");

        options ??= new MlTrainerOptions();
        if (options.Task != MlTask.Ranking) throw new ArgumentException($"排序训练器的任务必须为 Ranking，当前为 {options.Task}", nameof(options));
        if (options.GroupColumn.IsNullOrEmpty()) throw new ArgumentException("排序训练必须通过 GroupColumn 指定分组列", nameof(options));
        if (!frame.TryGetColumn(options.GroupColumn, out _)) throw new KeyNotFoundException($"不存在分组列[{options.GroupColumn}]");

        var featureNames = new List<String>();
        foreach (var name in frame.ColumnNames)
        {
            if (name != labelColumn && name != options.GroupColumn) featureNames.Add(name);
        }
        if (featureNames.Count == 0) throw new InvalidOperationException("至少需要一个特征列");

        var labels = frame.GetColumn(labelColumn);
        SplitGroups(frame, options.GroupColumn, options.ValidationRatio, options.Seed, out var trainRows, out var validationRows);

        var groupIds = BuildGroupIds(frame, options.GroupColumn, out var groupCount);
        MlModelInfo info;
        if (frame.RowCount >= 20 && groupCount >= 2)
        {
            // LambdaRank：以分组为单位优化 NDCG，适合正常规模的排序样本
            var ml = new MLContext(options.Seed);
            var trainView = FrameDataView.Create(frame, featureNames.ToArray(), labels, MlTask.Regression, 2, trainRows, null, groupIds);
            var evalView = FrameDataView.Create(frame, featureNames.ToArray(), labels, MlTask.Regression, 2, validationRows, null, groupIds);

            var rankingOptions = new LightGbmRankingTrainer.Options
            {
                LabelColumnName = "Label",
                FeatureColumnName = "Features",
                RowGroupColumnName = "GroupId",
                NumberOfIterations = options.MaximumIterations,
                LearningRate = options.LearningRate,
                NumberOfLeaves = options.NumberOfLeaves,
                MinimumExampleCountPerLeaf = options.MinimumExampleCountPerLeaf,
                EarlyStoppingRound = options.EarlyStoppingRounds,
                Seed = options.Seed,
                Silent = true,
            };

            var rankingTrainer = ml.Ranking.Trainers.LightGbm(rankingOptions);
            options.CancellationToken.ThrowIfCancellationRequested();
            options.Progress?.Report(new MlTrainingProgress
            {
                Stage = "train",
                TotalIterations = options.MaximumIterations,
                Message = "LambdaRank",
            });
            var transformer = validationRows.Length < frame.RowCount ? rankingTrainer.Fit(trainView, evalView) : rankingTrainer.Fit(trainView);
            var (ndcg, map) = EvaluateRanking(transformer, evalView, labels, validationRows, groupIds);

            info = new MlModelInfo
            {
                Name = !options.ModelName.IsNullOrEmpty() ? options.ModelName : labelColumn,
                Task = MlTask.Ranking,
                Version = !options.ModelVersion.IsNullOrEmpty() ? options.ModelVersion : "1.0",
                FeatureNames = featureNames.ToArray(),
                LabelNames = [],
                GroupColumn = options.GroupColumn,
                CreatedAt = DateTime.Now,
                Metrics = new Dictionary<String, Double>
                {
                    [$"NDCG@{_topK}"] = ndcg,
                    [$"MAP@{_topK}"] = map,
                },
                TrainingRows = frame.RowCount,
            };
            if (options.ComputeFingerprint) info.Fingerprint = MlTrainingFingerprint.Compute(frame, info.FeatureNames, labelColumn, options).ToJsonText();

            Info = info;
            Model = LightGbmModel.Create(transformer, trainView.Schema, info);

            return info;
        }

        // 小样本兜底：退化为 Pointwise 回归，避免分组过少时排序目标无法收敛
        var trainColumns = new List<String>(featureNames) { labelColumn };
        var evalColumns = new List<String>(featureNames) { labelColumn, options.GroupColumn };
        var trainFrame = frame.SelectColumns(trainColumns).Subset(trainRows);
        var evalFrame = frame.SelectColumns(evalColumns).Subset(validationRows);

        var regressionOptions = options.Clone();
        regressionOptions.Task = MlTask.Regression;
        regressionOptions.ValidationRatio = 0;
        regressionOptions.LabelNames = [];

        var trainer = new LightGbmTrainer();
        trainer.Train(trainFrame, labelColumn, regressionOptions);

        var (pointNdcg, pointMap) = EvaluateRanking(trainer, evalFrame, labelColumn, options.GroupColumn);
        info = trainer.Info;
        info.Task = MlTask.Ranking;
        info.GroupColumn = options.GroupColumn;
        info.Metrics = new Dictionary<String, Double>
        {
            [$"NDCG@{_topK}"] = pointNdcg,
            [$"MAP@{_topK}"] = pointMap,
        };

        Info = info;
        Model = trainer.Model;

        return info;
    }

    /// <summary>预测单条样本，取样本容器第一行</summary>
    /// <param name="frame">含一行样本的特征容器</param>
    /// <returns>预测结果，<see cref="MlPrediction.RankScore"/> 为排序分</returns>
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
        var model = Model as LightGbmModel ?? throw new InvalidOperationException("尚未训练模型，请先调用 Train");

        return new LightGbmRankerPredictor(model).PredictBatch(frame);
    }

    /// <summary>按分组切分，避免同一分组的样本同时出现在训练集与验证集</summary>
    private static void SplitGroups(MlFrame frame, String groupColumn, Double ratio, Int32 seed, out Int32[] trainRows, out Int32[] validationRows)
    {
        var groups = frame.GetColumn(groupColumn);
        var order = new List<Double>();
        var map = new Dictionary<Double, List<Int32>>();
        for (var i = 0; i < groups.Length; i++)
        {
            var key = groups[i];
            if (!map.TryGetValue(key, out var rows))
            {
                rows = [];
                map[key] = rows;
                order.Add(key);
            }
            rows.Add(i);
        }

        var indices = new Int32[order.Count];
        for (var i = 0; i < indices.Length; i++) indices[i] = i;
        if (ratio > 0 && ratio < 1 && order.Count > 1)
        {
            var rand = new Random(seed);
            for (var i = indices.Length - 1; i > 0; i--)
            {
                var j = rand.Next(i + 1);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }
        }

        var validationGroups = ratio > 0 && ratio < 1 && order.Count > 1 ? (Int32)Math.Round(order.Count * ratio) : 0;
        if (validationGroups < 1 && ratio > 0 && ratio < 1 && order.Count > 1) validationGroups = 1;
        if (validationGroups >= order.Count) validationGroups = order.Count - 1;

        var train = new List<Int32>();
        var validation = new List<Int32>();
        for (var i = 0; i < indices.Length; i++)
        {
            var target = i < validationGroups ? validation : train;
            target.AddRange(map[order[indices[i]]]);
        }

        trainRows = train.ToArray();
        validationRows = validation.ToArray();
        if (validationRows.Length == 0) validationRows = trainRows;
    }

    /// <summary>把分组值映射为连续的分组编号</summary>
    private static Double[] BuildGroupIds(MlFrame frame, String groupColumn, out Int32 groupCount)
    {
        var groups = frame.GetColumn(groupColumn);
        var map = new Dictionary<Double, Int32>();
        var ids = new Double[groups.Length];
        for (var i = 0; i < groups.Length; i++)
        {
            if (!map.TryGetValue(groups[i], out var id))
            {
                id = map.Count;
                map[groups[i]] = id;
            }
            ids[i] = id;
        }

        groupCount = map.Count;

        return ids;
    }

    /// <summary>按分组计算 LambdaRank 的 NDCG@K 与 MAP@K</summary>
    private static (Double Ndcg, Double Map) EvaluateRanking(ITransformer transformer, IDataView view, Double[] labels, Int32[] rows, Double[] groupIds)
    {
        var scored = transformer.Transform(view);
        var scores = DataViewHelper.ReadColumn<Single>(scored, "Score");
        var order = new List<Double>();
        var relevances = new Dictionary<Double, List<Double>>();
        var values = new Dictionary<Double, List<Double>>();
        for (var i = 0; i < rows.Length; i++)
        {
            var key = groupIds[rows[i]];
            if (!relevances.TryGetValue(key, out var relevance))
            {
                relevance = [];
                relevances[key] = relevance;
                values[key] = [];
                order.Add(key);
            }
            relevance.Add(labels[rows[i]]);
            values[key].Add(scores[i]);
        }

        var sumNdcg = 0D;
        var sumMap = 0D;
        foreach (var key in order)
        {
            sumNdcg += RankingMetrics.Ndcg(relevances[key].ToArray(), values[key].ToArray(), _topK);
            sumMap += RankingMetrics.AveragePrecision(relevances[key].ToArray(), values[key].ToArray(), _topK);
        }

        return order.Count > 0 ? (sumNdcg / order.Count, sumMap / order.Count) : (0, 0);
    }

    /// <summary>按分组计算 NDCG@K 与 MAP@K</summary>
    private static (Double Ndcg, Double Map) EvaluateRanking(LightGbmTrainer trainer, MlFrame evalFrame, String labelColumn, String groupColumn)
    {
        var predictions = trainer.PredictBatch(evalFrame);
        var labels = evalFrame.GetColumn(labelColumn);
        var groups = evalFrame.GetColumn(groupColumn);
        var order = new List<Double>();
        var relevances = new Dictionary<Double, List<Double>>();
        var scores = new Dictionary<Double, List<Double>>();
        for (var i = 0; i < groups.Length; i++)
        {
            var key = groups[i];
            if (!relevances.TryGetValue(key, out var relevance))
            {
                relevance = [];
                relevances[key] = relevance;
                scores[key] = [];
                order.Add(key);
            }
            relevance.Add(labels[i]);
            scores[key].Add(predictions[i].Value);
        }

        var sumNdcg = 0D;
        var sumMap = 0D;
        for (var i = 0; i < order.Count; i++)
        {
            var key = order[i];
            var relevance = relevances[key].ToArray();
            var score = scores[key].ToArray();
            sumNdcg += RankingMetrics.Ndcg(relevance, score, _topK);
            sumMap += RankingMetrics.AveragePrecision(relevance, score, _topK);
        }

        return order.Count > 0 ? (sumNdcg / order.Count, sumMap / order.Count) : (0, 0);
    }
}
