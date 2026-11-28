using System.ComponentModel;
using NewLife.ML;
using NewLife.ML.Algorithms;
using NewLife.ML.LightGbm;
using Xunit;

namespace XUnitTest;

/// <summary>训练控制测试</summary>
public class TrainingControlTests
{
    [Fact]
    [DisplayName("分层切分保持类别比例")]
    public void Stratified_PreservesClassRatio()
    {
        var frame = CreateBinaryFrame(200);
        var options = new MlTrainerOptions { SplitStrategy = MlSplitStrategy.Stratified, Seed = 7 };

        MlSplitter.TrainValidation(frame, "Churn", 0.25, options, out var train, out var validation);

        var allRows = Enumerable.Range(0, 200).ToArray();
        var overall = ClassRate(frame, allRows);

        Assert.Equal(200, train.Length + validation.Length);
        Assert.Equal(50, validation.Length);
        Assert.True(Math.Abs(ClassRate(frame, validation) - overall) < 0.05);
        Assert.True(Math.Abs(ClassRate(frame, train) - overall) < 0.05);
    }

    [Fact]
    [DisplayName("分组切分保证同一分组不跨训练与验证")]
    public void Group_NoOverlap()
    {
        var frame = CreateBinaryFrame(200);
        var groups = new Double[200];
        for (var i = 0; i < groups.Length; i++) groups[i] = i % 10;
        frame.AddColumn("Group", groups);

        var options = new MlTrainerOptions { SplitStrategy = MlSplitStrategy.Group, GroupColumn = "Group", Seed = 7 };
        MlSplitter.TrainValidation(frame, "Churn", 0.3, options, out var train, out var validation);

        Assert.NotEmpty(train);
        Assert.NotEmpty(validation);
        var trainGroups = new HashSet<Double>();
        foreach (var row in train) trainGroups.Add(groups[row]);
        foreach (var row in validation) Assert.DoesNotContain(groups[row], trainGroups);
    }

    [Fact]
    [DisplayName("时间切分用后面的时间做验证集")]
    public void Time_UsesLaterRows()
    {
        var frame = CreateBinaryFrame(100);
        var times = new Double[100];
        for (var i = 0; i < times.Length; i++) times[i] = i + 1;
        frame.AddColumn("Time", times);

        var options = new MlTrainerOptions { SplitStrategy = MlSplitStrategy.Time, TimeColumn = "Time" };
        MlSplitter.TrainValidation(frame, "Churn", 0.2, options, out var train, out var validation);

        var maxTrain = 0D;
        foreach (var row in train) maxTrain = Math.Max(maxTrain, times[row]);
        var minValidation = Double.MaxValue;
        foreach (var row in validation) minValidation = Math.Min(minValidation, times[row]);

        Assert.True(maxTrain < minValidation);
        Assert.Equal(20, validation.Length);
    }

    [Fact]
    [DisplayName("类别权重按频率反比计算")]
    public void ClassWeights_Balanced()
    {
        var frame = new MlFrame();
        var x = new Double[100];
        var label = new Double[100];
        for (var i = 0; i < 100; i++)
        {
            x[i] = i;
            label[i] = i < 90 ? 0 : 1;
        }
        frame.AddColumn("X", x);
        frame.AddColumn("Churn", label);

        var options = new MlTrainerOptions { Task = MlTask.BinaryClassification, ClassWeight = MlClassWeight.Balanced };
        var weights = MlSampleWeights.Compute(frame, "Churn", options);

        Assert.NotNull(weights);
        Assert.Equal(100D / (2 * 90), weights[0], 6);
        Assert.Equal(100D / (2 * 10), weights[95], 6);
    }

    [Fact]
    [DisplayName("基线模型取多数类并可保存加载")]
    public void Baseline_MajorityAndRoundTrip()
    {
        var frame = new MlFrame();
        var x = new Double[100];
        var label = new Double[100];
        for (var i = 0; i < 100; i++)
        {
            x[i] = i;
            label[i] = i < 80 ? 0 : 1;
        }
        frame.AddColumn("X", x);
        frame.AddColumn("Churn", label);

        var trainer = new MlBaselineTrainer();
        var info = trainer.Train(frame, "Churn", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.2,
            Seed = 3,
        });

        var prediction = trainer.Predict(frame);
        Assert.Equal(0, prediction.Label);
        Assert.Equal(2, prediction.Scores.Length);

        var path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.model");
        try
        {
            trainer.Model.Save(path);
            var loaded = new MlBaselineModel();
            loaded.Load(path);
            var restored = new MlBaselinePredictor(loaded).Predict(frame);

            Assert.Equal(prediction.Label, restored.Label);
            Assert.Equal(prediction.Scores[1], restored.Scores[1], 6);
            Assert.True(info.Metrics["Accuracy"] >= 0.7);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    [DisplayName("基线对比写入相对提升")]
    public void BaselineComparison_Attach()
    {
        var frame = CreateBinaryFrame(100);
        var info = new MlModelInfo { Task = MlTask.BinaryClassification };
        info.Metrics["Accuracy"] = 0.9;

        var trainRows = Enumerable.Range(0, 80).ToArray();
        var validationRows = Enumerable.Range(80, 20).ToArray();
        MlBaselineComparison.Attach(info, frame, "Churn", trainRows, validationRows, MlTask.BinaryClassification);

        Assert.True(info.Metrics.ContainsKey("Baseline_Accuracy"));
        Assert.True(info.Metrics.ContainsKey("LiftOverBaseline"));
    }

    [Fact]
    [DisplayName("训练指纹写入元信息")]
    public void Fingerprint_WrittenIntoInfo()
    {
        var frame = CreateBinaryFrame(120);
        var trainer = new LightGbmTrainer();
        var info = trainer.Train(frame, "Churn", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.2,
            MaximumIterations = 20,
            NumberOfLeaves = 7,
            MinimumExampleCountPerLeaf = 2,
        });

        Assert.Equal(120, info.TrainingRows);
        Assert.False(String.IsNullOrEmpty(info.Fingerprint));
        Assert.Contains("DataHash", info.Fingerprint);
    }

    [Fact]
    [DisplayName("训练指纹可核对数据与参数")]
    public void Fingerprint_Verify()
    {
        var frame = CreateBinaryFrame(80);
        var options = new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.2,
            MaximumIterations = 10,
            NumberOfLeaves = 5,
            MinimumExampleCountPerLeaf = 2,
            Seed = 7,
            ComputeFingerprint = true,
        };
        var trainer = new LightGbmTrainer();
        trainer.Train(frame, "Churn", options);

        Assert.True(MlTrainingFingerprint.Verify(trainer.Info, frame, "Churn", options, out var differences));
        Assert.Empty(differences);

        var x1 = (Double[])frame.GetColumn("X1").Clone();
        x1[0] += 100;
        var changed = new MlFrame();
        changed.AddColumn("X1", x1);
        changed.AddColumn("X2", (Double[])frame.GetColumn("X2").Clone());
        changed.AddColumn("Churn", (Double[])frame.GetColumn("Churn").Clone());

        Assert.False(MlTrainingFingerprint.Verify(trainer.Info, changed, "Churn", options, out var changedDifferences));
        Assert.Contains("DataHash", changedDifferences);
    }

    [Fact]
    [DisplayName("样本权重列参与LightGBM训练")]
    public void SampleWeight_LightGbm()
    {
        var frame = CreateBinaryFrame(120);
        var weights = new Double[120];
        for (var i = 0; i < weights.Length; i++) weights[i] = i % 3 == 0 ? 2 : 1;
        frame.AddColumn("Weight", weights);

        var trainer = new LightGbmTrainer();
        var info = trainer.Train(frame, "Churn", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.2,
            MaximumIterations = 20,
            NumberOfLeaves = 7,
            MinimumExampleCountPerLeaf = 2,
            WeightColumn = "Weight",
            CompareBaseline = true,
        });

        Assert.True(info.Metrics.ContainsKey("AUC"));
        Assert.True(info.Metrics.ContainsKey("Baseline_Accuracy"));

        // 训练时带权重列，预测时不带权重列也应正常
        var predictions = trainer.PredictBatch(frame);
        Assert.Equal(frame.RowCount, predictions.Count);
    }

    [Fact]
    [DisplayName("早停开启后可完成训练")]
    public void EarlyStopping_LightGbm()
    {
        var frame = CreateBinaryFrame(200);
        var trainer = new LightGbmTrainer();
        var info = trainer.Train(frame, "Churn", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.25,
            MaximumIterations = 200,
            LearningRate = 0.3,
            NumberOfLeaves = 15,
            MinimumExampleCountPerLeaf = 5,
            EarlyStoppingRounds = 10,
        });

        Assert.True(info.Metrics["AUC"] > 0.7, $"AUC={info.Metrics["AUC"]}");
        Assert.True(info.Metrics.TryGetValue("BestIteration", out var best) && best > 0);
    }

    [Fact]
    [DisplayName("训练进度回调收到阶段事件")]
    public void Progress_Reported()
    {
        var frame = CreateBinaryFrame(80);
        var progress = new SynchronousProgress();
        var trainer = new LightGbmTrainer();
        trainer.Train(frame, "Churn", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.2,
            MaximumIterations = 10,
            NumberOfLeaves = 5,
            MinimumExampleCountPerLeaf = 2,
            Progress = progress,
        });

        Assert.True(progress.Items.Count >= 2);
        Assert.Contains(progress.Items, p => p.Stage == "train");
        Assert.Contains(progress.Items, p => p.Stage == "evaluate");
    }

    [Fact]
    [DisplayName("已取消的令牌阻止训练")]
    public void Cancellation_Throws()
    {
        var frame = CreateBinaryFrame(50);
        var trainer = new LightGbmTrainer();

        Assert.ThrowsAny<OperationCanceledException>(() => trainer.Train(frame, "Churn", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.2,
            MaximumIterations = 10,
            CancellationToken = new CancellationToken(true),
        }));
    }

    [Fact]
    [DisplayName("KMeans训练上报进度并可取消")]
    public void KMeans_ProgressAndCancellation()
    {
        var frame = CreateClusterFrame(200);
        using var cts = new CancellationTokenSource();
        var progress = new SynchronousProgress(p =>
        {
            if (p.Iteration >= 2) cts.Cancel();
        });

        var options = new KMeansOptions
        {
            ClusterCount = 5,
            MaximumIterations = 50,
            Tolerance = 0,
            Progress = progress,
            CancellationToken = cts.Token,
        };

        Assert.ThrowsAny<OperationCanceledException>(() => new KMeansTrainer().Train(frame, null, options));
        Assert.Contains(progress.Items, p => p.Stage == "train" && p.Iteration >= 2);
    }

    [Fact]
    [DisplayName("通用训练参数中的取消令牌传递给KMeans")]
    public void KMeans_GenericOptionsCancellation()
    {
        var frame = CreateClusterFrame(100);

        Assert.ThrowsAny<OperationCanceledException>(() => new KMeansTrainer().Train(frame, null, new MlTrainerOptions
        {
            CancellationToken = new CancellationToken(true),
        }));
    }

    [Fact]
    [DisplayName("加权分类指标按权重统计")]
    public void WeightedMetrics_Classification()
    {
        var metrics = MlWeightedMetrics.ComputeClassification([0, 1, 1], [0, 0, 1], [1, 3, 1], 2);

        Assert.Equal(2D / 5, metrics.Accuracy, 6);
        Assert.Equal(1D, metrics.Precision, 6);
        Assert.Equal(1D / 4, metrics.Recall, 6);
    }

    private sealed class SynchronousProgress : IProgress<MlTrainingProgress>
    {
        private readonly Action<MlTrainingProgress> _onReport;

        public SynchronousProgress(Action<MlTrainingProgress> onReport = null) => _onReport = onReport;

        public List<MlTrainingProgress> Items { get; } = [];

        public void Report(MlTrainingProgress value)
        {
            Items.Add(value);
            _onReport?.Invoke(value);
        }
    }

    private static MlFrame CreateClusterFrame(Int32 count)
    {
        var frame = new MlFrame();
        var x1 = new Double[count];
        var x2 = new Double[count];
        var rand = new Random(31);
        for (var i = 0; i < count; i++)
        {
            x1[i] = rand.NextDouble() * 10;
            x2[i] = rand.NextDouble() * 10;
        }
        frame.AddColumn("X1", x1);
        frame.AddColumn("X2", x2);

        return frame;
    }

    private static Double ClassRate(MlFrame frame, Int32[] rows)
    {
        var labels = frame.GetColumn("Churn");
        var positive = 0;
        foreach (var row in rows) if (labels[row] > 0.5) positive++;

        return rows.Length > 0 ? (Double)positive / rows.Length : 0;
    }

    private static MlFrame CreateBinaryFrame(Int32 count)
    {
        var frame = new MlFrame();
        var x1 = new Double[count];
        var x2 = new Double[count];
        var label = new Double[count];
        var rand = new Random(20261128);
        for (var i = 0; i < count; i++)
        {
            x1[i] = rand.NextDouble() * 10;
            x2[i] = rand.NextDouble() * 10;
            // 平滑决策边界，便于模型在验证集上泛化
            label[i] = x1[i] + x2[i] >= 10 ? 1 : 0;
        }
        frame.AddColumn("X1", x1);
        frame.AddColumn("X2", x2);
        frame.AddColumn("Churn", label);

        return frame;
    }
}
