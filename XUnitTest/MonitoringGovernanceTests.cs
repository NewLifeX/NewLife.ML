using System.ComponentModel;
using System.IO;
using NewLife.ML;
using NewLife.ML.LightGbm;
using Xunit;

namespace XUnitTest;

/// <summary>监控与治理测试</summary>
public class MonitoringGovernanceTests
{
    [Fact]
    [DisplayName("漂移检测识别分布偏移")]
    public void Drift_DetectsShift()
    {
        var train = CreateNumericFrame(200, 0, 1);
        var baseline = MlDriftDetector.Fit(train);

        var shifted = CreateNumericFrame(200, 10, 11);
        var report = MlDriftDetector.Detect(baseline, shifted);

        Assert.True(report.Drifted);
        Assert.Contains(report.Features, f => f.Name == "X" && f.Level == MlDriftLevel.Alert);
        Assert.Contains("漂移检测", report.ToMarkdown());
    }

    [Fact]
    [DisplayName("模型衰减按时间窗输出指标")]
    public void Decay_OutputsWindows()
    {
        var frame = CreateBinaryFrame(100);
        var times = new Double[100];
        for (var i = 0; i < times.Length; i++) times[i] = i + 1;
        frame.AddColumn("Day", times);

        var trainer = new MlBaselineTrainer();
        trainer.Train(frame, "Churn", new MlTrainerOptions { Task = MlTask.BinaryClassification, ValidationRatio = 0.2 });
        var report = MlModelDecay.Evaluate(trainer, frame, "Day", "Churn", 5);

        Assert.Equal(5, report.Points.Count);
        Assert.Equal("AUC", report.Metric);
        Assert.Contains("模型衰减", report.ToMarkdown());
    }

    [Fact]
    [DisplayName("模型卡包含用途指标与局限")]
    public void ModelCard_ContainsSections()
    {
        var info = new MlModelInfo
        {
            Name = "Churn",
            Task = MlTask.BinaryClassification,
            Version = "1.0",
            FeatureNames = ["X1", "X2"],
            TrainingRows = 1000,
        };
        info.Metrics["AUC"] = 0.85;
        info.DecisionThreshold = 0.4;

        var card = MlModelCard.Create(info);
        var markdown = card.ToMarkdown();

        Assert.Contains("模型卡：Churn", markdown);
        Assert.Contains("0.8500", markdown);
        Assert.Contains("局限", markdown);
        Assert.Contains("0.4000", markdown);
    }

    [Fact]
    [DisplayName("模型对比输出排行榜")]
    public void Comparison_RanksCandidates()
    {
        var frame = CreateBinaryFrame(160);
        var options = new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.25,
            MaximumIterations = 20,
            NumberOfLeaves = 7,
            MinimumExampleCountPerLeaf = 2,
        };

        var result = MlModelComparison.Run(
        [
            new MlModelCandidate("LightGBM", () => new LightGbmTrainer()),
            new MlModelCandidate("基线", () => new MlBaselineTrainer()),
        ], frame, "Churn", options);

        Assert.Equal(2, result.Entries.Count);
        Assert.NotNull(result.Best);
        Assert.Contains("模型对比", result.ToMarkdown());
    }

    [Fact]
    [DisplayName("网格搜索返回最优参数")]
    public void GridSearch_ReturnsBest()
    {
        var frame = CreateBinaryFrame(120);
        var baseOptions = new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.25,
            NumberOfLeaves = 5,
            MinimumExampleCountPerLeaf = 2,
        };
        var candidates = MlGridSearch.Grid(baseOptions, new Dictionary<String, Object[]>
        {
            ["MaximumIterations"] = [10, 20],
        });

        var result = MlGridSearch.Run(o => new LightGbmTrainer(), frame, "Churn", candidates, folds: 0);

        Assert.Equal(2, result.Entries.Count);
        Assert.NotNull(result.BestOptions);
        Assert.Contains("超参搜索", result.ToMarkdown());
    }

    [Fact]
    [DisplayName("模型目录索引读取元信息并记录当前版本")]
    public void ModelStore_IndexAndCurrent()
    {
        var directory = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        try
        {
            var frame = CreateBinaryFrame(60);
            for (var version = 1; version <= 2; version++)
            {
                var trainer = new MlBaselineTrainer();
                trainer.Train(frame, "Churn", new MlTrainerOptions
                {
                    Task = MlTask.BinaryClassification,
                    ModelName = "Churn",
                    ModelVersion = $"v{version}",
                    ValidationRatio = 0.2,
                });
                MlModelStore.Save(trainer.Model, directory, "Churn", $"v{version}");
            }

            var index = MlModelStore.Index(directory);
            Assert.Equal(2, index.Count);
            Assert.Contains(index, x => x.Name == "Churn" && x.Version == "v2");
            Assert.Equal(MlTask.BinaryClassification, index[0].Task);

            MlModelStore.SetCurrent(directory, "Churn", "v1");
            Assert.Equal("v1", MlModelStore.GetCurrent(directory, "Churn"));
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, true);
        }
    }

    [Fact]
    [DisplayName("模型文件校验发现篡改")]
    public void ModelFile_ChecksumDetectsCorruption()
    {
        var frame = CreateBinaryFrame(60);
        var trainer = new MlBaselineTrainer();
        trainer.Train(frame, "Churn", new MlTrainerOptions { Task = MlTask.BinaryClassification, ValidationRatio = 0.2 });

        var path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.model");
        try
        {
            trainer.Model.Save(path);

            var loaded = new MlBaselineModel();
            loaded.Load(path);
            Assert.Equal("Churn", loaded.Info.Name);

            var bytes = File.ReadAllBytes(path);
            bytes[^1] ^= 0xFF;
            File.WriteAllBytes(path, bytes);

            var broken = new MlBaselineModel();
            Assert.Throws<InvalidDataException>(() => broken.Load(path));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    [DisplayName("预测器支持并发调用")]
    public void Predictor_ConcurrentCalls()
    {
        var frame = CreateBinaryFrame(120);
        var trainer = new LightGbmTrainer();
        trainer.Train(frame, "Churn", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.2,
            MaximumIterations = 20,
            NumberOfLeaves = 7,
            MinimumExampleCountPerLeaf = 2,
        });

        var sample = frame.Subset([0]);
        var expected = trainer.Predict(sample).GetScore(1);
        var values = new Double[100];
        Parallel.For(0, values.Length, i => values[i] = trainer.Predict(sample).GetScore(1));

        foreach (var value in values) Assert.Equal(expected, value, 6);
    }

    [Fact]
    [DisplayName("报告输出可组合多段内容")]
    public void ReportWriter_CombinesSections()
    {
        var profile = MlDataProfile.Analyze(CreateBinaryFrame(50), "Churn");
        var baseline = MlDriftDetector.Fit(CreateBinaryFrame(50));
        var drift = MlDriftDetector.Detect(baseline, CreateBinaryFrame(50));
        var card = MlModelCard.Create(new MlModelInfo { Name = "Churn", Task = MlTask.BinaryClassification });

        var report = MlReportWriter.Build(profile, drift, card);

        Assert.Contains("数据体检", report);
        Assert.Contains("漂移检测", report);
        Assert.Contains("模型卡", report);
    }

    private static MlFrame CreateNumericFrame(Int32 count, Double min, Double max)
    {
        var frame = new MlFrame();
        var values = new Double[count];
        var rand = new Random(11);
        for (var i = 0; i < count; i++) values[i] = min + rand.NextDouble() * (max - min);
        frame.AddColumn("X", values);

        return frame;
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
            label[i] = x1[i] + x2[i] >= 10 ? 1 : 0;
        }
        frame.AddColumn("X1", x1);
        frame.AddColumn("X2", x2);
        frame.AddColumn("Churn", label);

        return frame;
    }
}
