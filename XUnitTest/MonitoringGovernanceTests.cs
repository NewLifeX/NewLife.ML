using System.ComponentModel;
using System.IO;
using NewLife.ML;
using NewLife.ML.Algorithms;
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
        Assert.Equal(0.1, report.WarningThreshold);
        Assert.Equal(0.25, report.AlertThreshold);
        Assert.Contains("漂移检测", report.ToMarkdown());
    }

    [Fact]
    [DisplayName("聚类模型支持预测级漂移")]
    public void Drift_ClusteringPrediction()
    {
        var frame = new MlFrame();
        var x1 = new Double[120];
        var x2 = new Double[120];
        var rand = new Random(13);
        for (var i = 0; i < x1.Length; i++)
        {
            x1[i] = rand.NextDouble() * 10;
            x2[i] = rand.NextDouble() * 10;
        }
        frame.AddColumn("X1", x1);
        frame.AddColumn("X2", x2);

        var trainer = new KMeansTrainer();
        var info = trainer.Train(frame, null, new KMeansOptions { ClusterCount = 3, MaximumIterations = 20, Seed = 7 });
        var baseline = MlDriftDetector.Fit(info, trainer, frame);
        Assert.Equal(MlDriftDetector.PredictionColumnName, baseline.Columns[0].Name);

        var shifted = new MlFrame();
        var sx1 = new Double[120];
        var sx2 = new Double[120];
        for (var i = 0; i < sx1.Length; i++)
        {
            sx1[i] = 100 + rand.NextDouble();
            sx2[i] = 100 + rand.NextDouble();
        }
        shifted.AddColumn("X1", sx1);
        shifted.AddColumn("X2", sx2);

        var report = MlDriftDetector.Detect(baseline, trainer, shifted, MlTask.Clustering);

        Assert.True(report.Drifted);
        Assert.Contains(report.Features, f => f.Name == MlDriftDetector.PredictionColumnName);
    }

    [Fact]
    [DisplayName("超参搜索缺少主指标时标记失败")]
    public void GridSearch_MissingMetric()
    {
        var frame = CreateBinaryFrame(60);
        var options = new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.2,
            MaximumIterations = 10,
            NumberOfLeaves = 5,
            MinimumExampleCountPerLeaf = 2,
        };

        var result = MlGridSearch.Run(o => new LightGbmTrainer(), frame, "Churn", [options], folds: 0, metric: "NotExists");

        Assert.Contains("不存在", result.Entries[0].Error);
        Assert.Null(result.BestOptions);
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
        trainer.Info.Metrics["AUC"] = 0.9;
        var report = MlModelDecay.Evaluate(trainer.Info, trainer, frame, "Day", "Churn", 5);

        Assert.Equal(5, report.Points.Count);
        Assert.Equal("AUC", report.Metric);
        Assert.Equal(0.9, report.TrainingMetric);
        Assert.NotNull(report.ChangeFromTraining);
        Assert.Contains("训练指标", report.ToMarkdown());
    }

    [Fact]
    [DisplayName("衰减评估对专用任务给出明确异常")]
    public void Decay_UnsupportedTask_Throws()
    {
        var frame = CreateBinaryFrame(20);
        var day = new Double[frame.RowCount];
        for (var i = 0; i < day.Length; i++) day[i] = i;
        frame.AddColumn("Day", day);

        var info = new MlModelInfo { Task = MlTask.SurvivalAnalysis };
        Assert.Throws<NotSupportedException>(() => MlModelDecay.Evaluate(info, new MlBaselineTrainer(), frame, "Day", "Churn", 2));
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
    [DisplayName("模型卡容忍指标为空")]
    public void ModelCard_NullMetrics()
    {
        var info = new MlModelInfo { Name = "NoMetrics", Task = MlTask.BinaryClassification, Metrics = null };

        var markdown = MlModelCard.Create(info).ToMarkdown();

        Assert.Contains("指标", markdown);
    }

    [Fact]
    [DisplayName("模型卡包含回归分群表现")]
    public void ModelCard_RegressionGroups()
    {
        var info = new MlModelInfo { Name = "Price", Task = MlTask.Regression, Version = "1.0" };
        var groups = new[]
        {
            new MlGroupRegressionMetrics { Group = 1, Count = 50, Sufficient = true, MAE = 2.5, RMSE = 3.1 },
        };

        var card = MlModelCard.CreateRegression(info, groups: groups);
        var markdown = card.ToMarkdown();

        Assert.Contains("MAE", markdown);
        Assert.Contains("2.5000", markdown);
        Assert.Contains("3.1000", markdown);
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
        var version = new MlModelVersionComparison { Name = "Churn", VersionA = "v1", VersionB = "v2" };
        version.MetricsA["AUC"] = 0.70;
        version.MetricsB["AUC"] = 0.80;
        version.Deltas["AUC"] = 0.10;

        var report = MlReportWriter.Build(profile, drift, card, version);

        Assert.Contains("数据体检", report);
        Assert.Contains("漂移检测", report);
        Assert.Contains("模型卡", report);
        Assert.Contains("模型版本对比", report);
    }

    [Fact]
    [DisplayName("预测级漂移以预测分为基准")]
    public void Drift_PredictionLevel()
    {
        var frame = CreateBinaryFrame(200);
        var trainer = new LightGbmTrainer();
        trainer.Train(frame, "Churn", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.2,
            MaximumIterations = 20,
            NumberOfLeaves = 7,
            MinimumExampleCountPerLeaf = 2,
        });

        var baseline = MlDriftDetector.Fit(trainer.Info, trainer, frame);
        Assert.Single(baseline.Columns);
        Assert.Equal(MlDriftDetector.PredictionColumnName, baseline.Columns[0].Name);

        MlDriftDetector.Attach(trainer.Info, baseline);

        var shifted = new MlFrame();
        var x1 = new Double[200];
        var x2 = new Double[200];
        var rand = new Random(7);
        for (var i = 0; i < x1.Length; i++)
        {
            x1[i] = 20 + rand.NextDouble() * 10;
            x2[i] = 20 + rand.NextDouble() * 10;
        }
        shifted.AddColumn("X1", x1);
        shifted.AddColumn("X2", x2);

        var report = MlDriftDetector.Detect(trainer.Info, trainer, shifted);

        Assert.True(report.Drifted);
        Assert.Contains(report.Features, f => f.Name == MlDriftDetector.PredictionColumnName);
    }

    [Fact]
    [DisplayName("模型目录支持筛选与版本对比")]
    public void ModelStore_FilterAndCompare()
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
                trainer.Info.Metrics["AUC"] = version == 1 ? 0.70 : 0.82;
                MlModelStore.Save(trainer.Model, directory, "Churn", $"v{version}");
            }

            var filtered = MlModelStore.Find(directory, "Churn", MlTask.BinaryClassification, "v2");
            Assert.Single(filtered);
            Assert.Equal("v2", filtered[0].Version);

            var recent = MlModelStore.Find(directory, start: DateTime.Now.AddMinutes(-5));
            Assert.Equal(2, recent.Count);

            var comparison = MlModelStore.Compare(directory, "Churn", "v1", "v2");
            Assert.Equal("AUC", comparison.PrimaryMetricName);
            Assert.Equal(0.12, comparison.PrimaryDelta, 6);
            Assert.Equal(0.12, comparison.Deltas["AUC"], 6);
            Assert.Contains("模型版本对比", comparison.ToMarkdown());

            Assert.Throws<FileNotFoundException>(() => MlModelStore.Compare(directory, "Churn", "v1", "v9"));
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, true);
        }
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
