using System.ComponentModel;
using NewLife.ML;
using NewLife.ML.LightGbm;
using Xunit;

namespace XUnitTest;

/// <summary>多标签分类测试</summary>
public class MultiLabelTests
{
    [Fact]
    [DisplayName("多标签指标准确计算微宏平均与汉明损失")]
    public void Metrics_Compute_MicroMacroHamming()
    {
        Int32[][] expected = [[1, 0], [1, 1], [0, 1], [0, 0]];
        Int32[][] predicted = [[1, 0], [1, 0], [0, 1], [1, 0]];

        var metrics = MultiLabelMetrics.Compute(expected, predicted);

        Assert.Equal(2, metrics.LabelCount);
        Assert.Equal(4, metrics.SampleCount);
        Assert.Equal(0.75, metrics.MicroPrecision, 6);
        Assert.Equal(0.75, metrics.MicroRecall, 6);
        Assert.Equal(0.75, metrics.MicroF1, 6);
        Assert.Equal(5D / 6, metrics.MacroPrecision, 6);
        Assert.Equal(0.75, metrics.MacroRecall, 6);
        Assert.Equal(0.8, metrics.LabelF1[0], 6);
        Assert.Equal(2D / 3, metrics.LabelF1[1], 6);
        Assert.Equal(0.5, metrics.SubsetAccuracy, 6);
        Assert.Equal(0.25, metrics.HammingLoss, 6);
        Assert.Equal(0, metrics.LabelAUC[0]);
    }

    [Fact]
    [DisplayName("多标签指标可计算各标签AUC")]
    public void Metrics_Compute_LabelAUC()
    {
        Int32[][] expected = [[1, 0], [1, 1], [0, 1], [0, 0]];
        Int32[][] predicted = [[1, 0], [1, 0], [0, 1], [0, 0]];
        Double[][] scores = [[0.9, 0.1], [0.8, 0.4], [0.2, 0.9], [0.7, 0.2]];

        var metrics = MultiLabelMetrics.Compute(expected, predicted, scores);

        Assert.Equal(1D, metrics.LabelAUC[0], 6);
        Assert.Equal(1D, metrics.LabelAUC[1], 6);
    }

    [Fact]
    [DisplayName("多标签维度不一致时抛出异常")]
    public void Metrics_DimensionMismatch_Throws()
    {
        Assert.Throws<ArgumentException>(() => MultiLabelMetrics.Compute([[1, 0]], [[1]]));
        Assert.Throws<ArgumentException>(() => MultiLabelMetrics.Compute([[1, 0]], [[1, 0]], [[0.5, 0.5], [0.5, 0.5]]));
        Assert.Throws<ArgumentException>(() => MultiLabelMetrics.Compute([], []));
    }

    [Fact]
    [DisplayName("LightGBM多标签端到端指标超过阈值")]
    public void LightGbmMultiLabel_EndToEnd_MetricsAboveThreshold()
    {
        var frame = CreateFrame(240);

        var trainer = new LightGbmMultiLabelTrainer();
        var info = trainer.Train(frame, null, new MlTrainerOptions
        {
            Task = MlTask.MultiLabel,
            LabelColumns = ["FaultA", "FaultB"],
            ValidationRatio = 0.2,
            MaximumIterations = 60,
            LearningRate = 0.3,
            NumberOfLeaves = 15,
            MinimumExampleCountPerLeaf = 5,
        });

        Assert.Equal(MlTask.MultiLabel, info.Task);
        Assert.Equal(["FaultA", "FaultB"], info.LabelNames);
        Assert.Equal(["X1", "X2"], info.FeatureNames);
        Assert.Equal(2, info.LabelThresholds.Length);
        Assert.True(info.Metrics["MacroF1"] > 0.9, $"MacroF1 {info.Metrics["MacroF1"]:F3} 未达到 0.9");
        Assert.True(info.Metrics["SubsetAccuracy"] > 0.85, $"子集准确率 {info.Metrics["SubsetAccuracy"]:F3} 未达到 0.85");
        Assert.True(info.Metrics["FaultA.AUC"] > 0.9);

        var sample = new MlFrame().AddColumn("X1", [2.0]).AddColumn("X2", [-2.0]);
        var prediction = trainer.Predict(sample);
        Assert.Equal(2, prediction.Scores.Length);
        Assert.Contains(0, prediction.PositiveLabels);
        Assert.DoesNotContain(1, prediction.PositiveLabels);
    }

    [Fact]
    [DisplayName("多标签模型按时间窗评估衰减")]
    public void MultiLabel_DecayByWindow()
    {
        var frame = CreateFrame(240);
        var trainer = new LightGbmMultiLabelTrainer();
        var info = trainer.Train(frame, null, new MlTrainerOptions
        {
            Task = MlTask.MultiLabel,
            LabelColumns = ["FaultA", "FaultB"],
            ValidationRatio = 0.2,
            MaximumIterations = 20,
            NumberOfLeaves = 7,
            MinimumExampleCountPerLeaf = 3,
        });

        var day = new Double[frame.RowCount];
        for (var i = 0; i < day.Length; i++) day[i] = i;
        frame.AddColumn("Day", day);

        var report = MlModelDecay.Evaluate(info, trainer, frame, "Day", windows: 4);

        Assert.Equal("SubsetAccuracy", report.Metric);
        Assert.Equal(4, report.Points.Count);
        Assert.All(report.Points, p => Assert.InRange(p.Metric, 0, 1));
        Assert.NotNull(report.TrainingMetric);
        Assert.Equal(info.Metrics["SubsetAccuracy"], report.TrainingMetric.Value, 6);
    }

    [Fact]
    [DisplayName("多标签模型保存加载后预测保持一致")]
    public void LightGbmMultiLabel_SaveAndLoad_PredictionsMatch()
    {
        var frame = CreateFrame(160);
        var trainer = new LightGbmMultiLabelTrainer();
        trainer.Train(frame, null, new MlTrainerOptions
        {
            Task = MlTask.MultiLabel,
            LabelColumns = ["FaultA", "FaultB"],
            ValidationRatio = 0,
            MaximumIterations = 40,
        });

        using var ms = new MemoryStream();
        trainer.Model.Save(ms);
        ms.Position = 0;

        var model = new LightGbmMultiLabelModel();
        model.Load(ms);
        Assert.Equal(2, model.Models.Count);
        Assert.Equal(MlTask.MultiLabel, model.Info.Task);

        var before = trainer.PredictBatch(frame);
        var after = new LightGbmMultiLabelPredictor(model).PredictBatch(frame);
        Assert.Equal(before.Count, after.Count);
        for (var i = 0; i < before.Count; i++)
        {
            Assert.Equal(before[i].Scores[0], after[i].Scores[0], 6);
            Assert.Equal(before[i].Scores[1], after[i].Scores[1], 6);
            Assert.Equal(before[i].PositiveLabels, after[i].PositiveLabels);
        }
    }

    [Fact]
    [DisplayName("多标签标签列非法时抛出异常")]
    public void LightGbmMultiLabel_InvalidLabels_Throws()
    {
        var frame = new MlFrame()
            .AddColumn("X", [1.0, 2.0, 3.0, 4.0])
            .AddColumn("A", [0.0, 0.5, 1.0, 0.0]);

        Assert.Throws<ArgumentException>(() => new LightGbmMultiLabelTrainer().Train(frame, null, new MlTrainerOptions
        {
            Task = MlTask.MultiLabel,
            LabelColumns = ["A"],
            ValidationRatio = 0,
        }));

        Assert.Throws<KeyNotFoundException>(() => new LightGbmMultiLabelTrainer().Train(frame, null, new MlTrainerOptions
        {
            Task = MlTask.MultiLabel,
            LabelColumns = ["Missing"],
            ValidationRatio = 0,
        }));
    }

    [Fact]
    [DisplayName("多标签任务参数错误时抛出异常")]
    public void LightGbmMultiLabel_WrongTask_Throws()
    {
        var frame = CreateFrame(40);

        Assert.Throws<ArgumentException>(() => new LightGbmMultiLabelTrainer().Train(frame, null, new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            LabelColumns = ["FaultA"],
        }));
        Assert.Throws<ArgumentException>(() => new LightGbmMultiLabelTrainer().Train(frame, null, new MlTrainerOptions
        {
            Task = MlTask.MultiLabel,
        }));
    }

    private static MlFrame CreateFrame(Int32 count)
    {
        var rand = new Random(20261128);
        var x1 = new Double[count];
        var x2 = new Double[count];
        var faultA = new Double[count];
        var faultB = new Double[count];
        for (var i = 0; i < count; i++)
        {
            x1[i] = rand.NextDouble() * 4 - 2;
            x2[i] = rand.NextDouble() * 4 - 2;
            faultA[i] = x1[i] > 0 ? 1 : 0;
            faultB[i] = x2[i] > 0 ? 1 : 0;
        }

        return new MlFrame().AddColumn("X1", x1).AddColumn("X2", x2).AddColumn("FaultA", faultA).AddColumn("FaultB", faultB);
    }
}
