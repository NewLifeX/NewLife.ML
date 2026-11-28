using System.ComponentModel;
using NewLife.ML;
using NewLife.ML.Algorithms;
using Xunit;

namespace XUnitTest;

/// <summary>生存分析测试</summary>
public class SurvivalTests
{
    [Fact]
    [DisplayName("C-index对风险排序打分正确")]
    public void SurvivalMetrics_CIndex_KnownValues()
    {
        Double[] durations = [1, 2, 3];
        Int32[] events = [1, 1, 1];

        Assert.Equal(1D, SurvivalMetrics.CIndex(durations, events, [3, 2, 1]), 6);
        Assert.Equal(0D, SurvivalMetrics.CIndex(durations, events, [1, 2, 3]), 6);

        // 第二条删失后不可比较，只剩 1 对
        Assert.Equal(1D, SurvivalMetrics.CIndex([1, 2, 3], [1, 0, 1], [3, 2, 0]), 6);
    }

    [Fact]
    [DisplayName("Kaplan-Meier曲线按事件时点递减")]
    public void SurvivalMetrics_KaplanMeier_Steps()
    {
        var curve = SurvivalMetrics.KaplanMeier([1, 2, 3], [1, 1, 1]);

        Assert.Equal([0D, 1D, 2D, 3D], curve.Times);
        Assert.Equal(1D, curve.Probabilities[0], 6);
        Assert.Equal(2D / 3, curve.Probabilities[1], 6);
        Assert.Equal(1D / 3, curve.Probabilities[2], 6);
        Assert.Equal(0D, curve.Probabilities[3], 6);
        Assert.Throws<ArgumentException>(() => SurvivalMetrics.KaplanMeier([1, 2], [1, 2]));
        Assert.Throws<ArgumentException>(() => SurvivalMetrics.CIndex([1, 2], [1], [0.1, 0.2]));
    }

    [Fact]
    [DisplayName("Cox模型识别风险因素且C-index超过0.7")]
    public void CoxTrainer_RiskFactor_CIndexAboveThreshold()
    {
        var frame = CreateSurvivalFrame(240, out var events);
        var trainer = new CoxTrainer();
        var info = trainer.Train(frame, "Days", new SurvivalOptions
        {
            EventColumn = "Failed",
            MaximumIterations = 60,
            L2Regularization = 0.001,
        });

        Assert.Equal(MlTask.SurvivalAnalysis, info.Task);
        Assert.Equal(["X1", "X2"], info.FeatureNames);
        var model = (CoxModel)trainer.Model;
        Assert.True(info.Metrics["CIndex"] > 0.7, $"C-index {info.Metrics["CIndex"]:F3} 未达到 0.7；系数=[{String.Join(",", model.Coefficients.Select(v => v.ToString("F4")))}]");
        Assert.True(info.Metrics["Events"] > 0);
        Assert.Equal(frame.RowCount, (Int32)info.Metrics["Samples"]);

        var high = new MlFrame().AddColumn("X1", [2.0]).AddColumn("X2", [0.0]);
        var low = new MlFrame().AddColumn("X1", [-2.0]).AddColumn("X2", [0.0]);
        var highPrediction = trainer.Predict(high);
        var lowPrediction = trainer.Predict(low);

        Assert.True(highPrediction.RiskScore > lowPrediction.RiskScore);
        Assert.Equal(highPrediction.SurvivalTimes.Length, highPrediction.SurvivalProbabilities.Length);
        Assert.Equal(0D, highPrediction.SurvivalTimes[0], 6);
        Assert.Equal(1D, highPrediction.SurvivalProbabilities[0], 6);
        for (var i = 1; i < highPrediction.SurvivalProbabilities.Length; i++)
        {
            Assert.True(highPrediction.SurvivalProbabilities[i] <= highPrediction.SurvivalProbabilities[i - 1] + 1e-9);
        }
        Assert.True(highPrediction.SurvivalProbabilities[^1] < lowPrediction.SurvivalProbabilities[^1]);
        Assert.Contains(events, e => e == 0);
    }

    [Fact]
    [DisplayName("Cox模型保存加载后风险分与生存曲线一致")]
    public void CoxTrainer_SaveAndLoad_PredictionsMatch()
    {
        var frame = CreateSurvivalFrame(120, out _);
        var trainer = new CoxTrainer();
        trainer.Train(frame, "Days", new SurvivalOptions { EventColumn = "Failed", MaximumIterations = 40 });

        using var ms = new MemoryStream();
        trainer.Model.Save(ms);
        ms.Position = 0;

        var model = new CoxModel();
        model.Load(ms);

        var features = frame.SelectColumns(["X1", "X2"]);
        var before = trainer.PredictBatch(features);
        var after = new CoxPredictor(model).PredictBatch(features);
        for (var i = 0; i < before.Count; i++)
        {
            Assert.Equal(before[i].RiskScore, after[i].RiskScore, 6);
            Assert.Equal(before[i].SurvivalProbabilities, after[i].SurvivalProbabilities);
        }
    }

    [Fact]
    [DisplayName("Cox训练缺少事件列或非法标记时抛出异常")]
    public void CoxTrainer_InvalidInput_Throws()
    {
        var frame = CreateSurvivalFrame(40, out _);
        var trainer = new CoxTrainer();

        Assert.Throws<ArgumentException>(() => trainer.Train(frame, "Days", new SurvivalOptions()));
        Assert.Throws<KeyNotFoundException>(() => trainer.Train(frame, "Days", new SurvivalOptions { EventColumn = "Missing" }));

        var invalid = new MlFrame()
            .AddColumn("X1", [1.0, 2.0, 3.0, 4.0])
            .AddColumn("Days", [10.0, 8.0, 6.0, 4.0])
            .AddColumn("Failed", [1.0, 0.0, 2.0, 1.0]);
        Assert.Throws<ArgumentException>(() => trainer.Train(invalid, "Days", new SurvivalOptions { EventColumn = "Failed" }));
    }

    private static MlFrame CreateSurvivalFrame(Int32 count, out Int32[] events)
    {
        var rand = new Random(20261128);
        var x1 = new Double[count];
        var x2 = new Double[count];
        var days = new Double[count];
        var failed = new Double[count];
        events = new Int32[count];
        for (var i = 0; i < count; i++)
        {
            x1[i] = NextGaussian(rand);
            x2[i] = NextGaussian(rand);
            var hazard = 0.15 * Math.Exp(1.5 * x1[i]);
            var eventTime = -Math.Log(Math.Max(1e-9, rand.NextDouble())) / hazard;
            var censorTime = 20 + rand.NextDouble() * 60;
            if (eventTime <= censorTime)
            {
                days[i] = eventTime;
                failed[i] = 1;
                events[i] = 1;
            }
            else
            {
                days[i] = censorTime;
                failed[i] = 0;
            }
        }

        return new MlFrame().AddColumn("X1", x1).AddColumn("X2", x2).AddColumn("Days", days).AddColumn("Failed", failed);
    }

    private static Double NextGaussian(Random rand)
    {
        var u1 = 1 - rand.NextDouble();
        var u2 = 1 - rand.NextDouble();

        return Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2);
    }
}
