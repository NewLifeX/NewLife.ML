using System.ComponentModel;
using NewLife.ML;
using NewLife.ML.Algorithms;
using Xunit;

namespace XUnitTest;

/// <summary>异常检测测试</summary>
public class AnomalyTests
{
    [Fact]
    [DisplayName("孤立森林把远离正常分布的样本判为异常")]
    public void IsolationForest_Outliers_Flagged()
    {
        var frame = CreateNormalFrame(120, out var outliers);
        var trainer = new IsolationForestTrainer();
        var info = trainer.Train(frame, null, new IsolationForestOptions
        {
            TreeCount = 80,
            SampleSize = 64,
            Contamination = 0.05,
            Seed = 7,
        });

        Assert.Equal(MlTask.AnomalyDetection, info.Task);
        Assert.True(info.Metrics["Threshold"] > 0);
        Assert.InRange(info.Metrics["ScoreMean"], 0, 1);

        var predictions = trainer.PredictBatch(frame);
        var flagged = 0;
        for (var i = outliers.Length - 3; i < outliers.Length; i++)
        {
            if (predictions[i].IsAnomaly) flagged++;
        }
        Assert.True(flagged >= 2, $"三个明显异常点只命中 {flagged} 个");
        Assert.All(predictions, p => Assert.InRange(p.AnomalyScore, 0, 1));
    }

    [Fact]
    [DisplayName("孤立森林模型保存加载后异常分一致")]
    public void IsolationForest_SaveAndLoad_ScoresMatch()
    {
        var frame = CreateNormalFrame(80, out _);
        var trainer = new IsolationForestTrainer();
        trainer.Train(frame, null, new IsolationForestOptions { TreeCount = 30, SampleSize = 40, Contamination = 0.05 });

        using var ms = new MemoryStream();
        trainer.Model.Save(ms);
        ms.Position = 0;

        var model = new IsolationForestModel();
        model.Load(ms);
        var before = trainer.PredictBatch(frame);
        var after = new IsolationForestPredictor(model).PredictBatch(frame);
        for (var i = 0; i < before.Count; i++)
        {
            Assert.Equal(before[i].AnomalyScore, after[i].AnomalyScore, 6);
            Assert.Equal(before[i].IsAnomaly, after[i].IsAnomaly);
        }
    }

    [Fact]
    [DisplayName("统计规则识别出明显离群点")]
    public void StatisticalAnomaly_Rules_DetectOutlier()
    {
        Double[] values = [1, 1, 1, 1, 1, 1, 1, 1, 1, 100];

        Assert.True(StatisticalAnomaly.Detect3Sigma(values)[9]);
        Assert.True(StatisticalAnomaly.DetectIqr(values)[9]);
        Assert.False(StatisticalAnomaly.Detect3Sigma(values)[0]);
        Assert.Equal(0D, StatisticalAnomaly.ZScore([2, 2, 2])[0], 6);

        var z = StatisticalAnomaly.MovingZScore([1, 1, 1, 1, 1, 50], 4);
        Assert.True(z[5] > 3, $"移动 Z 分数 {z[5]:F2} 未超过 3");
    }

    [Fact]
    [DisplayName("时序检测区分突增突降与漂移")]
    public void TemporalAnomaly_Detect_SpikeDropDrift()
    {
        var spike = new Double[41];
        spike[20] = 10;
        var spikePoints = TemporalAnomalyDetector.Detect(spike, 3);
        Assert.Contains(spikePoints, p => p.Index == 20 && p.Kind == TemporalAnomalyKind.Spike);

        var drop = new Double[41];
        drop[20] = -10;
        var dropPoints = TemporalAnomalyDetector.Detect(drop, 3);
        Assert.Contains(dropPoints, p => p.Index == 20 && p.Kind == TemporalAnomalyKind.Drop);

        var drift = new Double[60];
        for (var i = 30; i < drift.Length; i++) drift[i] = 5;
        var driftPoints = TemporalAnomalyDetector.Detect(drift, 3, driftWindow: 10);
        Assert.Contains(driftPoints, p => p.Kind == TemporalAnomalyKind.Drift);
    }

    [Fact]
    [DisplayName("异常指标计算PR-AUC与RecallAtK")]
    public void AnomalyMetrics_KnownValues()
    {
        Int32[] labels = [1, 0, 1, 0];
        Double[] scores = [0.9, 0.8, 0.7, 0.1];

        var auc = AnomalyMetrics.PrecisionRecallAUC(labels, scores);
        Assert.Equal(5D / 6, auc, 6);
        Assert.Equal(0.5, AnomalyMetrics.RecallAtK(labels, scores, 1), 6);
        Assert.Equal(0.5, AnomalyMetrics.RecallAtK(labels, scores, 2), 6);
        Assert.Equal(1D, AnomalyMetrics.RecallAtK(labels, scores, 3), 6);
        Assert.Equal(0D, AnomalyMetrics.PrecisionRecallAUC([0, 0], [0.9, 0.1]), 6);
        Assert.Throws<ArgumentException>(() => AnomalyMetrics.PrecisionRecallAUC([1], [0.1, 0.2]));
    }

    private static MlFrame CreateNormalFrame(Int32 count, out Double[] values)
    {
        var rand = new Random(20261128);
        var x1 = new Double[count + 3];
        var x2 = new Double[count + 3];
        for (var i = 0; i < count; i++)
        {
            x1[i] = rand.NextDouble();
            x2[i] = rand.NextDouble();
        }
        x1[count] = 10;
        x2[count] = 10;
        x1[count + 1] = 12;
        x2[count + 1] = 9;
        x1[count + 2] = 11;
        x2[count + 2] = 12;
        values = x1;

        return new MlFrame().AddColumn("X1", x1).AddColumn("X2", x2);
    }
}
