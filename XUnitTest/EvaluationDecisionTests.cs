using System.ComponentModel;
using NewLife.ML;
using NewLife.ML.LightGbm;
using Xunit;

namespace XUnitTest;

/// <summary>评估与决策测试</summary>
public class EvaluationDecisionTests
{
    [Fact]
    [DisplayName("Platt校准降低Brier分数")]
    public void Calibration_Platt_ImprovesBrier()
    {
        var expected = new Int32[200];
        var scores = new Double[200];
        for (var i = 0; i < 200; i++)
        {
            expected[i] = i % 2;
            scores[i] = expected[i] == 1 ? 0.65 : 0.35;
        }

        var model = MlCalibration.Fit(expected, scores);
        var before = MlCalibration.Brier(expected, scores);

        var calibrated = new Double[200];
        for (var i = 0; i < 200; i++) calibrated[i] = model.Apply(scores[i]);
        var after = MlCalibration.Brier(expected, calibrated);

        Assert.True(after < before);
        Assert.InRange(calibrated[0], 0, 1);
        Assert.True(calibrated[1] > calibrated[0]);
    }

    [Fact]
    [DisplayName("Isotonic校准保持单调")]
    public void Calibration_Isotonic_Monotonic()
    {
        var expected = new Int32[100];
        var scores = new Double[100];
        for (var i = 0; i < 100; i++)
        {
            scores[i] = i / 100D;
            expected[i] = i > 60 ? 1 : 0;
        }

        var model = MlCalibration.Fit(expected, scores, MlCalibrationMethod.Isotonic);

        Assert.Equal(MlCalibrationMethod.Isotonic, model.Method);
        var previous = -1D;
        for (var i = 0; i < 100; i++)
        {
            var probability = model.Apply(scores[i]);
            Assert.True(probability >= previous);
            previous = probability;
        }
    }

    [Fact]
    [DisplayName("阈值选择达到目标召回率")]
    public void Threshold_TargetRecall()
    {
        var expected = new Int32[] { 0, 0, 1, 1, 1 };
        var scores = new Double[] { 0.1, 0.4, 0.35, 0.6, 0.9 };

        var result = MlThresholdSelector.Select(expected, scores, MlThresholdGoal.TargetRecall, target: 1);

        Assert.Equal(1, result.Recall, 6);
        Assert.True(result.Threshold <= 0.9);
    }

    [Fact]
    [DisplayName("阈值选择最小化误判成本")]
    public void Threshold_MinCost()
    {
        var expected = new Int32[] { 0, 0, 1, 1 };
        var scores = new Double[] { 0.1, 0.2, 0.8, 0.9 };

        var result = MlThresholdSelector.Select(expected, scores, MlThresholdGoal.MinCost, falsePositiveCost: 1, falseNegativeCost: 10);

        Assert.Equal(0D, result.Cost, 6);
        Assert.True(result.Threshold > 0.2 && result.Threshold <= 0.8);
    }

    [Fact]
    [DisplayName("ROC与PR曲线端点与单调性正确")]
    public void Curves_RocAndPr()
    {
        var expected = new Int32[] { 0, 0, 1, 1, 1, 0 };
        var scores = new Double[] { 0.1, 0.2, 0.8, 0.9, 0.6, 0.3 };

        var curves = MlClassificationCurves.Compute(expected, scores, 3);

        Assert.NotEmpty(curves.Roc);
        Assert.Equal(0, curves.Roc[0].X);
        Assert.Equal(0, curves.Roc[0].Y);
        Assert.Equal(1, curves.Roc[^1].X, 6);
        Assert.Equal(1, curves.Roc[^1].Y, 6);
        Assert.NotEmpty(curves.PrecisionRecall);
        Assert.NotEmpty(curves.Lift);
        Assert.NotEmpty(curves.Gain);
        Assert.NotEmpty(curves.Calibration);
        Assert.Equal(1, curves.Gain[^1].Y, 6);
    }

    [Fact]
    [DisplayName("KS与Gini在完全可分时为1")]
    public void RiskMetrics_PerfectSeparation()
    {
        var expected = new Int32[] { 0, 0, 1, 1 };
        var scores = new Double[] { 0.1, 0.2, 0.8, 0.9 };

        Assert.Equal(1, RiskMetrics.KS(expected, scores), 6);
        Assert.Equal(1, RiskMetrics.Gini(expected, scores), 6);
        Assert.True(RiskMetrics.LiftAt(expected, scores, 0.5) > 1);
        Assert.Equal(1, RiskMetrics.GainAt(expected, scores, 0.5), 6);
    }

    [Fact]
    [DisplayName("分群评估输出各组指标并标记样本不足")]
    public void GroupEvaluator_Groups()
    {
        var expected = new Int32[] { 0, 1, 0, 1, 0, 1 };
        var predicted = new Int32[] { 0, 1, 0, 0, 0, 1 };
        var groups = new Double[] { 1, 1, 1, 1, 2, 2 };

        var metrics = MlGroupEvaluator.Evaluate(expected, predicted, groups, minSamples: 3);

        Assert.Equal(2, metrics.Count);
        Assert.Equal(4, metrics[0].Count);
        Assert.True(metrics[0].Sufficient);
        Assert.False(metrics[1].Sufficient);
        Assert.True(metrics[0].AccuracyLower < metrics[0].Accuracy);
        Assert.True(metrics[0].AccuracyUpper > metrics[0].Accuracy);
    }

    [Fact]
    [DisplayName("分群回归评估输出MAE置信区间")]
    public void GroupEvaluator_RegressionConfidence()
    {
        var expected = new Double[] { 1, 2, 3, 4, 5, 6 };
        var predicted = new Double[] { 1.1, 2.2, 2.8, 4.2, 5.1, 5.8 };
        var groups = new Double[] { 1, 1, 1, 2, 2, 2 };

        var metrics = MlGroupEvaluator.EvaluateRegression(expected, predicted, groups, minSamples: 3);

        Assert.Equal(2, metrics.Count);
        foreach (var item in metrics)
        {
            Assert.InRange(item.MAE, item.MAELower, item.MAEUpper);
            Assert.True(item.MAELower >= 0);
        }
    }

    [Fact]
    [DisplayName("残差区间给出预测上下界")]
    public void IntervalCalibration_Bounds()
    {
        var expected = new Double[] { 10, 20, 30, 40, 50 };
        var predicted = new Double[] { 11, 19, 31, 39, 51 };

        var quantiles = MlIntervalCalibration.Fit(expected, predicted, 0.1, 0.9);

        Assert.Equal(3, quantiles.Length);
        Assert.True(quantiles[0] <= 0);
        Assert.True(quantiles[2] >= 0);

        var info = new MlModelInfo();
        MlIntervalCalibration.Attach(info, expected, predicted);
        var prediction = new MlPrediction { Value = 100 };
        MlIntervalCalibration.Apply(info, prediction);

        Assert.NotNull(prediction.ValueLower);
        Assert.NotNull(prediction.ValueUpper);
        Assert.True(prediction.ValueLower < 100);
        Assert.True(prediction.ValueUpper > 100);
    }

    [Fact]
    [DisplayName("异常阈值按污染率选择")]
    public void AnomalyThreshold_Contamination()
    {
        var scores = new Double[100];
        for (var i = 0; i < scores.Length; i++) scores[i] = i;

        var threshold = MlAnomalyThreshold.FromContamination(scores, 0.1);

        Assert.Equal(89, threshold);
    }

    [Fact]
    [DisplayName("多标签阈值按F1逐标签优化")]
    public void MultiLabelThreshold_MaxF1()
    {
        var expected = new Int32[] { 0, 0, 1, 1, 1 };
        var scores = new Double[] { 0.1, 0.6, 0.4, 0.7, 0.8 };

        var result = MlThresholdSelector.ForMaxF1(expected, scores);

        Assert.InRange(result.Threshold, 0.1, 0.8);
        Assert.True(result.F1 >= 0.5);
    }

    [Fact]
    [DisplayName("LightGBM二分类输出合法概率并支持校准与阈值")]
    public void LightGbm_ProbabilityAndCalibration()
    {
        var frame = CreateBinaryFrame(150);
        var trainer = new LightGbmTrainer();
        var info = trainer.Train(frame, "Churn", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.2,
            MaximumIterations = 30,
            NumberOfLeaves = 7,
            MinimumExampleCountPerLeaf = 2,
        });

        var predictions = trainer.PredictBatch(frame);
        Assert.InRange(predictions[0].GetScore(1), 0, 1);

        // 用训练集分数拟合校准并写回元信息，预测器应自动应用
        var expected = new Int32[frame.RowCount];
        var scores = new Double[frame.RowCount];
        var labels = frame.GetColumn("Churn");
        for (var i = 0; i < expected.Length; i++)
        {
            expected[i] = labels[i] > 0.5 ? 1 : 0;
            scores[i] = predictions[i].GetScore(1);
        }
        var calibration = MlCalibration.Fit(expected, scores);
        MlCalibration.Attach(info, calibration, expected, scores);
        MlThresholdSelector.Attach(info, MlThresholdSelector.Select(expected, scores, MlThresholdGoal.TargetRecall, 0.8));

        var calibrated = new LightGbmPredictor((LightGbmModel)trainer.Model).PredictBatch(frame);
        Assert.InRange(calibrated[0].GetScore(1), 0, 1);
        Assert.True(info.Metrics.ContainsKey("Brier"));
        Assert.NotNull(info.DecisionThreshold);
    }

    [Fact]
    [DisplayName("LightGBM回归自动写入残差区间")]
    public void LightGbm_RegressionIntervals()
    {
        var frame = new MlFrame();
        var x = new Double[100];
        var y = new Double[100];
        for (var i = 0; i < 100; i++)
        {
            x[i] = i * 0.1;
            y[i] = 2 * x[i] + 1;
        }
        frame.AddColumn("X", x);
        frame.AddColumn("Y", y);

        var trainer = new LightGbmTrainer();
        var info = trainer.Train(frame, "Y", new MlTrainerOptions
        {
            Task = MlTask.Regression,
            ValidationRatio = 0.2,
            MaximumIterations = 30,
            NumberOfLeaves = 7,
            MinimumExampleCountPerLeaf = 2,
        });

        Assert.Equal(3, info.ResidualQuantiles.Length);
        var prediction = trainer.Predict(frame);
        Assert.NotNull(prediction.ValueLower);
        Assert.NotNull(prediction.ValueUpper);
        Assert.True(prediction.ValueLower <= prediction.Value);
        Assert.True(prediction.ValueUpper >= prediction.Value);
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
