using System.ComponentModel;
using NewLife.ML;
using NewLife.ML.Algorithms;
using Xunit;

namespace XUnitTest;

/// <summary>模型解释测试</summary>
public class ExplainabilityTests
{
    [Fact]
    [DisplayName("置换重要性识别出真正有用的特征")]
    public void PermutationImportance_IdentifiesUsefulFeature()
    {
        var frame = CreateFrame(200);
        var trainer = new LinearRegressionTrainer();
        var info = trainer.Train(frame, "Y", new MlTrainerOptions { Task = MlTask.Regression, ValidationRatio = 0 });

        var importance = MlExplainer.PermutationImportance(trainer, frame, "Y", MlTask.Regression);

        Assert.Equal(2, importance.Count);
        Assert.Equal("X1", importance[0].FeatureName);
        Assert.True(importance[0].Importance > 0.5, $"X1 重要性 {importance[0].Importance:F3} 过低；基线={importance[0].Baseline:F3}，X2={importance[1].Importance:F3}，X2基线={importance[1].Baseline:F3}");
        Assert.True(importance[0].Importance > importance[1].Importance);
        Assert.True(info.Metrics["R2"] > 0.99);
    }

    [Fact]
    [DisplayName("部分依赖曲线随线性特征单调上升")]
    public void PartialDependence_LinearFeature_MonotonicIncrease()
    {
        var frame = CreateFrame(100);
        var trainer = new LinearRegressionTrainer();
        trainer.Train(frame, "Y", new MlTrainerOptions { Task = MlTask.Regression, ValidationRatio = 0 });

        var curve = MlExplainer.PartialDependence(trainer, frame, "X1", MlTask.Regression, gridPoints: 5);

        Assert.Equal(5, curve.Count);
        for (var i = 1; i < curve.Count; i++)
        {
            Assert.True(curve[i].Prediction > curve[i - 1].Prediction, $"第 {i} 点未上升");
            Assert.True(curve[i].Value > curve[i - 1].Value);
        }
    }

    [Fact]
    [DisplayName("单样本贡献指出推高预测的特征")]
    public void ExplainSample_PositiveFeature_PositiveContribution()
    {
        var frame = CreateFrame(100);
        var trainer = new LinearRegressionTrainer();
        trainer.Train(frame, "Y", new MlTrainerOptions { Task = MlTask.Regression, ValidationRatio = 0 });

        var sample = new MlFrame().AddColumn("X1", [4.0]).AddColumn("X2", [0.0]);
        var contributions = MlExplainer.ExplainSample(trainer, frame, sample, MlTask.Regression, "Y", samples: 20);

        var x1 = contributions.Single(c => c.FeatureName == "X1");
        var x2 = contributions.Single(c => c.FeatureName == "X2");
        Assert.True(x1.Contribution > 5, $"X1 贡献 {x1.Contribution:F3} 未体现正向作用");
        Assert.True(Math.Abs(x2.Contribution) < Math.Abs(x1.Contribution));
    }

    [Fact]
    [DisplayName("解释结果按模型版本保存并读回")]
    public void Explanation_SaveAndLoad_RoundTrip()
    {
        var frame = CreateFrame(80);
        var trainer = new LinearRegressionTrainer();
        var info = trainer.Train(frame, "Y", new MlTrainerOptions { Task = MlTask.Regression, ValidationRatio = 0 });

        var explanation = MlExplainer.Explain(info, trainer, frame, "Y", MlTask.Regression);
        var path = Path.Combine(AppContext.BaseDirectory, $"explanation-{Guid.NewGuid():N}.json");
        try
        {
            explanation.Save(path);
            var loaded = MlExplanation.Load(path);

            Assert.Equal(info.Name, loaded.ModelName);
            Assert.Equal(info.Version, loaded.ModelVersion);
            Assert.Equal(MlTask.Regression, loaded.Task);
            Assert.Equal(explanation.FeatureImportance.Count, loaded.FeatureImportance.Count);
            Assert.Equal(explanation.FeatureImportance[0].FeatureName, loaded.FeatureImportance[0].FeatureName);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    [DisplayName("可解释分析遇到不支持的任务抛出异常")]
    public void PermutationImportance_UnsupportedTask_Throws()
    {
        var frame = CreateFrame(20);
        var trainer = new LinearRegressionTrainer();
        trainer.Train(frame, "Y", new MlTrainerOptions { Task = MlTask.Regression, ValidationRatio = 0 });

        Assert.Throws<NotSupportedException>(() => MlExplainer.PermutationImportance(trainer, frame, "Y", MlTask.Clustering));
        Assert.Throws<KeyNotFoundException>(() => MlExplainer.PermutationImportance(trainer, frame, "Missing", MlTask.Regression));
    }

    private static MlFrame CreateFrame(Int32 count)
    {
        var rand = new Random(20261128);
        var x1 = new Double[count];
        var x2 = new Double[count];
        var y = new Double[count];
        for (var i = 0; i < count; i++)
        {
            x1[i] = rand.NextDouble() * 10 - 5;
            x2[i] = rand.NextDouble() * 2 - 1;
            y[i] = 2 * x1[i] + 0.01 * x2[i];
        }

        return new MlFrame().AddColumn("X1", x1).AddColumn("X2", x2).AddColumn("Y", y);
    }
}
