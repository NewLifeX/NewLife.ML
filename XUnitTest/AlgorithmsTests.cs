using System.ComponentModel;
using NewLife.ML;
using NewLife.ML.Algorithms;
using Xunit;

namespace XUnitTest;

/// <summary>纯托管线性模型测试</summary>
public class AlgorithmsTests
{
    [Fact]
    [DisplayName("线性回归拟合线性关系R2超过0.99")]
    public void LinearRegression_LinearRelation_R2AboveThreshold()
    {
        var frame = CreateLinearFrame(200);
        var trainer = new LinearRegressionTrainer();
        var info = trainer.Train(frame, "Y", new MlTrainerOptions
        {
            Task = MlTask.Regression,
            ValidationRatio = 0.2,
            L2Regularization = 0,
        });

        Assert.Equal(MlTask.Regression, info.Task);
        Assert.Equal(["X1", "X2"], info.FeatureNames);
        Assert.True(info.Metrics["R2"] > 0.99, $"R2 {info.Metrics["R2"]:F4} 未达到 0.99");

        var prediction = trainer.Predict(frame.Subset([0]));
        Assert.Equal(2 * frame.GetColumn("X1")[0] + 3 * frame.GetColumn("X2")[0] + 1, prediction.Value, 4);
    }

    [Fact]
    [DisplayName("线性回归模型保存加载后预测保持一致")]
    public void LinearRegression_SaveAndLoad_PredictionsMatch()
    {
        var frame = CreateLinearFrame(120);
        var trainer = new LinearRegressionTrainer();
        trainer.Train(frame, "Y", new MlTrainerOptions { Task = MlTask.Regression, ValidationRatio = 0 });

        using var ms = new MemoryStream();
        trainer.Model.Save(ms);
        ms.Position = 0;

        var model = new LinearRegressionModel();
        model.Load(ms);

        Assert.Equal(trainer.Info.Name, model.Info.Name);
        Assert.Equal(trainer.Info.FeatureNames, model.Info.FeatureNames);
        Assert.Equal(2, model.Coefficients.Length);

        var before = trainer.PredictBatch(frame);
        var after = new LinearRegressionPredictor(model).PredictBatch(frame);
        Assert.Equal(before.Count, after.Count);
        for (var i = 0; i < before.Count; i++) Assert.Equal(before[i].Value, after[i].Value, 6);
    }

    [Fact]
    [DisplayName("线性回归遇到非回归任务抛出异常")]
    public void LinearRegression_WrongTask_Throws()
    {
        var frame = CreateLinearFrame(50);

        Assert.Throws<ArgumentException>(() => new LinearRegressionTrainer().Train(frame, "Y", new MlTrainerOptions { Task = MlTask.BinaryClassification }));
    }

    [Fact]
    [DisplayName("逻辑回归二分类准确率超过0.95")]
    public void LogisticRegression_SeparableData_AccuracyAboveThreshold()
    {
        var frame = CreateLogisticFrame(300);
        var trainer = new LogisticRegressionTrainer();
        var info = trainer.Train(frame, "Label", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.2,
            MaximumIterations = 50,
            L2Regularization = 0.001,
        });

        Assert.Equal(MlTask.BinaryClassification, info.Task);
        Assert.True(info.Metrics["Accuracy"] > 0.95, $"准确率 {info.Metrics["Accuracy"]:F3} 未达到 0.95");
        Assert.True(info.Metrics["AUC"] > 0.95, $"AUC {info.Metrics["AUC"]:F3} 未达到 0.95");

        var prediction = trainer.Predict(frame.Subset([0]));
        Assert.Equal(1D, prediction.GetScore(0) + prediction.GetScore(1), 6);
        Assert.InRange(prediction.GetScore(1), 0, 1);
    }

    [Fact]
    [DisplayName("逻辑回归模型保存加载后预测保持一致")]
    public void LogisticRegression_SaveAndLoad_PredictionsMatch()
    {
        var frame = CreateLogisticFrame(120);
        var trainer = new LogisticRegressionTrainer();
        trainer.Train(frame, "Label", new MlTrainerOptions { Task = MlTask.BinaryClassification, ValidationRatio = 0 });

        using var ms = new MemoryStream();
        trainer.Model.Save(ms);
        ms.Position = 0;

        var model = new LogisticRegressionModel();
        model.Load(ms);
        Assert.Equal(trainer.Info.FeatureNames, model.Info.FeatureNames);

        var before = trainer.PredictBatch(frame);
        var after = new LogisticRegressionPredictor(model).PredictBatch(frame);
        Assert.Equal(before.Count, after.Count);
        for (var i = 0; i < before.Count; i++)
        {
            Assert.Equal(before[i].Label, after[i].Label);
            Assert.Equal(before[i].GetScore(1), after[i].GetScore(1), 6);
        }
    }

    [Fact]
    [DisplayName("逻辑回归遇到非法标签抛出异常")]
    public void LogisticRegression_InvalidLabel_Throws()
    {
        var frame = new MlFrame()
            .AddColumn("X", [1.0, 2.0, 3.0])
            .AddColumn("Label", [0.0, 0.5, 1.0]);

        Assert.Throws<ArgumentException>(() => new LogisticRegressionTrainer().Train(frame, "Label", new MlTrainerOptions { Task = MlTask.BinaryClassification, ValidationRatio = 0 }));
    }

    [Fact]
    [DisplayName("交叉验证返回每折指标与均值标准差")]
    public void CrossValidation_LinearRegression_ReturnsFoldsAndSummary()
    {
        var frame = CreateLinearFrame(120);
        var result = MlCrossValidation.Run(
            () => new LinearRegressionTrainer(),
            frame,
            "Y",
            new MlTrainerOptions { Task = MlTask.Regression, L2Regularization = 0 },
            folds: 3,
            seed: 7);

        Assert.Equal(3, result.Folds);
        Assert.Equal(3, result.FoldMetrics.Count);
        Assert.True(result.Mean["R2"] > 0.99, $"R2 均值 {result.Mean["R2"]:F4} 未达到 0.99");
        Assert.True(result.StandardDeviation["R2"] >= 0);
        Assert.True(result.Mean["MAE"] < 1e-6);
    }

    [Fact]
    [DisplayName("交叉验证要求训练器同时实现预测器")]
    public void CrossValidation_TrainerWithoutPredictor_Throws()
    {
        var frame = CreateLinearFrame(40);

        Assert.Throws<InvalidOperationException>(() => MlCrossValidation.Run(
            () => new TrainOnly(),
            frame,
            "Y",
            new MlTrainerOptions { Task = MlTask.Regression },
            folds: 2));
    }

    [Fact]
    [DisplayName("样本数不足折数两倍时交叉验证抛出异常")]
    public void CrossValidation_TooFewRows_Throws()
    {
        var frame = CreateLinearFrame(5);

        Assert.Throws<ArgumentException>(() => MlCrossValidation.Run(
            () => new LinearRegressionTrainer(),
            frame,
            "Y",
            new MlTrainerOptions { Task = MlTask.Regression },
            folds: 5));
    }

    private static MlFrame CreateLinearFrame(Int32 count)
    {
        var rand = new Random(20261128);
        var x1 = new Double[count];
        var x2 = new Double[count];
        var y = new Double[count];
        for (var i = 0; i < count; i++)
        {
            x1[i] = rand.NextDouble() * 10 - 5;
            x2[i] = rand.NextDouble() * 4 - 2;
            y[i] = 2 * x1[i] + 3 * x2[i] + 1;
        }

        return new MlFrame().AddColumn("X1", x1).AddColumn("X2", x2).AddColumn("Y", y);
    }

    private static MlFrame CreateLogisticFrame(Int32 count)
    {
        var rand = new Random(20261128);
        var x1 = new Double[count];
        var x2 = new Double[count];
        var label = new Double[count];
        for (var i = 0; i < count; i++)
        {
            x1[i] = rand.NextDouble() * 4 - 2;
            x2[i] = rand.NextDouble() * 4 - 2;
            label[i] = x1[i] + x2[i] > 0 ? 1 : 0;
        }

        return new MlFrame().AddColumn("X1", x1).AddColumn("X2", x2).AddColumn("Label", label);
    }

    private sealed class TrainOnly : IMlTrainer
    {
        public MlModelInfo Train(MlFrame frame, String labelColumn, MlTrainerOptions options) => new();
    }
}
