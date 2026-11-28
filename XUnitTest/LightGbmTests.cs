using System.ComponentModel;
using System.Reflection;
using NewLife.ML;
using NewLife.ML.LightGbm;
using Xunit;

namespace XUnitTest;

/// <summary>LightGBM 适配包端到端测试</summary>
public class LightGbmTests
{
    [Fact]
    [DisplayName("LightGBM二分类端到端训练后准确率超过0.9")]
    public void Binary_EndToEnd_AccuracyAboveThreshold()
    {
        var frame = CreateBinaryFrame(200);

        var trainer = new LightGbmTrainer();
        var info = trainer.Train(frame, "Churn", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0,
            MaximumIterations = 60,
            LearningRate = 0.2,
            NumberOfLeaves = 15,
            MinimumExampleCountPerLeaf = 5,
        });

        Assert.Equal(MlTask.BinaryClassification, info.Task);
        Assert.Equal("Churn", info.Name);
        Assert.Equal(["X1", "X2"], info.FeatureNames);
        Assert.Equal(["C0", "C1"], info.LabelNames);
        Assert.True(info.Metrics.ContainsKey("AUC"));

        var accuracy = info.Metrics["Accuracy"];
        Assert.True(accuracy > 0.9, $"准确率 {accuracy:F3} 未达到 0.9");

        var predictions = trainer.PredictBatch(frame);
        Assert.Equal(frame.RowCount, predictions.Count);
        Assert.True(predictions[0].Scores.Length == 2);
        Assert.Equal(1D, predictions[0].GetScore(0) + predictions[0].GetScore(1), 6);
    }

    [Fact]
    [DisplayName("LightGBM回归端到端训练后R2超过0.9")]
    public void Regression_EndToEnd_R2AboveThreshold()
    {
        var frame = CreateRegressionFrame(200);

        var trainer = new LightGbmTrainer();
        var info = trainer.Train(frame, "Y", new MlTrainerOptions
        {
            Task = MlTask.Regression,
            ValidationRatio = 0,
            MaximumIterations = 100,
            LearningRate = 0.2,
            NumberOfLeaves = 31,
            MinimumExampleCountPerLeaf = 5,
        });

        Assert.Equal(MlTask.Regression, info.Task);
        Assert.Equal(["X"], info.FeatureNames);
        Assert.Empty(info.LabelNames);
        Assert.True(info.Metrics.ContainsKey("RMSE"));

        var r2 = info.Metrics["R2"];
        Assert.True(r2 > 0.9, $"R2 {r2:F3} 未达到 0.9");

        var predictions = trainer.PredictBatch(frame);
        Assert.Equal(frame.RowCount, predictions.Count);
        Assert.True(predictions[0].Value > 1);
    }

    [Fact]
    [DisplayName("LightGBM多分类端到端训练后准确率超过0.9")]
    public void Multiclass_EndToEnd_AccuracyAboveThreshold()
    {
        var frame = CreateMulticlassFrame(300);

        var trainer = new LightGbmTrainer();
        var info = trainer.Train(frame, "Label", new MlTrainerOptions
        {
            Task = MlTask.MulticlassClassification,
            LabelNames = ["Low", "Middle", "High"],
            ValidationRatio = 0,
            MaximumIterations = 60,
            LearningRate = 0.3,
            NumberOfLeaves = 15,
            MinimumExampleCountPerLeaf = 5,
        });

        Assert.Equal(3, info.LabelNames.Length);
        Assert.Equal(["Low", "Middle", "High"], info.LabelNames);

        var accuracy = info.Metrics["Accuracy"];
        Assert.True(accuracy > 0.9, $"准确率 {accuracy:F3} 未达到 0.9");

        var predictions = trainer.PredictBatch(frame);
        Assert.Equal(3, predictions[0].Scores.Length);
    }

    [Fact]
    [DisplayName("二分类模型保存加载后预测保持一致")]
    public void Binary_SaveAndLoad_PredictionsMatch()
    {
        var frame = CreateBinaryFrame(200);
        var trainer = new LightGbmTrainer();
        var info = trainer.Train(frame, "Churn", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.2,
            MaximumIterations = 60,
            LearningRate = 0.2,
            NumberOfLeaves = 15,
            MinimumExampleCountPerLeaf = 5,
        });

        using var ms = new MemoryStream();
        trainer.Model.Save(ms);
        Assert.True(ms.Length > 0);

        ms.Position = 0;
        var model = new LightGbmModel();
        model.Load(ms);

        Assert.True(model.IsLoaded);
        Assert.Equal(info.Name, model.Info.Name);
        Assert.Equal(info.Task, model.Info.Task);
        Assert.Equal(info.FeatureNames, model.Info.FeatureNames);
        Assert.Equal(info.Metrics["Accuracy"], model.Info.Metrics["Accuracy"], 6);

        var predictor = new LightGbmPredictor(model);
        var before = trainer.PredictBatch(frame);
        var after = predictor.PredictBatch(frame);
        Assert.Equal(before.Count, after.Count);
        for (var i = 0; i < before.Count; i++)
        {
            Assert.Equal(before[i].Label, after[i].Label);
            Assert.Equal(before[i].Scores[1], after[i].Scores[1], 6);
        }
    }

    [Fact]
    [DisplayName("回归模型保存到文件后重新加载预测一致")]
    public void Regression_SaveToFile_PredictionsMatch()
    {
        var frame = CreateRegressionFrame(120);
        var trainer = new LightGbmTrainer();
        trainer.Train(frame, "Y", new MlTrainerOptions
        {
            Task = MlTask.Regression,
            ValidationRatio = 0,
            MaximumIterations = 60,
            LearningRate = 0.2,
            NumberOfLeaves = 15,
            MinimumExampleCountPerLeaf = 5,
        });

        var path = Path.Combine(AppContext.BaseDirectory, $"newlife-ml-{Guid.NewGuid():N}.model");
        try
        {
            trainer.Model.Save(path);

            var model = new LightGbmModel();
            model.Load(path);
            var before = trainer.PredictBatch(frame);
            var after = new LightGbmPredictor(model).PredictBatch(frame);
            for (var i = 0; i < before.Count; i++) Assert.Equal(before[i].Value, after[i].Value, 4);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    [DisplayName("缺少特征列时预测抛出异常")]
    public void Predict_MissingFeature_Throws()
    {
        var frame = CreateBinaryFrame(80);
        var trainer = new LightGbmTrainer();
        trainer.Train(frame, "Churn", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0,
            MaximumIterations = 30,
        });

        var sample = new MlFrame().AddColumn("X1", [0.5]);
        Assert.Throws<ArgumentException>(() => trainer.Predict(sample));
    }

    [Fact]
    [DisplayName("多分类标签越界或非整数时抛出异常")]
    public void Multiclass_InvalidLabels_Throw()
    {
        var outOfRange = new MlFrame()
            .AddColumn("X", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .AddColumn("Label", [0.0, 1.0, 2.0, 0.0, 1.0, 3.0]);
        var ex = Assert.Throws<ArgumentException>(() => new LightGbmTrainer().Train(outOfRange, "Label", new MlTrainerOptions
        {
            Task = MlTask.MulticlassClassification,
            LabelNames = ["A", "B", "C"],
            ValidationRatio = 0,
        }));
        Assert.Contains("超出类别数", ex.Message);

        var fractional = new MlFrame()
            .AddColumn("X", [1.0, 2.0, 3.0, 4.0])
            .AddColumn("Label", [0.0, 1.0, 1.5, 2.0]);
        var ex2 = Assert.Throws<ArgumentException>(() => new LightGbmTrainer().Train(fractional, "Label", new MlTrainerOptions
        {
            Task = MlTask.MulticlassClassification,
            ValidationRatio = 0,
        }));
        Assert.Contains("必须为整数", ex2.Message);
    }

    [Fact]
    [DisplayName("适配包公共API不暴露Microsoft.ML类型")]
    public void Adapter_PublicApi_HasNoMicrosoftMlTypes()
    {
        var assembly = typeof(LightGbmTrainer).Assembly;
        var offenders = new List<String>();
        foreach (var type in assembly.GetExportedTypes())
        {
            CheckType(type, offenders);
            foreach (var method in type.GetMethods(BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly))
            {
                CheckType(method.ReturnType, offenders);
                foreach (var parameter in method.GetParameters()) CheckType(parameter.ParameterType, offenders);
            }
            foreach (var property in type.GetProperties(BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly)) CheckType(property.PropertyType, offenders);
            foreach (var field in type.GetFields(BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly)) CheckType(field.FieldType, offenders);
            foreach (var constructor in type.GetConstructors(BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly))
            {
                foreach (var parameter in constructor.GetParameters()) CheckType(parameter.ParameterType, offenders);
            }
        }

        Assert.Empty(offenders);
    }

    private static void CheckType(Type type, List<String> offenders)
    {
        if (type == null) return;
        if (type.IsByRef || type.IsArray || type.IsPointer)
        {
            CheckType(type.GetElementType(), offenders);

            return;
        }
        if (type.IsGenericType)
        {
            foreach (var argument in type.GetGenericArguments()) CheckType(argument, offenders);
        }
        if (type.Namespace != null && type.Namespace.StartsWith("Microsoft.ML", StringComparison.Ordinal)) offenders.Add(type.FullName ?? type.Name);
    }

    #region 合成数据
    private static MlFrame CreateBinaryFrame(Int32 count)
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

        return new MlFrame().AddColumn("X1", x1).AddColumn("X2", x2).AddColumn("Churn", label);
    }

    private static MlFrame CreateRegressionFrame(Int32 count)
    {
        var rand = new Random(20261128);
        var x = new Double[count];
        var y = new Double[count];
        for (var i = 0; i < count; i++)
        {
            x[i] = rand.NextDouble() * 10 - 5;
            y[i] = 2 * x[i] + 1;
        }

        return new MlFrame().AddColumn("X", x).AddColumn("Y", y);
    }

    private static MlFrame CreateMulticlassFrame(Int32 count)
    {
        var rand = new Random(20261128);
        var x1 = new Double[count];
        var x2 = new Double[count];
        var label = new Double[count];
        for (var i = 0; i < count; i++)
        {
            var c = i % 3;
            label[i] = c;
            x1[i] = c * 3 + rand.NextDouble() * 0.5;
            x2[i] = rand.NextDouble();
        }

        return new MlFrame().AddColumn("X1", x1).AddColumn("X2", x2).AddColumn("Label", label);
    }
    #endregion
}
