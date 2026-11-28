using System.ComponentModel;
using NewLife.ML;
using NewLife.ML.LightGbm;
using Xunit;

namespace XUnitTest;

/// <summary>特征工程测试</summary>
public class FeatureEngineeringTests
{
    [Fact]
    [DisplayName("均值填充缺失值并生成缺失标记")]
    public void FillMissing_Mean_WithIndicator()
    {
        var frame = new MlFrame()
            .AddColumn("X", [1.0, Double.NaN, 3.0, Double.NaN, 5.0])
            .AddColumn("Target", [0.0, 1.0, 0.0, 1.0, 0.0]);
        var step = MlFeatureStep.FillMissing(MlFillStrategy.Mean);
        step.AddMissingIndicator = true;
        step.TargetColumn = "Target";

        var result = new MlFeaturePipeline { TargetColumn = "Target" }.Add(step).FitTransform(frame);

        Assert.Equal(3D, result.GetColumn("X")[1], 6);
        Assert.Equal([0D, 1D, 0D, 1D, 0D], result.GetColumn("X_Missing"));
        Assert.Equal(frame.GetColumn("Target"), result.GetColumn("Target"));
    }

    [Fact]
    [DisplayName("前向填充沿用上一个有效值")]
    public void FillMissing_Forward_CarriesLastValue()
    {
        var frame = new MlFrame().AddColumn("X", [2.0, Double.NaN, Double.NaN, 8.0]);
        var result = new MlFeaturePipeline().Add(MlFeatureStep.FillMissing(MlFillStrategy.Forward, "X")).FitTransform(frame);

        Assert.Equal([2D, 2D, 2D, 8D], result.GetColumn("X"));
    }

    [Fact]
    [DisplayName("标准化与归一化结果符合定义")]
    public void Scale_StandardizeAndMinMax()
    {
        var frame = new MlFrame().AddColumn("X", [1.0, 2.0, 3.0, 4.0]);

        var standard = new MlFeaturePipeline().Add(MlFeatureStep.Scale(MlScalerKind.Standardize, "X")).FitTransform(frame).GetColumn("X");
        Assert.Equal(0D, standard.Average(), 6);
        Assert.Equal(1D, Math.Sqrt(standard.Select(v => v * v).Average()), 6);

        var scaled = new MlFeaturePipeline().Add(MlFeatureStep.Scale(MlScalerKind.MinMax, "X")).FitTransform(frame).GetColumn("X");
        Assert.Equal(0D, scaled[0], 6);
        Assert.Equal(1D, scaled[3], 6);
        Assert.Equal(1D / 3, scaled[1], 6);
    }

    [Fact]
    [DisplayName("等频分箱把连续值转成箱号")]
    public void Binning_Quantile_BinIndexes()
    {
        var frame = new MlFrame().AddColumn("X", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        var result = new MlFeaturePipeline().Add(MlFeatureStep.Binning(4, "X")).FitTransform(frame);

        var values = result.GetColumn("X");
        Assert.Equal(0D, values[0], 6);
        Assert.Equal(3D, values[7], 6);
        Assert.All(values, v => Assert.InRange(v, 0, 3));
    }

    [Fact]
    [DisplayName("序号编码与独热编码按类别取值展开")]
    public void Encoding_OrdinalAndOneHot()
    {
        var frame = new MlFrame().AddColumn("Color", [2.0, 0.0, 1.0, 2.0]);

        var ordinal = new MlFeaturePipeline().Add(MlFeatureStep.Encode(MlEncodingKind.Ordinal, "Color")).FitTransform(frame);
        Assert.Equal([2D, 0D, 1D, 2D], ordinal.GetColumn("Color"));

        var oneHot = new MlFeaturePipeline().Add(MlFeatureStep.Encode(MlEncodingKind.OneHot, "Color")).FitTransform(frame);
        Assert.Equal(["Color_0", "Color_1", "Color_2"], oneHot.ColumnNames);
        Assert.Equal([0D, 1D, 0D, 0D], oneHot.GetColumn("Color_0"));
        Assert.Equal([1D, 0D, 0D, 1D], oneHot.GetColumn("Color_2"));
    }

    [Fact]
    [DisplayName("目标编码用类别目标均值替换")]
    public void Encoding_Target_UsesTargetMean()
    {
        var frame = new MlFrame()
            .AddColumn("City", [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
            .AddColumn("Churn", [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
        var step = MlFeatureStep.Encode(MlEncodingKind.Target, "City");
        var pipeline = new MlFeaturePipeline { TargetColumn = "Churn" }.Add(step);

        var result = pipeline.FitTransform(frame);
        var values = result.GetColumn("City");
        Assert.Equal(1D / 3, values[0], 6);
        Assert.Equal(1D, values[3], 6);
    }

    [Fact]
    [DisplayName("WOE编码与IV值反映特征区分度")]
    public void Woe_Compute_InformationValue()
    {
        var frame = new MlFrame()
            .AddColumn("Score", [1.0, 2.0, 3.0, 8.0, 9.0, 10.0])
            .AddColumn("Bad", [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        var pipeline = new MlFeaturePipeline().Add(MlFeatureStep.Woe("Bad", 2, "Score"));

        var result = pipeline.FitTransform(frame);

        Assert.True(pipeline.Steps[0].InformationValues[0] > 0.5, $"IV {pipeline.Steps[0].InformationValues[0]:F2} 过低");
        Assert.True(result.GetColumn("Score")[0] > 0);
        Assert.True(result.GetColumn("Score")[5] < 0);
    }

    [Fact]
    [DisplayName("特征变换链可序列化并随模型自动重放")]
    public void Pipeline_AttachToModel_ReplaysOnPredict()
    {
        var frame = CreateRawFrame(160);
        var pipeline = new MlFeaturePipeline { TargetColumn = "Churn" }
            .Add(MlFeatureStep.FillMissing(MlFillStrategy.Mean))
            .Add(MlFeatureStep.Scale(MlScalerKind.Standardize))
            .Add(MlFeatureStep.Encode(MlEncodingKind.Ordinal, "Channel"));
        var transformed = pipeline.FitTransform(frame);

        var trainer = new LightGbmTrainer();
        trainer.Train(transformed, "Churn", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0,
            MaximumIterations = 60,
            LearningRate = 0.3,
            NumberOfLeaves = 15,
            MinimumExampleCountPerLeaf = 5,
        });

        // 先保存不含变换链的模型，用于与"手工变换后预测"对比
        using var ms = new MemoryStream();
        trainer.Model.Save(ms);

        pipeline.AttachTo(trainer.Info);
        var fromRaw = trainer.PredictBatch(frame);

        ms.Position = 0;
        var rawModel = new LightGbmModel();
        rawModel.Load(ms);
        var fromTransformed = new LightGbmPredictor(rawModel).PredictBatch(transformed);
        Assert.Equal(fromRaw.Count, fromTransformed.Count);
        for (var i = 0; i < fromRaw.Count; i++) Assert.Equal(fromRaw[i].GetScore(1), fromTransformed[i].GetScore(1), 6);

        var json = pipeline.ToJsonText();
        var restored = MlFeaturePipeline.FromJson(json);
        Assert.Equal(pipeline.Steps.Count, restored.Steps.Count);
        Assert.Equal(pipeline.Steps[0].FillValues, restored.Steps[0].FillValues);
        Assert.Equal(MlFeaturePipeline.FromModelInfo(trainer.Info).Steps.Count, pipeline.Steps.Count);
    }

    private static MlFrame CreateRawFrame(Int32 count)
    {
        var rand = new Random(20261128);
        var x = new Double[count];
        var channel = new Double[count];
        var churn = new Double[count];
        for (var i = 0; i < count; i++)
        {
            x[i] = rand.NextDouble() * 10;
            channel[i] = i % 3;
            churn[i] = x[i] + channel[i] > 6 ? 1 : 0;
        }
        x[0] = Double.NaN;

        return new MlFrame().AddColumn("X", x).AddColumn("Channel", channel).AddColumn("Churn", churn);
    }
}
