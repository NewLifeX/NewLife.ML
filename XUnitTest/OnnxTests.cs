using System.ComponentModel;
using NewLife.ML;
using NewLife.ML.Onnx;
using Xunit;

namespace XUnitTest;

/// <summary>ONNX 推理适配测试</summary>
public class OnnxTests
{
    [Fact]
    [DisplayName("ONNX回归模型输出与线性函数一致")]
    public void Onnx_Regression_LinearFunction()
    {
        var info = new MlModelInfo
        {
            Name = "Linear",
            Task = MlTask.Regression,
            FeatureNames = ["X1", "X2"],
        };
        using var model = OnnxModel.LoadOnnx(GetModelPath(), info);
        var predictor = new OnnxPredictor(model);

        var frame = new MlFrame().AddColumn("X1", [1.0, 0.0]).AddColumn("X2", [0.0, 2.0]);
        var predictions = predictor.PredictBatch(frame);

        Assert.Equal(2, predictions.Count);
        Assert.Equal(3D, predictions[0].Value, 4);
        Assert.Equal(7D, predictions[1].Value, 4);
    }

    [Fact]
    [DisplayName("ONNX二分类把单输出当logit转概率")]
    public void Onnx_Binary_LogitToProbability()
    {
        var info = new MlModelInfo
        {
            Name = "Linear",
            Task = MlTask.BinaryClassification,
            FeatureNames = ["X1", "X2"],
        };
        using var model = OnnxModel.LoadOnnx(GetModelPath(), info);
        var predictor = new OnnxPredictor(model);

        var prediction = predictor.Predict(new MlFrame().AddColumn("X1", [1.0]).AddColumn("X2", [0.0]));

        Assert.Equal(2, prediction.Scores.Length);
        Assert.Equal(1D, prediction.Scores[0] + prediction.Scores[1], 6);
        Assert.Equal(1 / (1 + Math.Exp(-3)), prediction.Scores[1], 4);
        Assert.Equal(1, prediction.Label);
    }

    [Fact]
    [DisplayName("ONNX模型统一容器保存加载后预测一致")]
    public void Onnx_SaveAndLoad_PredictionsMatch()
    {
        var info = new MlModelInfo
        {
            Name = "Linear",
            Task = MlTask.Regression,
            FeatureNames = ["X1", "X2"],
        };
        using var source = OnnxModel.LoadOnnx(GetModelPath(), info);
        using var ms = new MemoryStream();
        source.Save(ms);
        ms.Position = 0;

        using var model = new OnnxModel();
        model.Load(ms);
        Assert.Equal(info.Name, model.Info.Name);
        Assert.Equal(info.FeatureNames, model.Info.FeatureNames);

        var frame = new MlFrame().AddColumn("X1", [2.0]).AddColumn("X2", [1.0]);
        Assert.Equal(new OnnxPredictor(source).Predict(frame).Value, new OnnxPredictor(model).Predict(frame).Value, 4);
        Assert.Equal(8D, new OnnxPredictor(model).Predict(frame).Value, 4);
    }

    [Fact]
    [DisplayName("ONNX缺少特征列或未知任务时抛出异常")]
    public void Onnx_InvalidInput_Throws()
    {
        var info = new MlModelInfo { Task = MlTask.Regression, FeatureNames = ["X1", "X2"] };
        using var model = OnnxModel.LoadOnnx(GetModelPath(), info);
        var predictor = new OnnxPredictor(model);

        Assert.Throws<ArgumentException>(() => predictor.Predict(new MlFrame().AddColumn("X1", [1.0])));

        info.Task = MlTask.Clustering;
        Assert.Throws<NotSupportedException>(() => predictor.Predict(new MlFrame().AddColumn("X1", [1.0]).AddColumn("X2", [1.0])));
    }

    private static String GetModelPath() => Path.Combine(AppContext.BaseDirectory, "Assets", "tiny_linear.onnx");
}
