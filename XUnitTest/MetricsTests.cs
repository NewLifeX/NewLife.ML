using System.ComponentModel;
using NewLife.ML;
using Xunit;

namespace XUnitTest;

/// <summary>评估指标测试</summary>
public class MetricsTests
{
    [Fact]
    [DisplayName("分类指标计算准确率与F1")]
    public void Classification_Compute_AccuracyAndF1()
    {
        var metrics = ClassificationMetrics.Compute([0, 1, 1, 0, 1, 1], [0, 1, 0, 0, 1, 1], 2);

        // 预测正确 5 条，正类 TP=3 FP=0 FN=1
        Assert.Equal(5D / 6, metrics.Accuracy, 6);
        Assert.Equal(1D, metrics.Precision, 6);
        Assert.Equal(0.75, metrics.Recall, 6);
        Assert.Equal(6D / 7, metrics.F1, 6);
        Assert.Equal(6, metrics.SampleCount);
        Assert.Equal(2, metrics.ClassCount);
    }

    [Fact]
    [DisplayName("分类指标计算混淆矩阵")]
    public void Classification_Compute_ConfusionMatrix()
    {
        var metrics = ClassificationMetrics.Compute([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0]);

        var matrix = metrics.ConfusionMatrix;
        Assert.Equal(3, matrix.GetLength(0));
        Assert.Equal(3, matrix.GetLength(1));
        Assert.Equal(1, matrix[0, 0]);
        Assert.Equal(1, matrix[0, 1]);
        Assert.Equal(0, matrix[1, 0]);
        Assert.Equal(2, matrix[1, 1]);
        Assert.Equal(1, matrix[2, 0]);
        Assert.Equal(0, matrix[2, 1]);
        Assert.Equal(1, matrix[2, 2]);
        Assert.Equal(4D / 6, metrics.Accuracy, 6);
    }

    [Fact]
    [DisplayName("二分类AUC完全可分时为1")]
    public void Classification_ComputeAUC_PerfectSeparation()
    {
        var auc = ClassificationMetrics.ComputeAUC([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]);

        Assert.Equal(1D, auc, 6);

        // 同分时按平均秩计算，正负样本各一条时恒为 0.5；完全反序时面积为 0
        Assert.Equal(0.5, ClassificationMetrics.ComputeAUC([0, 1], [0.5, 0.5]), 6);
        Assert.Equal(0D, ClassificationMetrics.ComputeAUC([0, 1], [0.9, 0.1]), 6);
    }

    [Fact]
    [DisplayName("回归指标计算MAE与RMSE")]
    public void Regression_Compute_MaeAndRmse()
    {
        var metrics = RegressionMetrics.Compute([1, 2, 3, 4], [1.5, 2, 3, 4.5]);

        Assert.Equal(0.25, metrics.MAE, 6);
        Assert.Equal(0.125, metrics.MSE, 6);
        Assert.Equal(Math.Sqrt(0.125), metrics.RMSE, 6);
        Assert.Equal(0.9, metrics.R2, 6);
        Assert.Equal(4, metrics.SampleCount);
    }

    [Fact]
    [DisplayName("回归指标样本数不一致时抛出异常")]
    public void Regression_Compute_Mismatch_Throws()
    {
        Assert.Throws<ArgumentException>(() => RegressionMetrics.Compute([1, 2], [1]));
    }
}
