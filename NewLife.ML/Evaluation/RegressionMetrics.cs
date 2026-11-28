namespace NewLife.ML;

/// <summary>回归评估指标</summary>
/// <remarks><see cref="R2"/> 越接近 1 越好，0 表示与直接取均值相当，负数表示比均值还差</remarks>
/// <example>
/// <code>
/// var metrics = RegressionMetrics.Compute([1, 2, 3], [1.1, 1.9, 3.2]);
/// Console.WriteLine($"MAE={metrics.MAE:F3} R2={metrics.R2:F3}");
/// </code>
/// </example>
public class RegressionMetrics
{
    /// <summary>平均绝对误差</summary>
    public Double MAE { get; set; }

    /// <summary>均方误差</summary>
    public Double MSE { get; set; }

    /// <summary>均方根误差</summary>
    public Double RMSE { get; set; }

    /// <summary>决定系数</summary>
    public Double R2 { get; set; }

    /// <summary>样本数</summary>
    public Int32 SampleCount { get; set; }

    /// <summary>根据真实值与预测值计算回归指标</summary>
    /// <param name="expected">真实值</param>
    /// <param name="predicted">预测值</param>
    /// <returns>回归指标</returns>
    public static RegressionMetrics Compute(Double[] expected, Double[] predicted)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (predicted == null) throw new ArgumentNullException(nameof(predicted));
        if (expected.Length != predicted.Length) throw new ArgumentException("真实值与预测值的样本数不一致", nameof(predicted));
        if (expected.Length == 0) throw new ArgumentException("样本不能为空", nameof(expected));

        var total = expected.Length;
        var sum = 0D;
        var mae = 0D;
        var mse = 0D;
        for (var i = 0; i < total; i++)
        {
            var diff = expected[i] - predicted[i];
            mae += Math.Abs(diff);
            mse += diff * diff;
            sum += expected[i];
        }
        var sse = mse;
        mae /= total;
        mse /= total;

        // 总平方和用于计算决定系数，真实值完全相同时 R2 记为 0
        var mean = sum / total;
        var sst = 0D;
        for (var i = 0; i < total; i++)
        {
            var diff = expected[i] - mean;
            sst += diff * diff;
        }

        return new RegressionMetrics
        {
            MAE = mae,
            MSE = mse,
            RMSE = Math.Sqrt(mse),
            R2 = sst > 0 ? 1 - sse / sst : 0,
            SampleCount = total,
        };
    }
}
