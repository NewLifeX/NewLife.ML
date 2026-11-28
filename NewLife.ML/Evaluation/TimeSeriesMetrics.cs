namespace NewLife.ML;

/// <summary>时序预测评估指标</summary>
/// <remarks>
/// MAE/RMSE 衡量绝对误差，MAPE/sMAPE 衡量相对误差，MASE 用"朴素预测"做基准：
/// MASE 小于 1 表示比"直接照搬上一期"更好。
/// </remarks>
/// <example>
/// <code>
/// var metrics = TimeSeriesMetrics.Compute(expected, predicted, training, seasonLength: 12);
/// Console.WriteLine($"MAPE={metrics.MAPE:P1} MASE={metrics.MASE:F2}");
/// </code>
/// </example>
public class TimeSeriesMetrics
{
    /// <summary>平均绝对误差</summary>
    public Double MAE { get; set; }

    /// <summary>均方根误差</summary>
    public Double RMSE { get; set; }

    /// <summary>平均绝对百分比误差；真实值为 0 的点不参与计算</summary>
    public Double MAPE { get; set; }

    /// <summary>对称平均绝对百分比误差</summary>
    public Double SMAPE { get; set; }

    /// <summary>平均绝对标度误差；小于 1 表示优于朴素预测</summary>
    public Double MASE { get; set; }

    /// <summary>样本数</summary>
    public Int32 SampleCount { get; set; }

    /// <summary>计算时序指标</summary>
    /// <param name="expected">真实值</param>
    /// <param name="predicted">预测值</param>
    /// <param name="training">训练序列，用于 MASE 的朴素误差分母；为空时 MASE 为 0</param>
    /// <param name="seasonLength">季节长度，用于季节性朴素基准，默认 1</param>
    /// <returns>时序指标</returns>
    public static TimeSeriesMetrics Compute(Double[] expected, Double[] predicted, Double[] training = null, Int32 seasonLength = 1)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (predicted == null) throw new ArgumentNullException(nameof(predicted));
        if (expected.Length != predicted.Length) throw new ArgumentException("真实值与预测值的样本数不一致", nameof(predicted));
        if (expected.Length == 0) throw new ArgumentException("样本不能为空", nameof(expected));
        if (seasonLength < 1) throw new ArgumentOutOfRangeException(nameof(seasonLength), "季节长度至少为 1");

        var count = expected.Length;
        var mae = 0D;
        var mse = 0D;
        var mape = 0D;
        var mapeCount = 0;
        var smape = 0D;
        for (var i = 0; i < count; i++)
        {
            var diff = Math.Abs(expected[i] - predicted[i]);
            mae += diff;
            mse += diff * diff;
            if (Math.Abs(expected[i]) > 1e-12)
            {
                mape += diff / Math.Abs(expected[i]);
                mapeCount++;
            }

            var denominator = Math.Abs(expected[i]) + Math.Abs(predicted[i]);
            if (denominator > 1e-12) smape += 2 * diff / denominator;
        }
        mae /= count;
        mse /= count;
        mape = mapeCount > 0 ? mape / mapeCount : 0;
        smape /= count;

        var mase = 0D;
        if (training != null && training.Length > seasonLength)
        {
            var scale = 0D;
            for (var i = seasonLength; i < training.Length; i++) scale += Math.Abs(training[i] - training[i - seasonLength]);
            scale /= training.Length - seasonLength;
            if (scale > 1e-12) mase = mae / scale;
        }

        return new TimeSeriesMetrics
        {
            MAE = mae,
            RMSE = Math.Sqrt(mse),
            MAPE = mape,
            SMAPE = smape,
            MASE = mase,
            SampleCount = count,
        };
    }
}
