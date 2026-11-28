using NewLife.ML.Algorithms;

namespace NewLife.ML;

/// <summary>ARIMA 阶数</summary>
public class MlArimaOrder
{
    /// <summary>自回归阶数</summary>
    public Int32 P { get; set; }

    /// <summary>差分阶数</summary>
    public Int32 D { get; set; }

    /// <summary>移动平均阶数，当前实现固定为 0</summary>
    public Int32 Q { get; set; }

    /// <summary>AIC 信息准则</summary>
    public Double Aic { get; set; }

    /// <summary>已重载。输出阶数与 AIC</summary>
    /// <returns>描述文本</returns>
    public override String ToString() => $"ARIMA({P},{D},{Q}) AIC={Aic:F2}";
}

/// <summary>ARIMA 自动定阶</summary>
/// <remarks>
/// 当前引擎是 ARIMA(p,d,0)，没有移动平均项，因此 q 固定为 0。
/// 在 d=0..2、p=0..maxP 的小网格上拟合，用 AIC 选择；适合业务方不知道该填几阶的场景。
/// </remarks>
/// <example>
/// <code>
/// var order = MlArimaOrderSelector.Select(values);
/// Console.WriteLine(order);
/// </code>
/// </example>
public static class MlArimaOrderSelector
{
    /// <summary>选择阶数</summary>
    /// <param name="values">按时间顺序排列的序列</param>
    /// <param name="maxP">最大自回归阶数，默认 2</param>
    /// <param name="maxD">最大差分阶数，默认 2</param>
    /// <returns>最优阶数</returns>
    public static MlArimaOrder Select(Double[] values, Int32 maxP = 2, Int32 maxD = 2)
    {
        if (values == null) throw new ArgumentNullException(nameof(values));
        if (values.Length < 8) throw new ArgumentException("序列至少需要 8 个点", nameof(values));
        if (maxP < 0) throw new ArgumentOutOfRangeException(nameof(maxP));
        if (maxD < 0 || maxD > 2) throw new ArgumentOutOfRangeException(nameof(maxD));

        var best = new MlArimaOrder { P = 0, D = 0, Q = 0, Aic = Double.MaxValue };
        var series = (Double[])values.Clone();
        for (var d = 0; d <= maxD; d++)
        {
            if (d > 0)
            {
                if (series.Length < 8) break;
                var diff = new Double[series.Length - 1];
                for (var i = 1; i < series.Length; i++) diff[i - 1] = series[i] - series[i - 1];
                series = diff;
            }

            for (var p = 0; p <= maxP; p++)
            {
                if (series.Length <= p + 2) continue;

                var aic = FitAic(series, p);
                if (aic < best.Aic)
                {
                    best = new MlArimaOrder { P = p, D = d, Q = 0, Aic = aic };
                }
            }
        }

        return best;
    }

    private static Double FitAic(Double[] series, Int32 p)
    {
        var rows = series.Length - p;
        var size = p + 1;
        var a = new Double[size][];
        var b = new Double[size];
        for (var i = 0; i < size; i++) a[i] = new Double[size];

        for (var r = 0; r < rows; r++)
        {
            var t = p + r;
            var row = new Double[size];
            row[0] = 1;
            for (var j = 1; j <= p; j++) row[j] = series[t - j];
            for (var j = 0; j < size; j++)
            {
                b[j] += row[j] * series[t];
                for (var k = 0; k < size; k++) a[j][k] += row[j] * row[k];
            }
        }
        for (var j = 0; j < size; j++) a[j][j] += 1e-8;

        var weights = LinearAlgebra.Solve(a, b);
        var sse = 0D;
        for (var r = 0; r < rows; r++)
        {
            var t = p + r;
            var predicted = weights[0];
            for (var j = 1; j <= p; j++) predicted += weights[j] * series[t - j];
            var diff = series[t] - predicted;
            sse += diff * diff;
        }

        var sigma = Math.Max(1e-12, sse / rows);

        return rows * Math.Log(sigma) + 2 * (p + 1);
    }
}
