namespace NewLife.ML.Algorithms;

/// <summary>时序预测引擎</summary>
/// <remarks>
/// 提供两种轻量算法：Holt-Winters 加法指数平滑（水平 + 趋势 + 季节）与 ARIMA(p,d,0)（差分后自回归）。
/// 都是单指标方法，可解释、无需原生库，适合销量、负荷、流量等业务序列的短期预测。
/// </remarks>
public static class ForecastEngine
{
    /// <summary>预测未来若干步</summary>
    /// <param name="history">历史序列，按时间顺序排列</param>
    /// <param name="algorithm">算法</param>
    /// <param name="horizon">预测步数</param>
    /// <param name="seasonLength">季节长度，0 表示无季节</param>
    /// <param name="arOrder">自回归阶数，仅 ARIMA 使用</param>
    /// <param name="differenceOrder">差分阶数，仅 ARIMA 使用</param>
    /// <param name="residualStd">输出残差标准差，用于近似预测区间</param>
    /// <returns>预测值数组</returns>
    public static Double[] Forecast(Double[] history, ForecastAlgorithm algorithm, Int32 horizon, Int32 seasonLength, Int32 arOrder, Int32 differenceOrder, out Double residualStd)
    {
        if (history == null) throw new ArgumentNullException(nameof(history));
        if (history.Length < 2) throw new ArgumentException("历史序列至少需要 2 个点", nameof(history));
        if (horizon < 1) throw new ArgumentOutOfRangeException(nameof(horizon), "预测步数至少为 1");

        return algorithm == ForecastAlgorithm.Arima
            ? ForecastArima(history, horizon, arOrder, differenceOrder, out residualStd)
            : ForecastSmoothing(history, horizon, seasonLength, out residualStd);
    }

    private static Double[] ForecastSmoothing(Double[] history, Int32 horizon, Int32 seasonLength, out Double residualStd)
    {
        const Double alpha = 0.3;
        const Double beta = 0.1;
        const Double gamma = 0.1;

        var count = history.Length;
        var useSeason = seasonLength >= 2 && count >= seasonLength * 2;
        var level = 0D;
        var trend = 0D;
        var seasonal = useSeason ? new Double[seasonLength] : [];

        if (useSeason)
        {
            for (var i = 0; i < seasonLength; i++) level += history[i];
            level /= seasonLength;

            var second = 0D;
            for (var i = seasonLength; i < seasonLength * 2; i++) second += history[i];
            trend = (second / seasonLength - level) / seasonLength;

            for (var i = 0; i < seasonLength; i++) seasonal[i] = history[i] - level;
        }
        else
        {
            level = history[0];
            trend = history[1] - history[0];
        }

        var residuals = new Double[count];
        var start = useSeason ? seasonLength * 2 : 1;
        for (var i = start; i < count; i++)
        {
            var predicted = level + trend + (useSeason ? seasonal[i % seasonLength] : 0);
            residuals[i] = history[i] - predicted;

            var value = history[i] - (useSeason ? seasonal[i % seasonLength] : 0);
            var newLevel = alpha * value + (1 - alpha) * (level + trend);
            trend = beta * (newLevel - level) + (1 - beta) * trend;
            if (useSeason) seasonal[i % seasonLength] = gamma * (history[i] - newLevel) + (1 - gamma) * seasonal[i % seasonLength];
            level = newLevel;
        }

        residualStd = Std(residuals, start);
        var result = new Double[horizon];
        for (var h = 0; h < horizon; h++)
        {
            var season = useSeason ? seasonal[(count + h) % seasonLength] : 0;
            result[h] = level + (h + 1) * trend + season;
        }

        return result;
    }

    private static Double[] ForecastArima(Double[] history, Int32 horizon, Int32 arOrder, Int32 differenceOrder, out Double residualStd)
    {
        var order = differenceOrder;
        if (order < 0) order = 0;
        if (order > 2) order = 2;

        var series = (Double[])history.Clone();
        var lastValues = new Double[order];
        for (var d = 0; d < order; d++)
        {
            lastValues[d] = series[series.Length - 1];
            var diff = new Double[series.Length - 1];
            for (var i = 1; i < series.Length; i++) diff[i - 1] = series[i] - series[i - 1];
            series = diff;
        }

        var length = series.Length;
        var p = Math.Min(arOrder, Math.Max(1, length / 2 - 1));
        if (length <= p + 1)
        {
            residualStd = 0;
            var naive = new Double[horizon];
            var last = history[history.Length - 1];
            var slope = history.Length > 1 ? history[history.Length - 1] - history[history.Length - 2] : 0;
            for (var h = 0; h < horizon; h++) naive[h] = last + (h + 1) * slope;

            return naive;
        }

        // 构造 y_t = c + Σ φ_i y_{t-i} 的设计矩阵，用最小二乘拟合
        var rows = length - p;
        var size = p + 1;
        var a = new Double[size][];
        var b = new Double[size];
        for (var i = 0; i < size; i++) a[i] = new Double[size];

        var design = new Double[rows][];
        for (var r = 0; r < rows; r++)
        {
            var t = p + r;
            var row = new Double[size];
            row[0] = 1;
            for (var j = 1; j <= p; j++) row[j] = series[t - j];
            design[r] = row;
            for (var j = 0; j < size; j++)
            {
                b[j] += row[j] * series[t];
                for (var k = 0; k < size; k++) a[j][k] += row[j] * row[k];
            }
        }
        for (var j = 0; j < size; j++) a[j][j] += 1e-8;

        var weights = LinearAlgebra.Solve(a, b);

        var residuals = new Double[rows];
        for (var r = 0; r < rows; r++)
        {
            var predicted = 0D;
            for (var j = 0; j < size; j++) predicted += design[r][j] * weights[j];
            residuals[r] = series[p + r] - predicted;
        }
        residualStd = Std(residuals, 0);

        // 递归预测平稳序列，再逐层积分还原
        var work = new List<Double>(series);
        for (var h = 0; h < horizon; h++)
        {
            var value = weights[0];
            for (var j = 1; j <= p; j++) value += weights[j] * work[work.Count - j];
            work.Add(value);
        }

        var differenced = work.GetRange(length, horizon).ToArray();
        for (var d = order - 1; d >= 0; d--)
        {
            var integrated = new Double[horizon];
            var last = lastValues[d];
            for (var h = 0; h < horizon; h++)
            {
                last += differenced[h];
                integrated[h] = last;
            }
            differenced = integrated;
        }

        return differenced;
    }

    private static Double Std(Double[] values, Int32 start)
    {
        var count = values.Length - start;
        if (count <= 1) return 0;

        var mean = 0D;
        for (var i = start; i < values.Length; i++) mean += values[i];
        mean /= count;

        var variance = 0D;
        for (var i = start; i < values.Length; i++)
        {
            var diff = values[i] - mean;
            variance += diff * diff;
        }

        return Math.Sqrt(variance / (count - 1));
    }
}
