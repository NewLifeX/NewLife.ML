namespace NewLife.ML.Algorithms;

/// <summary>时序预测算法</summary>
public enum ForecastAlgorithm
{
    /// <summary>指数平滑（Holt-Winters 加法模型）</summary>
    ExponentialSmoothing,

    /// <summary>ARIMA(p,d,0)：差分后用自回归拟合</summary>
    Arima,
}

/// <summary>时序预测参数</summary>
public class ForecastOptions : MlTrainerOptions
{
    /// <summary>时间列名，可为空；指定后按时间排序并校验严格递增</summary>
    public new String TimeColumn { get; set; }

    /// <summary>目标列名，为空时使用训练入参的标签列</summary>
    public String TargetColumn { get; set; }

    /// <summary>预测步数，默认 7</summary>
    public Int32 Horizon { get; set; } = 7;

    /// <summary>季节长度，0 表示不建模季节性</summary>
    public Int32 SeasonLength { get; set; }

    /// <summary>自回归阶数，默认 2</summary>
    public Int32 ArOrder { get; set; } = 2;

    /// <summary>差分阶数，默认 1</summary>
    public Int32 DifferenceOrder { get; set; } = 1;

    /// <summary>预测算法，默认指数平滑</summary>
    public ForecastAlgorithm Algorithm { get; set; } = ForecastAlgorithm.ExponentialSmoothing;

    /// <summary>是否自动定阶。开启后按 AIC 在 p、d 小范围内选择，仅 ARIMA 有效</summary>
    public Boolean AutoOrder { get; set; }

    /// <summary>把通用参数复制为时序参数</summary>
    /// <param name="options">通用参数，可为空</param>
    /// <returns>时序参数</returns>
    public static ForecastOptions From(MlTrainerOptions options)
    {
        if (options is ForecastOptions forecast) return forecast;

        var result = new ForecastOptions();
        if (options != null)
        {
            result.Seed = options.Seed;
            result.ModelName = options.ModelName;
            result.ModelVersion = options.ModelVersion;
            result.ValidationRatio = options.ValidationRatio;
            result.Progress = options.Progress;
            result.CancellationToken = options.CancellationToken;
        }

        return result;
    }
}
