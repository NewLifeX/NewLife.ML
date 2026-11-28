namespace NewLife.ML.Algorithms;

/// <summary>孤立森林训练参数</summary>
public class IsolationForestOptions : MlTrainerOptions
{
    /// <summary>树数量，默认 100</summary>
    public Int32 TreeCount { get; set; } = 100;

    /// <summary>每棵树的采样数，默认 256</summary>
    public Int32 SampleSize { get; set; } = 256;

    /// <summary>异常比例，默认 0.01，用于确定阈值</summary>
    public Double Contamination { get; set; } = 0.01;

    /// <summary>把通用参数复制为孤立森林参数</summary>
    /// <param name="options">通用参数，可为空</param>
    /// <returns>孤立森林参数</returns>
    public static IsolationForestOptions From(MlTrainerOptions options)
    {
        if (options is IsolationForestOptions forest) return forest;

        var result = new IsolationForestOptions();
        if (options != null)
        {
            result.Seed = options.Seed;
            result.ModelName = options.ModelName;
            result.ModelVersion = options.ModelVersion;
            result.Progress = options.Progress;
            result.CancellationToken = options.CancellationToken;
        }

        return result;
    }
}
