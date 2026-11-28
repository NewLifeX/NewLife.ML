namespace NewLife.ML.Algorithms;

/// <summary>KMeans 训练参数</summary>
public class KMeansOptions : MlTrainerOptions
{
    /// <summary>簇数，默认 3</summary>
    public Int32 ClusterCount { get; set; } = 3;

    /// <summary>中心点收敛阈值，默认 1e-6</summary>
    public Double Tolerance { get; set; } = 1e-6;

    /// <summary>把通用参数复制为 KMeans 参数</summary>
    /// <param name="options">通用参数，可为空</param>
    /// <returns>KMeans 参数</returns>
    public static KMeansOptions From(MlTrainerOptions options)
    {
        if (options is KMeansOptions kmeans) return kmeans;

        var result = new KMeansOptions();
        if (options != null)
        {
            result.Seed = options.Seed;
            result.MaximumIterations = options.MaximumIterations;
            result.ModelName = options.ModelName;
            result.ModelVersion = options.ModelVersion;
            result.ValidationRatio = options.ValidationRatio;
            result.Progress = options.Progress;
            result.CancellationToken = options.CancellationToken;
        }

        return result;
    }
}
