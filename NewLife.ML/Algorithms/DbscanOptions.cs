namespace NewLife.ML.Algorithms;

/// <summary>DBSCAN 训练参数</summary>
public class DbscanOptions : MlTrainerOptions
{
    /// <summary>邻域半径，默认 0.5</summary>
    public Double Epsilon { get; set; } = 0.5;

    /// <summary>核心点的最小邻居数（含自身），默认 5</summary>
    public Int32 MinimumPoints { get; set; } = 5;

    /// <summary>把通用参数复制为 DBSCAN 参数</summary>
    /// <param name="options">通用参数，可为空</param>
    /// <returns>DBSCAN 参数</returns>
    public static DbscanOptions From(MlTrainerOptions options)
    {
        if (options is DbscanOptions dbscan) return dbscan;

        var result = new DbscanOptions();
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
