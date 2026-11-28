namespace NewLife.ML.Algorithms;

/// <summary>生存分析训练参数</summary>
public class SurvivalOptions : MlTrainerOptions
{
    /// <summary>持续时长列名，为空时使用训练入参的标签列</summary>
    public new String TimeColumn { get; set; }

    /// <summary>事件标记列名，1 表示已发生，0 表示删失；必填</summary>
    public String EventColumn { get; set; }

    /// <summary>把通用参数复制为生存分析参数</summary>
    /// <param name="options">通用参数，可为空</param>
    /// <returns>生存分析参数</returns>
    public static SurvivalOptions From(MlTrainerOptions options)
    {
        if (options is SurvivalOptions survival) return survival;

        var result = new SurvivalOptions();
        if (options != null)
        {
            result.Seed = options.Seed;
            result.MaximumIterations = options.MaximumIterations;
            result.L2Regularization = options.L2Regularization;
            result.ModelName = options.ModelName;
            result.ModelVersion = options.ModelVersion;
            result.Progress = options.Progress;
            result.CancellationToken = options.CancellationToken;
        }

        return result;
    }
}
