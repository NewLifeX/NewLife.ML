namespace NewLife.ML;

/// <summary>训练进度</summary>
/// <remarks>由训练器通过 <see cref="MlTrainerOptions.Progress"/> 回调上报，供界面显示或日志记录。</remarks>
/// <example>
/// <code>
/// var options = new MlTrainerOptions
/// {
///     Progress = new Progress&lt;MlTrainingProgress&gt;(p =&gt; Console.WriteLine($"{p.Stage} {p.Iteration}/{p.TotalIterations}")),
/// };
/// </code>
/// </example>
public class MlTrainingProgress
{
    /// <summary>阶段名称，如 prepare、train、evaluate</summary>
    public String Stage { get; set; } = "train";

    /// <summary>当前迭代轮次，从 1 开始；非迭代阶段为 0</summary>
    public Int32 Iteration { get; set; }

    /// <summary>总迭代轮次，未知时为 0</summary>
    public Int32 TotalIterations { get; set; }

    /// <summary>当前指标，如损失或验证集指标</summary>
    public IDictionary<String, Double> Metrics { get; set; } = new Dictionary<String, Double>();

    /// <summary>附加消息</summary>
    public String Message { get; set; }

    /// <summary>已重载。输出阶段与进度</summary>
    /// <returns>描述文本</returns>
    public override String ToString() => TotalIterations > 0 ? $"{Stage} {Iteration}/{TotalIterations}" : Stage;
}
