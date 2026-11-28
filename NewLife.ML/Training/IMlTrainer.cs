namespace NewLife.ML;

/// <summary>训练器契约</summary>
/// <remarks>训练器负责把样本转成模型，并返回包含特征名与指标的元信息</remarks>
/// <example>
/// <code>
/// IMlTrainer trainer = new LightGbmTrainer();
/// var info = trainer.Train(frame, "Churn", new MlTrainerOptions { Task = MlTask.BinaryClassification });
/// </code>
/// </example>
public interface IMlTrainer
{
    /// <summary>使用样本训练模型</summary>
    /// <param name="frame">样本容器，含特征列与标签列</param>
    /// <param name="labelColumn">标签列名，该列不参与特征</param>
    /// <param name="options">训练参数</param>
    /// <returns>模型元信息</returns>
    MlModelInfo Train(MlFrame frame, String labelColumn, MlTrainerOptions options);
}
