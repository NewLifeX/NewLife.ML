using System.Text;
using NewLife.Serialization;

namespace NewLife.ML;

/// <summary>模型解释结果</summary>
/// <remarks>
/// 把全局特征重要性与可选的单样本贡献打包在一起，按模型名称与版本保存为 JSON 文件，
/// 便于在 Cube 等界面按模型版本展示与对比。
/// </remarks>
/// <example>
/// <code>
/// var explanation = MlExplainer.Explain(modelInfo, predictor, frame, "Churn", MlTask.BinaryClassification);
/// explanation.Save("explanations/churn-v1.json");
/// </code>
/// </example>
public class MlExplanation
{
    /// <summary>模型名称</summary>
    public String ModelName { get; set; }

    /// <summary>模型版本</summary>
    public String ModelVersion { get; set; }

    /// <summary>任务类型</summary>
    public MlTask Task { get; set; }

    /// <summary>创建时间</summary>
    public DateTime CreatedAt { get; set; } = DateTime.Now;

    /// <summary>全局特征重要性，按重要性从大到小排列</summary>
    public List<FeatureImportance> FeatureImportance { get; set; } = [];

    /// <summary>单样本贡献，可为空</summary>
    public List<FeatureContribution> Contributions { get; set; } = [];

    /// <summary>把解释结果写入 JSON 文件</summary>
    /// <param name="path">文件路径，父目录必须存在</param>
    public void Save(String path)
    {
        if (path == null) throw new ArgumentNullException(nameof(path));

        File.WriteAllText(path, ToJsonText(), Encoding.UTF8);
    }

    /// <summary>从 JSON 文件读取解释结果</summary>
    /// <param name="path">文件路径</param>
    /// <returns>解释结果</returns>
    public static MlExplanation Load(String path)
    {
        if (path == null) throw new ArgumentNullException(nameof(path));

        var json = File.ReadAllText(path, Encoding.UTF8);
        return json.ToJsonEntity<MlExplanation>() ?? throw new InvalidDataException("解释结果文件损坏");
    }

    /// <summary>转换为 JSON 文本</summary>
    /// <returns>JSON 字符串</returns>
    public String ToJsonText() => this.ToJson();

    /// <summary>已重载。输出模型与特征数</summary>
    /// <returns>描述文本</returns>
    public override String ToString() => $"{nameof(MlExplanation)}[{ModelName} v{ModelVersion}] {FeatureImportance.Count}个特征";
}
