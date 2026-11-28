namespace NewLife.ML;

/// <summary>模型目录条目</summary>
public class MlModelIndexEntry
{
    /// <summary>模型文件完整路径</summary>
    public String Path { get; set; }

    /// <summary>模型名称</summary>
    public String Name { get; set; }

    /// <summary>任务类型</summary>
    public MlTask Task { get; set; }

    /// <summary>模型版本</summary>
    public String Version { get; set; }

    /// <summary>创建时间</summary>
    public DateTime CreatedAt { get; set; }

    /// <summary>评估指标</summary>
    public IDictionary<String, Double> Metrics { get; set; } = new Dictionary<String, Double>();

    /// <summary>主指标值，按任务取 AUC、Accuracy 或 RMSE</summary>
    public Double PrimaryMetric { get; set; }

    /// <summary>主指标名称</summary>
    public String PrimaryMetricName { get; set; }
}
