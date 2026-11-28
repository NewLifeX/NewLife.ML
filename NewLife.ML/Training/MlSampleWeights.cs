namespace NewLife.ML;

/// <summary>类别权重策略</summary>
public enum MlClassWeight
{
    /// <summary>不加权</summary>
    None,

    /// <summary>按类别频率的反比加权，缓解类别不平衡</summary>
    Balanced,

    /// <summary>使用 <see cref="MlTrainerOptions.ClassWeights"/> 指定的权重</summary>
    Custom,
}

/// <summary>样本权重计算</summary>
/// <remarks>
/// 权重可以来自数据列（如业务置信度、金额），也可以由类别频率自动生成。
/// 两者同时存在时相乘，调用方需保证量纲合理。
/// </remarks>
/// <example>
/// <code>
/// var options = new MlTrainerOptions { ClassWeight = MlClassWeight.Balanced };
/// var weights = MlSampleWeights.Compute(frame, "Fraud", options);
/// </code>
/// </example>
public static class MlSampleWeights
{
    /// <summary>计算每个样本的权重</summary>
    /// <param name="frame">样本容器</param>
    /// <param name="labelColumn">标签列名，类别加权时必填</param>
    /// <param name="options">训练参数，提供权重列与类别权重策略</param>
    /// <returns>与行数一致的权重数组；不需要加权时返回 null</returns>
    public static Double[] Compute(MlFrame frame, String labelColumn, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        options ??= new MlTrainerOptions();

        Double[] weights = null;
        if (!options.WeightColumn.IsNullOrEmpty())
        {
            if (!frame.TryGetColumn(options.WeightColumn, out var column)) throw new KeyNotFoundException($"不存在权重列[{options.WeightColumn}]");

            weights = new Double[column.Length];
            for (var i = 0; i < column.Length; i++)
            {
                var value = column[i];
                if (Double.IsNaN(value) || value < 0) throw new ArgumentException($"权重列[{options.WeightColumn}]第 {i + 1} 行为非法值 {value}", nameof(options));
                weights[i] = value;
            }
        }

        if (options.ClassWeight != MlClassWeight.None)
        {
            var classWeights = BuildClassWeights(frame, labelColumn, options);
            if (weights == null)
            {
                weights = new Double[frame.RowCount];
                for (var i = 0; i < weights.Length; i++) weights[i] = 1;
            }

            var labels = frame.GetColumn(labelColumn);
            for (var i = 0; i < weights.Length; i++) weights[i] *= classWeights[(Int32)labels[i]];
        }

        return weights;
    }

    private static Double[] BuildClassWeights(MlFrame frame, String labelColumn, MlTrainerOptions options)
    {
        if (labelColumn.IsNullOrEmpty()) throw new ArgumentException("类别加权必须指定标签列", nameof(labelColumn));
        if (options.Task == MlTask.MultiLabel) throw new NotSupportedException("多标签任务的类别加权请在标签维度自行处理");
        if (!frame.TryGetColumn(labelColumn, out var labels)) throw new KeyNotFoundException($"不存在标签列[{labelColumn}]");

        var classCount = 0;
        for (var i = 0; i < labels.Length; i++)
        {
            var value = (Int32)labels[i];
            if (value + 1 > classCount) classCount = value + 1;
        }
        if (classCount <= 0) throw new ArgumentException("标签列没有有效类别", nameof(labelColumn));

        var counts = new Int32[classCount];
        for (var i = 0; i < labels.Length; i++) counts[(Int32)labels[i]]++;

        var result = new Double[classCount];
        if (options.ClassWeight == MlClassWeight.Custom)
        {
            var custom = options.ClassWeights;
            for (var c = 0; c < classCount; c++) result[c] = custom != null && custom.TryGetValue(c, out var weight) ? weight : 1;
        }
        else
        {
            var total = labels.Length;
            for (var c = 0; c < classCount; c++)
            {
                result[c] = counts[c] > 0 ? (Double)total / (classCount * counts[c]) : 0;
            }
        }

        return result;
    }
}
