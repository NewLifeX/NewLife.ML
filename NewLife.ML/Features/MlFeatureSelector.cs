namespace NewLife.ML;

/// <summary>特征选择参数</summary>
public class MlFeatureSelectorOptions
{
    /// <summary>最小方差，低于该值的列被剔除，默认 1e-12</summary>
    public Double MinVariance { get; set; } = 1e-12;

    /// <summary>最大缺失率，超过该值的列被剔除，默认 0.5</summary>
    public Double MaxMissingRate { get; set; } = 0.5;

    /// <summary>最大相关系数，超过该值的两列只保留一列，默认 0.95</summary>
    public Double MaxCorrelation { get; set; } = 0.95;

    /// <summary>最多保留的特征数，0 表示不限制</summary>
    public Int32 MaxFeatures { get; set; }

    /// <summary>互信息分箱数，默认 10</summary>
    public Int32 Bins { get; set; } = 10;

    /// <summary>是否按重要性递归消除特征，默认关闭</summary>
    /// <remarks>开启后从全部候选特征开始，每轮剔除重要性最低的一列，直到达到 <see cref="MaxFeatures"/></remarks>
    public Boolean RecursiveElimination { get; set; }

    /// <summary>特征重要性函数，参数为样本、当前特征与标签列，返回与特征一一对应的重要性</summary>
    /// <remarks>为空时使用互信息作为重要性；需要模型重要性时可传入自定义函数</remarks>
    public Func<MlFrame, String[], String, Double[]> Importance { get; set; }
}

/// <summary>特征选择</summary>
/// <remarks>
/// 宽表里大量噪声列会拖慢训练并稀释信号。先按方差与缺失率做粗筛，再剔除高度相关的冗余列，
/// 最后按与标签的互信息排序取前 N 个。选择结果可写入特征变换链，随模型保存。
/// </remarks>
/// <example>
/// <code>
/// var selected = MlFeatureSelector.Select(frame, "Churn", new MlFeatureSelectorOptions { MaxFeatures = 20 });
/// </code>
/// </example>
public static class MlFeatureSelector
{
    /// <summary>选择特征列</summary>
    /// <param name="frame">样本容器</param>
    /// <param name="labelColumn">标签列名，可为空；为空时只做方差、缺失率与相关性过滤</param>
    /// <param name="options">选择参数</param>
    /// <returns>保留下来的特征列名，按原列顺序</returns>
    public static String[] Select(MlFrame frame, String labelColumn = null, MlFeatureSelectorOptions options = null)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        options ??= new MlFeatureSelectorOptions();

        var candidates = new List<String>();
        foreach (var name in frame.ColumnNames)
        {
            if (name != labelColumn) candidates.Add(name);
        }

        // 方差与缺失率粗筛
        var kept = new List<String>();
        foreach (var name in candidates)
        {
            var values = frame.GetColumn(name);
            var count = 0;
            var sum = 0D;
            var sumSquares = 0D;
            var missing = 0;
            for (var i = 0; i < values.Length; i++)
            {
                if (Double.IsNaN(values[i]))
                {
                    missing++;
                    continue;
                }
                count++;
                sum += values[i];
                sumSquares += values[i] * values[i];
            }

            if (values.Length > 0 && (Double)missing / values.Length > options.MaxMissingRate) continue;
            if (count < 2) continue;

            var mean = sum / count;
            var variance = Math.Max(0, sumSquares / count - mean * mean);
            if (variance < options.MinVariance) continue;

            kept.Add(name);
        }

        // 相关性去冗余，保留先出现的列
        var filtered = new List<String>();
        foreach (var name in kept)
        {
            var redundant = false;
            foreach (var existing in filtered)
            {
                var correlation = Math.Abs(Correlation(frame.GetColumn(name), frame.GetColumn(existing)));
                if (correlation > options.MaxCorrelation)
                {
                    redundant = true;
                    break;
                }
            }
            if (!redundant) filtered.Add(name);
        }

        // 互信息排序或按重要性递归消除
        if (!labelColumn.IsNullOrEmpty() && frame.TryGetColumn(labelColumn, out var labels) && filtered.Count > 1)
        {
            if (options.RecursiveElimination && options.MaxFeatures > 0 && filtered.Count > options.MaxFeatures)
            {
                filtered = new List<String>(RecursiveEliminate(frame, filtered.ToArray(), labelColumn, options.Importance, options.MaxFeatures, options.Bins));
            }
            else
            {
                var scores = new Dictionary<String, Double>();
                foreach (var name in filtered) scores[name] = MutualInformation(frame.GetColumn(name), labels, options.Bins);

                filtered.Sort((a, b) => scores[b].CompareTo(scores[a]));
                if (options.MaxFeatures > 0 && filtered.Count > options.MaxFeatures) filtered.RemoveRange(options.MaxFeatures, filtered.Count - options.MaxFeatures);
            }

            // 恢复原列顺序，便于阅读与复现
            var order = new Dictionary<String, Int32>();
            for (var i = 0; i < frame.ColumnCount; i++) order[frame.ColumnNames[i]] = i;
            filtered.Sort((a, b) => order[a].CompareTo(order[b]));
        }
        else if (options.MaxFeatures > 0 && filtered.Count > options.MaxFeatures)
        {
            filtered.RemoveRange(options.MaxFeatures, filtered.Count - options.MaxFeatures);
        }

        return filtered.ToArray();
    }

    /// <summary>按重要性递归消除特征</summary>
    /// <param name="frame">样本容器</param>
    /// <param name="features">候选特征列</param>
    /// <param name="labelColumn">标签列名；重要性函数不为空时可为空</param>
    /// <param name="importance">重要性函数，每轮基于当前特征重新计算；为空时使用互信息</param>
    /// <param name="maxFeatures">最多保留的特征数</param>
    /// <param name="bins">互信息分箱数，默认 10</param>
    /// <returns>保留下来的特征列名，按输入顺序排列</returns>
    public static String[] RecursiveEliminate(MlFrame frame, String[] features, String labelColumn, Func<MlFrame, String[], String, Double[]> importance, Int32 maxFeatures, Int32 bins = 10)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (features == null) throw new ArgumentNullException(nameof(features));
        if (maxFeatures < 0) throw new ArgumentOutOfRangeException(nameof(maxFeatures));
        if (maxFeatures == 0 || features.Length <= maxFeatures) return (String[])features.Clone();

        Double[] labels = null;
        if (!labelColumn.IsNullOrEmpty() && !frame.TryGetColumn(labelColumn, out labels)) throw new KeyNotFoundException($"不存在标签列[{labelColumn}]");
        if (labels == null && importance == null) throw new ArgumentException("递归消除需要标签列或自定义重要性函数", nameof(labelColumn));

        var remaining = new List<String>(features);
        while (remaining.Count > maxFeatures)
        {
            var scores = importance != null
                ? importance(frame, remaining.ToArray(), labelColumn)
                : ComputeImportance(frame, remaining, labels, bins);
            if (scores == null || scores.Length != remaining.Count) throw new ArgumentException("重要性函数返回的数组长度必须与特征数一致", nameof(importance));

            var worst = 0;
            for (var i = 1; i < scores.Length; i++)
            {
                if (scores[i] < scores[worst]) worst = i;
            }
            remaining.RemoveAt(worst);
        }

        return remaining.ToArray();
    }

    private static Double[] ComputeImportance(MlFrame frame, List<String> features, Double[] labels, Int32 bins)
    {
        var result = new Double[features.Count];
        for (var i = 0; i < features.Count; i++) result[i] = MutualInformation(frame.GetColumn(features[i]), labels, bins);

        return result;
    }

    private static Double Correlation(Double[] x, Double[] y)
    {
        var count = 0;
        var sumX = 0D;
        var sumY = 0D;
        var sumXX = 0D;
        var sumYY = 0D;
        var sumXY = 0D;
        for (var i = 0; i < x.Length; i++)
        {
            if (Double.IsNaN(x[i]) || Double.IsNaN(y[i])) continue;

            count++;
            sumX += x[i];
            sumY += y[i];
            sumXX += x[i] * x[i];
            sumYY += y[i] * y[i];
            sumXY += x[i] * y[i];
        }
        if (count < 2) return 0;

        var covariance = sumXY - sumX * sumY / count;
        var varianceX = sumXX - sumX * sumX / count;
        var varianceY = sumYY - sumY * sumY / count;
        if (varianceX <= 0 || varianceY <= 0) return 0;

        return covariance / Math.Sqrt(varianceX * varianceY);
    }

    private static Double MutualInformation(Double[] values, Double[] labels, Int32 bins)
    {
        if (bins < 2) bins = 2;

        var labelBins = Discretize(labels, bins);
        var featureBins = Discretize(values, bins);
        var total = 0;
        for (var i = 0; i < values.Length; i++)
        {
            if (!Double.IsNaN(values[i]) && !Double.IsNaN(labels[i])) total++;
        }
        if (total == 0) return 0;

        var joint = new Dictionary<Int64, Int32>();
        var featureCounts = new Int32[bins];
        var labelCounts = new Int32[bins];
        for (var i = 0; i < values.Length; i++)
        {
            if (Double.IsNaN(values[i]) || Double.IsNaN(labels[i])) continue;

            var fx = featureBins[i];
            var ly = labelBins[i];
            featureCounts[fx]++;
            labelCounts[ly]++;
            var key = (Int64)fx * bins + ly;
            joint[key] = joint.TryGetValue(key, out var count) ? count + 1 : 1;
        }

        var mi = 0D;
        foreach (var pair in joint)
        {
            var fx = (Int32)(pair.Key / bins);
            var ly = (Int32)(pair.Key % bins);
            var pxy = (Double)pair.Value / total;
            var px = (Double)featureCounts[fx] / total;
            var py = (Double)labelCounts[ly] / total;
            if (px <= 0 || py <= 0) continue;

            mi += pxy * Math.Log(pxy / (px * py));
        }

        return Math.Max(0, mi);
    }

    private static Int32[] Discretize(Double[] values, Int32 bins)
    {
        var result = new Int32[values.Length];
        var valid = new List<Double>();
        foreach (var value in values) if (!Double.IsNaN(value)) valid.Add(value);
        if (valid.Count == 0) return result;

        valid.Sort();
        var edges = new Double[bins - 1];
        for (var i = 1; i < bins; i++) edges[i - 1] = Quantile(valid, (Double)i / bins);

        for (var i = 0; i < values.Length; i++)
        {
            if (Double.IsNaN(values[i]))
            {
                result[i] = -1;
                continue;
            }

            var bin = 0;
            while (bin < edges.Length && values[i] > edges[bin]) bin++;
            result[i] = bin;
        }

        return result;
    }

    private static Double Quantile(List<Double> sorted, Double percentile)
    {
        if (sorted.Count == 0) return 0;
        if (sorted.Count == 1) return sorted[0];

        var position = (sorted.Count - 1) * percentile;
        var lower = (Int32)Math.Floor(position);
        var upper = (Int32)Math.Ceiling(position);
        if (lower == upper) return sorted[lower];

        return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
    }
}
