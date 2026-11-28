namespace NewLife.ML.Algorithms;

/// <summary>聚类评估指标</summary>
/// <remarks>轮廓系数衡量"簇内紧、簇间远"，CH 指数衡量簇间离散与簇内离散的比值，都是越大越好</remarks>
public static class ClusterMetrics
{
    /// <summary>计算轮廓系数，忽略噪声点（标签为 -1）</summary>
    /// <param name="points">样本点</param>
    /// <param name="labels">簇编号，-1 表示噪声</param>
    /// <returns>轮廓系数，-1~1；簇数不足 2 时返回 0</returns>
    public static Double Silhouette(Double[][] points, Int32[] labels)
    {
        Validate(points, labels);

        var clusterCount = 0;
        var max = -1;
        for (var i = 0; i < labels.Length; i++)
        {
            if (labels[i] > max) max = labels[i];
        }
        clusterCount = max + 1;
        if (clusterCount < 2) return 0;

        var sum = 0D;
        var count = 0;
        var sizes = new Int32[clusterCount];
        for (var i = 0; i < labels.Length; i++)
        {
            if (labels[i] >= 0) sizes[labels[i]]++;
        }

        for (var i = 0; i < points.Length; i++)
        {
            var label = labels[i];
            if (label < 0 || sizes[label] < 2) continue;

            var intra = 0D;
            var inter = new Double[clusterCount];
            for (var j = 0; j < clusterCount; j++) inter[j] = 0;
            for (var j = 0; j < points.Length; j++)
            {
                if (i == j || labels[j] < 0) continue;

                var distance = Distance(points[i], points[j]);
                if (labels[j] == label) intra += distance;
                else inter[labels[j]] += distance;
            }

            var a = intra / (sizes[label] - 1);
            var b = Double.MaxValue;
            for (var c = 0; c < clusterCount; c++)
            {
                if (c == label || sizes[c] == 0) continue;

                var value = inter[c] / sizes[c];
                if (value < b) b = value;
            }
            if (b == Double.MaxValue) continue;

            var denominator = Math.Max(a, b);
            sum += denominator > 0 ? (b - a) / denominator : 0;
            count++;
        }

        return count > 0 ? sum / count : 0;
    }

    /// <summary>计算 CH 指数（Calinski-Harabasz）</summary>
    /// <param name="points">样本点</param>
    /// <param name="labels">簇编号，-1 表示噪声</param>
    /// <returns>CH 指数，越大越好；簇数不足 2 时返回 0</returns>
    public static Double CalinskiHarabasz(Double[][] points, Int32[] labels)
    {
        Validate(points, labels);

        var max = -1;
        for (var i = 0; i < labels.Length; i++)
        {
            if (labels[i] > max) max = labels[i];
        }
        var clusterCount = max + 1;
        if (clusterCount < 2) return 0;

        var dimension = points[0].Length;
        var means = new Double[clusterCount][];
        var sizes = new Int32[clusterCount];
        for (var c = 0; c < clusterCount; c++) means[c] = new Double[dimension];
        var overall = new Double[dimension];
        var total = 0;
        for (var i = 0; i < points.Length; i++)
        {
            if (labels[i] < 0) continue;

            var label = labels[i];
            sizes[label]++;
            total++;
            for (var j = 0; j < dimension; j++)
            {
                means[label][j] += points[i][j];
                overall[j] += points[i][j];
            }
        }
        if (total <= clusterCount) return 0;

        for (var j = 0; j < dimension; j++) overall[j] /= total;
        for (var c = 0; c < clusterCount; c++)
        {
            for (var j = 0; j < dimension; j++) means[c][j] /= sizes[c];
        }

        var within = 0D;
        for (var i = 0; i < points.Length; i++)
        {
            if (labels[i] < 0) continue;

            within += SquaredDistance(points[i], means[labels[i]]);
        }

        var between = 0D;
        for (var c = 0; c < clusterCount; c++) between += sizes[c] * SquaredDistance(means[c], overall);

        return within > 0 ? between / (clusterCount - 1) / (within / (total - clusterCount)) : 0;
    }

    private static void Validate(Double[][] points, Int32[] labels)
    {
        if (points == null) throw new ArgumentNullException(nameof(points));
        if (labels == null) throw new ArgumentNullException(nameof(labels));
        if (points.Length != labels.Length) throw new ArgumentException("样本点与簇编号的数量不一致", nameof(labels));
        if (points.Length == 0) throw new ArgumentException("样本不能为空", nameof(points));
    }

    private static Double Distance(Double[] a, Double[] b) => Math.Sqrt(SquaredDistance(a, b));

    private static Double SquaredDistance(Double[] a, Double[] b)
    {
        var sum = 0D;
        for (var i = 0; i < a.Length; i++)
        {
            var diff = a[i] - b[i];
            sum += diff * diff;
        }

        return sum;
    }
}
