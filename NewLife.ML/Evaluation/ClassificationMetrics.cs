namespace NewLife.ML;

/// <summary>分类评估指标</summary>
/// <remarks>
/// <see cref="Precision"/>、<see cref="Recall"/>、<see cref="F1"/> 在二分类时取正类（标签 1），
/// 多分类时取各类别的宏平均；<see cref="AUC"/> 只支持二分类，多分类保持 0。
/// </remarks>
/// <example>
/// <code>
/// var metrics = ClassificationMetrics.Compute([0, 1, 1, 0], [0, 1, 0, 1]);
/// Console.WriteLine($"Accuracy={metrics.Accuracy:F3} F1={metrics.F1:F3}");
/// </code>
/// </example>
public class ClassificationMetrics
{
    /// <summary>准确率，预测正确样本占比</summary>
    public Double Accuracy { get; set; }

    /// <summary>精确率。二分类取正类，多分类取宏平均</summary>
    public Double Precision { get; set; }

    /// <summary>召回率。二分类取正类，多分类取宏平均</summary>
    public Double Recall { get; set; }

    /// <summary>F1 分数，精确率与召回率的调和平均</summary>
    public Double F1 { get; set; }

    /// <summary>ROC 曲线下面积，仅二分类有效</summary>
    public Double AUC { get; set; }

    /// <summary>混淆矩阵，行是真实类别，列是预测类别</summary>
    public Int32[,] ConfusionMatrix { get; set; }

    /// <summary>类别数</summary>
    public Int32 ClassCount { get; set; }

    /// <summary>样本数</summary>
    public Int32 SampleCount { get; set; }

    /// <summary>根据真实标签与预测标签计算分类指标</summary>
    /// <param name="expected">真实标签</param>
    /// <param name="predicted">预测标签</param>
    /// <param name="classCount">类别数，0 表示按标签最大值推断</param>
    /// <returns>分类指标</returns>
    public static ClassificationMetrics Compute(Int32[] expected, Int32[] predicted, Int32 classCount = 0)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (predicted == null) throw new ArgumentNullException(nameof(predicted));
        if (expected.Length != predicted.Length) throw new ArgumentException("真实标签与预测标签的样本数不一致", nameof(predicted));
        if (expected.Length == 0) throw new ArgumentException("样本不能为空", nameof(expected));

        if (classCount <= 0)
        {
            var max = 0;
            for (var i = 0; i < expected.Length; i++)
            {
                if (expected[i] > max) max = expected[i];
                if (predicted[i] > max) max = predicted[i];
            }
            classCount = max + 1;
        }

        var matrix = new Int32[classCount, classCount];
        var correct = 0;
        for (var i = 0; i < expected.Length; i++)
        {
            var y = expected[i];
            var p = predicted[i];
            if (y < 0 || y >= classCount) throw new ArgumentException($"真实标签 {y} 超出类别数 {classCount}", nameof(expected));
            if (p < 0 || p >= classCount) throw new ArgumentException($"预测标签 {p} 超出类别数 {classCount}", nameof(predicted));

            matrix[y, p]++;
            if (y == p) correct++;
        }

        var total = expected.Length;
        var precision = 0D;
        var recall = 0D;
        var f1 = 0D;
        if (classCount == 2)
        {
            GetClassMetrics(matrix, 1, classCount, out precision, out recall, out f1);
        }
        else
        {
            var sumP = 0D;
            var sumR = 0D;
            var sumF = 0D;
            for (var c = 0; c < classCount; c++)
            {
                GetClassMetrics(matrix, c, classCount, out var p, out var r, out var f);
                sumP += p;
                sumR += r;
                sumF += f;
            }
            precision = sumP / classCount;
            recall = sumR / classCount;
            f1 = sumF / classCount;
        }

        return new ClassificationMetrics
        {
            Accuracy = (Double)correct / total,
            Precision = precision,
            Recall = recall,
            F1 = f1,
            ConfusionMatrix = matrix,
            ClassCount = classCount,
            SampleCount = total,
        };
    }

    /// <summary>计算二分类 ROC 曲线下面积</summary>
    /// <param name="expected">真实标签，0 或 1</param>
    /// <param name="positiveScores">正类得分，越大越可能是正类</param>
    /// <returns>AUC 面积，0~1。样本中缺少正类或负类时返回 0</returns>
    public static Double ComputeAUC(Int32[] expected, Double[] positiveScores)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (positiveScores == null) throw new ArgumentNullException(nameof(positiveScores));
        if (expected.Length != positiveScores.Length) throw new ArgumentException("标签与得分的样本数不一致", nameof(positiveScores));

        var posCount = 0;
        for (var i = 0; i < expected.Length; i++)
        {
            if (expected[i] == 1) posCount++;
        }
        var negCount = expected.Length - posCount;
        if (posCount == 0 || negCount == 0) return 0;

        // 按得分升序排列，同分取平均秩，再用 Mann-Whitney U 统计量换算 AUC
        var orders = new Int32[expected.Length];
        for (var i = 0; i < orders.Length; i++) orders[i] = i;
        Array.Sort(orders, (a, b) => positiveScores[a].CompareTo(positiveScores[b]));

        var rankSum = 0D;
        var i2 = 0;
        while (i2 < orders.Length)
        {
            var end = i2;
            while (end + 1 < orders.Length && positiveScores[orders[end + 1]] == positiveScores[orders[i2]]) end++;

            // 秩从 1 开始，同分取区间平均秩
            var averageRank = (i2 + end + 2) / 2D;
            for (var k = i2; k <= end; k++)
            {
                if (expected[orders[k]] == 1) rankSum += averageRank;
            }
            i2 = end + 1;
        }

        return (rankSum - posCount * (posCount + 1) / 2D) / ((Double)posCount * negCount);
    }

    private static void GetClassMetrics(Int32[,] matrix, Int32 label, Int32 classCount, out Double precision, out Double recall, out Double f1)
    {
        var truePositive = matrix[label, label];
        var predictedPositive = 0;
        var actualPositive = 0;
        for (var i = 0; i < classCount; i++)
        {
            predictedPositive += matrix[i, label];
            actualPositive += matrix[label, i];
        }

        precision = predictedPositive > 0 ? (Double)truePositive / predictedPositive : 0;
        recall = actualPositive > 0 ? (Double)truePositive / actualPositive : 0;
        f1 = precision + recall > 0 ? 2 * precision * recall / (precision + recall) : 0;
    }
}
