namespace NewLife.ML;

/// <summary>加权评估指标</summary>
/// <remarks>
/// 默认评估不加权，每个样本同等重要；当样本带有业务权重（金额、置信度）时，
/// 用本类按权重统计，避免大额样本被普通样本淹没。
/// </remarks>
/// <example>
/// <code>
/// var metrics = MlWeightedMetrics.ComputeClassification(expected, predicted, weights, 2);
/// Console.WriteLine($"加权准确率 {metrics.Accuracy:F3}");
/// </code>
/// </example>
public static class MlWeightedMetrics
{
    /// <summary>计算加权分类指标</summary>
    /// <param name="expected">真实标签</param>
    /// <param name="predicted">预测标签</param>
    /// <param name="weights">样本权重</param>
    /// <param name="classCount">类别数，0 表示按标签最大值推断</param>
    /// <returns>加权分类指标</returns>
    public static ClassificationMetrics ComputeClassification(Int32[] expected, Int32[] predicted, Double[] weights, Int32 classCount = 0)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (predicted == null) throw new ArgumentNullException(nameof(predicted));
        if (weights == null) throw new ArgumentNullException(nameof(weights));
        if (expected.Length != predicted.Length || expected.Length != weights.Length) throw new ArgumentException("标签与权重的样本数不一致");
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

        var matrix = new Double[classCount, classCount];
        var total = 0D;
        var correct = 0D;
        for (var i = 0; i < expected.Length; i++)
        {
            var y = expected[i];
            var p = predicted[i];
            if (y < 0 || y >= classCount || p < 0 || p >= classCount) throw new ArgumentException("标签超出类别数");

            matrix[y, p] += weights[i];
            total += weights[i];
            if (y == p) correct += weights[i];
        }
        if (total <= 0) throw new ArgumentException("权重之和必须大于 0", nameof(weights));

        var (precision, recall, f1) = ComputeClassMetrics(matrix, classCount);

        return new ClassificationMetrics
        {
            Accuracy = correct / total,
            Precision = precision,
            Recall = recall,
            F1 = f1,
            ClassCount = classCount,
            SampleCount = expected.Length,
        };
    }

    /// <summary>计算加权回归指标</summary>
    /// <param name="expected">真实值</param>
    /// <param name="predicted">预测值</param>
    /// <param name="weights">样本权重</param>
    /// <returns>加权回归指标</returns>
    public static RegressionMetrics ComputeRegression(Double[] expected, Double[] predicted, Double[] weights)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (predicted == null) throw new ArgumentNullException(nameof(predicted));
        if (weights == null) throw new ArgumentNullException(nameof(weights));
        if (expected.Length != predicted.Length || expected.Length != weights.Length) throw new ArgumentException("数值与权重的样本数不一致");
        if (expected.Length == 0) throw new ArgumentException("样本不能为空", nameof(expected));

        var total = 0D;
        var sum = 0D;
        for (var i = 0; i < weights.Length; i++)
        {
            total += weights[i];
            sum += weights[i] * expected[i];
        }
        if (total <= 0) throw new ArgumentException("权重之和必须大于 0", nameof(weights));

        var mean = sum / total;
        var mae = 0D;
        var mse = 0D;
        var sst = 0D;
        for (var i = 0; i < expected.Length; i++)
        {
            var weight = weights[i];
            var diff = predicted[i] - expected[i];
            mae += weight * Math.Abs(diff);
            mse += weight * diff * diff;
            var centered = expected[i] - mean;
            sst += weight * centered * centered;
        }
        mae /= total;
        mse /= total;

        return new RegressionMetrics
        {
            MAE = mae,
            MSE = mse,
            RMSE = Math.Sqrt(mse),
            R2 = sst > 1e-12 ? 1 - mse * total / sst : 0,
            SampleCount = expected.Length,
        };
    }

    private static (Double Precision, Double Recall, Double F1) ComputeClassMetrics(Double[,] matrix, Int32 classCount)
    {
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

        return (precision, recall, f1);
    }

    private static void GetClassMetrics(Double[,] matrix, Int32 label, Int32 classCount, out Double precision, out Double recall, out Double f1)
    {
        var truePositive = matrix[label, label];
        var predictedPositive = 0D;
        var actualPositive = 0D;
        for (var i = 0; i < classCount; i++)
        {
            predictedPositive += matrix[i, label];
            actualPositive += matrix[label, i];
        }

        precision = predictedPositive > 0 ? truePositive / predictedPositive : 0;
        recall = actualPositive > 0 ? truePositive / actualPositive : 0;
        f1 = precision + recall > 0 ? 2 * precision * recall / (precision + recall) : 0;
    }
}
