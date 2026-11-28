namespace NewLife.ML;

/// <summary>数据集切分工具</summary>
/// <remarks>所有切分均基于固定随机种子洗牌，保证同一份数据重复运行得到相同结果</remarks>
/// <example>
/// <code>
/// MlDataSplit.TrainValidation(1000, 0.2, 42, out var trainRows, out var validationRows);
/// var trainFrame = frame.Subset(trainRows);
/// </code>
/// </example>
public static class MlDataSplit
{
    /// <summary>生成洗牌后的行号数组</summary>
    /// <param name="count">样本行数</param>
    /// <param name="seed">随机种子</param>
    /// <returns>行号数组</returns>
    public static Int32[] Shuffle(Int32 count, Int32 seed = 42)
    {
        if (count < 0) throw new ArgumentOutOfRangeException(nameof(count));

        var indices = new Int32[count];
        for (var i = 0; i < count; i++) indices[i] = i;
        if (count < 2) return indices;

        // Fisher-Yates 洗牌，保证结果可复现
        var rand = new Random(seed);
        for (var i = count - 1; i > 0; i--)
        {
            var j = rand.Next(i + 1);
            (indices[i], indices[j]) = (indices[j], indices[i]);
        }

        return indices;
    }

    /// <summary>按比例切分训练集与验证集</summary>
    /// <param name="count">样本行数</param>
    /// <param name="ratio">验证集比例，小于等于 0 或大于等于 1 时两份都返回全部行</param>
    /// <param name="seed">随机种子</param>
    /// <param name="train">训练集行号</param>
    /// <param name="validation">验证集行号</param>
    public static void TrainValidation(Int32 count, Double ratio, Int32 seed, out Int32[] train, out Int32[] validation)
    {
        if (count < 0) throw new ArgumentOutOfRangeException(nameof(count));

        var indices = Shuffle(count, seed);
        if (ratio <= 0 || ratio >= 1 || count < 4)
        {
            train = indices;
            validation = indices;
            return;
        }

        var validationCount = (Int32)Math.Round(count * ratio);
        if (validationCount < 1) validationCount = 1;
        if (validationCount >= count) validationCount = count - 1;

        validation = new Int32[validationCount];
        Array.Copy(indices, validation, validationCount);

        train = new Int32[count - validationCount];
        Array.Copy(indices, validationCount, train, 0, train.Length);
    }

    /// <summary>把行号均分为若干折，每折轮流作为验证集</summary>
    /// <param name="count">样本行数</param>
    /// <param name="folds">折数，至少 2</param>
    /// <param name="seed">随机种子</param>
    /// <returns>每折的行号数组，数组长度为折数</returns>
    public static Int32[][] Fold(Int32 count, Int32 folds, Int32 seed = 42)
    {
        if (count < 0) throw new ArgumentOutOfRangeException(nameof(count));
        if (folds < 2) throw new ArgumentOutOfRangeException(nameof(folds), "折数至少为 2");
        if (count < folds * 2) throw new ArgumentException($"样本数 {count} 太少，{folds} 折交叉验证至少需要 {folds * 2} 行", nameof(count));

        var indices = Shuffle(count, seed);
        var result = new Int32[folds][];
        var baseSize = count / folds;
        var remainder = count % folds;
        var offset = 0;
        for (var f = 0; f < folds; f++)
        {
            var size = baseSize + (f < remainder ? 1 : 0);
            result[f] = new Int32[size];
            Array.Copy(indices, offset, result[f], 0, size);
            offset += size;
        }

        return result;
    }
}
