namespace NewLife.ML;

/// <summary>数据切分策略</summary>
public enum MlSplitStrategy
{
    /// <summary>随机切分，适用于样本独立同分布的常规场景</summary>
    Random,

    /// <summary>分层切分，按标签比例分配，适用于类别不平衡</summary>
    Stratified,

    /// <summary>分组切分，同一分组只出现在训练集或验证集一侧，避免信息泄漏</summary>
    Group,

    /// <summary>时间切分，按时间列先后切分，用过去预测未来</summary>
    Time,
}

/// <summary>数据切分器</summary>
/// <remarks>
/// 随机切分是最常见的做法，但客户、设备、门店等分组数据会因同一对象跨训练与验证而虚高指标；
/// 时序数据随机切分则会把未来信息泄漏到训练集。本类按策略提供对应的切分与分折方式。
/// </remarks>
/// <example>
/// <code>
/// var options = new MlTrainerOptions { SplitStrategy = MlSplitStrategy.Group, GroupColumn = "CustomerId" };
/// MlSplitter.TrainValidation(frame, "Churn", 0.25, options, out var trainRows, out var validationRows);
/// </code>
/// </example>
public static class MlSplitter
{
    /// <summary>按策略切分训练集与验证集</summary>
    /// <param name="frame">样本容器</param>
    /// <param name="labelColumn">标签列名，分层切分时必填</param>
    /// <param name="ratio">验证集比例，小于等于 0 或大于等于 1 时两份都返回全部行</param>
    /// <param name="options">训练参数，提供策略、种子、分组列与时间列</param>
    /// <param name="train">训练集行号</param>
    /// <param name="validation">验证集行号</param>
    public static void TrainValidation(MlFrame frame, String labelColumn, Double ratio, MlTrainerOptions options, out Int32[] train, out Int32[] validation)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        options ??= new MlTrainerOptions();

        var count = frame.RowCount;
        var all = new Int32[count];
        for (var i = 0; i < count; i++) all[i] = i;

        if (ratio <= 0 || ratio >= 1 || count < 4)
        {
            train = all;
            validation = all;
            return;
        }

        switch (options.SplitStrategy)
        {
            case MlSplitStrategy.Stratified:
                Stratified(frame, labelColumn, ratio, options.Seed, out train, out validation);
                break;
            case MlSplitStrategy.Group:
                Group(frame, options.GroupColumn, ratio, options.Seed, out train, out validation);
                break;
            case MlSplitStrategy.Time:
                Time(frame, options.TimeColumn, ratio, out train, out validation);
                break;
            default:
                MlDataSplit.TrainValidation(count, ratio, options.Seed, out train, out validation);
                break;
        }

        // 极端样本下某侧可能为空，退回随机切分保证训练可以继续
        if (train.Length == 0 || validation.Length == 0)
            MlDataSplit.TrainValidation(count, ratio, options.Seed, out train, out validation);
    }

    /// <summary>按策略把行号切成若干折</summary>
    /// <param name="frame">样本容器</param>
    /// <param name="labelColumn">标签列名，分层切分时必填</param>
    /// <param name="folds">折数，至少 2</param>
    /// <param name="options">训练参数，提供策略、种子、分组列与时间列</param>
    /// <returns>每折的行号数组</returns>
    public static Int32[][] Fold(MlFrame frame, String labelColumn, Int32 folds, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (folds < 2) throw new ArgumentOutOfRangeException(nameof(folds), "折数至少为 2");

        options ??= new MlTrainerOptions();
        var count = frame.RowCount;

        return options.SplitStrategy switch
        {
            MlSplitStrategy.Stratified => StratifiedFold(frame, labelColumn, folds, options.Seed),
            MlSplitStrategy.Group => GroupFold(frame, options.GroupColumn, folds, options.Seed),
            MlSplitStrategy.Time => TimeFold(frame, options.TimeColumn, folds),
            _ => MlDataSplit.Fold(count, folds, options.Seed),
        };
    }

    private static void Stratified(MlFrame frame, String labelColumn, Double ratio, Int32 seed, out Int32[] train, out Int32[] validation)
    {
        if (labelColumn.IsNullOrEmpty()) throw new ArgumentException("分层切分必须指定标签列", nameof(labelColumn));
        if (!frame.TryGetColumn(labelColumn, out var labels)) throw new KeyNotFoundException($"不存在标签列[{labelColumn}]");

        var groups = GroupRowsByValue(labels);
        var trainRows = new List<Int32>(frame.RowCount);
        var validationRows = new List<Int32>();
        var index = 0;
        foreach (var group in groups.Values)
        {
            var rows = group.ToArray();
            Shuffle(rows, seed + index++);

            var validationCount = (Int32)Math.Round(rows.Length * ratio);
            if (rows.Length >= 2)
            {
                if (validationCount < 1) validationCount = 1;
                if (validationCount >= rows.Length) validationCount = rows.Length - 1;
            }
            else
            {
                validationCount = 0;
            }

            for (var i = 0; i < rows.Length; i++)
            {
                if (i < validationCount) validationRows.Add(rows[i]);
                else trainRows.Add(rows[i]);
            }
        }

        train = trainRows.ToArray();
        validation = validationRows.ToArray();
    }

    private static void Group(MlFrame frame, String groupColumn, Double ratio, Int32 seed, out Int32[] train, out Int32[] validation)
    {
        if (groupColumn.IsNullOrEmpty()) throw new ArgumentException("分组切分必须指定分组列", nameof(groupColumn));
        if (!frame.TryGetColumn(groupColumn, out var groups)) throw new KeyNotFoundException($"不存在分组列[{groupColumn}]");

        var rowsByGroup = GroupRowsByValue(groups);
        var keys = new List<Double>(rowsByGroup.Keys);
        Shuffle(keys, seed);

        var target = (Int32)Math.Round(frame.RowCount * ratio);
        var validationRows = new List<Int32>();
        var trainRows = new List<Int32>();
        for (var i = 0; i < keys.Count; i++)
        {
            var rows = rowsByGroup[keys[i]];
            // 至少留一个分组给训练集
            if (validationRows.Count < target && i < keys.Count - 1) validationRows.AddRange(rows);
            else trainRows.AddRange(rows);
        }

        train = trainRows.ToArray();
        validation = validationRows.ToArray();
    }

    private static void Time(MlFrame frame, String timeColumn, Double ratio, out Int32[] train, out Int32[] validation)
    {
        if (timeColumn.IsNullOrEmpty()) throw new ArgumentException("时间切分必须指定时间列", nameof(timeColumn));
        if (!frame.TryGetColumn(timeColumn, out var times)) throw new KeyNotFoundException($"不存在时间列[{timeColumn}]");

        var rows = SortByTime(times);
        var validationCount = (Int32)Math.Round(rows.Length * ratio);
        if (validationCount < 1) validationCount = 1;
        if (validationCount >= rows.Length) validationCount = rows.Length - 1;

        train = new Int32[rows.Length - validationCount];
        Array.Copy(rows, train, train.Length);
        validation = new Int32[validationCount];
        Array.Copy(rows, train.Length, validation, 0, validationCount);
    }

    private static Int32[][] StratifiedFold(MlFrame frame, String labelColumn, Int32 folds, Int32 seed)
    {
        if (labelColumn.IsNullOrEmpty()) throw new ArgumentException("分层切分必须指定标签列", nameof(labelColumn));
        if (!frame.TryGetColumn(labelColumn, out var labels)) throw new KeyNotFoundException($"不存在标签列[{labelColumn}]");

        var result = new List<Int32>[folds];
        for (var i = 0; i < folds; i++) result[i] = [];

        var groups = GroupRowsByValue(labels);
        var offset = 0;
        foreach (var group in groups.Values)
        {
            var rows = group.ToArray();
            Shuffle(rows, seed + offset++);
            for (var i = 0; i < rows.Length; i++) result[i % folds].Add(rows[i]);
        }

        var foldsResult = new Int32[folds][];
        for (var i = 0; i < folds; i++)
        {
            if (result[i].Count == 0) throw new ArgumentException($"样本数太少，{folds} 折交叉验证至少需要 {folds} 行", nameof(folds));
            foldsResult[i] = result[i].ToArray();
        }

        return foldsResult;
    }

    private static Int32[][] GroupFold(MlFrame frame, String groupColumn, Int32 folds, Int32 seed)
    {
        if (groupColumn.IsNullOrEmpty()) throw new ArgumentException("分组切分必须指定分组列", nameof(groupColumn));
        if (!frame.TryGetColumn(groupColumn, out var groups)) throw new KeyNotFoundException($"不存在分组列[{groupColumn}]");

        var rowsByGroup = GroupRowsByValue(groups);
        var keys = new List<Double>(rowsByGroup.Keys);
        Shuffle(keys, seed);

        var result = new List<Int32>[folds];
        for (var i = 0; i < folds; i++) result[i] = [];
        for (var i = 0; i < keys.Count; i++) result[i % folds].AddRange(rowsByGroup[keys[i]]);

        var foldsResult = new Int32[folds][];
        for (var i = 0; i < folds; i++)
        {
            if (result[i].Count == 0) throw new ArgumentException($"分组数太少，{folds} 折交叉验证至少需要 {folds} 个分组", nameof(folds));
            foldsResult[i] = result[i].ToArray();
        }

        return foldsResult;
    }

    private static Int32[][] TimeFold(MlFrame frame, String timeColumn, Int32 folds)
    {
        if (timeColumn.IsNullOrEmpty()) throw new ArgumentException("时间切分必须指定时间列", nameof(timeColumn));
        if (!frame.TryGetColumn(timeColumn, out var times)) throw new KeyNotFoundException($"不存在时间列[{timeColumn}]");

        var rows = SortByTime(times);
        var baseSize = rows.Length / folds;
        if (baseSize < 1) throw new ArgumentException($"样本数 {rows.Length} 太少，{folds} 折交叉验证至少需要 {folds} 行", nameof(folds));

        var result = new Int32[folds][];
        var offset = 0;
        for (var f = 0; f < folds; f++)
        {
            var size = baseSize + (f < rows.Length % folds ? 1 : 0);
            result[f] = new Int32[size];
            Array.Copy(rows, offset, result[f], 0, size);
            offset += size;
        }

        return result;
    }

    private static Dictionary<Double, List<Int32>> GroupRowsByValue(Double[] values)
    {
        var groups = new Dictionary<Double, List<Int32>>();
        for (var i = 0; i < values.Length; i++)
        {
            var key = values[i];
            if (!groups.TryGetValue(key, out var list))
            {
                list = [];
                groups[key] = list;
            }
            list.Add(i);
        }

        return groups;
    }

    private static Int32[] SortByTime(Double[] times)
    {
        var rows = new Int32[times.Length];
        for (var i = 0; i < rows.Length; i++) rows[i] = i;

        Array.Sort(rows, (a, b) =>
        {
            var compare = times[a].CompareTo(times[b]);
            return compare != 0 ? compare : a.CompareTo(b);
        });

        return rows;
    }

    private static void Shuffle<T>(IList<T> values, Int32 seed)
    {
        var rand = new Random(seed);
        for (var i = values.Count - 1; i > 0; i--)
        {
            var j = rand.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }
}
