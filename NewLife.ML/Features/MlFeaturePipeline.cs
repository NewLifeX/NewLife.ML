using NewLife.Serialization;

namespace NewLife.ML;

/// <summary>缺失值填充策略</summary>
public enum MlFillStrategy
{
    /// <summary>均值填充</summary>
    Mean,

    /// <summary>中位数填充</summary>
    Median,

    /// <summary>众数填充</summary>
    Mode,

    /// <summary>常量填充</summary>
    Constant,

    /// <summary>前向填充，适合时序</summary>
    Forward,
}

/// <summary>数值变换类型</summary>
public enum MlScalerKind
{
    /// <summary>标准化，均值 0、标准差 1</summary>
    Standardize,

    /// <summary>归一化到 0~1</summary>
    MinMax,

    /// <summary>对数变换</summary>
    Log,
}

/// <summary>类别编码类型</summary>
public enum MlEncodingKind
{
    /// <summary>序号编码</summary>
    Ordinal,

    /// <summary>独热编码</summary>
    OneHot,

    /// <summary>目标编码，用类别对应的目标均值替换</summary>
    Target,

    /// <summary>频次编码，用类别出现次数替换，适合高基数类别</summary>
    Frequency,

    /// <summary>哈希编码，把类别映射到固定数量的桶</summary>
    Hash,
}

/// <summary>特征变换步骤类型</summary>
public enum MlFeatureStepKind
{
    /// <summary>缺失值填充</summary>
    FillMissing,

    /// <summary>数值变换</summary>
    Scale,

    /// <summary>等频分箱</summary>
    Binning,

    /// <summary>类别编码</summary>
    Encoding,

    /// <summary>WOE 编码</summary>
    Woe,

    /// <summary>特征选择</summary>
    Select,
}

/// <summary>单个特征变换步骤</summary>
/// <remarks>
/// 步骤先 <see cref="Fit"/> 学习参数，再 <see cref="Transform"/> 应用；
/// 学习到的参数全部是基础类型数组，可随 <see cref="MlFeaturePipeline"/> 序列化进模型元信息。
/// </remarks>
public class MlFeatureStep
{
    /// <summary>步骤类型</summary>
    public MlFeatureStepKind Kind { get; set; }

    /// <summary>作用列，为空时表示除目标列外的全部列</summary>
    public String[] Columns { get; set; } = [];

    /// <summary>目标列名，目标编码与 WOE 必填</summary>
    public String TargetColumn { get; set; }

    /// <summary>缺失值填充策略</summary>
    public MlFillStrategy FillStrategy { get; set; }

    /// <summary>常量填充值</summary>
    public Double FillValue { get; set; }

    /// <summary>是否追加缺失标记列</summary>
    public Boolean AddMissingIndicator { get; set; }

    /// <summary>数值变换类型</summary>
    public MlScalerKind Scaler { get; set; }

    /// <summary>类别编码类型</summary>
    public MlEncodingKind Encoding { get; set; }

    /// <summary>分箱数</summary>
    public Int32 BinCount { get; set; } = 10;

    /// <summary>独热编码的最大类别数</summary>
    public Int32 MaxCategories { get; set; } = 50;

    /// <summary>哈希编码的桶数量，默认 64</summary>
    public Int32 HashBucketCount { get; set; } = 64;

    /// <summary>特征选择保留的最大特征数，0 表示不限制</summary>
    public Int32 MaxFeatures { get; set; }

    /// <summary>特征选择的最小方差</summary>
    public Double MinVariance { get; set; } = 1e-12;

    /// <summary>特征选择的最大相关系数</summary>
    public Double MaxCorrelation { get; set; } = 0.95;

    /// <summary>频次编码的类别计数，按列顺序</summary>
    public Double[][] FrequencyCounts { get; set; } = [];

    /// <summary>特征选择前的候选列，变换时用于保留新出现的列</summary>
    public String[] CandidateColumns { get; set; } = [];

    /// <summary>填充值，按列顺序</summary>
    public Double[] FillValues { get; set; } = [];

    /// <summary>均值，按列顺序</summary>
    public Double[] Means { get; set; } = [];

    /// <summary>标准差，按列顺序</summary>
    public Double[] StandardDeviations { get; set; } = [];

    /// <summary>最小值，按列顺序</summary>
    public Double[] Mins { get; set; } = [];

    /// <summary>最大值，按列顺序</summary>
    public Double[] Maxs { get; set; } = [];

    /// <summary>对数变换偏移，按列顺序</summary>
    public Double[] Offsets { get; set; } = [];

    /// <summary>分箱边界，按列存放升序内边界</summary>
    public Double[][] BinEdges { get; set; } = [];

    /// <summary>类别取值，按列存放升序类别</summary>
    public Double[][] Categories { get; set; } = [];

    /// <summary>目标编码均值，按列存放类别对应的目标均值</summary>
    public Double[][] TargetMeans { get; set; } = [];

    /// <summary>WOE 值，按列存放分箱对应的 WOE</summary>
    public Double[][] WoeValues { get; set; } = [];

    /// <summary>IV 值，按列顺序</summary>
    public Double[] InformationValues { get; set; } = [];

    /// <summary>创建缺失值填充步骤</summary>
    /// <param name="strategy">填充策略</param>
    /// <param name="columns">作用列，为空表示全部特征列</param>
    /// <returns>变换步骤</returns>
    public static MlFeatureStep FillMissing(MlFillStrategy strategy, params String[] columns) => new()
    {
        Kind = MlFeatureStepKind.FillMissing,
        FillStrategy = strategy,
        Columns = columns ?? [],
    };

    /// <summary>创建数值变换步骤</summary>
    /// <param name="kind">变换类型</param>
    /// <param name="columns">作用列，为空表示全部特征列</param>
    /// <returns>变换步骤</returns>
    public static MlFeatureStep Scale(MlScalerKind kind, params String[] columns) => new()
    {
        Kind = MlFeatureStepKind.Scale,
        Scaler = kind,
        Columns = columns ?? [],
    };

    /// <summary>创建等频分箱步骤</summary>
    /// <param name="bins">分箱数，至少 2</param>
    /// <param name="columns">作用列，为空表示全部特征列</param>
    /// <returns>变换步骤</returns>
    public static MlFeatureStep Binning(Int32 bins, params String[] columns) => new()
    {
        Kind = MlFeatureStepKind.Binning,
        BinCount = bins,
        Columns = columns ?? [],
    };

    /// <summary>创建类别编码步骤</summary>
    /// <param name="kind">编码类型</param>
    /// <param name="columns">作用列，必须显式指定</param>
    /// <returns>变换步骤</returns>
    public static MlFeatureStep Encode(MlEncodingKind kind, params String[] columns) => new()
    {
        Kind = MlFeatureStepKind.Encoding,
        Encoding = kind,
        Columns = columns ?? [],
    };

    /// <summary>创建 WOE 编码步骤</summary>
    /// <param name="targetColumn">二分类目标列，取值 0/1</param>
    /// <param name="bins">分箱数，至少 2</param>
    /// <param name="columns">作用列，必须显式指定</param>
    /// <returns>变换步骤</returns>
    public static MlFeatureStep Woe(String targetColumn, Int32 bins, params String[] columns) => new()
    {
        Kind = MlFeatureStepKind.Woe,
        TargetColumn = targetColumn,
        BinCount = bins,
        Columns = columns ?? [],
    };

    /// <summary>创建频次编码步骤</summary>
    /// <param name="columns">作用列，必须显式指定</param>
    /// <returns>变换步骤</returns>
    public static MlFeatureStep Frequency(params String[] columns) => new()
    {
        Kind = MlFeatureStepKind.Encoding,
        Encoding = MlEncodingKind.Frequency,
        Columns = columns ?? [],
    };

    /// <summary>创建哈希编码步骤</summary>
    /// <param name="buckets">桶数量</param>
    /// <param name="columns">作用列，必须显式指定</param>
    /// <returns>变换步骤</returns>
    public static MlFeatureStep Hash(Int32 buckets, params String[] columns) => new()
    {
        Kind = MlFeatureStepKind.Encoding,
        Encoding = MlEncodingKind.Hash,
        HashBucketCount = buckets,
        Columns = columns ?? [],
    };

    /// <summary>创建特征选择步骤</summary>
    /// <param name="targetColumn">标签列名，用于互信息排序，可为空</param>
    /// <param name="maxFeatures">保留的最大特征数，0 表示不限制</param>
    /// <returns>变换步骤</returns>
    public static MlFeatureStep Select(String targetColumn, Int32 maxFeatures = 0) => new()
    {
        Kind = MlFeatureStepKind.Select,
        TargetColumn = targetColumn,
        MaxFeatures = maxFeatures,
    };

    /// <summary>从样本学习变换参数</summary>
    /// <param name="frame">训练样本</param>
    /// <returns>当前步骤，便于链式调用</returns>
    public MlFeatureStep Fit(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        Columns = ResolveColumns(frame);
        if (Columns.Length == 0) throw new InvalidOperationException("至少需要一个作用列");

        switch (Kind)
        {
            case MlFeatureStepKind.FillMissing:
                FitFill(frame);
                break;
            case MlFeatureStepKind.Scale:
                FitScale(frame);
                break;
            case MlFeatureStepKind.Binning:
                FitBinning(frame);
                break;
            case MlFeatureStepKind.Encoding:
                FitEncoding(frame);
                break;
            case MlFeatureStepKind.Woe:
                FitWoe(frame);
                break;
            case MlFeatureStepKind.Select:
                FitSelect(frame);
                break;
            default:
                throw new NotSupportedException($"不支持的特征变换 {Kind}");
        }

        return this;
    }

    /// <summary>应用变换</summary>
    /// <param name="frame">样本</param>
    /// <returns>变换后的新容器</returns>
    public MlFrame Transform(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (Columns.Length == 0) throw new InvalidOperationException("步骤尚未拟合，请先调用 Fit");

        return Kind switch
        {
            MlFeatureStepKind.FillMissing => TransformFill(frame),
            MlFeatureStepKind.Scale => TransformScale(frame),
            MlFeatureStepKind.Binning => TransformBinning(frame),
            MlFeatureStepKind.Encoding => TransformEncoding(frame),
            MlFeatureStepKind.Woe => TransformWoe(frame),
            MlFeatureStepKind.Select => TransformSelect(frame),
            _ => throw new NotSupportedException($"不支持的特征变换 {Kind}"),
        };
    }

    private String[] ResolveColumns(MlFrame frame)
    {
        if (Columns is { Length: > 0 }) return (String[])Columns.Clone();

        var names = new List<String>();
        foreach (var name in frame.ColumnNames)
        {
            if (TargetColumn.IsNullOrEmpty() || name != TargetColumn) names.Add(name);
        }

        return names.ToArray();
    }

    private Int32 IndexOf(String name)
    {
        for (var i = 0; i < Columns.Length; i++)
        {
            if (Columns[i] == name) return i;
        }

        return -1;
    }

    private void FitFill(MlFrame frame)
    {
        FillValues = new Double[Columns.Length];
        for (var c = 0; c < Columns.Length; c++)
        {
            var values = frame.GetColumn(Columns[c]);
            FillValues[c] = FillStrategy switch
            {
                MlFillStrategy.Mean => Mean(values),
                MlFillStrategy.Median => Quantile(Sorted(values), 0.5),
                MlFillStrategy.Mode => Mode(values),
                MlFillStrategy.Constant => FillValue,
                _ => 0,
            };
        }
    }

    private MlFrame TransformFill(MlFrame frame)
    {
        var result = new MlFrame();
        for (var c = 0; c < frame.ColumnCount; c++)
        {
            var name = frame.ColumnNames[c];
            var values = (Double[])frame.GetColumn(name).Clone();
            var index = IndexOf(name);
            if (index < 0)
            {
                result.AddColumn(name, values);
                continue;
            }

            var fill = FillValues[index];
            var last = Double.NaN;
            var source = frame.GetColumn(name);
            for (var i = 0; i < values.Length; i++)
            {
                if (!Double.IsNaN(values[i]))
                {
                    last = values[i];
                    continue;
                }

                values[i] = FillStrategy == MlFillStrategy.Forward ? last : fill;
            }
            result.AddColumn(name, values);

            if (AddMissingIndicator)
            {
                var flags = new Double[source.Length];
                for (var i = 0; i < flags.Length; i++) flags[i] = Double.IsNaN(source[i]) ? 1 : 0;
                result.AddColumn($"{name}_Missing", flags);
            }
        }

        return result;
    }

    private void FitScale(MlFrame frame)
    {
        Means = new Double[Columns.Length];
        StandardDeviations = new Double[Columns.Length];
        Mins = new Double[Columns.Length];
        Maxs = new Double[Columns.Length];
        Offsets = new Double[Columns.Length];
        for (var c = 0; c < Columns.Length; c++)
        {
            var values = Sorted(frame.GetColumn(Columns[c]));
            var min = values[0];
            var max = values[values.Length - 1];
            Mins[c] = min;
            Maxs[c] = max;
            Means[c] = Mean(values);
            StandardDeviations[c] = Std(values, Means[c]);
            Offsets[c] = min <= 0 ? 1 - min : 0;
        }
    }

    private MlFrame TransformScale(MlFrame frame)
    {
        var result = new MlFrame();
        for (var c = 0; c < frame.ColumnCount; c++)
        {
            var name = frame.ColumnNames[c];
            var source = frame.GetColumn(name);
            var index = IndexOf(name);
            var values = (Double[])source.Clone();
            if (index >= 0)
            {
                for (var i = 0; i < values.Length; i++)
                {
                    values[i] = Scaler switch
                    {
                        MlScalerKind.Standardize => StandardDeviations[index] > 0 ? (source[i] - Means[index]) / StandardDeviations[index] : 0,
                        MlScalerKind.MinMax => Maxs[index] > Mins[index] ? (source[i] - Mins[index]) / (Maxs[index] - Mins[index]) : 0,
                        _ => Math.Log(Math.Max(0, source[i] + Offsets[index]) + 1e-12),
                    };
                }
            }
            result.AddColumn(name, values);
        }

        return result;
    }

    private void FitBinning(MlFrame frame)
    {
        if (BinCount < 2) throw new ArgumentOutOfRangeException(nameof(BinCount), "分箱数至少为 2");

        BinEdges = new Double[Columns.Length][];
        for (var c = 0; c < Columns.Length; c++)
        {
            var sorted = Sorted(frame.GetColumn(Columns[c]));
            var edges = new Double[BinCount - 1];
            for (var i = 1; i < BinCount; i++) edges[i - 1] = Quantile(sorted, (Double)i / BinCount);
            BinEdges[c] = edges;
        }
    }

    private MlFrame TransformBinning(MlFrame frame)
    {
        var result = new MlFrame();
        for (var c = 0; c < frame.ColumnCount; c++)
        {
            var name = frame.ColumnNames[c];
            var source = frame.GetColumn(name);
            var index = IndexOf(name);
            if (index < 0)
            {
                result.AddColumn(name, (Double[])source.Clone());
                continue;
            }

            var values = new Double[source.Length];
            for (var i = 0; i < values.Length; i++) values[i] = BinOf(source[i], BinEdges[index]);
            result.AddColumn(name, values);
        }

        return result;
    }

    private void FitEncoding(MlFrame frame)
    {
        if (Columns.Length == 0) throw new InvalidOperationException("类别编码必须显式指定作用列");

        Categories = new Double[Columns.Length][];
        TargetMeans = new Double[Columns.Length][];
        FrequencyCounts = new Double[Columns.Length][];
        Double[] target = null;
        if (Encoding == MlEncodingKind.Target)
        {
            if (TargetColumn.IsNullOrEmpty()) throw new ArgumentException("目标编码必须指定目标列", nameof(TargetColumn));
            target = frame.GetColumn(TargetColumn);
        }

        for (var c = 0; c < Columns.Length; c++)
        {
            var values = frame.GetColumn(Columns[c]);
            var distinct = new List<Double>();
            for (var i = 0; i < values.Length; i++)
            {
                if (Double.IsNaN(values[i]) || distinct.Contains(values[i])) continue;

                distinct.Add(values[i]);
            }
            distinct.Sort();
            if (Encoding == MlEncodingKind.OneHot && distinct.Count > MaxCategories)
                throw new InvalidOperationException($"列[{Columns[c]}]类别数 {distinct.Count} 超过上限 {MaxCategories}");

            Categories[c] = distinct.ToArray();
            if (Encoding == MlEncodingKind.Frequency)
            {
                var counts = new Double[distinct.Count];
                for (var i = 0; i < values.Length; i++)
                {
                    var position = distinct.IndexOf(values[i]);
                    if (position >= 0) counts[position]++;
                }
                FrequencyCounts[c] = counts;
            }
            if (Encoding == MlEncodingKind.Target)
            {
                var means = new Double[distinct.Count];
                for (var k = 0; k < distinct.Count; k++)
                {
                    var sum = 0D;
                    var count = 0;
                    for (var i = 0; i < values.Length; i++)
                    {
                        if (values[i] != distinct[k]) continue;

                        sum += target[i];
                        count++;
                    }
                    means[k] = count > 0 ? sum / count : 0;
                }
                TargetMeans[c] = means;
            }
        }
    }

    private MlFrame TransformEncoding(MlFrame frame)
    {
        var result = new MlFrame();
        for (var c = 0; c < frame.ColumnCount; c++)
        {
            var name = frame.ColumnNames[c];
            var source = frame.GetColumn(name);
            var index = IndexOf(name);
            if (index < 0)
            {
                result.AddColumn(name, (Double[])source.Clone());
                continue;
            }

            if (Encoding == MlEncodingKind.OneHot)
            {
                for (var k = 0; k < Categories[index].Length; k++)
                {
                    var flags = new Double[source.Length];
                    for (var i = 0; i < flags.Length; i++) flags[i] = source[i] == Categories[index][k] ? 1 : 0;
                    result.AddColumn($"{name}_{FormatCategory(Categories[index][k])}", flags);
                }
                continue;
            }

            var values = new Double[source.Length];
            if (Encoding == MlEncodingKind.Hash)
            {
                var buckets = HashBucketCount > 0 ? HashBucketCount : 64;
                for (var i = 0; i < values.Length; i++) values[i] = HashValue(source[i]) % buckets;
                result.AddColumn(name, values);
                continue;
            }

            for (var i = 0; i < values.Length; i++)
            {
                var position = Array.IndexOf(Categories[index], source[i]);
                values[i] = Encoding switch
                {
                    MlEncodingKind.Ordinal => position,
                    MlEncodingKind.Frequency => position >= 0 ? FrequencyCounts[index][position] : 0,
                    _ => position >= 0 ? TargetMeans[index][position] : 0,
                };
            }
            result.AddColumn(name, values);
        }

        return result;
    }

    private void FitSelect(MlFrame frame)
    {
        CandidateColumns = ResolveColumns(frame);
        var options = new MlFeatureSelectorOptions
        {
            MaxFeatures = MaxFeatures,
            MinVariance = MinVariance,
            MaxCorrelation = MaxCorrelation,
        };

        Columns = MlFeatureSelector.Select(frame, TargetColumn, options);
        if (Columns.Length == 0) throw new InvalidOperationException("特征选择后没有可用特征");
    }

    private MlFrame TransformSelect(MlFrame frame)
    {
        var selected = new HashSet<String>(Columns, StringComparer.Ordinal);
        var candidates = new HashSet<String>(CandidateColumns ?? [], StringComparer.Ordinal);

        var result = new MlFrame();
        foreach (var name in frame.ColumnNames)
        {
            if (selected.Contains(name) || !candidates.Contains(name)) result.AddColumn(name, frame.GetColumn(name));
        }

        return result;
    }

    private static Int32 HashValue(Double value)
    {
        if (Double.IsNaN(value)) return 0;

        var bits = BitConverter.DoubleToInt64Bits(value);
        var hash = (UInt32)(bits ^ (bits >> 32));
        hash ^= hash >> 16;
        hash *= 0x7feb352d;
        hash ^= hash >> 15;
        hash *= 0x846ca68b;
        hash ^= hash >> 16;

        return (Int32)(hash & 0x7FFFFFFF);
    }

    private void FitWoe(MlFrame frame)
    {
        if (TargetColumn.IsNullOrEmpty()) throw new ArgumentException("WOE 编码必须指定目标列", nameof(TargetColumn));
        if (BinCount < 2) throw new ArgumentOutOfRangeException(nameof(BinCount), "分箱数至少为 2");

        var target = frame.GetColumn(TargetColumn);
        var totalBad = 0;
        var totalGood = 0;
        for (var i = 0; i < target.Length; i++)
        {
            if (Math.Abs(target[i]) > 1e-6 && Math.Abs(target[i] - 1) > 1e-6)
                throw new ArgumentException($"WOE 目标列必须为 0/1，第 {i + 1} 行为 {target[i]}", nameof(target));

            if (target[i] > 0.5) totalBad++;
            else totalGood++;
        }
        if (totalBad == 0 || totalGood == 0) throw new ArgumentException("WOE 目标列必须同时包含 0 和 1", nameof(target));

        BinEdges = new Double[Columns.Length][];
        WoeValues = new Double[Columns.Length][];
        InformationValues = new Double[Columns.Length];
        for (var c = 0; c < Columns.Length; c++)
        {
            var source = frame.GetColumn(Columns[c]);
            var sorted = Sorted(source);
            var edges = new Double[BinCount - 1];
            for (var i = 1; i < BinCount; i++) edges[i - 1] = Quantile(sorted, (Double)i / BinCount);
            BinEdges[c] = edges;

            var bad = new Int32[BinCount];
            var good = new Int32[BinCount];
            for (var i = 0; i < source.Length; i++)
            {
                var bin = BinOf(source[i], edges);
                if (target[i] > 0.5) bad[bin]++;
                else good[bin]++;
            }

            var woe = new Double[BinCount];
            var iv = 0D;
            for (var b = 0; b < BinCount; b++)
            {
                var badShare = (bad[b] + 0.5) / (totalBad + 0.5 * BinCount);
                var goodShare = (good[b] + 0.5) / (totalGood + 0.5 * BinCount);
                woe[b] = Math.Log(goodShare / badShare);
                iv += (goodShare - badShare) * woe[b];
            }
            WoeValues[c] = woe;
            InformationValues[c] = iv;
        }
    }

    private MlFrame TransformWoe(MlFrame frame)
    {
        var result = new MlFrame();
        for (var c = 0; c < frame.ColumnCount; c++)
        {
            var name = frame.ColumnNames[c];
            var source = frame.GetColumn(name);
            var index = IndexOf(name);
            if (index < 0)
            {
                result.AddColumn(name, (Double[])source.Clone());
                continue;
            }

            var values = new Double[source.Length];
            for (var i = 0; i < values.Length; i++) values[i] = WoeValues[index][BinOf(source[i], BinEdges[index])];
            result.AddColumn(name, values);
        }

        return result;
    }

    private static Int32 BinOf(Double value, Double[] edges)
    {
        var bin = 0;
        while (bin < edges.Length && value > edges[bin]) bin++;

        return bin;
    }

    private static String FormatCategory(Double value) => value.ToString("0.################");

    private static Double[] Sorted(Double[] values)
    {
        var result = new List<Double>(values.Length);
        for (var i = 0; i < values.Length; i++)
        {
            if (!Double.IsNaN(values[i])) result.Add(values[i]);
        }
        if (result.Count == 0) result.Add(0);

        var array = result.ToArray();
        Array.Sort(array);

        return array;
    }

    private static Double Mean(Double[] values)
    {
        var sum = 0D;
        var count = 0;
        for (var i = 0; i < values.Length; i++)
        {
            if (Double.IsNaN(values[i])) continue;

            sum += values[i];
            count++;
        }

        return count > 0 ? sum / count : 0;
    }

    private static Double Std(Double[] sorted, Double mean)
    {
        var sum = 0D;
        for (var i = 0; i < sorted.Length; i++)
        {
            var diff = sorted[i] - mean;
            sum += diff * diff;
        }

        return sorted.Length > 1 ? Math.Sqrt(sum / sorted.Length) : 0;
    }

    private static Double Mode(Double[] values)
    {
        var best = 0D;
        var bestCount = 0;
        for (var i = 0; i < values.Length; i++)
        {
            if (Double.IsNaN(values[i])) continue;

            var count = 0;
            for (var j = 0; j < values.Length; j++)
            {
                if (values[j] == values[i]) count++;
            }
            if (count > bestCount)
            {
                bestCount = count;
                best = values[i];
            }
        }

        return best;
    }

    private static Double Quantile(Double[] sorted, Double ratio)
    {
        if (sorted.Length == 0) return 0;

        var position = (sorted.Length - 1) * ratio;
        var lower = (Int32)Math.Floor(position);
        var upper = (Int32)Math.Ceiling(position);
        if (lower == upper) return sorted[lower];

        return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
    }
}

/// <summary>特征变换链</summary>
/// <remarks>
/// 按顺序拟合并应用多个变换步骤；整条链可序列化为 JSON 并写入模型元信息，
/// 预测时由适配包自动重放，避免"训练用一套特征、预测用另一套"。
/// </remarks>
/// <example>
/// <code>
/// var pipeline = new MlFeaturePipeline()
///     .Add(MlFeatureStep.FillMissing(MlFillStrategy.Mean))
///     .Add(MlFeatureStep.Scale(MlScalerKind.Standardize));
/// var trainFrame = pipeline.FitTransform(frame);
/// pipeline.AttachTo(trainer.Info);
/// </code>
/// </example>
public class MlFeaturePipeline
{
    /// <summary>变换步骤，按顺序执行</summary>
    public List<MlFeatureStep> Steps { get; set; } = [];

    /// <summary>目标列名，填充与数值变换默认跳过该列</summary>
    public String TargetColumn { get; set; }

    /// <summary>追加一个步骤</summary>
    /// <param name="step">变换步骤</param>
    /// <returns>当前实例，便于链式调用</returns>
    public MlFeaturePipeline Add(MlFeatureStep step)
    {
        if (step == null) throw new ArgumentNullException(nameof(step));

        Steps.Add(step);

        return this;
    }

    /// <summary>依次拟合每个步骤并返回变换后的样本</summary>
    /// <param name="frame">原始样本</param>
    /// <returns>变换后的样本</returns>
    public MlFrame FitTransform(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        var current = frame;
        foreach (var step in Steps)
        {
            if (step.TargetColumn.IsNullOrEmpty() && !TargetColumn.IsNullOrEmpty()) step.TargetColumn = TargetColumn;
            step.Fit(current);
            current = step.Transform(current);
        }

        return current;
    }

    /// <summary>用已拟合的参数依次应用变换</summary>
    /// <param name="frame">原始样本</param>
    /// <returns>变换后的样本</returns>
    public MlFrame Transform(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        var current = frame;
        foreach (var step in Steps) current = step.Transform(current);

        return current;
    }

    /// <summary>序列化为 JSON 文本</summary>
    /// <returns>JSON 字符串</returns>
    public String ToJsonText() => this.ToJson();

    /// <summary>从 JSON 文本还原</summary>
    /// <param name="json">JSON 字符串</param>
    /// <returns>特征变换链</returns>
    public static MlFeaturePipeline FromJson(String json)
    {
        if (json == null) throw new ArgumentNullException(nameof(json));

        return json.ToJsonEntity<MlFeaturePipeline>() ?? throw new InvalidDataException("特征变换链 JSON 损坏");
    }

    /// <summary>写入模型元信息，随模型文件一起保存</summary>
    /// <param name="info">模型元信息</param>
    public void AttachTo(MlModelInfo info)
    {
        if (info == null) throw new ArgumentNullException(nameof(info));

        info.FeaturePipeline = ToJsonText();
    }

    /// <summary>从模型元信息读取特征变换链</summary>
    /// <param name="info">模型元信息</param>
    /// <returns>特征变换链，元信息中没有时为 null</returns>
    public static MlFeaturePipeline FromModelInfo(MlModelInfo info)
    {
        if (info == null || info.FeaturePipeline.IsNullOrEmpty()) return null;

        return FromJson(info.FeaturePipeline);
    }
}

/// <summary>特征变换重放</summary>
public static class MlFeatureReplay
{
    /// <summary>若模型元信息带特征变换链，则先变换样本</summary>
    /// <param name="info">模型元信息</param>
    /// <param name="frame">原始样本</param>
    /// <returns>变换后的样本；没有变换链时原样返回</returns>
    public static MlFrame Apply(MlModelInfo info, MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (info == null || info.FeaturePipeline.IsNullOrEmpty()) return frame;

        return MlFeaturePipeline.FromJson(info.FeaturePipeline).Transform(frame);
    }
}
