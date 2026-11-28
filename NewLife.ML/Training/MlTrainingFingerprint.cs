using System.Globalization;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using NewLife.Serialization;

namespace NewLife.ML;

/// <summary>训练指纹</summary>
/// <remarks>
/// 记录训练时的数据规模、特征、标签分布与关键参数，用于回答"这个模型是怎么训出来的"。
/// 数据哈希采用列级摘要而非全量哈希，避免训练前扫描一遍全表，代价是只能证明"摘要一致"而非"逐字节一致"。
/// </remarks>
/// <example>
/// <code>
/// var fingerprint = MlTrainingFingerprint.Compute(frame, featureNames, "Churn", options);
/// Console.WriteLine(fingerprint.DataHash);
/// </code>
/// </example>
public class MlTrainingFingerprint
{
    /// <summary>训练样本行数</summary>
    public Int32 Rows { get; set; }

    /// <summary>特征名</summary>
    public String[] Features { get; set; } = [];

    /// <summary>特征名哈希</summary>
    public String FeatureHash { get; set; }

    /// <summary>数据摘要哈希，由各列的和、平方和、最小值、最大值生成</summary>
    public String DataHash { get; set; }

    /// <summary>标签均值</summary>
    public Double LabelMean { get; set; }

    /// <summary>标签标准差</summary>
    public Double LabelStdDev { get; set; }

    /// <summary>各标签取值计数</summary>
    public Int32[] ClassCounts { get; set; } = [];

    /// <summary>随机种子</summary>
    public Int32 Seed { get; set; }

    /// <summary>最大迭代轮数</summary>
    public Int32 MaximumIterations { get; set; }

    /// <summary>学习率</summary>
    public Double LearningRate { get; set; }

    /// <summary>叶子数</summary>
    public Int32 NumberOfLeaves { get; set; }

    /// <summary>库版本</summary>
    public String PackageVersion { get; set; }

    /// <summary>计算训练指纹</summary>
    /// <param name="frame">样本容器</param>
    /// <param name="featureNames">参与训练的特征名</param>
    /// <param name="labelColumn">标签列名，可为空</param>
    /// <param name="options">训练参数</param>
    /// <returns>训练指纹</returns>
    public static MlTrainingFingerprint Compute(MlFrame frame, String[] featureNames, String labelColumn, MlTrainerOptions options)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        options ??= new MlTrainerOptions();
        featureNames ??= [];

        var fingerprint = new MlTrainingFingerprint
        {
            Rows = frame.RowCount,
            Features = featureNames,
            FeatureHash = Hash(String.Join("|", featureNames)),
            Seed = options.Seed,
            MaximumIterations = options.MaximumIterations,
            LearningRate = options.LearningRate,
            NumberOfLeaves = options.NumberOfLeaves,
            PackageVersion = ResolveVersion(),
        };

        var builder = new StringBuilder();
        foreach (var name in featureNames)
        {
            if (!frame.TryGetColumn(name, out var column)) continue;

            var sum = 0D;
            var sumSquares = 0D;
            var min = Double.MaxValue;
            var max = Double.MinValue;
            for (var i = 0; i < column.Length; i++)
            {
                var value = column[i];
                if (Double.IsNaN(value)) continue;
                sum += value;
                sumSquares += value * value;
                if (value < min) min = value;
                if (value > max) max = value;
            }
            if (min == Double.MaxValue) min = 0;
            if (max == Double.MinValue) max = 0;

            builder.Append(name).Append(':')
                .Append(sum.ToString("F6", CultureInfo.InvariantCulture)).Append(',')
                .Append(sumSquares.ToString("F6", CultureInfo.InvariantCulture)).Append(',')
                .Append(min.ToString("F6", CultureInfo.InvariantCulture)).Append(',')
                .Append(max.ToString("F6", CultureInfo.InvariantCulture)).Append(';');
        }

        if (!labelColumn.IsNullOrEmpty() && frame.TryGetColumn(labelColumn, out var labels))
        {
            var sum = 0D;
            var sumSquares = 0D;
            for (var i = 0; i < labels.Length; i++)
            {
                var value = labels[i];
                sum += value;
                sumSquares += value * value;
            }

            var mean = labels.Length > 0 ? sum / labels.Length : 0;
            var variance = labels.Length > 1 ? Math.Max(0, (sumSquares - labels.Length * mean * mean) / (labels.Length - 1)) : 0;
            fingerprint.LabelMean = mean;
            fingerprint.LabelStdDev = Math.Sqrt(variance);

            // 只有分类任务才统计类别分布，回归标签的数值没有类别语义
            if (options.Task == MlTask.BinaryClassification || options.Task == MlTask.MulticlassClassification)
            {
                var counts = new Dictionary<Int32, Int32>();
                var classCount = 0;
                for (var i = 0; i < labels.Length; i++)
                {
                    var key = (Int32)labels[i];
                    if (key < 0 || key > 100000) continue;

                    counts[key] = counts.TryGetValue(key, out var count) ? count + 1 : 1;
                    if (key + 1 > classCount) classCount = key + 1;
                }

                var classCounts = new Int32[classCount];
                foreach (var pair in counts) classCounts[pair.Key] = pair.Value;
                fingerprint.ClassCounts = classCounts;
            }

            builder.Append('|').Append("label:").Append(mean.ToString("F6", CultureInfo.InvariantCulture)).Append(',')
                .Append(variance.ToString("F6", CultureInfo.InvariantCulture));
            if (fingerprint.ClassCounts.Length > 0)
            {
                builder.Append('|').Append("classes:");
                foreach (var count in fingerprint.ClassCounts) builder.Append(count).Append(',');
            }
        }

        fingerprint.DataHash = Hash(builder.ToString());

        return fingerprint;
    }

    /// <summary>把指纹序列化为 JSON</summary>
    /// <returns>JSON 文本</returns>
    public String ToJsonText() => this.ToJson();

    /// <summary>从 JSON 还原指纹</summary>
    /// <param name="json">JSON 文本</param>
    /// <returns>训练指纹，解析失败时返回 null</returns>
    public static MlTrainingFingerprint FromJson(String json) => json.IsNullOrEmpty() ? null : json.ToJsonEntity<MlTrainingFingerprint>();

    /// <summary>核对模型训练指纹</summary>
    /// <param name="info">模型元信息</param>
    /// <param name="frame">待核对样本</param>
    /// <param name="labelColumn">标签列名，可为空</param>
    /// <param name="options">训练参数，应与训练时一致</param>
    /// <param name="differences">不一致的字段名；一致时为空数组</param>
    /// <returns>指纹是否一致</returns>
    public static Boolean Verify(MlModelInfo info, MlFrame frame, String labelColumn, MlTrainerOptions options, out String[] differences)
    {
        if (info == null) throw new ArgumentNullException(nameof(info));
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        if (info.Fingerprint.IsNullOrEmpty())
        {
            differences = ["模型未记录训练指纹"];
            return false;
        }

        var expected = FromJson(info.Fingerprint);
        if (expected == null)
        {
            differences = ["训练指纹无法解析"];
            return false;
        }

        var actual = Compute(frame, info.FeatureNames ?? [], labelColumn, options ?? new MlTrainerOptions());
        var expectedClasses = expected.ClassCounts ?? [];
        var actualClasses = actual.ClassCounts ?? [];
        var sameClasses = expectedClasses.Length == actualClasses.Length;
        if (sameClasses)
        {
            for (var i = 0; i < expectedClasses.Length; i++)
            {
                if (expectedClasses[i] != actualClasses[i])
                {
                    sameClasses = false;
                    break;
                }
            }
        }

        var list = new List<String>();
        if (expected.Rows != actual.Rows) list.Add("Rows");
        if (!String.Equals(expected.FeatureHash, actual.FeatureHash, StringComparison.Ordinal)) list.Add("FeatureHash");
        if (!String.Equals(expected.DataHash, actual.DataHash, StringComparison.Ordinal)) list.Add("DataHash");
        if (expected.Seed != actual.Seed) list.Add("Seed");
        if (expected.MaximumIterations != actual.MaximumIterations) list.Add("MaximumIterations");
        if (Math.Abs(expected.LearningRate - actual.LearningRate) > 1e-12) list.Add("LearningRate");
        if (expected.NumberOfLeaves != actual.NumberOfLeaves) list.Add("NumberOfLeaves");
        if (!String.Equals(expected.PackageVersion, actual.PackageVersion, StringComparison.Ordinal)) list.Add("PackageVersion");
        if (!sameClasses) list.Add("ClassCounts");

        differences = list.ToArray();
        return list.Count == 0;
    }

    private static String Hash(String text)
    {
        using var sha = SHA256.Create();
        var bytes = sha.ComputeHash(Encoding.UTF8.GetBytes(text));
        var builder = new StringBuilder(bytes.Length * 2);
        foreach (var b in bytes) builder.Append(b.ToString("x2", CultureInfo.InvariantCulture));

        return builder.ToString();
    }

    private static String ResolveVersion()
    {
        var assembly = typeof(MlTrainingFingerprint).Assembly;
        var version = assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion;
        if (!version.IsNullOrEmpty()) return version;

        return assembly.GetName().Version?.ToString();
    }
}
