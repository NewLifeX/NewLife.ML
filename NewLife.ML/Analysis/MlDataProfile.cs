using System.Globalization;
using System.Text;
using NewLife.Serialization;

namespace NewLife.ML;

/// <summary>列类型</summary>
public enum MlColumnKind
{
    /// <summary>数值列</summary>
    Numeric,

    /// <summary>类别列</summary>
    Categorical,

    /// <summary>常量列</summary>
    Constant,

    /// <summary>疑似标识列</summary>
    Identifier,

    /// <summary>布尔列</summary>
    Boolean,
}

/// <summary>预警类型</summary>
public enum MlDataWarningKind
{
    /// <summary>常量列，对模型没有信息量</summary>
    ConstantColumn,

    /// <summary>疑似标识列，容易导致过拟合</summary>
    IdentifierColumn,

    /// <summary>缺失率过高</summary>
    HighMissing,

    /// <summary>类别取值过多</summary>
    HighCardinality,

    /// <summary>存在重复行</summary>
    DuplicateRows,

    /// <summary>单列即可区分标签，疑似泄漏</summary>
    LabelLeakage,

    /// <summary>类别不平衡</summary>
    ClassImbalance,
}

/// <summary>单列画像</summary>
public class MlColumnProfile
{
    /// <summary>列名</summary>
    public String Name { get; set; }

    /// <summary>列类型</summary>
    public MlColumnKind Kind { get; set; }

    /// <summary>行数</summary>
    public Int32 Count { get; set; }

    /// <summary>缺失值数量</summary>
    public Int32 MissingCount { get; set; }

    /// <summary>缺失率</summary>
    public Double MissingRate { get; set; }

    /// <summary>唯一值数量</summary>
    public Int32 UniqueCount { get; set; }

    /// <summary>最小值</summary>
    public Double Min { get; set; }

    /// <summary>最大值</summary>
    public Double Max { get; set; }

    /// <summary>均值</summary>
    public Double Mean { get; set; }

    /// <summary>标准差</summary>
    public Double StdDev { get; set; }

    /// <summary>25% 分位</summary>
    public Double P25 { get; set; }

    /// <summary>中位数</summary>
    public Double P50 { get; set; }

    /// <summary>75% 分位</summary>
    public Double P75 { get; set; }

    /// <summary>高频取值及计数，按出现次数降序</summary>
    public KeyValuePair<Double, Int32>[] TopValues { get; set; } = [];

    /// <summary>与标签的区分度。二分类为 AUC，回归为相关系数绝对值</summary>
    public Double LabelSignal { get; set; }
}

/// <summary>数据预警</summary>
public class MlDataWarning
{
    /// <summary>预警类型</summary>
    public MlDataWarningKind Kind { get; set; }

    /// <summary>相关列名，全局预警为空</summary>
    public String Column { get; set; }

    /// <summary>预警说明</summary>
    public String Message { get; set; }

    /// <summary>已重载。输出预警说明</summary>
    /// <returns>描述文本</returns>
    public override String ToString() => Column.IsNullOrEmpty() ? Message : $"[{Column}] {Message}";
}

/// <summary>数据体检报告</summary>
/// <remarks>
/// 训练前先看数据：缺失、常量列、疑似 ID 列、重复行与标签泄漏，这些问题会让指标虚高或模型无法收敛。
/// 体检只做统计与预警，不修改数据；输出可直接作为 JSON 存档或 Markdown 报告。
/// </remarks>
/// <example>
/// <code>
/// var profile = MlDataProfile.Analyze(frame, "Churn");
/// foreach (var warning in profile.Warnings) Console.WriteLine(warning);
/// Console.WriteLine(profile.ToMarkdown());
/// </code>
/// </example>
public class MlDataProfile
{
    /// <summary>行数</summary>
    public Int32 Rows { get; set; }

    /// <summary>列数</summary>
    public Int32 Columns { get; set; }

    /// <summary>标签列名</summary>
    public String LabelColumn { get; set; }

    /// <summary>各列画像</summary>
    public IList<MlColumnProfile> ColumnProfiles { get; set; } = [];

    /// <summary>预警列表</summary>
    public IList<MlDataWarning> Warnings { get; set; } = [];

    /// <summary>分析样本容器</summary>
    /// <param name="frame">样本容器</param>
    /// <param name="labelColumn">标签列名，可为空；指定后分析标签分布与泄漏</param>
    /// <param name="options">阈值选项，为空时使用默认值</param>
    /// <returns>数据体检报告</returns>
    public static MlDataProfile Analyze(MlFrame frame, String labelColumn = null, MlDataProfileOptions options = null)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        options ??= new MlDataProfileOptions();
        var profile = new MlDataProfile
        {
            Rows = frame.RowCount,
            Columns = frame.ColumnCount,
            LabelColumn = labelColumn,
        };

        var labels = !labelColumn.IsNullOrEmpty() && frame.TryGetColumn(labelColumn, out var labelValues) ? labelValues : null;
        var binaryLabel = IsBinary(labels);

        foreach (var name in frame.ColumnNames)
        {
            var column = frame.GetColumn(name);
            var item = AnalyzeColumn(name, column, options);
            if (labels != null && name != labelColumn) item.LabelSignal = ComputeLabelSignal(column, labels, binaryLabel);

            profile.ColumnProfiles.Add(item);

            if (item.Kind == MlColumnKind.Constant)
                profile.Warnings.Add(new MlDataWarning { Kind = MlDataWarningKind.ConstantColumn, Column = name, Message = "常量列，对模型没有信息量" });
            if (item.Kind == MlColumnKind.Identifier)
                profile.Warnings.Add(new MlDataWarning { Kind = MlDataWarningKind.IdentifierColumn, Column = name, Message = "疑似标识列，唯一值接近行数，建议排除" });
            if (item.MissingRate > options.HighMissingRate)
                profile.Warnings.Add(new MlDataWarning { Kind = MlDataWarningKind.HighMissing, Column = name, Message = $"缺失率 {item.MissingRate:P1} 超过阈值 {options.HighMissingRate:P1}" });
            if (item.Kind == MlColumnKind.Categorical && (item.UniqueCount > options.MaxCategoryCount || item.Count > 0 && (Double)item.UniqueCount / item.Count > options.HighCardinalityRate))
                profile.Warnings.Add(new MlDataWarning { Kind = MlDataWarningKind.HighCardinality, Column = name, Message = $"类别取值 {item.UniqueCount} 个，建议频次/哈希编码" });
            if (labels != null && name != labelColumn && item.LabelSignal >= options.LeakageThreshold)
                profile.Warnings.Add(new MlDataWarning { Kind = MlDataWarningKind.LabelLeakage, Column = name, Message = $"单列与标签区分度 {item.LabelSignal:F3}，疑似标签泄漏" });
        }

        var duplicates = CountDuplicateRows(frame);
        if (duplicates > 0)
            profile.Warnings.Add(new MlDataWarning { Kind = MlDataWarningKind.DuplicateRows, Message = $"存在 {duplicates} 行重复数据" });

        if (binaryLabel && labels != null)
        {
            var positive = 0;
            for (var i = 0; i < labels.Length; i++) if (labels[i] > 0.5) positive++;
            var rate = labels.Length > 0 ? (Double)positive / labels.Length : 0;
            if (rate > 0.5) rate = 1 - rate;
            if (rate < options.ClassImbalanceRate)
                profile.Warnings.Add(new MlDataWarning { Kind = MlDataWarningKind.ClassImbalance, Column = labelColumn, Message = $"少数类占比 {rate:P1}，建议使用类别权重" });
        }

        return profile;
    }

    /// <summary>输出 Markdown 报告</summary>
    /// <returns>Markdown 文本</returns>
    public String ToMarkdown()
    {
        var builder = new StringBuilder();
        builder.AppendLine("## 数据体检");
        builder.AppendLine();
        builder.AppendLine($"- 行数：{Rows}");
        builder.AppendLine($"- 列数：{Columns}");
        if (!LabelColumn.IsNullOrEmpty()) builder.AppendLine($"- 标签列：{LabelColumn}");
        builder.AppendLine();
        builder.AppendLine("| 列 | 类型 | 缺失率 | 唯一值 | 最小 | 中位 | 最大 | 标签区分度 |");
        builder.AppendLine("|---|---|---:|---:|---:|---:|---:|---:|");
        foreach (var column in ColumnProfiles)
        {
            builder.AppendLine($"| {column.Name} | {column.Kind} | {column.MissingRate:P1} | {column.UniqueCount} | {Format(column.Min)} | {Format(column.P50)} | {Format(column.Max)} | {column.LabelSignal:F3} |");
        }

        if (Warnings.Count > 0)
        {
            builder.AppendLine();
            builder.AppendLine("### 预警");
            foreach (var warning in Warnings) builder.AppendLine($"- **{warning.Kind}** {warning}");
        }

        return builder.ToString();
    }

    /// <summary>输出 JSON</summary>
    /// <returns>JSON 文本</returns>
    public String ToJsonText() => this.ToJson();

    private static MlColumnProfile AnalyzeColumn(String name, Double[] values, MlDataProfileOptions options)
    {
        var item = new MlColumnProfile { Name = name, Count = values.Length };
        var numbers = new List<Double>(values.Length);
        var unique = new HashSet<Double>();
        for (var i = 0; i < values.Length; i++)
        {
            var value = values[i];
            if (Double.IsNaN(value))
            {
                item.MissingCount++;
                continue;
            }

            numbers.Add(value);
            unique.Add(value);
        }

        item.MissingRate = values.Length > 0 ? (Double)item.MissingCount / values.Length : 0;
        item.UniqueCount = unique.Count;

        if (numbers.Count == 0)
        {
            item.Kind = MlColumnKind.Constant;
            return item;
        }

        numbers.Sort();
        item.Min = numbers[0];
        item.Max = numbers[numbers.Count - 1];
        item.P25 = Quantile(numbers, 0.25);
        item.P50 = Quantile(numbers, 0.5);
        item.P75 = Quantile(numbers, 0.75);

        var sum = 0D;
        foreach (var value in numbers) sum += value;
        var mean = sum / numbers.Count;
        var squares = 0D;
        foreach (var value in numbers)
        {
            var diff = value - mean;
            squares += diff * diff;
        }
        item.Mean = mean;
        item.StdDev = numbers.Count > 1 ? Math.Sqrt(squares / (numbers.Count - 1)) : 0;

        var allBoolean = true;
        foreach (var value in numbers)
        {
            if (value != 0 && value != 1)
            {
                allBoolean = false;
                break;
            }
        }

        if (unique.Count == 1)
            item.Kind = MlColumnKind.Constant;
        else if (allBoolean)
            item.Kind = MlColumnKind.Boolean;
        else if (IsIdentifier(name, unique.Count, numbers.Count, options))
            item.Kind = MlColumnKind.Identifier;
        else if (unique.Count <= options.MaxCategoryCount)
            item.Kind = MlColumnKind.Categorical;
        else
            item.Kind = MlColumnKind.Numeric;

        if (item.Kind == MlColumnKind.Categorical) item.TopValues = TopValues(numbers, options.TopValueCount);

        return item;
    }

    private static Boolean IsIdentifier(String name, Int32 uniqueCount, Int32 count, MlDataProfileOptions options)
    {
        var ratio = count > 0 ? (Double)uniqueCount / count : 0;
        if (ratio >= options.IdentifierUniqueness) return true;
        if (name != null && (name.Equals("Id", StringComparison.OrdinalIgnoreCase) || name.EndsWith("Id", StringComparison.OrdinalIgnoreCase) || name.EndsWith("_id", StringComparison.OrdinalIgnoreCase)))
            return ratio > 0.5;

        return false;
    }

    private static Double ComputeLabelSignal(Double[] column, Double[] labels, Boolean binaryLabel)
    {
        if (binaryLabel)
        {
            var expected = new List<Int32>(column.Length);
            var scores = new List<Double>(column.Length);
            for (var i = 0; i < column.Length; i++)
            {
                if (Double.IsNaN(column[i])) continue;

                expected.Add(labels[i] > 0.5 ? 1 : 0);
                scores.Add(column[i]);
            }
            if (expected.Count == 0) return 0;

            var auc = ClassificationMetrics.ComputeAUC(expected.ToArray(), scores.ToArray());

            return Math.Max(auc, 1 - auc);
        }

        // 回归标签用相关系数绝对值
        var count = 0;
        var sumX = 0D;
        var sumY = 0D;
        var sumXX = 0D;
        var sumYY = 0D;
        var sumXY = 0D;
        for (var i = 0; i < column.Length; i++)
        {
            if (Double.IsNaN(column[i])) continue;

            var x = column[i];
            var y = labels[i];
            count++;
            sumX += x;
            sumY += y;
            sumXX += x * x;
            sumYY += y * y;
            sumXY += x * y;
        }
        if (count < 2) return 0;

        var covariance = sumXY - sumX * sumY / count;
        var varianceX = sumXX - sumX * sumX / count;
        var varianceY = sumYY - sumY * sumY / count;
        if (varianceX <= 0 || varianceY <= 0) return 0;

        return Math.Abs(covariance / Math.Sqrt(varianceX * varianceY));
    }

    private static Boolean IsBinary(Double[] labels)
    {
        if (labels == null || labels.Length == 0) return false;

        var hasZero = false;
        var hasOne = false;
        foreach (var value in labels)
        {
            if (value == 0) hasZero = true;
            else if (value == 1) hasOne = true;
            else return false;
        }

        return hasZero || hasOne;
    }

    private static Int32 CountDuplicateRows(MlFrame frame)
    {
        if (frame.RowCount == 0 || frame.ColumnCount == 0) return 0;

        var seen = new HashSet<String>(StringComparer.Ordinal);
        var duplicates = 0;
        var builder = new StringBuilder();
        for (var row = 0; row < frame.RowCount; row++)
        {
            builder.Clear();
            for (var c = 0; c < frame.ColumnCount; c++) builder.Append(frame.GetColumn(frame.ColumnNames[c])[row].ToString("R", CultureInfo.InvariantCulture)).Append('|');
            if (!seen.Add(builder.ToString())) duplicates++;
        }

        return duplicates;
    }

    private static KeyValuePair<Double, Int32>[] TopValues(List<Double> values, Int32 count)
    {
        var map = new Dictionary<Double, Int32>();
        foreach (var value in values) map[value] = map.TryGetValue(value, out var existing) ? existing + 1 : 1;

        var list = new List<KeyValuePair<Double, Int32>>(map);
        list.Sort((a, b) => b.Value.CompareTo(a.Value));

        if (list.Count > count) list.RemoveRange(count, list.Count - count);

        return list.ToArray();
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

    private static String Format(Double value) => value.ToString("G6", CultureInfo.InvariantCulture);
}
