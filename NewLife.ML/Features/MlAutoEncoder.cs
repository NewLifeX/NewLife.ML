using System.Data;
using System.Globalization;
using NewLife.Serialization;

namespace NewLife.ML;

/// <summary>自动编码列类型</summary>
public enum MlAutoColumnKind
{
    /// <summary>数值</summary>
    Numeric,

    /// <summary>布尔</summary>
    Boolean,

    /// <summary>日期时间</summary>
    DateTime,

    /// <summary>类别</summary>
    Categorical,
}

/// <summary>自动编码列定义</summary>
public class MlAutoColumn
{
    /// <summary>列名</summary>
    public String Name { get; set; }

    /// <summary>列类型</summary>
    public MlAutoColumnKind Kind { get; set; }

    /// <summary>类别取值表，按编码顺序</summary>
    public String[] Categories { get; set; } = [];
}

/// <summary>表格自动编码器</summary>
/// <remarks>
/// 业务表常有布尔、枚举、日期与字符串类别列，直接转 Double 会失败。
/// 本类在训练集上学习每列的类型与类别映射，转换时按同一规则编码；日期默认拆为年/月/日/星期/是否周末。
/// 映射随模型保存，预测时不会因为新类别而错位。
/// </remarks>
/// <example>
/// <code>
/// var encoder = MlAutoEncoder.Fit(table);
/// var frame = encoder.Transform(table);
/// // 保存编码规则
/// var json = encoder.ToJsonText();
/// </code>
/// </example>
public class MlAutoEncoder
{
    /// <summary>列定义</summary>
    public List<MlAutoColumn> Columns { get; set; } = [];

    /// <summary>类别列最多保留的取值数量，超出部分编码为 -1</summary>
    public Int32 MaxCategories { get; set; } = 50;

    /// <summary>日期列是否拆分为日历特征，false 时输出 Ticks</summary>
    public Boolean ExpandDateTime { get; set; } = true;

    /// <summary>在数据表上学习编码规则</summary>
    /// <param name="table">数据表</param>
    /// <param name="excludeColumns">不参与编码的列，如标签列</param>
    /// <returns>编码器</returns>
    public static MlAutoEncoder Fit(DataTable table, String[] excludeColumns = null)
    {
        if (table == null) throw new ArgumentNullException(nameof(table));

        var excluded = new HashSet<String>(excludeColumns ?? [], StringComparer.Ordinal);
        var encoder = new MlAutoEncoder();
        foreach (DataColumn column in table.Columns)
        {
            if (excluded.Contains(column.ColumnName)) continue;

            var item = new MlAutoColumn { Name = column.ColumnName };
            var type = column.DataType;
            if (type == typeof(Boolean)) item.Kind = MlAutoColumnKind.Boolean;
            else if (type == typeof(DateTime) || type == typeof(DateTimeOffset)) item.Kind = MlAutoColumnKind.DateTime;
            else if (type == typeof(String))
            {
                item.Kind = AllNumeric(table, column) ? MlAutoColumnKind.Numeric : MlAutoColumnKind.Categorical;
                if (item.Kind == MlAutoColumnKind.Categorical) item.Categories = BuildCategories(table, column, encoder.MaxCategories);
            }
            else if (type.IsEnum) item.Kind = MlAutoColumnKind.Categorical;
            else item.Kind = MlAutoColumnKind.Numeric;

            encoder.Columns.Add(item);
        }

        return encoder;
    }

    /// <summary>按学习到的规则编码数据表</summary>
    /// <param name="table">数据表</param>
    /// <returns>样本容器</returns>
    public MlFrame Transform(DataTable table)
    {
        if (table == null) throw new ArgumentNullException(nameof(table));

        var frame = new MlFrame();
        foreach (var column in Columns)
        {
            if (!table.Columns.Contains(column.Name)) throw new KeyNotFoundException($"数据表缺少列[{column.Name}]");

            var source = table.Columns[column.Name];
            switch (column.Kind)
            {
                case MlAutoColumnKind.Boolean:
                    frame.AddColumn(column.Name, EncodeBoolean(table, source));
                    break;
                case MlAutoColumnKind.DateTime:
                    EncodeDateTime(frame, table, source, column.Name);
                    break;
                case MlAutoColumnKind.Categorical:
                    frame.AddColumn(column.Name, EncodeCategorical(table, source, column.Categories));
                    break;
                default:
                    frame.AddColumn(column.Name, EncodeNumeric(table, source));
                    break;
            }
        }

        return frame;
    }

    /// <summary>序列化为 JSON</summary>
    /// <returns>JSON 文本</returns>
    public String ToJsonText() => this.ToJson();

    /// <summary>从 JSON 还原</summary>
    /// <param name="json">JSON 文本</param>
    /// <returns>编码器，解析失败时返回 null</returns>
    public static MlAutoEncoder FromJson(String json) => json.IsNullOrEmpty() ? null : json.ToJsonEntity<MlAutoEncoder>();

    private static Boolean AllNumeric(DataTable table, DataColumn column)
    {
        foreach (DataRow row in table.Rows)
        {
            var value = row[column];
            if (value == null || value == DBNull.Value) continue;
            if (!Double.TryParse(Convert.ToString(value, CultureInfo.InvariantCulture), NumberStyles.Float, CultureInfo.InvariantCulture, out _)) return false;
        }

        return true;
    }

    private static String[] BuildCategories(DataTable table, DataColumn column, Int32 maxCategories)
    {
        var counts = new Dictionary<String, Int32>(StringComparer.Ordinal);
        foreach (DataRow row in table.Rows)
        {
            var value = row[column];
            if (value == null || value == DBNull.Value) continue;

            var text = Convert.ToString(value, CultureInfo.InvariantCulture);
            counts[text] = counts.TryGetValue(text, out var count) ? count + 1 : 1;
        }

        var list = new List<KeyValuePair<String, Int32>>(counts);
        list.Sort((a, b) => b.Value.CompareTo(a.Value));

        var result = new List<String>();
        foreach (var pair in list)
        {
            if (maxCategories > 0 && result.Count >= maxCategories) break;
            result.Add(pair.Key);
        }

        return result.ToArray();
    }

    private static Double[] EncodeNumeric(DataTable table, DataColumn column)
    {
        var values = new Double[table.Rows.Count];
        for (var i = 0; i < values.Length; i++)
        {
            var value = table.Rows[i][column];
            if (value == null || value == DBNull.Value)
            {
                values[i] = Double.NaN;
                continue;
            }

            if (value is Boolean flag) values[i] = flag ? 1 : 0;
            else if (value is DateTime time) values[i] = time.Ticks;
            else if (value is Enum) values[i] = Convert.ToInt32(value, CultureInfo.InvariantCulture);
            else if (!Double.TryParse(Convert.ToString(value, CultureInfo.InvariantCulture), NumberStyles.Float, CultureInfo.InvariantCulture, out values[i])) values[i] = Double.NaN;
        }

        return values;
    }

    private static Double[] EncodeBoolean(DataTable table, DataColumn column)
    {
        var values = new Double[table.Rows.Count];
        for (var i = 0; i < values.Length; i++)
        {
            var value = table.Rows[i][column];
            if (value == null || value == DBNull.Value) values[i] = Double.NaN;
            else if (value is Boolean flag) values[i] = flag ? 1 : 0;
            else if (Boolean.TryParse(Convert.ToString(value, CultureInfo.InvariantCulture), out var parsed)) values[i] = parsed ? 1 : 0;
            else values[i] = Double.NaN;
        }

        return values;
    }

    private static Double[] EncodeCategorical(DataTable table, DataColumn column, String[] categories)
    {
        var values = new Double[table.Rows.Count];
        for (var i = 0; i < values.Length; i++)
        {
            var value = table.Rows[i][column];
            if (value == null || value == DBNull.Value)
            {
                values[i] = -1;
                continue;
            }

            var text = Convert.ToString(value, CultureInfo.InvariantCulture);
            values[i] = Array.IndexOf(categories, text);
        }

        return values;
    }

    private void EncodeDateTime(MlFrame frame, DataTable table, DataColumn column, String name)
    {
        if (!ExpandDateTime)
        {
            var ticks = new Double[table.Rows.Count];
            for (var i = 0; i < ticks.Length; i++) ticks[i] = TryGetDateTime(table.Rows[i][column], out var time) ? time.Ticks : Double.NaN;
            frame.AddColumn(name, ticks);
            return;
        }

        var year = new Double[table.Rows.Count];
        var month = new Double[table.Rows.Count];
        var day = new Double[table.Rows.Count];
        var week = new Double[table.Rows.Count];
        var weekend = new Double[table.Rows.Count];
        for (var i = 0; i < year.Length; i++)
        {
            if (!TryGetDateTime(table.Rows[i][column], out var time))
            {
                year[i] = month[i] = day[i] = week[i] = weekend[i] = Double.NaN;
                continue;
            }

            year[i] = time.Year;
            month[i] = time.Month;
            day[i] = time.Day;
            week[i] = (Int32)time.DayOfWeek;
            weekend[i] = time.DayOfWeek is DayOfWeek.Saturday or DayOfWeek.Sunday ? 1 : 0;
        }

        frame.AddColumn($"{name}_Year", year);
        frame.AddColumn($"{name}_Month", month);
        frame.AddColumn($"{name}_Day", day);
        frame.AddColumn($"{name}_Week", week);
        frame.AddColumn($"{name}_IsWeekend", weekend);
    }

    private static Boolean TryGetDateTime(Object value, out DateTime time)
    {
        time = default;
        if (value == null || value == DBNull.Value) return false;
        if (value is DateTime date) { time = date; return true; }
        if (value is DateTimeOffset offset) { time = offset.DateTime; return true; }
        if (value is Double number) { time = DateTime.FromOADate(number); return true; }

        var text = Convert.ToString(value, CultureInfo.InvariantCulture);
        return DateTime.TryParse(text, CultureInfo.InvariantCulture, DateTimeStyles.None, out time) || DateTime.TryParse(text, out time);
    }
}
