using System.Data;
using System.Globalization;
using System.Text;

namespace NewLife.ML;

/// <summary>CSV 读取结果</summary>
public class MlCsvData
{
    /// <summary>样本容器</summary>
    public MlFrame Frame { get; set; } = new();

    /// <summary>类别列取值表，键为列名；数值列不出现在此表中</summary>
    public IDictionary<String, String[]> Categories { get; set; } = new Dictionary<String, String[]>();
}

/// <summary>表格与流适配</summary>
/// <remarks>
/// 业务数据常在 DataTable、DataReader 或 CSV 里。本类负责把它们转成 <see cref="MlFrame"/>：
/// 布尔转 0/1，数值直接转换，缺失值统一为 NaN；字符串列需使用 <see cref="MlAutoEncoder"/> 编码。
/// </remarks>
/// <example>
/// <code>
/// var csv = MlFrameAdapter.FromCsv("sales.csv");
/// var frame = csv.Frame;
/// </code>
/// </example>
public static class MlFrameAdapter
{
    /// <summary>从 DataTable 读取样本</summary>
    /// <param name="table">数据表，列类型必须是数值、布尔或日期</param>
    /// <returns>样本容器</returns>
    public static MlFrame FromDataTable(DataTable table)
    {
        if (table == null) throw new ArgumentNullException(nameof(table));

        var frame = new MlFrame();
        foreach (DataColumn column in table.Columns)
        {
            var values = new Double[table.Rows.Count];
            for (var i = 0; i < table.Rows.Count; i++) values[i] = ConvertValue(table.Rows[i][column]);
            frame.AddColumn(column.ColumnName, values);
        }

        return frame;
    }

    /// <summary>从 DataReader 读取样本</summary>
    /// <param name="reader">数据读取器，读取完毕后不关闭</param>
    /// <returns>样本容器</returns>
    public static MlFrame FromDataReader(IDataReader reader)
    {
        if (reader == null) throw new ArgumentNullException(nameof(reader));

        var names = new String[reader.FieldCount];
        for (var i = 0; i < names.Length; i++) names[i] = reader.GetName(i);

        var columns = new List<Double>[names.Length];
        for (var i = 0; i < columns.Length; i++) columns[i] = [];
        while (reader.Read())
        {
            for (var i = 0; i < names.Length; i++) columns[i].Add(reader.IsDBNull(i) ? Double.NaN : ConvertValue(reader.GetValue(i)));
        }

        var frame = new MlFrame();
        for (var i = 0; i < names.Length; i++) frame.AddColumn(names[i], columns[i].ToArray());

        return frame;
    }

    /// <summary>读取 CSV 文件</summary>
    /// <param name="path">文件路径</param>
    /// <returns>样本容器与类别取值表</returns>
    public static MlCsvData FromCsv(String path)
    {
        if (path == null) throw new ArgumentNullException(nameof(path));

        return FromCsvText(File.ReadAllText(path));
    }

    /// <summary>读取 CSV 文本</summary>
    /// <param name="text">CSV 文本，首行为列名</param>
    /// <returns>样本容器与类别取值表</returns>
    public static MlCsvData FromCsvText(String text)
    {
        if (text == null) throw new ArgumentNullException(nameof(text));

        var rows = ParseCsv(text);
        if (rows.Count == 0) throw new ArgumentException("CSV 没有数据", nameof(text));

        var header = rows[0];
        var data = rows.GetRange(1, rows.Count - 1);
        var result = new MlCsvData();

        for (var c = 0; c < header.Length; c++)
        {
            var name = header[c];
            if (name.IsNullOrWhiteSpace()) name = $"C{c}";

            var numeric = true;
            for (var r = 0; r < data.Count; r++)
            {
                var value = c < data[r].Length ? data[r][c] : null;
                if (value.IsNullOrWhiteSpace()) continue;
                if (!Double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out _))
                {
                    numeric = false;
                    break;
                }
            }

            var values = new Double[data.Count];
            if (numeric)
            {
                for (var r = 0; r < data.Count; r++)
                {
                    var value = c < data[r].Length ? data[r][c] : null;
                    values[r] = value.IsNullOrWhiteSpace() ? Double.NaN : Double.Parse(value, CultureInfo.InvariantCulture);
                }
            }
            else
            {
                var categories = new List<String>();
                for (var r = 0; r < data.Count; r++)
                {
                    var value = c < data[r].Length ? data[r][c] : "";
                    if (!categories.Contains(value)) categories.Add(value);
                    values[r] = categories.IndexOf(value);
                }
                result.Categories[name] = categories.ToArray();
            }

            result.Frame.AddColumn(name, values);
        }

        return result;
    }

    /// <summary>转换为 DataTable</summary>
    /// <param name="frame">样本容器</param>
    /// <returns>数据表，所有列为 Double</returns>
    public static DataTable ToDataTable(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        var table = new DataTable();
        foreach (var name in frame.ColumnNames) table.Columns.Add(name, typeof(Double));

        for (var row = 0; row < frame.RowCount; row++)
        {
            var values = new Object[frame.ColumnCount];
            for (var c = 0; c < values.Length; c++) values[c] = frame.GetColumn(frame.ColumnNames[c])[row];
            table.Rows.Add(values);
        }

        return table;
    }

    /// <summary>写出 CSV 文件</summary>
    /// <param name="frame">样本容器</param>
    /// <param name="path">文件路径</param>
    public static void ToCsv(MlFrame frame, String path)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (path == null) throw new ArgumentNullException(nameof(path));

        var builder = new StringBuilder();
        builder.AppendLine(String.Join(",", frame.ColumnNames));
        for (var row = 0; row < frame.RowCount; row++)
        {
            for (var c = 0; c < frame.ColumnCount; c++)
            {
                if (c > 0) builder.Append(',');
                var value = frame.GetColumn(frame.ColumnNames[c])[row];
                if (!Double.IsNaN(value)) builder.Append(value.ToString("R", CultureInfo.InvariantCulture));
            }
            builder.AppendLine();
        }

        File.WriteAllText(path, builder.ToString());
    }

    private static Double ConvertValue(Object value)
    {
        if (value == null || value == DBNull.Value) return Double.NaN;
        if (value is Boolean flag) return flag ? 1 : 0;
        if (value is DateTime time) return time.Ticks;
        if (value is Enum) return Convert.ToInt32(value, CultureInfo.InvariantCulture);
        if (value is Double number) return number;
        if (value is Single single) return single;

        try
        {
            return Convert.ToDouble(value, CultureInfo.InvariantCulture);
        }
        catch (Exception ex)
        {
            throw new ArgumentException($"列值[{value}]不是数值，请先使用 MlAutoEncoder 编码字符串列", ex);
        }
    }

    private static List<String[]> ParseCsv(String text)
    {
        var rows = new List<String[]>();
        var fields = new List<String>();
        var builder = new StringBuilder();
        var quoted = false;

        for (var i = 0; i < text.Length; i++)
        {
            var ch = text[i];
            if (quoted)
            {
                if (ch == '"')
                {
                    if (i + 1 < text.Length && text[i + 1] == '"')
                    {
                        builder.Append('"');
                        i++;
                    }
                    else
                    {
                        quoted = false;
                    }
                }
                else
                {
                    builder.Append(ch);
                }
                continue;
            }

            switch (ch)
            {
                case '"':
                    quoted = true;
                    break;
                case ',':
                    fields.Add(builder.ToString());
                    builder.Clear();
                    break;
                case '\r':
                    break;
                case '\n':
                    fields.Add(builder.ToString());
                    rows.Add(fields.ToArray());
                    fields.Clear();
                    builder.Clear();
                    break;
                default:
                    builder.Append(ch);
                    break;
            }
        }

        if (builder.Length > 0 || fields.Count > 0)
        {
            fields.Add(builder.ToString());
            rows.Add(fields.ToArray());
        }

        return rows;
    }
}
