using System.Collections.ObjectModel;

namespace NewLife.ML;

/// <summary>列式特征容器，按列存放表格样本</summary>
/// <remarks>
/// 机器学习样本通常来自数据库表或 Excel 表格，天然是列式结构。
/// 每个特征一列，行数由首列长度决定；标签列也作为普通列存放，训练时按列名指定。
/// 所有列长度必须一致，列名不可为空且不可重复。
/// </remarks>
/// <example>
/// <code>
/// var frame = new MlFrame();
/// frame.AddColumn("Age", [18, 25, 32, 47]);
/// frame.AddColumn("Score", [0.2, 0.5, 0.8, 0.9]);
/// frame.AddColumn("Churn", [0, 0, 1, 1]);
/// </code>
/// </example>
public class MlFrame
{
    private readonly List<String> _names = [];
    private readonly List<Double[]> _columns = [];
    private readonly Dictionary<String, Int32> _index = new(StringComparer.Ordinal);
    private IList<String> _namesView;

    /// <summary>列名集合，顺序与列数据一致</summary>
    public IList<String> ColumnNames => _namesView ??= new ReadOnlyCollection<String>(_names);

    /// <summary>列数</summary>
    public Int32 ColumnCount => _names.Count;

    /// <summary>行数。尚未添加任何列时为 0</summary>
    public Int32 RowCount => _columns.Count > 0 ? _columns[0].Length : 0;

    /// <summary>添加一列数据</summary>
    /// <remarks>列长度必须与已有列一致；列名为空或重复时抛出异常</remarks>
    /// <param name="name">列名，用于后续按名取列</param>
    /// <param name="values">列数据，同一列内所有行共享</param>
    /// <returns>当前实例，便于链式调用</returns>
    public MlFrame AddColumn(String name, Double[] values)
    {
        if (name == null) throw new ArgumentNullException(nameof(name));
        if (name.IsNullOrWhiteSpace()) throw new ArgumentException("列名不能为空", nameof(name));
        if (values == null) throw new ArgumentNullException(nameof(values));
        if (_index.ContainsKey(name)) throw new ArgumentException($"列名[{name}]已存在，不能重复添加", nameof(name));

        var rows = RowCount;
        if (_columns.Count > 0 && values.Length != rows)
            throw new ArgumentException($"列[{name}]长度 {values.Length} 与已有列的 {rows} 不一致", nameof(values));

        _names.Add(name);
        _columns.Add(values);
        _index[name] = _columns.Count - 1;

        return this;
    }

    /// <summary>按列名获取列数据</summary>
    /// <param name="name">列名</param>
    /// <returns>该列的原始数组，不复制</returns>
    public Double[] GetColumn(String name)
    {
        if (name == null) throw new ArgumentNullException(nameof(name));
        if (!_index.TryGetValue(name, out var index)) throw new KeyNotFoundException($"不存在列[{name}]");

        return _columns[index];
    }

    /// <summary>尝试按列名获取列数据</summary>
    /// <param name="name">列名</param>
    /// <param name="values">列数据，不存在时返回 null</param>
    /// <returns>列是否存在</returns>
    public Boolean TryGetColumn(String name, out Double[] values)
    {
        values = null;
        if (name == null || !_index.TryGetValue(name, out var index)) return false;

        values = _columns[index];

        return true;
    }

    /// <summary>按列名获取列索引</summary>
    /// <param name="name">列名</param>
    /// <returns>列索引，列不存在时返回 -1</returns>
    public Int32 GetColumnIndex(String name) => name != null && _index.TryGetValue(name, out var index) ? index : -1;

    /// <summary>获取指定行的全部列值</summary>
    /// <param name="row">行号，从 0 开始</param>
    /// <returns>按列顺序排列的行数据</returns>
    public Double[] GetRow(Int32 row)
    {
        if (row < 0 || row >= RowCount) throw new ArgumentOutOfRangeException(nameof(row), $"行号 {row} 超出范围 0~{RowCount - 1}");

        if (_columns.Count == 0) return [];

        var values = new Double[_columns.Count];
        for (var i = 0; i < values.Length; i++) values[i] = _columns[i][row];

        return values;
    }

    /// <summary>转换为行优先二维数组，每个元素是一行的全部列值</summary>
    /// <returns>行优先数组，长度为 <see cref="RowCount"/>，每个元素长度为 <see cref="ColumnCount"/></returns>
    public Double[][] ToArray()
    {
        var rows = RowCount;
        var cols = _columns.Count;
        var result = new Double[rows][];
        for (var i = 0; i < rows; i++)
        {
            var row = new Double[cols];
            for (var j = 0; j < cols; j++) row[j] = _columns[j][i];
            result[i] = row;
        }

        return result;
    }

    /// <summary>按行号集合抽取子集，列名与列顺序保持不变</summary>
    /// <param name="rows">行号集合，可乱序或重复</param>
    /// <returns>新的样本容器</returns>
    public MlFrame Subset(IList<Int32> rows)
    {
        if (rows == null) throw new ArgumentNullException(nameof(rows));

        var result = new MlFrame();
        var count = rows.Count;
        for (var c = 0; c < _columns.Count; c++)
        {
            var source = _columns[c];
            var values = new Double[count];
            for (var i = 0; i < count; i++)
            {
                var row = rows[i];
                if (row < 0 || row >= source.Length) throw new ArgumentOutOfRangeException(nameof(rows), $"行号 {row} 超出范围 0~{source.Length - 1}");

                values[i] = source[row];
            }
            result.AddColumn(_names[c], values);
        }

        return result;
    }

    /// <summary>复制一份样本容器，列数据独立</summary>
    /// <returns>新的样本容器</returns>
    public MlFrame Clone()
    {
        var result = new MlFrame();
        for (var c = 0; c < _columns.Count; c++) result.AddColumn(_names[c], (Double[])_columns[c].Clone());

        return result;
    }

    /// <summary>按列名集合抽取子集，列顺序与传入顺序一致</summary>
    /// <param name="names">列名集合</param>
    /// <returns>新的样本容器</returns>
    public MlFrame SelectColumns(IList<String> names)
    {
        if (names == null) throw new ArgumentNullException(nameof(names));

        var result = new MlFrame();
        for (var i = 0; i < names.Count; i++) result.AddColumn(names[i], GetColumn(names[i]));

        return result;
    }

    /// <summary>已重载。输出列数与行数</summary>
    /// <returns>描述文本</returns>
    public override String ToString() => $"{nameof(MlFrame)}[{ColumnCount}列 x {RowCount}行]";
}
