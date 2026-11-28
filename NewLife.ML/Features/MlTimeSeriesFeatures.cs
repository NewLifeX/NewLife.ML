namespace NewLife.ML;

/// <summary>时间取值方式</summary>
public enum MlTimeKind
{
    /// <summary>OLE 自动化日期，DateTime.ToOADate 的结果</summary>
    OADate,

    /// <summary>DateTime.Ticks</summary>
    Ticks,

    /// <summary>Unix 秒</summary>
    EpochSeconds,

    /// <summary>Unix 天</summary>
    EpochDays,
}

/// <summary>时序特征参数</summary>
public class MlTimeSeriesFeatureOptions
{
    /// <summary>滞后阶数，默认 1、2、3、7</summary>
    public Int32[] Lags { get; set; } = [1, 2, 3, 7];

    /// <summary>滑窗长度，默认 7、14</summary>
    public Int32[] Windows { get; set; } = [7, 14];

    /// <summary>是否生成一阶差分</summary>
    public Boolean AddDiff { get; set; } = true;

    /// <summary>是否生成环比比例</summary>
    public Boolean AddRatio { get; set; } = true;

    /// <summary>同比滞后期，0 表示不生成；例如 12 表示与 12 个时间点前比较</summary>
    public Int32 YearOverYearLag { get; set; }

    /// <summary>是否生成日历特征</summary>
    public Boolean AddCalendar { get; set; } = true;

    /// <summary>时间列取值方式</summary>
    public MlTimeKind TimeKind { get; set; } = MlTimeKind.OADate;
}

/// <summary>时序特征工厂</summary>
/// <remarks>
/// 单指标预测需要把序列转成监督表格。本类按时间排序后生成滞后、滑窗统计、差分、环比、同比与日历特征
/// （星期、月、日、周末、月初与月末），输出可直接交给表格模型训练；支持按门店、设备等分组列分别计算，避免跨序列串值。
/// </remarks>
/// <example>
/// <code>
/// var frame = MlTimeSeriesFeatures.Build(raw, "Day", "Sales", new MlTimeSeriesFeatureOptions { Lags = [1, 7] });
/// </code>
/// </example>
public static class MlTimeSeriesFeatures
{
    /// <summary>生成时序特征</summary>
    /// <param name="frame">原始容器，至少含时间列与数值列</param>
    /// <param name="timeColumn">时间列名</param>
    /// <param name="valueColumn">数值列名</param>
    /// <param name="options">特征参数</param>
    /// <param name="groupColumn">分组列名，可为空；指定后每个分组独立计算</param>
    /// <returns>包含原始列与新特征列的容器</returns>
    public static MlFrame Build(MlFrame frame, String timeColumn, String valueColumn, MlTimeSeriesFeatureOptions options = null, String groupColumn = null)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (timeColumn.IsNullOrEmpty()) throw new ArgumentException("必须指定时间列", nameof(timeColumn));
        if (valueColumn.IsNullOrEmpty()) throw new ArgumentException("必须指定数值列", nameof(valueColumn));
        if (!frame.TryGetColumn(timeColumn, out var times)) throw new KeyNotFoundException($"不存在时间列[{timeColumn}]");
        if (!frame.TryGetColumn(valueColumn, out var values)) throw new KeyNotFoundException($"不存在数值列[{valueColumn}]");

        options ??= new MlTimeSeriesFeatureOptions();
        var lags = options.Lags ?? [];
        var windows = options.Windows ?? [];

        var result = new MlFrame();
        foreach (var name in frame.ColumnNames) result.AddColumn(name, frame.GetColumn(name));

        var lagColumns = new Double[lags.Length][];
        for (var i = 0; i < lags.Length; i++) lagColumns[i] = Fill(frame.RowCount, Double.NaN);
        var meanColumns = new Double[windows.Length][];
        var stdColumns = new Double[windows.Length][];
        var minColumns = new Double[windows.Length][];
        var maxColumns = new Double[windows.Length][];
        for (var i = 0; i < windows.Length; i++)
        {
            meanColumns[i] = Fill(frame.RowCount, Double.NaN);
            stdColumns[i] = Fill(frame.RowCount, Double.NaN);
            minColumns[i] = Fill(frame.RowCount, Double.NaN);
            maxColumns[i] = Fill(frame.RowCount, Double.NaN);
        }

        var diff = Fill(frame.RowCount, Double.NaN);
        var ratio = Fill(frame.RowCount, Double.NaN);
        var yearOverYear = Fill(frame.RowCount, Double.NaN);
        var dayOfWeek = Fill(frame.RowCount, Double.NaN);
        var month = Fill(frame.RowCount, Double.NaN);
        var day = Fill(frame.RowCount, Double.NaN);
        var isWeekend = Fill(frame.RowCount, Double.NaN);
        var isMonthStart = Fill(frame.RowCount, Double.NaN);
        var isMonthEnd = Fill(frame.RowCount, Double.NaN);

        foreach (var rows in GroupRows(frame, groupColumn))
        {
            rows.Sort((a, b) =>
            {
                var compare = times[a].CompareTo(times[b]);
                return compare != 0 ? compare : a.CompareTo(b);
            });

            for (var position = 0; position < rows.Count; position++)
            {
                var row = rows[position];
                for (var i = 0; i < lags.Length; i++)
                {
                    var lag = lags[i];
                    if (lag > 0 && position - lag >= 0) lagColumns[i][row] = values[rows[position - lag]];
                }

                for (var i = 0; i < windows.Length; i++)
                {
                    var window = windows[i];
                    if (window <= 0) continue;

                    var start = Math.Max(0, position - window);
                    var count = 0;
                    var sum = 0D;
                    var sumSquares = 0D;
                    var min = Double.MaxValue;
                    var max = Double.MinValue;
                    for (var k = start; k < position; k++)
                    {
                        var value = values[rows[k]];
                        if (Double.IsNaN(value)) continue;

                        count++;
                        sum += value;
                        sumSquares += value * value;
                        if (value < min) min = value;
                        if (value > max) max = value;
                    }
                    if (count == 0) continue;

                    var mean = sum / count;
                    meanColumns[i][row] = mean;
                    stdColumns[i][row] = count > 1 ? Math.Sqrt(Math.Max(0, (sumSquares - count * mean * mean) / (count - 1))) : 0;
                    minColumns[i][row] = min;
                    maxColumns[i][row] = max;
                }

                if (position > 0)
                {
                    var previous = values[rows[position - 1]];
                    if (!Double.IsNaN(previous) && !Double.IsNaN(values[row]))
                    {
                        if (options.AddDiff) diff[row] = values[row] - previous;
                        if (options.AddRatio && Math.Abs(previous) > 1e-12) ratio[row] = (values[row] - previous) / Math.Abs(previous);
                    }
                }

                if (options.YearOverYearLag > 0 && position >= options.YearOverYearLag)
                {
                    var previous = values[rows[position - options.YearOverYearLag]];
                    if (!Double.IsNaN(previous) && !Double.IsNaN(values[row]) && Math.Abs(previous) > 1e-12)
                        yearOverYear[row] = (values[row] - previous) / Math.Abs(previous);
                }

                if (options.AddCalendar && TryToDateTime(times[row], options.TimeKind, out var time))
                {
                    dayOfWeek[row] = (Int32)time.DayOfWeek;
                    month[row] = time.Month;
                    day[row] = time.Day;
                    isWeekend[row] = time.DayOfWeek is DayOfWeek.Saturday or DayOfWeek.Sunday ? 1 : 0;
                    isMonthStart[row] = time.Day == 1 ? 1 : 0;
                    isMonthEnd[row] = time.Day == DateTime.DaysInMonth(time.Year, time.Month) ? 1 : 0;
                }
            }
        }

        for (var i = 0; i < lags.Length; i++) result.AddColumn($"{valueColumn}_lag{lags[i]}", lagColumns[i]);
        for (var i = 0; i < windows.Length; i++)
        {
            result.AddColumn($"{valueColumn}_mean{windows[i]}", meanColumns[i]);
            result.AddColumn($"{valueColumn}_std{windows[i]}", stdColumns[i]);
            result.AddColumn($"{valueColumn}_min{windows[i]}", minColumns[i]);
            result.AddColumn($"{valueColumn}_max{windows[i]}", maxColumns[i]);
        }
        if (options.AddDiff) result.AddColumn($"{valueColumn}_diff1", diff);
        if (options.AddRatio) result.AddColumn($"{valueColumn}_pct1", ratio);
        if (options.YearOverYearLag > 0) result.AddColumn($"{valueColumn}_yoy{options.YearOverYearLag}", yearOverYear);
        if (options.AddCalendar)
        {
            result.AddColumn($"{timeColumn}_dow", dayOfWeek);
            result.AddColumn($"{timeColumn}_month", month);
            result.AddColumn($"{timeColumn}_day", day);
            result.AddColumn($"{timeColumn}_isweekend", isWeekend);
            result.AddColumn($"{timeColumn}_ismonthstart", isMonthStart);
            result.AddColumn($"{timeColumn}_ismonthend", isMonthEnd);
        }

        return result;
    }

    private static List<List<Int32>> GroupRows(MlFrame frame, String groupColumn)
    {
        if (groupColumn.IsNullOrEmpty())
        {
            var rows = new List<Int32>(frame.RowCount);
            for (var i = 0; i < frame.RowCount; i++) rows.Add(i);

            return [rows];
        }

        if (!frame.TryGetColumn(groupColumn, out var groups)) throw new KeyNotFoundException($"不存在分组列[{groupColumn}]");

        var buckets = new Dictionary<Double, List<Int32>>();
        for (var i = 0; i < groups.Length; i++)
        {
            if (!buckets.TryGetValue(groups[i], out var list))
            {
                list = [];
                buckets[groups[i]] = list;
            }
            list.Add(i);
        }

        return [.. buckets.Values];
    }

    private static Double[] Fill(Int32 count, Double value)
    {
        var values = new Double[count];
        for (var i = 0; i < values.Length; i++) values[i] = value;

        return values;
    }

    private static Boolean TryToDateTime(Double value, MlTimeKind kind, out DateTime time)
    {
        time = default;
        if (Double.IsNaN(value)) return false;

        try
        {
            time = kind switch
            {
                MlTimeKind.Ticks => new DateTime((Int64)value),
                MlTimeKind.EpochSeconds => new DateTime(1970, 1, 1, 0, 0, 0, DateTimeKind.Utc).AddSeconds(value),
                MlTimeKind.EpochDays => new DateTime(1970, 1, 1, 0, 0, 0, DateTimeKind.Utc).AddDays(value),
                _ => DateTime.FromOADate(value),
            };
            return true;
        }
        catch
        {
            return false;
        }
    }
}
