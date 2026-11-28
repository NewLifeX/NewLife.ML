using System.ComponentModel;
using System.Data;
using NewLife.ML;
using Xunit;

namespace XUnitTest;

/// <summary>数据接入与特征增强测试</summary>
public class DataAccessFeatureTests
{
    [Fact]
    [DisplayName("DataTable与MlFrame互转")]
    public void DataTable_RoundTrip()
    {
        var table = new DataTable();
        table.Columns.Add("X", typeof(Double));
        table.Columns.Add("Y", typeof(Int32));
        table.Columns.Add("Flag", typeof(Boolean));
        table.Rows.Add(1.5, 2, true);
        table.Rows.Add(3.5, 4, false);

        var frame = MlFrameAdapter.FromDataTable(table);

        Assert.Equal(["X", "Y", "Flag"], frame.ColumnNames);
        Assert.Equal(1.5, frame.GetColumn("X")[0]);
        Assert.Equal(1, frame.GetColumn("Flag")[0]);

        var restored = MlFrameAdapter.ToDataTable(frame);
        Assert.Equal(2, restored.Rows.Count);
        Assert.Equal(3.5, (Double)restored.Rows[1]["X"]);
    }

    [Fact]
    [DisplayName("CSV解析数值列与类别列")]
    public void Csv_ParsesNumericAndCategorical()
    {
        var csv = "Id,City,Sales\n1,BJ,10\n2,SH,20\n3,BJ,\n";

        var data = MlFrameAdapter.FromCsvText(csv);

        Assert.Equal(3, data.Frame.RowCount);
        Assert.Equal(1, data.Frame.GetColumn("City")[1]);
        Assert.Equal(["BJ", "SH"], data.Categories["City"]);
        Assert.True(Double.IsNaN(data.Frame.GetColumn("Sales")[2]));
    }

    [Fact]
    [DisplayName("自动编码处理日期布尔与字符串")]
    public void AutoEncoder_EncodesTypes()
    {
        var table = new DataTable();
        table.Columns.Add("Date", typeof(DateTime));
        table.Columns.Add("City", typeof(String));
        table.Columns.Add("Flag", typeof(Boolean));
        table.Columns.Add("Amount", typeof(String));
        table.Rows.Add(new DateTime(2026, 11, 28), "BJ", true, "12.5");
        table.Rows.Add(new DateTime(2026, 11, 29), "SH", false, "8");

        var encoder = MlAutoEncoder.Fit(table);
        var frame = encoder.Transform(table);

        Assert.Contains("Date_Year", frame.ColumnNames);
        Assert.Contains("Date_Month", frame.ColumnNames);
        Assert.Contains("Date_IsWeekend", frame.ColumnNames);
        Assert.Equal(2026, frame.GetColumn("Date_Year")[0]);
        Assert.True(frame.GetColumn("City")[0] >= 0);
        Assert.NotEqual(frame.GetColumn("City")[0], frame.GetColumn("City")[1]);
        Assert.Equal(1, frame.GetColumn("Flag")[0]);
        Assert.Equal(12.5, frame.GetColumn("Amount")[0]);

        var json = encoder.ToJsonText();
        var restored = MlAutoEncoder.FromJson(json);
        Assert.Equal(encoder.Columns.Count, restored.Columns.Count);
    }

    [Fact]
    [DisplayName("自动编码遇未知类别输出负一")]
    public void AutoEncoder_UnseenCategory()
    {
        var table = new DataTable();
        table.Columns.Add("City", typeof(String));
        table.Rows.Add("BJ");
        table.Rows.Add("SH");

        var encoder = MlAutoEncoder.Fit(table);
        var next = new DataTable();
        next.Columns.Add("City", typeof(String));
        next.Rows.Add("GZ");

        var frame = encoder.Transform(next);

        Assert.Equal(-1, frame.GetColumn("City")[0]);
    }

    [Fact]
    [DisplayName("特征选择剔除常量与冗余列")]
    public void FeatureSelector_RemovesNoise()
    {
        var frame = new MlFrame();
        var rows = 100;
        var x1 = new Double[rows];
        var constant = new Double[rows];
        var noise = new Double[rows];
        var label = new Double[rows];
        var rand = new Random(7);
        for (var i = 0; i < rows; i++)
        {
            x1[i] = i;
            constant[i] = 1;
            noise[i] = rand.NextDouble();
            label[i] = i > 50 ? 1 : 0;
        }
        frame.AddColumn("X1", x1);
        frame.AddColumn("X1Copy", (Double[])x1.Clone());
        frame.AddColumn("Const", constant);
        frame.AddColumn("Noise", noise);
        frame.AddColumn("Y", label);

        var selected = MlFeatureSelector.Select(frame, "Y");

        Assert.Contains("X1", selected);
        Assert.DoesNotContain("Const", selected);
        Assert.DoesNotContain("X1Copy", selected);
    }

    [Fact]
    [DisplayName("特征选择支持按重要性递归消除")]
    public void FeatureSelector_RecursiveElimination()
    {
        var frame = new MlFrame();
        var rows = 120;
        var a = new Double[rows];
        var b = new Double[rows];
        var c = new Double[rows];
        var d = new Double[rows];
        var label = new Double[rows];
        for (var i = 0; i < rows; i++)
        {
            a[i] = i % 7;
            b[i] = i * 3 % 11;
            c[i] = i * 5 % 13;
            d[i] = i * 7 % 17;
            label[i] = i % 2;
        }
        frame.AddColumn("A", a);
        frame.AddColumn("B", b);
        frame.AddColumn("C", c);
        frame.AddColumn("D", d);
        frame.AddColumn("Y", label);

        var calls = 0;
        var options = new MlFeatureSelectorOptions
        {
            MaxFeatures = 2,
            RecursiveElimination = true,
            Importance = (_, features, _) =>
            {
                calls++;
                var scores = new Double[features.Length];
                for (var i = 0; i < features.Length; i++)
                {
                    scores[i] = features[i] switch
                    {
                        "A" => 10,
                        "B" => 5,
                        "C" => 1,
                        _ => 0.1,
                    };
                }
                return scores;
            },
        };

        var selected = MlFeatureSelector.Select(frame, "Y", options);

        Assert.Equal(new[] { "A", "B" }, selected);
        Assert.Equal(2, calls);
    }

    [Fact]
    [DisplayName("频次编码与哈希编码输出有效值")]
    public void Pipeline_FrequencyAndHash()
    {
        var frame = new MlFrame();
        frame.AddColumn("City", [0, 0, 1, 2, 1, 1]);

        var frequency = new MlFeaturePipeline().Add(MlFeatureStep.Frequency("City")).FitTransform(frame);
        Assert.Equal(2, frequency.GetColumn("City")[0]);
        Assert.Equal(3, frequency.GetColumn("City")[2]);

        var hash = new MlFeaturePipeline().Add(MlFeatureStep.Hash(8, "City")).FitTransform(frame);
        foreach (var value in hash.GetColumn("City")) Assert.InRange(value, 0, 7);
    }

    [Fact]
    [DisplayName("时序特征生成滞后滑窗差分与日历列")]
    public void TimeSeriesFeatures_Generate()
    {
        var frame = new MlFrame();
        var day = new Double[10];
        var sales = new Double[10];
        for (var i = 0; i < 10; i++)
        {
            day[i] = i;
            sales[i] = i + 1;
        }
        frame.AddColumn("Day", day);
        frame.AddColumn("Sales", sales);

        var result = MlTimeSeriesFeatures.Build(frame, "Day", "Sales", new MlTimeSeriesFeatureOptions
        {
            Lags = [1],
            Windows = [2],
            TimeKind = MlTimeKind.EpochDays,
            YearOverYearLag = 2,
        });

        Assert.Contains("Sales_lag1", result.ColumnNames);
        Assert.Contains("Sales_mean2", result.ColumnNames);
        Assert.Contains("Sales_diff1", result.ColumnNames);
        Assert.Contains("Sales_yoy2", result.ColumnNames);
        Assert.Contains("Day_dow", result.ColumnNames);
        Assert.Contains("Day_ismonthstart", result.ColumnNames);
        Assert.Contains("Day_ismonthend", result.ColumnNames);

        Assert.True(Double.IsNaN(result.GetColumn("Sales_lag1")[0]));
        Assert.Equal(1, result.GetColumn("Sales_lag1")[1]);
        Assert.Equal(1.5, result.GetColumn("Sales_mean2")[2], 6);
        Assert.Equal(1, result.GetColumn("Sales_diff1")[1], 6);
        Assert.Equal(2, result.GetColumn("Sales_yoy2")[2], 6);
        Assert.False(Double.IsNaN(result.GetColumn("Day_dow")[0]));
        Assert.Equal(1, result.GetColumn("Day_ismonthstart")[0], 6);
        Assert.Equal(0, result.GetColumn("Day_ismonthend")[0], 6);
    }

    [Fact]
    [DisplayName("时序特征按分组隔离计算")]
    public void TimeSeriesFeatures_GroupIsolation()
    {
        var frame = new MlFrame();
        var groups = new Double[] { 1, 2, 1, 2 };
        var day = new Double[] { 1, 1, 2, 2 };
        var sales = new Double[] { 10, 20, 11, 21 };
        frame.AddColumn("Group", groups);
        frame.AddColumn("Day", day);
        frame.AddColumn("Sales", sales);

        var result = MlTimeSeriesFeatures.Build(frame, "Day", "Sales", new MlTimeSeriesFeatureOptions { Lags = [1] }, "Group");

        Assert.True(Double.IsNaN(result.GetColumn("Sales_lag1")[0]));
        Assert.True(Double.IsNaN(result.GetColumn("Sales_lag1")[1]));
        Assert.Equal(10, result.GetColumn("Sales_lag1")[2], 6);
        Assert.Equal(20, result.GetColumn("Sales_lag1")[3], 6);
    }
}
