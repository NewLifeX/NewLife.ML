using System.ComponentModel;
using NewLife.ML;
using Xunit;

namespace XUnitTest;

/// <summary>特征容器测试</summary>
public class MlFrameTests
{
    [Fact]
    [DisplayName("列长度不一致时添加列抛出异常")]
    public void AddColumn_LengthMismatch_Throws()
    {
        var frame = new MlFrame();
        frame.AddColumn("Age", [18, 25, 32]);

        var ex = Assert.Throws<ArgumentException>(() => frame.AddColumn("Score", [0.5, 0.7]));
        Assert.Contains("不一致", ex.Message);
        Assert.Equal(1, frame.ColumnCount);
    }

    [Fact]
    [DisplayName("列名重复时添加列抛出异常")]
    public void AddColumn_DuplicateName_Throws()
    {
        var frame = new MlFrame();
        frame.AddColumn("Age", [18, 25, 32]);

        var ex = Assert.Throws<ArgumentException>(() => frame.AddColumn("Age", [1.0, 2.0, 3.0]));
        Assert.Contains("已存在", ex.Message);
        Assert.Equal(1, frame.ColumnCount);
    }

    [Fact]
    [DisplayName("列名为空时添加列抛出异常")]
    public void AddColumn_EmptyName_Throws()
    {
        var frame = new MlFrame();

        Assert.Throws<ArgumentNullException>(() => frame.AddColumn(null, [1.0]));
        Assert.Throws<ArgumentException>(() => frame.AddColumn("", [1.0]));
        Assert.Throws<ArgumentException>(() => frame.AddColumn("   ", [1.0]));
    }

    [Fact]
    [DisplayName("正常添加并读取列数据")]
    public void AddColumn_ThenRead_ReturnsValues()
    {
        var frame = new MlFrame();
        frame.AddColumn("Age", [18, 25, 32, 47])
             .AddColumn("Score", [0.2, 0.5, 0.8, 0.9]);

        Assert.Equal(2, frame.ColumnCount);
        Assert.Equal(4, frame.RowCount);
        Assert.Equal(["Age", "Score"], frame.ColumnNames);
        Assert.Equal(25, frame.GetColumn("Age")[1]);
        Assert.Equal(0.8, frame.GetColumn("Score")[2]);

        Assert.True(frame.TryGetColumn("Score", out var values));
        Assert.Equal(4, values.Length);
        Assert.False(frame.TryGetColumn("Missing", out var missing));
        Assert.Null(missing);

        var rows = frame.ToArray();
        Assert.Equal(4, rows.Length);
        Assert.Equal([18, 0.2], rows[0]);
        Assert.Equal([47, 0.9], rows[3]);
        Assert.Equal([32, 0.8], frame.GetRow(2));
    }

    [Fact]
    [DisplayName("未添加列时行数为零")]
    public void EmptyFrame_RowCountIsZero()
    {
        var frame = new MlFrame();

        Assert.Equal(0, frame.ColumnCount);
        Assert.Equal(0, frame.RowCount);
        Assert.Empty(frame.ToArray());
        Assert.Equal(-1, frame.GetColumnIndex("Age"));
    }

    [Fact]
    [DisplayName("按行号抽取子集保持列名与顺序")]
    public void Subset_SelectedRows_KeepsColumns()
    {
        var frame = new MlFrame()
            .AddColumn("Age", [18, 25, 32, 47])
            .AddColumn("Score", [0.2, 0.5, 0.8, 0.9]);

        var subset = frame.Subset([3, 1]);

        Assert.Equal(["Age", "Score"], subset.ColumnNames);
        Assert.Equal(2, subset.RowCount);
        Assert.Equal([47, 25], subset.GetColumn("Age"));
        Assert.Equal([0.9, 0.5], subset.GetColumn("Score"));
    }

    [Fact]
    [DisplayName("按行号抽取子集越界时抛出异常")]
    public void Subset_RowOutOfRange_Throws()
    {
        var frame = new MlFrame().AddColumn("Age", [18, 25]);

        Assert.Throws<ArgumentOutOfRangeException>(() => frame.Subset([0, 2]));
    }

    [Fact]
    [DisplayName("克隆容器后修改互不影响")]
    public void Clone_IndependentColumns()
    {
        var frame = new MlFrame().AddColumn("Age", [18, 25]);
        var clone = frame.Clone();

        clone.GetColumn("Age")[0] = 99;

        Assert.Equal(18, frame.GetColumn("Age")[0]);
        Assert.Equal(99, clone.GetColumn("Age")[0]);
    }

    [Fact]
    [DisplayName("按列名抽取子集按传入顺序排列")]
    public void SelectColumns_OrderedByName()
    {
        var frame = new MlFrame()
            .AddColumn("Age", [18, 25])
            .AddColumn("Score", [0.2, 0.5])
            .AddColumn("Churn", [0, 1]);

        var selected = frame.SelectColumns(["Churn", "Age"]);

        Assert.Equal(["Churn", "Age"], selected.ColumnNames);
        Assert.Equal([0, 1], selected.GetColumn("Churn"));
        Assert.Equal([18, 25], selected.GetColumn("Age"));
    }
}
