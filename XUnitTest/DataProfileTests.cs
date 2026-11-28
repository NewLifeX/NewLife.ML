using System.ComponentModel;
using NewLife.ML;
using Xunit;

namespace XUnitTest;

/// <summary>数据体检测试</summary>
public class DataProfileTests
{
    [Fact]
    [DisplayName("数据体检识别常量列、标识列、泄漏列与高缺失")]
    public void Analyze_DetectsWarnings()
    {
        var rows = 50;
        var frame = new MlFrame();
        var id = new Double[rows];
        var constant = new Double[rows];
        var leak = new Double[rows];
        var missing = new Double[rows];
        var label = new Double[rows];
        for (var i = 0; i < rows; i++)
        {
            id[i] = i + 1;
            constant[i] = 7;
            leak[i] = i % 2;
            missing[i] = i < 20 ? Double.NaN : i;
            label[i] = i % 2;
        }
        frame.AddColumn("Id", id);
        frame.AddColumn("Const", constant);
        frame.AddColumn("Leak", leak);
        frame.AddColumn("Missing", missing);
        frame.AddColumn("Churn", label);

        var profile = MlDataProfile.Analyze(frame, "Churn");

        Assert.Equal(rows, profile.Rows);
        Assert.Equal(5, profile.Columns);
        Assert.Contains(profile.Warnings, w => w.Kind == MlDataWarningKind.IdentifierColumn && w.Column == "Id");
        Assert.Contains(profile.Warnings, w => w.Kind == MlDataWarningKind.ConstantColumn && w.Column == "Const");
        Assert.Contains(profile.Warnings, w => w.Kind == MlDataWarningKind.LabelLeakage && w.Column == "Leak");
        Assert.Contains(profile.Warnings, w => w.Kind == MlDataWarningKind.HighMissing && w.Column == "Missing");

        var markdown = profile.ToMarkdown();
        Assert.Contains("数据体检", markdown);
        Assert.Contains("Id", markdown);

        var json = profile.ToJsonText();
        Assert.Contains("Warnings", json);
    }

    [Fact]
    [DisplayName("数据体检识别重复行与类别不平衡")]
    public void Analyze_DuplicateRowsAndImbalance()
    {
        var frame = new MlFrame();
        var x = new Double[20];
        var label = new Double[20];
        for (var i = 0; i < 20; i++)
        {
            x[i] = i < 18 ? 1 : 2;
            label[i] = i == 0 ? 1 : 0;
        }
        frame.AddColumn("X", x);
        frame.AddColumn("Y", label);

        var profile = MlDataProfile.Analyze(frame, "Y");

        Assert.Contains(profile.Warnings, w => w.Kind == MlDataWarningKind.DuplicateRows);
        Assert.Contains(profile.Warnings, w => w.Kind == MlDataWarningKind.ClassImbalance);
    }

    [Fact]
    [DisplayName("数据体检样本为空时抛出异常")]
    public void Analyze_NullFrame_Throws()
    {
        Assert.Throws<ArgumentNullException>(() => MlDataProfile.Analyze(null));
    }
}
