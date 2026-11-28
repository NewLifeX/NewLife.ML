using System.Text;
using NewLife.Serialization;

namespace NewLife.ML;

/// <summary>报告输出</summary>
/// <remarks>
/// 数据体检、漂移、模型卡与对比结果都能转成 Markdown；本类把它们按顺序拼成一份报告，
/// 并支持单独保存 JSON，便于入库、归档或前端展示。
/// </remarks>
/// <example>
/// <code>
/// MlReportWriter.SaveMarkdown("report.md", profile, drift, card);
/// MlReportWriter.SaveJson("report.json", new { profile, drift, card });
/// </code>
/// </example>
public static class MlReportWriter
{
    /// <summary>拼接 Markdown 报告</summary>
    /// <param name="sections">报告片段，支持体检、漂移、模型卡、对比与搜索，也支持直接传入字符串</param>
    /// <returns>Markdown 文本</returns>
    public static String Build(params Object[] sections)
    {
        if (sections == null) return String.Empty;

        var builder = new StringBuilder();
        foreach (var section in sections)
        {
            if (section == null) continue;

            var text = section switch
            {
                MlDataProfile profile => profile.ToMarkdown(),
                MlDriftReport drift => drift.ToMarkdown(),
                MlModelCard card => card.ToMarkdown(),
                MlModelComparisonResult comparison => comparison.ToMarkdown(),
                MlModelVersionComparison version => version.ToMarkdown(),
                MlSearchResult search => search.ToMarkdown(),
                MlModelDecayReport decay => decay.ToMarkdown(),
                String value => value,
                _ => section.ToString(),
            };

            if (text.IsNullOrEmpty()) continue;
            if (builder.Length > 0) builder.AppendLine();
            builder.AppendLine(text);
        }

        return builder.ToString();
    }

    /// <summary>保存 Markdown 报告</summary>
    /// <param name="path">文件路径</param>
    /// <param name="sections">报告片段</param>
    public static void SaveMarkdown(String path, params Object[] sections)
    {
        if (path == null) throw new ArgumentNullException(nameof(path));

        File.WriteAllText(path, Build(sections));
    }

    /// <summary>保存 JSON 报告</summary>
    /// <param name="path">文件路径</param>
    /// <param name="value">报告对象</param>
    public static void SaveJson(String path, Object value)
    {
        if (path == null) throw new ArgumentNullException(nameof(path));
        if (value == null) throw new ArgumentNullException(nameof(value));

        File.WriteAllText(path, value.ToJson());
    }
}
