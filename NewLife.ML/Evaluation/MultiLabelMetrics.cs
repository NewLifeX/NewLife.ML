namespace NewLife.ML;

/// <summary>多标签评估指标</summary>
/// <remarks>
/// 一条样本可同时命中多个标签，不能只用单标签准确率衡量：
/// <list type="bullet">
/// <item>Micro/Macro 精确率、召回率、F1：按标签汇总或按标签平均。</item>
/// <item>子集准确率：所有标签全部判对才算对，最严格。</item>
/// <item>汉明损失：错误标签数占总标签数的比例，越低越好。</item>
/// </list>
/// </remarks>
/// <example>
/// <code>
/// var metrics = MultiLabelMetrics.Compute(expected, predicted, scores);
/// Console.WriteLine($"MacroF1={metrics.MacroF1:F3} Hamming={metrics.HammingLoss:F3}");
/// </code>
/// </example>
public class MultiLabelMetrics
{
    /// <summary>标签数</summary>
    public Int32 LabelCount { get; set; }

    /// <summary>样本数</summary>
    public Int32 SampleCount { get; set; }

    /// <summary>微平均精确率，按全部标签的命中总数计算</summary>
    public Double MicroPrecision { get; set; }

    /// <summary>微平均召回率</summary>
    public Double MicroRecall { get; set; }

    /// <summary>微平均 F1</summary>
    public Double MicroF1 { get; set; }

    /// <summary>宏平均精确率，按标签平均</summary>
    public Double MacroPrecision { get; set; }

    /// <summary>宏平均召回率</summary>
    public Double MacroRecall { get; set; }

    /// <summary>宏平均 F1</summary>
    public Double MacroF1 { get; set; }

    /// <summary>子集准确率，所有标签全部判对的样本占比</summary>
    public Double SubsetAccuracy { get; set; }

    /// <summary>汉明损失，错误标签数占总标签数的比例，越低越好</summary>
    public Double HammingLoss { get; set; }

    /// <summary>各标签 F1，顺序与标签列一致</summary>
    public Double[] LabelF1 { get; set; } = [];

    /// <summary>各标签 AUC，未提供得分或标签只有单一类别时为 0</summary>
    public Double[] LabelAUC { get; set; } = [];

    /// <summary>根据真实标签、预测标签与可选得分计算多标签指标</summary>
    /// <param name="expected">真实标签矩阵，每行一条样本，每列一个标签，取值 0 或 1</param>
    /// <param name="predicted">预测标签矩阵，维度与 <paramref name="expected"/> 一致</param>
    /// <param name="scores">每个标签的预测概率，可为空；提供时计算各标签 AUC</param>
    /// <returns>多标签指标</returns>
    public static MultiLabelMetrics Compute(Int32[][] expected, Int32[][] predicted, Double[][] scores = null)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (predicted == null) throw new ArgumentNullException(nameof(predicted));
        if (expected.Length != predicted.Length) throw new ArgumentException("真实标签与预测标签的样本数不一致", nameof(predicted));
        if (expected.Length == 0) throw new ArgumentException("样本不能为空", nameof(expected));

        var labelCount = expected[0]?.Length ?? 0;
        if (labelCount == 0) throw new ArgumentException("至少需要一个标签", nameof(expected));
        for (var i = 0; i < expected.Length; i++)
        {
            if (expected[i] == null || predicted[i] == null) throw new ArgumentException("标签矩阵不能包含空行", nameof(expected));
            if (expected[i].Length != labelCount) throw new ArgumentException($"第 {i + 1} 行标签数与首行不一致", nameof(expected));
            if (predicted[i].Length != labelCount) throw new ArgumentException($"第 {i + 1} 行预测标签数与首行不一致", nameof(predicted));
        }

        var sampleCount = expected.Length;
        var truePositives = new Int32[labelCount];
        var falsePositives = new Int32[labelCount];
        var falseNegatives = new Int32[labelCount];
        var subsetCorrect = 0;
        var mismatches = 0;
        for (var i = 0; i < sampleCount; i++)
        {
            var allCorrect = true;
            for (var j = 0; j < labelCount; j++)
            {
                var actual = expected[i][j] > 0 ? 1 : 0;
                var guess = predicted[i][j] > 0 ? 1 : 0;
                if (actual == 1 && guess == 1) truePositives[j]++;
                else if (actual == 0 && guess == 1) falsePositives[j]++;
                else if (actual == 1 && guess == 0) falseNegatives[j]++;

                if (actual != guess)
                {
                    allCorrect = false;
                    mismatches++;
                }
            }
            if (allCorrect) subsetCorrect++;
        }

        var labelF1 = new Double[labelCount];
        var macroPrecision = 0D;
        var macroRecall = 0D;
        var macroF1 = 0D;
        var totalPositive = 0;
        var totalPredicted = 0;
        var totalTruePositive = 0;
        for (var j = 0; j < labelCount; j++)
        {
            var precision = truePositives[j] + falsePositives[j] > 0 ? (Double)truePositives[j] / (truePositives[j] + falsePositives[j]) : 0;
            var recall = truePositives[j] + falseNegatives[j] > 0 ? (Double)truePositives[j] / (truePositives[j] + falseNegatives[j]) : 0;
            var f1 = precision + recall > 0 ? 2 * precision * recall / (precision + recall) : 0;
            labelF1[j] = f1;
            macroPrecision += precision;
            macroRecall += recall;
            macroF1 += f1;

            totalPositive += truePositives[j] + falseNegatives[j];
            totalPredicted += truePositives[j] + falsePositives[j];
            totalTruePositive += truePositives[j];
        }

        var microPrecision = totalPredicted > 0 ? (Double)totalTruePositive / totalPredicted : 0;
        var microRecall = totalPositive > 0 ? (Double)totalTruePositive / totalPositive : 0;
        var microF1 = microPrecision + microRecall > 0 ? 2 * microPrecision * microRecall / (microPrecision + microRecall) : 0;

        var labelAuc = new Double[labelCount];
        if (scores != null)
        {
            if (scores.Length != sampleCount) throw new ArgumentException("得分矩阵的样本数不一致", nameof(scores));
            for (var j = 0; j < labelCount; j++)
            {
                var actual = new Int32[sampleCount];
                var values = new Double[sampleCount];
                for (var i = 0; i < sampleCount; i++)
                {
                    actual[i] = expected[i][j] > 0 ? 1 : 0;
                    values[i] = scores[i][j];
                }
                labelAuc[j] = ClassificationMetrics.ComputeAUC(actual, values);
            }
        }

        return new MultiLabelMetrics
        {
            LabelCount = labelCount,
            SampleCount = sampleCount,
            MicroPrecision = microPrecision,
            MicroRecall = microRecall,
            MicroF1 = microF1,
            MacroPrecision = macroPrecision / labelCount,
            MacroRecall = macroRecall / labelCount,
            MacroF1 = macroF1 / labelCount,
            SubsetAccuracy = (Double)subsetCorrect / sampleCount,
            HammingLoss = (Double)mismatches / ((Double)sampleCount * labelCount),
            LabelF1 = labelF1,
            LabelAUC = labelAuc,
        };
    }
}
