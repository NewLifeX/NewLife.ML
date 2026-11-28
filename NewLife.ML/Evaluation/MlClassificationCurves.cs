namespace NewLife.ML;

/// <summary>曲线点</summary>
/// <remarks>ROC 与 PR 的 X/Y 分别为假正率/真正率与召回率/精确率；Lift 与 Gain 的 X 为累计样本占比。</remarks>
public class MlCurvePoint
{
    /// <summary>阈值或分位</summary>
    public Double Threshold { get; set; }

    /// <summary>横坐标</summary>
    public Double X { get; set; }

    /// <summary>纵坐标</summary>
    public Double Y { get; set; }
}

/// <summary>分类曲线数据</summary>
/// <remarks>
/// 库内只计算点集，不做图形；Cube 等界面可直接把点集画成 ROC、PR、Lift/Gain 与校准曲线。
/// 分数需为概率（0~1），原始 logit 请先转换。
/// </remarks>
/// <example>
/// <code>
/// var curves = MlClassificationCurves.Compute(expected, probabilities);
/// foreach (var point in curves.Roc) Console.WriteLine($"{point.X:F2},{point.Y:F2}");
/// </code>
/// </example>
public class MlClassificationCurves
{
    /// <summary>ROC 曲线，X 为假正率，Y 为真正率</summary>
    public IList<MlCurvePoint> Roc { get; set; } = [];

    /// <summary>PR 曲线，X 为召回率，Y 为精确率</summary>
    public IList<MlCurvePoint> PrecisionRecall { get; set; } = [];

    /// <summary>Lift 曲线，X 为累计样本占比，Y 为相对基线的提升倍数</summary>
    public IList<MlCurvePoint> Lift { get; set; } = [];

    /// <summary>Gain 曲线，X 为累计样本占比，Y 为累计捕获的正例占比</summary>
    public IList<MlCurvePoint> Gain { get; set; } = [];

    /// <summary>校准曲线，X 为平均预测概率，Y 为实际正例率</summary>
    public IList<MlCurvePoint> Calibration { get; set; } = [];

    /// <summary>计算分类曲线</summary>
    /// <param name="expected">真实标签，0 或 1</param>
    /// <param name="scores">正类概率</param>
    /// <param name="bins">Lift/Gain 与校准曲线的分箱数，默认 10</param>
    /// <returns>曲线数据</returns>
    public static MlClassificationCurves Compute(Int32[] expected, Double[] scores, Int32 bins = 10)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (scores == null) throw new ArgumentNullException(nameof(scores));
        if (expected.Length != scores.Length) throw new ArgumentException("标签与分数的样本数不一致", nameof(scores));
        if (expected.Length == 0) throw new ArgumentException("样本不能为空", nameof(expected));
        if (bins < 1) throw new ArgumentOutOfRangeException(nameof(bins));

        var curves = new MlClassificationCurves
        {
            Calibration = MlCalibration.Curve(expected, scores, bins),
        };

        var positives = 0;
        for (var i = 0; i < expected.Length; i++) if (expected[i] == 1) positives++;
        var negatives = expected.Length - positives;
        if (positives == 0 || negatives == 0) return curves;

        var rows = new Int32[expected.Length];
        for (var i = 0; i < rows.Length; i++) rows[i] = i;
        Array.Sort(rows, (a, b) => scores[b].CompareTo(scores[a]));

        curves.Roc.Add(new MlCurvePoint { X = 0, Y = 0 });
        curves.PrecisionRecall.Add(new MlCurvePoint { X = 0, Y = 1 });

        var tp = 0;
        var fp = 0;
        var index = 0;
        while (index < rows.Length)
        {
            var score = scores[rows[index]];
            while (index < rows.Length && scores[rows[index]] == score)
            {
                if (expected[rows[index]] == 1) tp++;
                else fp++;
                index++;
            }

            curves.Roc.Add(new MlCurvePoint
            {
                Threshold = score,
                X = (Double)fp / negatives,
                Y = (Double)tp / positives,
            });

            var precision = tp + fp > 0 ? (Double)tp / (tp + fp) : 0;
            curves.PrecisionRecall.Add(new MlCurvePoint
            {
                Threshold = score,
                X = (Double)tp / positives,
                Y = precision,
            });
        }

        curves.Roc.Add(new MlCurvePoint { X = 1, Y = 1 });

        // Lift/Gain 按排序后的等频分箱累计
        var baseRate = (Double)positives / expected.Length;
        var captured = 0;
        var step = (Int32)Math.Ceiling((Double)rows.Length / bins);
        for (var start = 0; start < rows.Length; start += step)
        {
            var end = Math.Min(rows.Length, start + step);
            for (var i = start; i < end; i++) if (expected[rows[i]] == 1) captured++;

            var fraction = (Double)end / rows.Length;
            var gain = (Double)captured / positives;
            curves.Gain.Add(new MlCurvePoint { Threshold = fraction, X = fraction, Y = gain });
            curves.Lift.Add(new MlCurvePoint
            {
                Threshold = fraction,
                X = fraction,
                Y = baseRate > 0 && fraction > 0 ? gain / fraction : 0,
            });
        }

        return curves;
    }
}
