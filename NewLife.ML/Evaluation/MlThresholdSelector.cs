namespace NewLife.ML;

/// <summary>阈值选择目标</summary>
public enum MlThresholdGoal
{
    /// <summary>最大化 KS，风控常用</summary>
    MaxKS,

    /// <summary>达到目标召回率的前提下取最高阈值</summary>
    TargetRecall,

    /// <summary>达到目标精确率的前提下取最低阈值</summary>
    TargetPrecision,

    /// <summary>最小化误判成本</summary>
    MinCost,
}

/// <summary>阈值选择结果</summary>
public class MlThresholdResult
{
    /// <summary>决策阈值</summary>
    public Double Threshold { get; set; }

    /// <summary>精确率</summary>
    public Double Precision { get; set; }

    /// <summary>召回率</summary>
    public Double Recall { get; set; }

    /// <summary>F1</summary>
    public Double F1 { get; set; }

    /// <summary>准确率</summary>
    public Double Accuracy { get; set; }

    /// <summary>KS 统计量</summary>
    public Double KS { get; set; }

    /// <summary>误判成本</summary>
    public Double Cost { get; set; }

    /// <summary>判定为正类的样本数</summary>
    public Int32 PositiveCount { get; set; }

    /// <summary>已重载。输出阈值与关键指标</summary>
    /// <returns>描述文本</returns>
    public override String ToString() => $"Threshold={Threshold:F3} P={Precision:F3} R={Recall:F3} KS={KS:F3}";
}

/// <summary>决策阈值选择</summary>
/// <remarks>
/// 固定 0.5 只在误判成本对称且概率校准时合理。业务上常见"宁可多抓不可漏放"（目标召回）、
/// "误杀成本高"（目标精确）或"漏判与误判代价不同"（成本矩阵），本类按目标搜索最优阈值。
/// 结果写入 <see cref="MlModelInfo.DecisionThreshold"/>，预测器按该阈值给出类别。
/// </remarks>
/// <example>
/// <code>
/// var result = MlThresholdSelector.Select(expected, probabilities, MlThresholdGoal.TargetRecall, target: 0.9);
/// MlThresholdSelector.Attach(info, result);
/// </code>
/// </example>
public static class MlThresholdSelector
{
    /// <summary>按目标选择阈值</summary>
    /// <param name="expected">真实标签</param>
    /// <param name="scores">正类概率</param>
    /// <param name="goal">选择目标</param>
    /// <param name="target">目标召回率或精确率，仅对应目标有效</param>
    /// <param name="falsePositiveCost">误判为正类的代价</param>
    /// <param name="falseNegativeCost">漏判为正类的代价</param>
    /// <returns>阈值选择结果</returns>
    public static MlThresholdResult Select(Int32[] expected, Double[] scores, MlThresholdGoal goal = MlThresholdGoal.MaxKS, Double target = 0.8, Double falsePositiveCost = 1, Double falseNegativeCost = 1)
    {
        var candidates = Evaluate(expected, scores, falsePositiveCost, falseNegativeCost);
        if (candidates.Count == 0) throw new ArgumentException("样本不能为空", nameof(expected));

        MlThresholdResult best = null;
        switch (goal)
        {
            case MlThresholdGoal.TargetRecall:
                foreach (var item in candidates)
                {
                    if (item.Recall >= target && (best == null || item.Threshold > best.Threshold || Math.Abs(item.Threshold - best.Threshold) < 1e-12 && item.F1 > best.F1)) best = item;
                }
                if (best == null) best = MaxBy(candidates, x => x.Recall);
                break;
            case MlThresholdGoal.TargetPrecision:
                foreach (var item in candidates)
                {
                    if (item.Precision >= target && (best == null || item.Threshold < best.Threshold || Math.Abs(item.Threshold - best.Threshold) < 1e-12 && item.F1 > best.F1)) best = item;
                }
                if (best == null) best = MaxBy(candidates, x => x.Precision);
                break;
            case MlThresholdGoal.MinCost:
                best = candidates[0];
                foreach (var item in candidates)
                {
                    if (item.Cost < best.Cost || Math.Abs(item.Cost - best.Cost) < 1e-12 && item.F1 > best.F1) best = item;
                }
                break;
            default:
                best = MaxBy(candidates, x => x.KS);
                break;
        }

        return best;
    }

    /// <summary>选择使 F1 最大的阈值</summary>
    /// <param name="expected">真实标签</param>
    /// <param name="scores">正类概率</param>
    /// <returns>阈值选择结果</returns>
    public static MlThresholdResult ForMaxF1(Int32[] expected, Double[] scores) => MaxBy(Evaluate(expected, scores, 1, 1), x => x.F1);

    /// <summary>把阈值与指标写入模型元信息</summary>
    /// <param name="info">模型元信息</param>
    /// <param name="result">阈值选择结果</param>
    public static void Attach(MlModelInfo info, MlThresholdResult result)
    {
        if (info == null) throw new ArgumentNullException(nameof(info));
        if (result == null) throw new ArgumentNullException(nameof(result));

        info.DecisionThreshold = result.Threshold;
        info.Metrics["Threshold"] = result.Threshold;
        info.Metrics["ThresholdPrecision"] = result.Precision;
        info.Metrics["ThresholdRecall"] = result.Recall;
        info.Metrics["ThresholdF1"] = result.F1;
        info.Metrics["KS"] = result.KS;
    }

    private static MlThresholdResult MaxBy(List<MlThresholdResult> items, Func<MlThresholdResult, Double> selector)
    {
        var best = items[0];
        var bestValue = selector(best);
        foreach (var item in items)
        {
            var value = selector(item);
            if (value > bestValue || Math.Abs(value - bestValue) < 1e-12 && item.F1 > best.F1)
            {
                best = item;
                bestValue = value;
            }
        }

        return best;
    }

    private static List<MlThresholdResult> Evaluate(Int32[] expected, Double[] scores, Double falsePositiveCost, Double falseNegativeCost)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (scores == null) throw new ArgumentNullException(nameof(scores));
        if (expected.Length != scores.Length) throw new ArgumentException("标签与分数的样本数不一致", nameof(scores));

        var positives = 0;
        for (var i = 0; i < expected.Length; i++) if (expected[i] == 1) positives++;
        var negatives = expected.Length - positives;

        var values = new List<Double>(scores);
        values.Sort();
        var unique = new List<Double>();
        for (var i = values.Count - 1; i >= 0; i--)
        {
            if (unique.Count == 0 || Math.Abs(unique[unique.Count - 1] - values[i]) > 1e-12) unique.Add(values[i]);
        }

        var results = new List<MlThresholdResult>();
        // 全部判负：阈值高于最高分
        results.Add(Build(expected, scores, unique.Count > 0 ? unique[0] + 1 : 1, positives, negatives, falsePositiveCost, falseNegativeCost));
        foreach (var threshold in unique) results.Add(Build(expected, scores, threshold, positives, negatives, falsePositiveCost, falseNegativeCost));

        return results;
    }

    private static MlThresholdResult Build(Int32[] expected, Double[] scores, Double threshold, Int32 positives, Int32 negatives, Double falsePositiveCost, Double falseNegativeCost)
    {
        var tp = 0;
        var fp = 0;
        var tn = 0;
        var fn = 0;
        for (var i = 0; i < expected.Length; i++)
        {
            var positive = scores[i] >= threshold;
            if (expected[i] == 1)
            {
                if (positive) tp++;
                else fn++;
            }
            else
            {
                if (positive) fp++;
                else tn++;
            }
        }

        var precision = tp + fp > 0 ? (Double)tp / (tp + fp) : 0;
        var recall = tp + fn > 0 ? (Double)tp / (tp + fn) : 0;
        var f1 = precision + recall > 0 ? 2 * precision * recall / (precision + recall) : 0;
        var accuracy = expected.Length > 0 ? (Double)(tp + tn) / expected.Length : 0;
        var tpr = positives > 0 ? (Double)tp / positives : 0;
        var fpr = negatives > 0 ? (Double)fp / negatives : 0;

        return new MlThresholdResult
        {
            Threshold = threshold,
            Precision = precision,
            Recall = recall,
            F1 = f1,
            Accuracy = accuracy,
            KS = tpr - fpr,
            Cost = fp * falsePositiveCost + fn * falseNegativeCost,
            PositiveCount = tp + fp,
        };
    }
}
