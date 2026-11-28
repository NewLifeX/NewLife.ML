using NewLife.Serialization;

namespace NewLife.ML;

/// <summary>概率校准方法</summary>
public enum MlCalibrationMethod
{
    /// <summary>Platt 缩放，用逻辑回归把原始分数映射为概率</summary>
    Platt,

    /// <summary>Isotonic 保序回归，单调分段线性映射</summary>
    Isotonic,
}

/// <summary>概率校准模型</summary>
/// <remarks>
/// 分类器输出的分数不一定等于真实概率。Platt 用两个参数做 S 形缩放，Isotonic 用单调曲线拟合；
/// 两者都保持排序不变，只改变数值含义。参数随模型元信息保存，预测时自动应用。
/// </remarks>
public class MlCalibrationModel
{
    /// <summary>校准方法</summary>
    public MlCalibrationMethod Method { get; set; }

    /// <summary>Platt 斜率</summary>
    public Double A { get; set; }

    /// <summary>Platt 截距</summary>
    public Double B { get; set; }

    /// <summary>Isotonic 分段点（原始分数）</summary>
    public Double[] X { get; set; } = [];

    /// <summary>Isotonic 分段点对应的概率</summary>
    public Double[] Y { get; set; } = [];

    /// <summary>把原始分数转换为概率</summary>
    /// <param name="score">原始分数</param>
    /// <returns>校准后的概率</returns>
    public Double Apply(Double score)
    {
        if (Method == MlCalibrationMethod.Platt) return 1 / (1 + Math.Exp(-(A * score + B)));
        if (X == null || X.Length == 0) return score;
        if (X.Length == 1) return Y[0];

        if (score <= X[0]) return Y[0];
        if (score >= X[X.Length - 1]) return Y[Y.Length - 1];

        var index = Array.BinarySearch(X, score);
        if (index >= 0) return Y[index];

        var upper = ~index;
        var lower = upper - 1;
        if (lower < 0) return Y[0];
        if (upper >= X.Length) return Y[Y.Length - 1];

        var span = X[upper] - X[lower];
        if (span <= 0) return Y[lower];

        return Y[lower] + (Y[upper] - Y[lower]) * (score - X[lower]) / span;
    }

    /// <summary>序列化为 JSON</summary>
    /// <returns>JSON 文本</returns>
    public String ToJsonText() => this.ToJson();

    /// <summary>从 JSON 还原</summary>
    /// <param name="json">JSON 文本</param>
    /// <returns>校准模型，解析失败时返回 null</returns>
    public static MlCalibrationModel FromJson(String json) => json.IsNullOrEmpty() ? null : json.ToJsonEntity<MlCalibrationModel>();
}

/// <summary>概率校准</summary>
/// <example>
/// <code>
/// var calibration = MlCalibration.Fit(expected, scores);
/// var probability = calibration.Apply(0.8);
/// MlCalibration.Attach(info, calibration, expected, scores);
/// </code>
/// </example>
public static class MlCalibration
{
    /// <summary>拟合校准模型</summary>
    /// <param name="expected">真实标签，0 或 1</param>
    /// <param name="scores">原始分数</param>
    /// <param name="method">校准方法</param>
    /// <returns>校准模型</returns>
    public static MlCalibrationModel Fit(Int32[] expected, Double[] scores, MlCalibrationMethod method = MlCalibrationMethod.Platt)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (scores == null) throw new ArgumentNullException(nameof(scores));
        if (expected.Length != scores.Length) throw new ArgumentException("标签与分数的样本数不一致", nameof(scores));
        if (expected.Length == 0) throw new ArgumentException("样本不能为空", nameof(expected));

        return method == MlCalibrationMethod.Isotonic ? FitIsotonic(expected, scores) : FitPlatt(expected, scores);
    }

    /// <summary>计算 Brier 分数</summary>
    /// <param name="expected">真实标签</param>
    /// <param name="probabilities">预测概率</param>
    /// <returns>Brier 分数，越小越好</returns>
    public static Double Brier(Int32[] expected, Double[] probabilities)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (probabilities == null) throw new ArgumentNullException(nameof(probabilities));
        if (expected.Length != probabilities.Length) throw new ArgumentException("标签与概率的样本数不一致", nameof(probabilities));

        var sum = 0D;
        for (var i = 0; i < expected.Length; i++)
        {
            var diff = probabilities[i] - expected[i];
            sum += diff * diff;
        }

        return expected.Length > 0 ? sum / expected.Length : 0;
    }

    /// <summary>计算对数损失</summary>
    /// <param name="expected">真实标签</param>
    /// <param name="probabilities">预测概率</param>
    /// <returns>对数损失，越小越好</returns>
    public static Double LogLoss(Int32[] expected, Double[] probabilities)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (probabilities == null) throw new ArgumentNullException(nameof(probabilities));
        if (expected.Length != probabilities.Length) throw new ArgumentException("标签与概率的样本数不一致", nameof(probabilities));

        var sum = 0D;
        for (var i = 0; i < expected.Length; i++)
        {
            var p = Math.Min(1 - 1e-12, Math.Max(1e-12, probabilities[i]));
            sum += -(expected[i] * Math.Log(p) + (1 - expected[i]) * Math.Log(1 - p));
        }

        return expected.Length > 0 ? sum / expected.Length : 0;
    }

    /// <summary>计算校准曲线</summary>
    /// <param name="expected">真实标签</param>
    /// <param name="probabilities">预测概率</param>
    /// <param name="bins">分箱数，默认 10</param>
    /// <returns>每箱的平均预测概率与实际正例率</returns>
    public static MlCurvePoint[] Curve(Int32[] expected, Double[] probabilities, Int32 bins = 10)
    {
        if (expected == null) throw new ArgumentNullException(nameof(expected));
        if (probabilities == null) throw new ArgumentNullException(nameof(probabilities));
        if (expected.Length != probabilities.Length) throw new ArgumentException("标签与概率的样本数不一致", nameof(probabilities));
        if (bins < 1) throw new ArgumentOutOfRangeException(nameof(bins));

        var sums = new Double[bins];
        var positives = new Double[bins];
        var counts = new Int32[bins];
        for (var i = 0; i < expected.Length; i++)
        {
            var bin = (Int32)(probabilities[i] * bins);
            if (bin < 0) bin = 0;
            if (bin >= bins) bin = bins - 1;

            sums[bin] += probabilities[i];
            positives[bin] += expected[i];
            counts[bin]++;
        }

        var points = new List<MlCurvePoint>();
        for (var b = 0; b < bins; b++)
        {
            if (counts[b] == 0) continue;

            points.Add(new MlCurvePoint
            {
                Threshold = (b + 0.5) / bins,
                X = sums[b] / counts[b],
                Y = positives[b] / counts[b],
            });
        }

        return points.ToArray();
    }

    /// <summary>把校准参数与指标写入模型元信息</summary>
    /// <param name="info">模型元信息</param>
    /// <param name="model">校准模型</param>
    /// <param name="expected">真实标签</param>
    /// <param name="scores">原始分数</param>
    public static void Attach(MlModelInfo info, MlCalibrationModel model, Int32[] expected, Double[] scores)
    {
        if (info == null) throw new ArgumentNullException(nameof(info));
        if (model == null) throw new ArgumentNullException(nameof(model));

        info.Calibration = model.ToJsonText();

        var probabilities = new Double[scores.Length];
        for (var i = 0; i < scores.Length; i++) probabilities[i] = model.Apply(scores[i]);
        info.Metrics["Brier"] = Brier(expected, probabilities);
        info.Metrics["LogLoss"] = LogLoss(expected, probabilities);
    }

    private static MlCalibrationModel FitPlatt(Int32[] expected, Double[] scores)
    {
        var a = 0D;
        var b = 0D;
        for (var iteration = 0; iteration < 100; iteration++)
        {
            var gradientA = 0D;
            var gradientB = 0D;
            var hessianAA = 1e-9;
            var hessianAB = 0D;
            var hessianBB = 1e-9;
            for (var i = 0; i < expected.Length; i++)
            {
                var p = 1 / (1 + Math.Exp(-(a * scores[i] + b)));
                p = Math.Min(1 - 1e-12, Math.Max(1e-12, p));
                var diff = p - expected[i];
                var weight = p * (1 - p);
                gradientA += diff * scores[i];
                gradientB += diff;
                hessianAA += weight * scores[i] * scores[i];
                hessianAB += weight * scores[i];
                hessianBB += weight;
            }

            var determinant = hessianAA * hessianBB - hessianAB * hessianAB;
            if (Math.Abs(determinant) < 1e-12) break;

            var stepA = (hessianBB * gradientA - hessianAB * gradientB) / determinant;
            var stepB = (hessianAA * gradientB - hessianAB * gradientA) / determinant;
            a -= stepA;
            b -= stepB;

            if (Math.Abs(stepA) + Math.Abs(stepB) < 1e-10) break;
        }

        return new MlCalibrationModel { Method = MlCalibrationMethod.Platt, A = a, B = b };
    }

    private static MlCalibrationModel FitIsotonic(Int32[] expected, Double[] scores)
    {
        var rows = new (Double Score, Int32 Label)[expected.Length];
        for (var i = 0; i < expected.Length; i++) rows[i] = (scores[i], expected[i]);
        Array.Sort(rows, (x, y) => x.Score.CompareTo(y.Score));

        // 保序回归（PAVA）：相邻块均值违反单调时合并，块的右端点作为分段节点
        var sums = new List<Double>();
        var counts = new List<Int32>();
        var ends = new List<Double>();
        for (var i = 0; i < rows.Length; i++)
        {
            sums.Add(rows[i].Label);
            counts.Add(1);
            ends.Add(rows[i].Score);

            while (sums.Count > 1 && sums[sums.Count - 2] / counts[sums.Count - 2] > sums[sums.Count - 1] / counts[sums.Count - 1])
            {
                var last = sums.Count - 1;
                sums[last - 1] += sums[last];
                counts[last - 1] += counts[last];
                ends[last - 1] = ends[last];
                sums.RemoveAt(last);
                counts.RemoveAt(last);
                ends.RemoveAt(last);
            }
        }

        var ys = new Double[sums.Count];
        for (var i = 0; i < ys.Length; i++) ys[i] = sums[i] / counts[i];

        return new MlCalibrationModel
        {
            Method = MlCalibrationMethod.Isotonic,
            X = ends.ToArray(),
            Y = ys,
        };
    }
}
