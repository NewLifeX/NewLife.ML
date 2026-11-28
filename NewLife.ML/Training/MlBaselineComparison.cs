namespace NewLife.ML;

/// <summary>基线模型对比</summary>
/// <remarks>
/// 训练结束后把"全猜多数类"或"全填均值"作为基线，与真实模型使用同一验证集比较。
/// 结果写入 <see cref="MlModelInfo.Metrics"/>，键名以 Baseline_ 开头，并给出相对提升 LiftOverBaseline。
/// </remarks>
/// <example>
/// <code>
/// MlBaselineComparison.Attach(info, frame, "Churn", trainRows, validationRows, MlTask.BinaryClassification);
/// Console.WriteLine($"相对基线提升 {info.Metrics["LiftOverBaseline"]:P1}");
/// </code>
/// </example>
public static class MlBaselineComparison
{
    /// <summary>把基线指标写入模型元信息</summary>
    /// <param name="info">模型元信息</param>
    /// <param name="frame">样本容器</param>
    /// <param name="labelColumn">标签列名</param>
    /// <param name="trainRows">训练集行号，用于估计基线取值</param>
    /// <param name="validationRows">验证集行号，用于计算基线指标</param>
    /// <param name="task">任务类型</param>
    public static void Attach(MlModelInfo info, MlFrame frame, String labelColumn, Int32[] trainRows, Int32[] validationRows, MlTask task)
    {
        if (info == null || frame == null || labelColumn.IsNullOrEmpty()) return;
        if (trainRows == null || validationRows == null || trainRows.Length == 0 || validationRows.Length == 0) return;
        if (info.Metrics.ContainsKey("Baseline_Accuracy") || info.Metrics.ContainsKey("Baseline_RMSE")) return;
        if (!frame.TryGetColumn(labelColumn, out var labels)) return;

        if (task == MlTask.BinaryClassification || task == MlTask.MulticlassClassification)
        {
            var classCount = 0;
            for (var i = 0; i < trainRows.Length; i++)
            {
                var value = (Int32)labels[trainRows[i]];
                if (value + 1 > classCount) classCount = value + 1;
            }
            if (classCount <= 0) return;

            var counts = new Int32[classCount];
            for (var i = 0; i < trainRows.Length; i++) counts[(Int32)labels[trainRows[i]]]++;

            var majority = 0;
            for (var c = 1; c < classCount; c++)
            {
                if (counts[c] > counts[majority]) majority = c;
            }

            var correct = 0;
            for (var i = 0; i < validationRows.Length; i++)
            {
                if ((Int32)labels[validationRows[i]] == majority) correct++;
            }

            var baseline = (Double)correct / validationRows.Length;
            info.Metrics["Baseline_Accuracy"] = baseline;

            if (info.Metrics.TryGetValue("Accuracy", out var accuracy))
                info.Metrics["LiftOverBaseline"] = baseline > 1e-12 ? (accuracy - baseline) / baseline : 0;

            return;
        }

        if (task == MlTask.Regression)
        {
            var sum = 0D;
            for (var i = 0; i < trainRows.Length; i++) sum += labels[trainRows[i]];
            var mean = sum / trainRows.Length;

            var mae = 0D;
            var mse = 0D;
            for (var i = 0; i < validationRows.Length; i++)
            {
                var diff = labels[validationRows[i]] - mean;
                mae += Math.Abs(diff);
                mse += diff * diff;
            }
            mae /= validationRows.Length;
            mse /= validationRows.Length;

            info.Metrics["Baseline_MAE"] = mae;
            info.Metrics["Baseline_RMSE"] = Math.Sqrt(mse);

            if (info.Metrics.TryGetValue("RMSE", out var rmse) && rmse > 1e-12)
                info.Metrics["LiftOverBaseline"] = (Math.Sqrt(mse) - rmse) / Math.Sqrt(mse);
        }
    }
}
