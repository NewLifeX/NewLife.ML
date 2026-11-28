namespace NewLife.ML.Algorithms;

/// <summary>滞后特征构造</summary>
/// <remarks>
/// 把单指标时序转成监督学习表格：前 N 期作为特征，未来第 H 期作为标签，
/// 再交给 LightGBM、线性回归等表格模型训练，实现"多因素 + 时序"预测。
/// </remarks>
/// <example>
/// <code>
/// var supervised = LagFeatureBuilder.CreateSupervised(frame, "Sales", lags: 7, horizon: 1);
/// new LightGbmTrainer().Train(supervised, "Sales", new MlTrainerOptions { Task = MlTask.Regression });
/// </code>
/// </example>
public static class LagFeatureBuilder
{
    /// <summary>构造滞后特征表</summary>
    /// <param name="frame">原始样本，至少包含目标列</param>
    /// <param name="targetColumn">目标列名</param>
    /// <param name="lags">滞后阶数，至少 1</param>
    /// <param name="horizon">预测步长，至少 1，表示用 t 时刻特征预测 t+horizon-1 的目标</param>
    /// <returns>监督学习表格，含 lag_1…lag_N 与目标列</returns>
    public static MlFrame CreateSupervised(MlFrame frame, String targetColumn, Int32 lags, Int32 horizon = 1)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (targetColumn == null) throw new ArgumentNullException(nameof(targetColumn));
        if (lags < 1) throw new ArgumentOutOfRangeException(nameof(lags), "滞后阶数至少为 1");
        if (horizon < 1) throw new ArgumentOutOfRangeException(nameof(horizon), "预测步长至少为 1");
        if (!frame.TryGetColumn(targetColumn, out var target)) throw new KeyNotFoundException($"不存在目标列[{targetColumn}]");

        var rows = frame.RowCount - lags - horizon + 1;
        if (rows < 2) throw new ArgumentException($"样本数 {frame.RowCount} 太少，至少需要 {lags + horizon + 1} 行", nameof(frame));

        var result = new MlFrame();
        foreach (var name in frame.ColumnNames)
        {
            if (name == targetColumn) continue;

            var source = frame.GetColumn(name);
            var values = new Double[rows];
            for (var r = 0; r < rows; r++) values[r] = source[lags + r];
            result.AddColumn(name, values);
        }

        for (var lag = 1; lag <= lags; lag++)
        {
            var values = new Double[rows];
            for (var r = 0; r < rows; r++) values[r] = target[lags + r - lag];
            result.AddColumn($"lag_{lag}", values);
        }

        var label = new Double[rows];
        for (var r = 0; r < rows; r++) label[r] = target[lags + r + horizon - 1];
        result.AddColumn(targetColumn, label);

        return result;
    }
}
