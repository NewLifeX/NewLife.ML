namespace NewLife.ML;

/// <summary>模型文件目录管理</summary>
/// <remarks>
/// Cube 的模型列表页与 AntJob 的定时重训都按目录管理模型文件：
/// 统一命名、列出文件、按名称与版本保存。加载由各适配包负责。
/// </remarks>
/// <example>
/// <code>
/// var path = MlModelStore.Save(trainer.Model, "models", "churn", "v1");
/// foreach (var file in MlModelStore.ListModels("models")) Console.WriteLine(file);
/// </code>
/// </example>
public static class MlModelStore
{
    /// <summary>列出目录下的模型文件，按名称排序</summary>
    /// <param name="directory">模型目录</param>
    /// <returns>模型文件完整路径</returns>
    public static IList<String> ListModels(String directory)
    {
        if (directory == null) throw new ArgumentNullException(nameof(directory));
        if (!System.IO.Directory.Exists(directory)) return [];

        var files = new List<String>();
        foreach (var file in System.IO.Directory.GetFiles(directory, "*.model")) files.Add(file);
        files.Sort(StringComparer.Ordinal);

        return files;
    }

    /// <summary>按名称与版本生成模型文件路径</summary>
    /// <param name="directory">模型目录</param>
    /// <param name="name">模型名称</param>
    /// <param name="version">模型版本，可为空</param>
    /// <returns>模型文件路径</returns>
    public static String BuildPath(String directory, String name, String version = null)
    {
        if (directory == null) throw new ArgumentNullException(nameof(directory));
        if (name.IsNullOrWhiteSpace()) throw new ArgumentException("模型名称不能为空", nameof(name));

        var file = Sanitize(name);
        if (!version.IsNullOrWhiteSpace()) file += "-" + Sanitize(version);

        return System.IO.Path.Combine(directory, file + ".model");
    }

    /// <summary>保存模型到目录，返回文件路径</summary>
    /// <param name="model">模型</param>
    /// <param name="directory">模型目录，不存在时自动创建</param>
    /// <param name="name">模型名称，为空时取元信息名称</param>
    /// <param name="version">模型版本，为空时取元信息版本</param>
    /// <returns>模型文件路径</returns>
    public static String Save(MlModel model, String directory, String name = null, String version = null)
    {
        if (model == null) throw new ArgumentNullException(nameof(model));
        if (directory == null) throw new ArgumentNullException(nameof(directory));

        var info = model.Info;
        var actualName = !name.IsNullOrWhiteSpace() ? name : info?.Name;
        if (actualName.IsNullOrWhiteSpace()) throw new ArgumentException("模型名称不能为空", nameof(name));

        var actualVersion = !version.IsNullOrWhiteSpace() ? version : info?.Version;
        System.IO.Directory.CreateDirectory(directory);

        var path = BuildPath(directory, actualName, actualVersion);
        model.Save(path);

        return path;
    }

    private static String Sanitize(String value)
    {
        var invalid = System.IO.Path.GetInvalidFileNameChars();
        var builder = new System.Text.StringBuilder(value.Length);
        foreach (var ch in value)
        {
            builder.Append(Array.IndexOf(invalid, ch) >= 0 ? '_' : ch);
        }

        return builder.ToString();
    }
}

/// <summary>批量评分</summary>
/// <remarks>大表分批预测，避免一次性构造过大的特征矩阵；进度回调供 AntJob 记录日志。</remarks>
/// <example>
/// <code>
/// var predictions = MlBatchScorer.Score(predictor, frame, 1000, (done, total) => Console.WriteLine($"{done}/{total}"));
/// </code>
/// </example>
public static class MlBatchScorer
{
    /// <summary>分批预测</summary>
    /// <param name="predictor">预测器</param>
    /// <param name="frame">特征容器</param>
    /// <param name="batchSize">每批行数，至少 1</param>
    /// <param name="progress">进度回调，参数为已完成行数与总行数</param>
    /// <returns>预测结果，顺序与输入一致</returns>
    public static IList<MlPrediction> Score(IMlPredictor predictor, MlFrame frame, Int32 batchSize = 1000, Action<Int32, Int32> progress = null)
    {
        if (predictor == null) throw new ArgumentNullException(nameof(predictor));
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (batchSize < 1) throw new ArgumentOutOfRangeException(nameof(batchSize), "批大小至少为 1");

        var total = frame.RowCount;
        var result = new List<MlPrediction>(total);
        for (var start = 0; start < total; start += batchSize)
        {
            var count = Math.Min(batchSize, total - start);
            var rows = new Int32[count];
            for (var i = 0; i < count; i++) rows[i] = start + i;

            var predictions = predictor.PredictBatch(frame.Subset(rows));
            result.AddRange(predictions);
            progress?.Invoke(result.Count, total);
        }

        return result;
    }
}
