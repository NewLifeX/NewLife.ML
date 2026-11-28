namespace NewLife.ML.Algorithms;

/// <summary>DBSCAN 预测器</summary>
public class DbscanPredictor : IMlPredictor
{
    private readonly DbscanModel _model;

    /// <summary>使用模型实例化预测器</summary>
    /// <param name="model">已训练或已加载的模型</param>
    public DbscanPredictor(DbscanModel model) => _model = model ?? throw new ArgumentNullException(nameof(model));

    /// <summary>预测单条样本，取样本容器第一行</summary>
    /// <param name="frame">含一行样本的特征容器</param>
    /// <returns>预测结果，噪声点为 -1</returns>
    public MlPrediction Predict(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (frame.RowCount == 0) throw new ArgumentException("样本不能为空", nameof(frame));

        return PredictBatch(frame)[0];
    }

    /// <summary>批量预测，逐行输出结果，顺序与输入一致</summary>
    /// <param name="frame">特征容器</param>
    /// <returns>预测结果列表，<see cref="MlPrediction.ClusterId"/> 为簇编号，-1 表示噪声</returns>
    public IList<MlPrediction> PredictBatch(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        var names = _model.Info?.FeatureNames ?? throw new InvalidOperationException("模型缺少元信息");
        frame = MlFeatureReplay.Apply(_model.Info, frame);
        foreach (var name in names)
        {
            if (!frame.TryGetColumn(name, out _)) throw new ArgumentException($"样本缺少特征列[{name}]", nameof(frame));
        }

        var columns = new Double[names.Length][];
        for (var i = 0; i < names.Length; i++) columns[i] = frame.GetColumn(names[i]);

        var list = new List<MlPrediction>(frame.RowCount);
        for (var row = 0; row < frame.RowCount; row++)
        {
            var values = new Double[names.Length];
            for (var i = 0; i < values.Length; i++) values[i] = columns[i][row];

            list.Add(new MlPrediction { ClusterId = _model.Assign(values), Label = 0 });
        }

        return list;
    }
}
