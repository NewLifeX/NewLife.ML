namespace NewLife.ML.Onnx;

/// <summary>ONNX 推理预测器</summary>
/// <remarks>
/// 支持二分类（单输出按 logit 处理并做 sigmoid，双输出按 softmax）、多分类（softmax）与回归（直接取输出值）。
/// 输出必须是 float32；图像、语音等模型请先在调用方完成预处理，再以特征列传入。
/// </remarks>
public class OnnxPredictor : IMlPredictor
{
    private readonly OnnxModel _model;

    /// <summary>使用模型实例化预测器</summary>
    /// <param name="model">已加载的 ONNX 模型</param>
    public OnnxPredictor(OnnxModel model) => _model = model ?? throw new ArgumentNullException(nameof(model));

    /// <summary>预测单条样本，取样本容器第一行</summary>
    /// <param name="frame">含一行样本的特征容器</param>
    /// <returns>预测结果</returns>
    public MlPrediction Predict(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (frame.RowCount == 0) throw new ArgumentException("样本不能为空", nameof(frame));

        return PredictBatch(frame)[0];
    }

    /// <summary>批量预测，逐行输出结果，顺序与输入一致</summary>
    /// <param name="frame">特征容器</param>
    /// <returns>预测结果列表</returns>
    public IList<MlPrediction> PredictBatch(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        var info = _model.Info ?? throw new InvalidOperationException("模型缺少元信息");
        frame = MlFeatureReplay.Apply(info, frame);
        var names = info.FeatureNames;
        foreach (var name in names)
        {
            if (!frame.TryGetColumn(name, out _)) throw new ArgumentException($"样本缺少特征列[{name}]", nameof(frame));
        }

        var rows = new List<Single[]>(frame.RowCount);
        for (var i = 0; i < frame.RowCount; i++)
        {
            var values = new Single[names.Length];
            for (var j = 0; j < values.Length; j++) values[j] = (Single)frame.GetColumn(names[j])[i];
            rows.Add(values);
        }

        var flat = _model.Run(rows);
        if (frame.RowCount == 0) return [];
        if (flat.Length % frame.RowCount != 0) throw new InvalidDataException($"ONNX 输出长度 {flat.Length} 无法按 {frame.RowCount} 行均分");

        var width = flat.Length / frame.RowCount;
        var list = new List<MlPrediction>(frame.RowCount);
        for (var row = 0; row < frame.RowCount; row++)
        {
            var offset = row * width;
            if (info.Task == MlTask.Regression)
            {
                list.Add(new MlPrediction { Value = flat[offset], Label = 0 });
            }
            else if (info.Task == MlTask.BinaryClassification)
            {
                var scores = width == 1
                    ? [1 - Sigmoid(flat[offset]), Sigmoid(flat[offset])]
                    : Softmax(flat, offset, width);
                list.Add(new MlPrediction
                {
                    Scores = scores,
                    Label = scores[1] >= 0.5 ? 1 : 0,
                    Value = scores[1],
                });
            }
            else if (info.Task == MlTask.MulticlassClassification)
            {
                var scores = Softmax(flat, offset, width);
                var best = 0;
                for (var i = 1; i < scores.Length; i++)
                {
                    if (scores[i] > scores[best]) best = i;
                }
                list.Add(new MlPrediction { Scores = scores, Label = best });
            }
            else
            {
                throw new NotSupportedException($"ONNX 适配暂不支持任务 {info.Task}");
            }
        }

        return list;
    }

    private static Double Sigmoid(Single value)
    {
        var z = (Double)value;
        if (z >= 0)
        {
            var e = Math.Exp(-z);
            return 1 / (1 + e);
        }

        var exp = Math.Exp(z);

        return exp / (1 + exp);
    }

    private static Double[] Softmax(Single[] values, Int32 offset, Int32 width)
    {
        var max = Double.MinValue;
        for (var i = 0; i < width; i++)
        {
            var value = values[offset + i];
            if (value > max) max = value;
        }

        var result = new Double[width];
        var sum = 0D;
        for (var i = 0; i < width; i++)
        {
            result[i] = Math.Exp(values[offset + i] - max);
            sum += result[i];
        }
        for (var i = 0; i < width; i++) result[i] /= sum;

        return result;
    }
}
