using System.Collections.Generic;

namespace NewLife.ML.LightGbm;

/// <summary>LightGBM 预测器</summary>
/// <remarks>预测器只依赖已训练或已加载的 <see cref="LightGbmModel"/>，特征按模型元信息中的顺序读取</remarks>
/// <example>
/// <code>
/// var predictor = new LightGbmPredictor(model);
/// var prediction = predictor.Predict(frame);
/// Console.WriteLine(prediction.Label);
/// </code>
/// </example>
public class LightGbmPredictor : IMlPredictor
{
    private readonly LightGbmModel _model;
    private readonly MlCalibrationModel _calibration;

    /// <summary>使用模型实例化预测器</summary>
    /// <param name="model">已训练或已加载的模型</param>
    public LightGbmPredictor(LightGbmModel model)
    {
        if (model == null) throw new ArgumentNullException(nameof(model));
        if (!model.IsLoaded) throw new InvalidOperationException("模型尚未训练或加载");

        _model = model;
        _calibration = MlCalibrationModel.FromJson(model.Info?.Calibration);
    }

    /// <summary>预测单条样本，取样本容器第一行</summary>
    /// <param name="frame">含一行样本的特征容器</param>
    /// <returns>预测结果</returns>
    public MlPrediction Predict(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (frame.RowCount == 0) throw new ArgumentException("样本不能为空", nameof(frame));

        return PredictRows(frame, [0])[0];
    }

    /// <summary>批量预测，逐行输出结果，顺序与输入一致</summary>
    /// <param name="frame">特征容器</param>
    /// <returns>预测结果列表</returns>
    public IList<MlPrediction> PredictBatch(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));

        return PredictRows(frame, null);
    }

    private IList<MlPrediction> PredictRows(MlFrame frame, IList<Int32> rows)
    {
        var info = _model.Info ?? throw new InvalidOperationException("模型缺少元信息");
        frame = MlFeatureReplay.Apply(info, frame);
        var names = info.FeatureNames;
        if (names == null || names.Length == 0) throw new InvalidOperationException("模型缺少特征列信息");
        foreach (var name in names)
        {
            if (!frame.TryGetColumn(name, out _)) throw new ArgumentException($"样本缺少特征列[{name}]", nameof(frame));
        }

        var view = FrameDataView.Create(frame, names, null, info.Task, GetClassCount(info), rows);
        var scored = _model.Transform(view);

        return info.Task switch
        {
            MlTask.BinaryClassification => ReadBinary(scored, info, _calibration),
            MlTask.MulticlassClassification => ReadMulticlass(scored),
            _ => ReadRegression(scored, info),
        };
    }

    private static IList<MlPrediction> ReadBinary(Microsoft.ML.IDataView scored, MlModelInfo info, MlCalibrationModel calibration)
    {
        var scores = DataViewHelper.ReadColumn<Single>(scored, "Score");
        var list = new List<MlPrediction>(scores.Length);
        var threshold = info.DecisionThreshold ?? 0.5;
        for (var i = 0; i < scores.Length; i++)
        {
            var score = (Double)scores[i];
            if (score < 0 || score > 1) score = 1 / (1 + Math.Exp(-score));
            if (calibration != null) score = calibration.Apply(score);

            list.Add(new MlPrediction
            {
                Scores = [1 - score, score],
                Label = score >= threshold ? 1 : 0,
                Value = score,
            });
        }

        return list;
    }

    private static IList<MlPrediction> ReadMulticlass(Microsoft.ML.IDataView scored)
    {
        var scores = DataViewHelper.ReadVector(scored, "Score");
        var keys = DataViewHelper.ReadColumn<UInt32>(scored, "PredictedLabel");
        var list = new List<MlPrediction>(scores.Length);
        for (var i = 0; i < scores.Length; i++)
        {
            var row = new Double[scores[i].Length];
            for (var k = 0; k < row.Length; k++) row[k] = scores[i][k];

            // Key 从 1 开始，类别序号从 0 开始
            list.Add(new MlPrediction
            {
                Scores = row,
                Label = (Int32)keys[i] - 1,
                Value = 0,
            });
        }

        return list;
    }

    private static IList<MlPrediction> ReadRegression(Microsoft.ML.IDataView scored, MlModelInfo info)
    {
        var scores = DataViewHelper.ReadColumn<Single>(scored, "Score");
        var list = new List<MlPrediction>(scores.Length);
        for (var i = 0; i < scores.Length; i++)
        {
            var prediction = new MlPrediction { Scores = [], Label = 0, Value = scores[i] };
            MlIntervalCalibration.Apply(info, prediction);
            list.Add(prediction);
        }

        return list;
    }

    /// <summary>取类别数，多分类以外固定为 2</summary>
    private static Int32 GetClassCount(MlModelInfo info)
    {
        if (info.Task != MlTask.MulticlassClassification) return 2;
        if (info.LabelNames is { Length: > 0 }) return info.LabelNames.Length;

        return 2;
    }
}
