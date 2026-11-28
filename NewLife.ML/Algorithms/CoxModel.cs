using System.Text;

namespace NewLife.ML.Algorithms;

/// <summary>Cox 比例风险模型</summary>
/// <remarks>
/// 模型保存标准化参数、回归系数与基线累积风险：
/// 风险分 = exp(β·z)，生存曲线 S(t) = exp(-H0(t) · 风险分)。
/// 适合"设备什么时候坏、客户什么时候流失"这类带删失样本的寿命问题。
/// </remarks>
public class CoxModel : MlModel
{
    private static readonly Byte[] _magic = [0x4E, 0x4C, 0x43, 0x58];
    private const Int32 _formatVersion = 1;

    /// <summary>特征系数，顺序与 <see cref="MlModelInfo.FeatureNames"/> 一致</summary>
    public Double[] Coefficients { get; internal set; } = [];

    /// <summary>训练时每个特征的均值</summary>
    public Double[] Means { get; internal set; } = [];

    /// <summary>训练时每个特征的标准差</summary>
    public Double[] Deviations { get; internal set; } = [];

    /// <summary>基线累积风险对应的时间点，升序</summary>
    public Double[] BaselineTimes { get; internal set; } = [];

    /// <summary>基线累积风险 H0(t)，与时间点一一对应</summary>
    public Double[] BaselineHazards { get; internal set; } = [];

    /// <summary>计算风险分</summary>
    /// <param name="values">特征值</param>
    /// <returns>风险分，越大越早发生</returns>
    internal Double RiskScore(Double[] values)
    {
        var z = 0D;
        for (var i = 0; i < Coefficients.Length; i++) z += Coefficients[i] * (values[i] - Means[i]) / Deviations[i];

        return Math.Exp(z);
    }

    /// <summary>计算生存曲线</summary>
    /// <param name="values">特征值</param>
    /// <returns>生存曲线，首个点为 (0, 1)</returns>
    internal SurvivalCurve Survival(Double[] values)
    {
        var risk = RiskScore(values);
        var times = new Double[BaselineTimes.Length + 1];
        var probabilities = new Double[BaselineTimes.Length + 1];
        times[0] = 0;
        probabilities[0] = 1;
        for (var i = 0; i < BaselineTimes.Length; i++)
        {
            times[i + 1] = BaselineTimes[i];
            probabilities[i + 1] = Math.Exp(-BaselineHazards[i] * risk);
        }

        return new SurvivalCurve { Times = times, Probabilities = probabilities };
    }

    /// <summary>把模型写入数据流</summary>
    /// <param name="stream">可写数据流</param>
    public override void Save(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));
        var info = Info ?? throw new InvalidOperationException("模型缺少元信息，无法保存");

        var writer = new BinaryWriter(stream, Encoding.UTF8, true);
        ModelFile.WriteHeader(writer, _magic, _formatVersion, info);
        writer.Write(Coefficients.Length);
        for (var i = 0; i < Coefficients.Length; i++) writer.Write(Coefficients[i]);
        for (var i = 0; i < Means.Length; i++) writer.Write(Means[i]);
        for (var i = 0; i < Deviations.Length; i++) writer.Write(Deviations[i]);
        writer.Write(BaselineTimes.Length);
        for (var i = 0; i < BaselineTimes.Length; i++)
        {
            writer.Write(BaselineTimes[i]);
            writer.Write(BaselineHazards[i]);
        }
        writer.Flush();
    }

    /// <summary>从数据流读取模型，覆盖当前实例内容</summary>
    /// <param name="stream">可读数据流</param>
    public override void Load(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));

        var reader = new BinaryReader(stream, Encoding.UTF8, true);
        Info = ModelFile.ReadHeader(reader, _magic, _formatVersion);

        var count = reader.ReadInt32();
        if (count < 0) throw new InvalidDataException("系数长度无效");

        var coefficients = new Double[count];
        var means = new Double[count];
        var deviations = new Double[count];
        for (var i = 0; i < count; i++) coefficients[i] = reader.ReadDouble();
        for (var i = 0; i < count; i++) means[i] = reader.ReadDouble();
        for (var i = 0; i < count; i++) deviations[i] = reader.ReadDouble();
        Coefficients = coefficients;
        Means = means;
        Deviations = deviations;

        var baseline = reader.ReadInt32();
        if (baseline < 0) throw new InvalidDataException("基线风险长度无效");

        var times = new Double[baseline];
        var hazards = new Double[baseline];
        for (var i = 0; i < baseline; i++)
        {
            times[i] = reader.ReadDouble();
            hazards[i] = reader.ReadDouble();
        }
        BaselineTimes = times;
        BaselineHazards = hazards;
    }
}
