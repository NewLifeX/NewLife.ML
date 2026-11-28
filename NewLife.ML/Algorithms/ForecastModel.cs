using System.Text;

namespace NewLife.ML.Algorithms;

/// <summary>时序预测模型</summary>
/// <remarks>
/// 模型保存算法参数、残差标准差与最近一段历史序列；预测时可用新传入了目标列的历史覆盖模型内置历史。
/// </remarks>
public class ForecastModel : MlModel
{
    private static readonly Byte[] _magic = [0x4E, 0x4C, 0x46, 0x43];
    private const Int32 _formatVersion = 1;

    /// <summary>预测算法</summary>
    public ForecastAlgorithm Algorithm { get; internal set; }

    /// <summary>预测步数</summary>
    public Int32 Horizon { get; internal set; }

    /// <summary>季节长度，0 表示无季节</summary>
    public Int32 SeasonLength { get; internal set; }

    /// <summary>自回归阶数</summary>
    public Int32 ArOrder { get; internal set; }

    /// <summary>差分阶数</summary>
    public Int32 DifferenceOrder { get; internal set; }

    /// <summary>残差标准差，用于近似预测区间</summary>
    public Double ResidualStd { get; internal set; }

    /// <summary>时间列名，可为空</summary>
    public String TimeColumn { get; internal set; }

    /// <summary>目标列名</summary>
    public String TargetColumn { get; internal set; }

    /// <summary>训练用的历史序列尾部</summary>
    public Double[] History { get; internal set; } = [];

    /// <summary>把模型写入数据流</summary>
    /// <param name="stream">可写数据流</param>
    public override void Save(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));
        var info = Info ?? throw new InvalidOperationException("模型缺少元信息，无法保存");

        var writer = new BinaryWriter(stream, Encoding.UTF8, true);
        ModelFile.WriteHeader(writer, _magic, _formatVersion, info);
        writer.Write((Int32)Algorithm);
        writer.Write(Horizon);
        writer.Write(SeasonLength);
        writer.Write(ArOrder);
        writer.Write(DifferenceOrder);
        writer.Write(ResidualStd);
        writer.Write(TimeColumn ?? "");
        writer.Write(TargetColumn ?? "");
        writer.Write(History.Length);
        for (var i = 0; i < History.Length; i++) writer.Write(History[i]);
        writer.Flush();
    }

    /// <summary>从数据流读取模型，覆盖当前实例内容</summary>
    /// <param name="stream">可读数据流</param>
    public override void Load(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));

        var reader = new BinaryReader(stream, Encoding.UTF8, true);
        Info = ModelFile.ReadHeader(reader, _magic, _formatVersion);
        Algorithm = (ForecastAlgorithm)reader.ReadInt32();
        Horizon = reader.ReadInt32();
        SeasonLength = reader.ReadInt32();
        ArOrder = reader.ReadInt32();
        DifferenceOrder = reader.ReadInt32();
        ResidualStd = reader.ReadDouble();
        TimeColumn = reader.ReadString();
        TargetColumn = reader.ReadString();

        var count = reader.ReadInt32();
        if (count < 0) throw new InvalidDataException("历史序列长度无效");

        var history = new Double[count];
        for (var i = 0; i < count; i++) history[i] = reader.ReadDouble();
        History = history;
    }
}
