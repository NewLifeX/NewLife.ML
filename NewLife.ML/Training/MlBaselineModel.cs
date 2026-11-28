using System.Text;
using NewLife.ML.Algorithms;

namespace NewLife.ML;

/// <summary>基线模型容器</summary>
/// <remarks>保存基线取值或类别先验概率，格式与其它模型一致：魔数 + 版本 + 元信息 + 载荷。</remarks>
public class MlBaselineModel : MlModel
{
    private static readonly Byte[] _magic = [0x4E, 0x4C, 0x42, 0x4C];
    private const Int32 _formatVersion = 1;

    /// <summary>任务类型</summary>
    public MlTask Task { get; set; }

    /// <summary>回归基线取值</summary>
    public Double Value { get; set; }

    /// <summary>分类基线类别序号</summary>
    public Int32 Label { get; set; }

    /// <summary>类别先验概率，二分类为两个元素，多分类按类别序号排列</summary>
    public Double[] ClassProbabilities { get; set; } = [];

    /// <summary>把模型写入数据流</summary>
    /// <param name="stream">可写数据流</param>
    public override void Save(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));

        using var writer = new BinaryWriter(stream, Encoding.UTF8, true);
        ModelFile.WriteHeader(writer, _magic, _formatVersion, Info ?? new MlModelInfo());
        writer.Write((Int32)Task);
        writer.Write(Value);
        writer.Write(Label);
        writer.Write(ClassProbabilities?.Length ?? 0);
        if (ClassProbabilities != null)
        {
            foreach (var value in ClassProbabilities) writer.Write(value);
        }
        writer.Flush();
    }

    /// <summary>从数据流读取模型，覆盖当前实例内容</summary>
    /// <param name="stream">可读数据流</param>
    public override void Load(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));

        using var reader = new BinaryReader(stream, Encoding.UTF8, true);
        Info = ModelFile.ReadHeader(reader, _magic, _formatVersion);
        Task = (MlTask)reader.ReadInt32();
        Value = reader.ReadDouble();
        Label = reader.ReadInt32();
        var count = reader.ReadInt32();
        if (count < 0) throw new InvalidDataException("基线模型类别概率长度无效");

        var probabilities = new Double[count];
        for (var i = 0; i < count; i++) probabilities[i] = reader.ReadDouble();
        ClassProbabilities = probabilities;
    }
}
