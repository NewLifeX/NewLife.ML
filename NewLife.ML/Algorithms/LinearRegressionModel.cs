using System.Text;
using NewLife.Serialization;

namespace NewLife.ML.Algorithms;

/// <summary>线性回归模型容器</summary>
/// <remarks>
/// 模型文件采用「元信息 JSON + 系数数组」的容器：前 4 字节为魔数 NLLR，
/// 随后是格式版本、元信息长度、UTF-8 元信息、特征数与系数、截距。
/// </remarks>
public class LinearRegressionModel : MlModel
{
    private static readonly Byte[] _magic = [0x4E, 0x4C, 0x4C, 0x52];
    private const Int32 _formatVersion = 1;

    /// <summary>特征系数，顺序与 <see cref="MlModelInfo.FeatureNames"/> 一致</summary>
    public Double[] Coefficients { get; internal set; } = [];

    /// <summary>截距</summary>
    public Double Intercept { get; internal set; }

    /// <summary>用一行特征计算预测值</summary>
    /// <param name="values">特征值，顺序与模型一致</param>
    /// <returns>预测值</returns>
    internal Double Predict(Double[] values)
    {
        var sum = Intercept;
        for (var i = 0; i < Coefficients.Length; i++) sum += Coefficients[i] * values[i];

        return sum;
    }

    /// <summary>把模型写入数据流</summary>
    /// <param name="stream">可写数据流</param>
    public override void Save(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));
        var info = Info ?? throw new InvalidOperationException("模型缺少元信息，无法保存");

        var json = Encoding.UTF8.GetBytes(info.ToJson());
        var writer = new BinaryWriter(stream, Encoding.UTF8, true);
        writer.Write(_magic);
        writer.Write(_formatVersion);
        writer.Write(json.Length);
        writer.Write(json);
        writer.Write(Coefficients.Length);
        for (var i = 0; i < Coefficients.Length; i++) writer.Write(Coefficients[i]);
        writer.Write(Intercept);
        writer.Flush();
    }

    /// <summary>从数据流读取模型，覆盖当前实例内容</summary>
    /// <param name="stream">可读数据流</param>
    public override void Load(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));

        var reader = new BinaryReader(stream, Encoding.UTF8, true);
        var magic = reader.ReadBytes(_magic.Length);
        if (magic.Length != _magic.Length || magic[0] != _magic[0] || magic[1] != _magic[1] || magic[2] != _magic[2] || magic[3] != _magic[3])
            throw new InvalidDataException("不是有效的 NewLife.ML 线性回归模型数据");

        var version = reader.ReadInt32();
        if (version != _formatVersion) throw new InvalidDataException($"不支持的模型格式版本 {version}，当前支持 {_formatVersion}");

        var length = reader.ReadInt32();
        if (length <= 0) throw new InvalidDataException("模型元信息长度无效");

        var json = Encoding.UTF8.GetString(reader.ReadBytes(length));
        Info = json.ToJsonEntity<MlModelInfo>() ?? throw new InvalidDataException("模型元信息损坏");

        var count = reader.ReadInt32();
        if (count < 0) throw new InvalidDataException("模型系数长度无效");

        var coefficients = new Double[count];
        for (var i = 0; i < count; i++) coefficients[i] = reader.ReadDouble();
        Coefficients = coefficients;
        Intercept = reader.ReadDouble();
    }
}
