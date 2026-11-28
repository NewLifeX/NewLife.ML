using System.Text;

namespace NewLife.ML.Algorithms;

/// <summary>KMeans 聚类模型</summary>
/// <remarks>模型保存簇中心，预测时把样本分配到最近的中心</remarks>
public class KMeansModel : MlModel
{
    private static readonly Byte[] _magic = [0x4E, 0x4C, 0x4B, 0x4D];
    private const Int32 _formatVersion = 1;

    /// <summary>簇中心，每行一个中心，维度与特征数一致</summary>
    public Double[][] Centers { get; internal set; } = [];

    /// <summary>把一行样本分配到最近的中心</summary>
    /// <param name="values">特征值</param>
    /// <returns>簇编号，从 0 开始</returns>
    internal Int32 Assign(Double[] values)
    {
        var best = 0;
        var bestDistance = Double.MaxValue;
        for (var i = 0; i < Centers.Length; i++)
        {
            var distance = 0D;
            var center = Centers[i];
            for (var j = 0; j < values.Length; j++)
            {
                var diff = values[j] - center[j];
                distance += diff * diff;
            }
            if (distance < bestDistance)
            {
                bestDistance = distance;
                best = i;
            }
        }

        return best;
    }

    /// <summary>把模型写入数据流</summary>
    /// <param name="stream">可写数据流</param>
    public override void Save(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));
        var info = Info ?? throw new InvalidOperationException("模型缺少元信息，无法保存");

        var writer = new BinaryWriter(stream, Encoding.UTF8, true);
        ModelFile.WriteHeader(writer, _magic, _formatVersion, info);
        writer.Write(Centers.Length);
        for (var i = 0; i < Centers.Length; i++)
        {
            writer.Write(Centers[i].Length);
            for (var j = 0; j < Centers[i].Length; j++) writer.Write(Centers[i][j]);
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
        if (count <= 0) throw new InvalidDataException("簇中心数量无效");

        var centers = new Double[count][];
        for (var i = 0; i < count; i++)
        {
            var dimension = reader.ReadInt32();
            if (dimension <= 0) throw new InvalidDataException("簇中心维度无效");

            var center = new Double[dimension];
            for (var j = 0; j < dimension; j++) center[j] = reader.ReadDouble();
            centers[i] = center;
        }
        Centers = centers;
    }
}
