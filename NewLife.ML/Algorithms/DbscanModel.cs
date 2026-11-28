using System.Text;

namespace NewLife.ML.Algorithms;

/// <summary>DBSCAN 聚类模型</summary>
/// <remarks>
/// DBSCAN 本身不产生"可泛化的中心"，这里保存已归簇的样本与半径：
/// 新样本落在某个已归簇样本的半径内即继承其簇，否则判为噪声（-1）。
/// </remarks>
public class DbscanModel : MlModel
{
    private static readonly Byte[] _magic = [0x4E, 0x4C, 0x44, 0x42];
    private const Int32 _formatVersion = 1;

    /// <summary>已归簇的样本点</summary>
    public Double[][] Points { get; internal set; } = [];

    /// <summary>已归簇样本对应的簇编号</summary>
    public Int32[] Labels { get; internal set; } = [];

    /// <summary>邻域半径</summary>
    public Double Epsilon { get; internal set; }

    /// <summary>把一行样本分配到最近的已归簇样本</summary>
    /// <param name="values">特征值</param>
    /// <returns>簇编号，落在所有邻域之外时为 -1</returns>
    internal Int32 Assign(Double[] values)
    {
        var best = -1;
        var bestDistance = Epsilon * Epsilon;
        for (var i = 0; i < Points.Length; i++)
        {
            var distance = 0D;
            var point = Points[i];
            for (var j = 0; j < values.Length; j++)
            {
                var diff = values[j] - point[j];
                distance += diff * diff;
            }
            if (distance <= bestDistance)
            {
                bestDistance = distance;
                best = Labels[i];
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
        writer.Write(Epsilon);
        writer.Write(Points.Length);
        for (var i = 0; i < Points.Length; i++)
        {
            writer.Write(Points[i].Length);
            for (var j = 0; j < Points[i].Length; j++) writer.Write(Points[i][j]);
            writer.Write(Labels[i]);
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
        Epsilon = reader.ReadDouble();

        var count = reader.ReadInt32();
        if (count < 0) throw new InvalidDataException("已归簇样本数量无效");

        var points = new Double[count][];
        var labels = new Int32[count];
        for (var i = 0; i < count; i++)
        {
            var dimension = reader.ReadInt32();
            if (dimension <= 0) throw new InvalidDataException("样本维度无效");

            var point = new Double[dimension];
            for (var j = 0; j < dimension; j++) point[j] = reader.ReadDouble();
            points[i] = point;
            labels[i] = reader.ReadInt32();
        }
        Points = points;
        Labels = labels;
    }
}
