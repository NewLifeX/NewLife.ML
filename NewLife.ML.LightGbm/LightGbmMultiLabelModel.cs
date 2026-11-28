using System.Text;
using NewLife.Serialization;

namespace NewLife.ML.LightGbm;

/// <summary>多标签 LightGBM 模型容器</summary>
/// <remarks>
/// 多标签由多个二分类模型组合（OvR）实现，模型文件在标准容器头之后按顺序存放每个标签的子模型：
/// 魔数 NLML、格式版本 2、元信息 JSON、模型数，以及每个子模型的长度与二进制。
/// </remarks>
public class LightGbmMultiLabelModel : MlModel
{
    private static readonly Byte[] _magic = [0x4E, 0x4C, 0x4D, 0x4C];
    private const Int32 _formatVersion = 2;

    /// <summary>各标签的二分类子模型，顺序与 <see cref="MlModelInfo.LabelNames"/> 一致</summary>
    public IList<LightGbmModel> Models { get; } = new List<LightGbmModel>();

    /// <summary>把模型写入数据流</summary>
    /// <param name="stream">可写数据流</param>
    public override void Save(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));
        if (Models.Count == 0) throw new InvalidOperationException("模型尚未训练或加载，无法保存");

        var info = Info ?? throw new InvalidOperationException("模型缺少元信息，无法保存");
        var json = Encoding.UTF8.GetBytes(info.ToJson());
        var writer = new BinaryWriter(stream, Encoding.UTF8, true);
        writer.Write(_magic);
        writer.Write(_formatVersion);
        writer.Write(json.Length);
        writer.Write(json);
        writer.Write(Models.Count);
        for (var i = 0; i < Models.Count; i++)
        {
            using var buffer = new MemoryStream();
            Models[i].Save(buffer);
            writer.Write((Int32)buffer.Length);
            writer.Write(buffer.ToArray());
        }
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
            throw new InvalidDataException("不是有效的 NewLife.ML 模型数据");

        var version = reader.ReadInt32();
        if (version != _formatVersion) throw new InvalidDataException($"不支持的多标签模型格式版本 {version}，当前支持 {_formatVersion}");

        var length = reader.ReadInt32();
        if (length <= 0) throw new InvalidDataException("模型元信息长度无效");

        var json = Encoding.UTF8.GetString(reader.ReadBytes(length));
        Info = json.ToJsonEntity<MlModelInfo>() ?? throw new InvalidDataException("模型元信息损坏");

        var count = reader.ReadInt32();
        if (count <= 0) throw new InvalidDataException("多标签模型数量无效");

        Models.Clear();
        for (var i = 0; i < count; i++)
        {
            var size = reader.ReadInt32();
            if (size <= 0) throw new InvalidDataException($"第 {i + 1} 个子模型长度无效");

            using var buffer = new MemoryStream(reader.ReadBytes(size));
            var model = new LightGbmModel();
            model.Load(buffer);
            Models.Add(model);
        }
    }

    /// <summary>释放全部子模型占用的资源</summary>
    public override void Dispose()
    {
        for (var i = 0; i < Models.Count; i++) Models[i].Dispose();
        Models.Clear();
        base.Dispose();
    }
}
