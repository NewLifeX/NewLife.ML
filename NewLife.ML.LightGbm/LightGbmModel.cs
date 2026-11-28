using System.Text;
using Microsoft.ML;
using NewLife.Serialization;

namespace NewLife.ML.LightGbm;

/// <summary>LightGBM 模型容器</summary>
/// <remarks>
/// 模型文件采用「元信息 JSON + ML.NET 模型」的自定义容器：
/// 前 4 字节为魔数 NLML，随后是格式版本、元信息长度、UTF-8 元信息，其余为 ML.NET 模型数据。
/// 元信息与二进制分离，便于在不加载模型本体的情况下读取特征名与指标。
/// </remarks>
/// <example>
/// <code>
/// var model = new LightGbmModel();
/// model.Load("churn.model");
/// var predictor = new LightGbmPredictor(model);
/// </code>
/// </example>
public class LightGbmModel : MlModel
{
    private static readonly Byte[] _magic = [0x4E, 0x4C, 0x4D, 0x4C];
    private const Int32 _formatVersion = 1;

    private readonly MLContext _context = new();
    private ITransformer _transformer;
    private DataViewSchema _schema;

    /// <summary>模型是否已训练或加载</summary>
    public Boolean IsLoaded => _transformer != null;

    /// <summary>训练完成后创建模型实例</summary>
    /// <param name="transformer">训练得到的变换器</param>
    /// <param name="schema">训练数据架构</param>
    /// <param name="info">模型元信息</param>
    /// <returns>模型实例</returns>
    internal static LightGbmModel Create(ITransformer transformer, DataViewSchema schema, MlModelInfo info)
    {
        var model = new LightGbmModel { Info = info };
        model._transformer = transformer;
        model._schema = schema;

        return model;
    }

    /// <summary>把模型写入数据流</summary>
    /// <param name="stream">可写数据流</param>
    public override void Save(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));
        if (_transformer == null) throw new InvalidOperationException("模型尚未训练或加载，无法保存");

        var info = Info ?? throw new InvalidOperationException("模型缺少元信息，无法保存");
        var json = Encoding.UTF8.GetBytes(info.ToJson());

        var writer = new BinaryWriter(stream, Encoding.UTF8, true);
        writer.Write(_magic);
        writer.Write(_formatVersion);
        writer.Write(json.Length);
        writer.Write(json);
        writer.Flush();

        _context.Model.Save(_transformer, _schema, stream);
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
        if (version != _formatVersion) throw new InvalidDataException($"不支持的模型格式版本 {version}，当前支持 {_formatVersion}");

        var length = reader.ReadInt32();
        if (length <= 0) throw new InvalidDataException("模型元信息长度无效");

        var json = Encoding.UTF8.GetString(reader.ReadBytes(length));
        var info = json.ToJsonEntity<MlModelInfo>() ?? throw new InvalidDataException("模型元信息损坏");
        Info = info;

        _transformer = _context.Model.Load(stream, out var schema);
        _schema = schema;
    }

    /// <summary>用已加载的模型变换数据视图</summary>
    /// <param name="view">输入数据视图</param>
    /// <returns>带预测列的数据视图</returns>
    internal IDataView Transform(IDataView view)
    {
        if (_transformer == null) throw new InvalidOperationException("模型尚未训练或加载");

        return _transformer.Transform(view);
    }
}
