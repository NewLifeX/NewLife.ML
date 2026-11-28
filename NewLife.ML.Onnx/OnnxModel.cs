using System.Text;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NewLife.Serialization;

namespace NewLife.ML.Onnx;

/// <summary>ONNX 推理模型</summary>
/// <remarks>
/// 文本、图像、语音与深度模型在外部训练，导出 .onnx 后由本类在 .NET 内加载推理。
/// 模型文件可单独保存（.onnx），也可与元信息一起打包为本库的统一容器（魔数 NLOX）。
/// 输入统一为 float32 二维张量，形状 [行数, 特征数]，特征顺序由 <see cref="MlModelInfo.FeatureNames"/> 决定。
/// </remarks>
/// <example>
/// <code>
/// var info = new MlModelInfo { Name = "Defect", Task = MlTask.BinaryClassification, FeatureNames = ["F1", "F2"] };
/// var model = OnnxModel.LoadOnnx("defect.onnx", info);
/// var prediction = new OnnxPredictor(model).Predict(sample);
/// </code>
/// </example>
public class OnnxModel : MlModel
{
    private static readonly Byte[] _magic = [0x4E, 0x4C, 0x4F, 0x58];
    private const Int32 _formatVersion = 1;

    private Byte[] _bytes;
    private InferenceSession _session;

    /// <summary>输入节点名</summary>
    public String InputName { get; private set; }

    /// <summary>输出节点名，为空时取第一个输出</summary>
    public String OutputName { get; private set; }

    /// <summary>从 .onnx 文件加载模型</summary>
    /// <param name="path">onnx 文件路径</param>
    /// <param name="info">模型元信息，特征顺序必须与模型输入一致</param>
    /// <param name="inputName">输入节点名，为空时取模型第一个输入</param>
    /// <param name="outputName">输出节点名，为空时取模型第一个输出</param>
    /// <returns>ONNX 模型</returns>
    public static OnnxModel LoadOnnx(String path, MlModelInfo info, String inputName = null, String outputName = null)
    {
        if (path == null) throw new ArgumentNullException(nameof(path));
        if (info == null) throw new ArgumentNullException(nameof(info));
        if (!File.Exists(path)) throw new FileNotFoundException("ONNX 模型文件不存在", path);

        return Create(File.ReadAllBytes(path), info, inputName, outputName);
    }

    /// <summary>从字节数组加载模型</summary>
    /// <param name="bytes">onnx 内容</param>
    /// <param name="info">模型元信息</param>
    /// <param name="inputName">输入节点名</param>
    /// <param name="outputName">输出节点名</param>
    /// <returns>ONNX 模型</returns>
    public static OnnxModel Create(Byte[] bytes, MlModelInfo info, String inputName = null, String outputName = null)
    {
        if (bytes == null) throw new ArgumentNullException(nameof(bytes));
        if (info == null) throw new ArgumentNullException(nameof(info));
        if (info.FeatureNames == null || info.FeatureNames.Length == 0) throw new ArgumentException("模型元信息必须包含特征名", nameof(info));

        var model = new OnnxModel { Info = info, _bytes = bytes, _session = new InferenceSession(bytes) };
        model.InputName = !inputName.IsNullOrEmpty() ? inputName : model._session.InputMetadata.Keys.First();
        model.OutputName = !outputName.IsNullOrEmpty() ? outputName : model._session.OutputMetadata.Keys.First();

        return model;
    }

    /// <summary>用一行或多行特征执行推理，返回扁平输出</summary>
    /// <param name="rows">特征矩阵，每行长度必须等于特征数</param>
    /// <returns>扁平输出，按行优先排列</returns>
    internal Single[] Run(IList<Single[]> rows)
    {
        if (_session == null) throw new InvalidOperationException("模型尚未训练或加载");

        var featureCount = Info.FeatureNames.Length;
        var tensor = new DenseTensor<Single>(new[] { rows.Count, featureCount });
        for (var i = 0; i < rows.Count; i++)
        {
            if (rows[i].Length != featureCount) throw new ArgumentException($"第 {i + 1} 行特征数 {rows[i].Length} 与模型要求 {featureCount} 不一致");

            for (var j = 0; j < featureCount; j++) tensor[i, j] = rows[i][j];
        }

        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(InputName, tensor) };
        using var results = _session.Run(inputs);
        var output = results.FirstOrDefault(e => e.Name == OutputName) ?? results.First();

        return [.. output.AsEnumerable<Single>()];
    }

    /// <summary>把模型写入数据流</summary>
    /// <param name="stream">可写数据流</param>
    public override void Save(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));
        if (_bytes == null) throw new InvalidOperationException("模型尚未加载，无法保存");

        var info = Info ?? throw new InvalidOperationException("模型缺少元信息，无法保存");
        var json = Encoding.UTF8.GetBytes(info.ToJson());
        var writer = new BinaryWriter(stream, Encoding.UTF8, true);
        writer.Write(_magic);
        writer.Write(_formatVersion);
        writer.Write(json.Length);
        writer.Write(json);
        writer.Write(InputName ?? "");
        writer.Write(OutputName ?? "");
        writer.Write(_bytes.Length);
        writer.Write(_bytes);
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
            throw new InvalidDataException("不是有效的 NewLife.ML ONNX 模型数据");

        var version = reader.ReadInt32();
        if (version != _formatVersion) throw new InvalidDataException($"不支持的模型格式版本 {version}，当前支持 {_formatVersion}");

        var length = reader.ReadInt32();
        if (length <= 0) throw new InvalidDataException("模型元信息长度无效");

        var json = Encoding.UTF8.GetString(reader.ReadBytes(length));
        Info = json.ToJsonEntity<MlModelInfo>() ?? throw new InvalidDataException("模型元信息损坏");
        InputName = reader.ReadString();
        OutputName = reader.ReadString();

        var size = reader.ReadInt32();
        if (size <= 0) throw new InvalidDataException("ONNX 模型长度无效");

        _bytes = reader.ReadBytes(size);
        _session?.Dispose();
        _session = new InferenceSession(_bytes);
    }

    /// <summary>释放推理会话</summary>
    public override void Dispose()
    {
        _session?.Dispose();
        _session = null;
        base.Dispose();
    }
}
