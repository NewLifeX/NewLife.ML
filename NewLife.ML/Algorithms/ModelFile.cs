using System.Text;
using NewLife.Serialization;

namespace NewLife.ML.Algorithms;

/// <summary>模型文件头读写辅助</summary>
/// <remarks>统一「魔数 + 格式版本 + 元信息长度 + 元信息 JSON」的容器头，具体载荷由各模型自行读写</remarks>
internal static class ModelFile
{
    /// <summary>写入容器头</summary>
    /// <param name="writer">二进制写入器</param>
    /// <param name="magic">4 字节魔数</param>
    /// <param name="version">格式版本</param>
    /// <param name="info">模型元信息</param>
    public static void WriteHeader(BinaryWriter writer, Byte[] magic, Int32 version, MlModelInfo info)
    {
        var json = Encoding.UTF8.GetBytes(info.ToJson());
        writer.Write(magic);
        writer.Write(version);
        writer.Write(json.Length);
        writer.Write(json);
    }

    /// <summary>读取容器头并校验魔数与版本</summary>
    /// <param name="reader">二进制读取器</param>
    /// <param name="magic">4 字节魔数</param>
    /// <param name="version">期望的格式版本</param>
    /// <returns>模型元信息</returns>
    public static MlModelInfo ReadHeader(BinaryReader reader, Byte[] magic, Int32 version)
    {
        var actual = reader.ReadBytes(magic.Length);
        if (actual.Length != magic.Length)
            throw new InvalidDataException("不是有效的 NewLife.ML 模型数据");
        for (var i = 0; i < magic.Length; i++)
        {
            if (actual[i] != magic[i]) throw new InvalidDataException("不是有效的 NewLife.ML 模型数据");
        }

        var actualVersion = reader.ReadInt32();
        if (actualVersion != version) throw new InvalidDataException($"不支持的模型格式版本 {actualVersion}，当前支持 {version}");

        var length = reader.ReadInt32();
        if (length <= 0) throw new InvalidDataException("模型元信息长度无效");

        var json = Encoding.UTF8.GetString(reader.ReadBytes(length));

        return json.ToJsonEntity<MlModelInfo>() ?? throw new InvalidDataException("模型元信息损坏");
    }
}
