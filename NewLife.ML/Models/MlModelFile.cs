using System.Security.Cryptography;
using System.Text;
using NewLife.Serialization;

namespace NewLife.ML;

/// <summary>模型文件容器</summary>
/// <remarks>
/// 文件形式在原始模型数据外包一层校验容器：魔数 NLMC、格式版本、载荷 SHA256、载荷长度与载荷。
/// 加载时先校验哈希，能发现文件损坏或被替换；旧版无校验的文件仍可直接读取。
/// 流式 <see cref="MlModel.Save(Stream)"/> 保持原始格式，只有文件入口加校验。
/// </remarks>
internal static class MlModelFile
{
    private static readonly Byte[] _magic = [0x4E, 0x4C, 0x4D, 0x43];
    private const Int32 _version = 1;
    private const Int32 _hashLength = 32;

    public static void WriteWrapped(Stream target, Byte[] payload)
    {
        using var sha = SHA256.Create();
        var hash = sha.ComputeHash(payload);
        using var writer = new BinaryWriter(target, Encoding.UTF8, true);
        writer.Write(_magic);
        writer.Write(_version);
        writer.Write(hash);
        writer.Write(payload.Length);
        writer.Write(payload);
        writer.Flush();
    }

    public static Byte[] ReadWrapped(Stream source)
    {
        if (!source.CanSeek) return null;

        var start = source.Position;
        var header = new Byte[_magic.Length];
        if (source.Read(header, 0, header.Length) != header.Length)
        {
            source.Position = start;
            return null;
        }

        for (var i = 0; i < header.Length; i++)
        {
            if (header[i] != _magic[i])
            {
                source.Position = start;
                return null;
            }
        }

        using var reader = new BinaryReader(source, Encoding.UTF8, true);
        var version = reader.ReadInt32();
        if (version != _version) throw new InvalidDataException($"不支持的模型容器版本 {version}，当前支持 {_version}");

        var expected = reader.ReadBytes(_hashLength);
        var length = reader.ReadInt32();
        if (length < 0) throw new InvalidDataException("模型载荷长度无效");

        var payload = reader.ReadBytes(length);
        if (payload.Length != length) throw new InvalidDataException("模型载荷不完整");

        using var sha = SHA256.Create();
        var actual = sha.ComputeHash(payload);
        for (var i = 0; i < _hashLength; i++)
        {
            if (actual[i] != expected[i]) throw new InvalidDataException("模型文件校验失败，文件可能已损坏或被替换");
        }

        return payload;
    }

    public static MlModelInfo ReadInfo(String path)
    {
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        var payload = ReadWrapped(file);

        Stream source = file;
        MemoryStream buffer = null;
        try
        {
            if (payload != null)
            {
                buffer = new MemoryStream(payload);
                source = buffer;
            }
            else
            {
                file.Position = 0;
            }

            using var reader = new BinaryReader(source, Encoding.UTF8, true);
            var magic = reader.ReadBytes(4);
            if (magic.Length != 4) throw new InvalidDataException("不是有效的 NewLife.ML 模型数据");

            reader.ReadInt32();
            var length = reader.ReadInt32();
            if (length <= 0) throw new InvalidDataException("模型元信息长度无效");

            var json = Encoding.UTF8.GetString(reader.ReadBytes(length));

            return json.ToJsonEntity<MlModelInfo>() ?? throw new InvalidDataException("模型元信息损坏");
        }
        finally
        {
            buffer?.Dispose();
        }
    }
}
