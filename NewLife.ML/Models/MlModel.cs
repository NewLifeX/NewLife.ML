namespace NewLife.ML;

/// <summary>机器学习模型容器，负责模型二进制的存取</summary>
/// <remarks>
/// 核心包只定义存取契约，具体序列化格式由适配包实现。
/// 约定同一版本内 <see cref="Save(Stream)"/> 写出的内容必须能被 <see cref="Load(Stream)"/> 还原，且还原后预测结果一致。
/// 文件入口会额外写入 SHA256 校验，加载时自动校验；旧版无校验文件仍可读取。
/// 模型可被多个预测器共享，但 <see cref="Save(Stream)"/>、<see cref="Load(Stream)"/> 与预测不能并发执行。
/// </remarks>
/// <example>
/// <code>
/// var model = trainer.Model;
/// model.Save("churn.model");
///
/// var loaded = new LightGbmModel();
/// loaded.Load("churn.model");
/// </code>
/// </example>
public abstract class MlModel : IDisposable
{
    /// <summary>模型元信息</summary>
    public MlModelInfo Info { get; set; }

    /// <summary>把模型写入数据流</summary>
    /// <param name="stream">可写数据流</param>
    public abstract void Save(Stream stream);

    /// <summary>从数据流读取模型，覆盖当前实例内容</summary>
    /// <param name="stream">可读数据流</param>
    public abstract void Load(Stream stream);

    /// <summary>把模型写入文件，文件带 SHA256 校验</summary>
    /// <param name="path">文件路径，父目录必须存在</param>
    public void Save(String path)
    {
        if (path == null) throw new ArgumentNullException(nameof(path));

        using var buffer = new MemoryStream();
        Save(buffer);

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        MlModelFile.WriteWrapped(fs, buffer.ToArray());
    }

    /// <summary>从文件读取模型，覆盖当前实例内容</summary>
    /// <param name="path">文件路径</param>
    public void Load(String path)
    {
        if (path == null) throw new ArgumentNullException(nameof(path));

        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        var payload = MlModelFile.ReadWrapped(fs);
        if (payload != null)
        {
            using var buffer = new MemoryStream(payload);
            Load(buffer);
        }
        else
        {
            fs.Position = 0;
            Load(fs);
        }
    }

    /// <summary>释放模型占用的资源</summary>
    public virtual void Dispose() { }
}
