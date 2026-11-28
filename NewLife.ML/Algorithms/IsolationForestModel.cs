using System.Text;

namespace NewLife.ML.Algorithms;

/// <summary>孤立森林模型</summary>
/// <remarks>
/// 每棵树把样本空间随机切分，异常点更容易被"孤立"出来（路径更短）。
/// 模型保存全部树的切分节点与阈值，以及训练时按异常比例确定的判定阈值。
/// </remarks>
public class IsolationForestModel : MlModel
{
    private static readonly Byte[] _magic = [0x4E, 0x4C, 0x49, 0x46];
    private const Int32 _formatVersion = 1;

    /// <summary>各棵孤立树的节点数据</summary>
    public List<IsolationTree> Trees { get; } = new List<IsolationTree>();

    /// <summary>训练采样数，用于路径长度归一化</summary>
    public Int32 SampleSize { get; internal set; }

    /// <summary>异常判定阈值，异常分大于等于该值判为异常</summary>
    public Double Threshold { get; internal set; }

    /// <summary>计算一行样本的异常分</summary>
    /// <param name="values">特征值</param>
    /// <returns>异常分，0~1，越大越异常</returns>
    internal Double Score(Double[] values)
    {
        var pathLength = 0D;
        for (var i = 0; i < Trees.Count; i++) pathLength += Trees[i].PathLength(values);

        var average = pathLength / Trees.Count;
        var normalizer = IsolationTree.AveragePathLength(SampleSize);

        return normalizer > 0 ? Math.Pow(2, -average / normalizer) : 0;
    }

    /// <summary>把模型写入数据流</summary>
    /// <param name="stream">可写数据流</param>
    public override void Save(Stream stream)
    {
        if (stream == null) throw new ArgumentNullException(nameof(stream));
        var info = Info ?? throw new InvalidOperationException("模型缺少元信息，无法保存");

        var writer = new BinaryWriter(stream, Encoding.UTF8, true);
        ModelFile.WriteHeader(writer, _magic, _formatVersion, info);
        writer.Write(SampleSize);
        writer.Write(Threshold);
        writer.Write(Trees.Count);
        for (var t = 0; t < Trees.Count; t++)
        {
            var tree = Trees[t];
            writer.Write(tree.Feature.Length);
            for (var i = 0; i < tree.Feature.Length; i++)
            {
                writer.Write(tree.Feature[i]);
                writer.Write(tree.Threshold[i]);
                writer.Write(tree.Left[i]);
                writer.Write(tree.Right[i]);
                writer.Write(tree.Size[i]);
            }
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
        SampleSize = reader.ReadInt32();
        Threshold = reader.ReadDouble();
        var treeCount = reader.ReadInt32();
        if (treeCount <= 0) throw new InvalidDataException("孤立树数量无效");

        Trees.Clear();
        for (var t = 0; t < treeCount; t++)
        {
            var nodeCount = reader.ReadInt32();
            if (nodeCount <= 0) throw new InvalidDataException("孤立树节点数量无效");

            var tree = new IsolationTree(nodeCount);
            for (var i = 0; i < nodeCount; i++)
            {
                tree.Feature[i] = reader.ReadInt32();
                tree.Threshold[i] = reader.ReadDouble();
                tree.Left[i] = reader.ReadInt32();
                tree.Right[i] = reader.ReadInt32();
                tree.Size[i] = reader.ReadInt32();
            }
            Trees.Add(tree);
        }
    }
}

/// <summary>单棵孤立树的扁平节点数组</summary>
public class IsolationTree
{
    /// <summary>切分特征，-1 表示叶子节点</summary>
    public Int32[] Feature { get; }

    /// <summary>切分阈值，小于等于走左子树</summary>
    public Double[] Threshold { get; }

    /// <summary>左子节点索引，-1 表示无</summary>
    public Int32[] Left { get; }

    /// <summary>右子节点索引，-1 表示无</summary>
    public Int32[] Right { get; }

    /// <summary>节点内样本数</summary>
    public Int32[] Size { get; }

    internal IsolationTree(Int32 nodeCount)
    {
        Feature = new Int32[nodeCount];
        Threshold = new Double[nodeCount];
        Left = new Int32[nodeCount];
        Right = new Int32[nodeCount];
        Size = new Int32[nodeCount];
        for (var i = 0; i < nodeCount; i++)
        {
            Feature[i] = -1;
            Left[i] = -1;
            Right[i] = -1;
        }
    }

    /// <summary>计算一行样本在本树的路径长度</summary>
    /// <param name="values">特征值</param>
    /// <returns>路径长度，叶子节点加上按节点样本数修正的值</returns>
    internal Double PathLength(Double[] values)
    {
        var node = 0;
        var depth = 0;
        while (node >= 0 && Feature[node] >= 0)
        {
            node = values[Feature[node]] <= Threshold[node] ? Left[node] : Right[node];
            depth++;
        }

        return node >= 0 ? depth + AveragePathLength(Size[node]) : depth;
    }

    /// <summary>二叉搜索树平均路径长度 c(n)，用于把路径长度归一化到 0~1</summary>
    /// <param name="n">节点样本数</param>
    /// <returns>平均路径长度</returns>
    internal static Double AveragePathLength(Int32 n)
    {
        if (n <= 1) return 0;
        if (n == 2) return 1;

        return 2 * (Math.Log(n - 1) + 0.5772156649) - 2D * (n - 1) / n;
    }
}
