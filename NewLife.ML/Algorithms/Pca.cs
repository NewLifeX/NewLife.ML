namespace NewLife.ML.Algorithms;

/// <summary>主成分分析（PCA）</summary>
/// <remarks>
/// 把多维特征投影到少数几个"主方向"上，用于特征压缩、去噪与可视化。
/// 通过协方差矩阵的特征分解求主成分，并给出每个主成分解释的方差比例。
/// </remarks>
/// <example>
/// <code>
/// var pca = Pca.Fit(frame, 2);
/// var reduced = pca.Transform(frame);
/// Console.WriteLine($"PC1 解释方差 {pca.ExplainedVarianceRatio[0]:P1}");
/// </code>
/// </example>
public class Pca
{
    /// <summary>主成分方向，每行一个主成分，维度与特征数一致</summary>
    public Double[][] Components { get; private set; } = [];

    /// <summary>训练时每个特征的均值</summary>
    public Double[] Means { get; private set; } = [];

    /// <summary>每个主成分解释的方差比例，从大到小</summary>
    public Double[] ExplainedVarianceRatio { get; private set; } = [];

    /// <summary>原始特征名</summary>
    public String[] FeatureNames { get; private set; } = [];

    /// <summary>对样本做 PCA，返回主成分</summary>
    /// <param name="frame">样本容器</param>
    /// <param name="components">保留的主成分数，0 表示保留全部</param>
    /// <returns>PCA 结果</returns>
    public static Pca Fit(MlFrame frame, Int32 components = 0)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        if (frame.RowCount == 0) throw new ArgumentException("样本不能为空", nameof(frame));

        var names = new String[frame.ColumnCount];
        for (var i = 0; i < names.Length; i++) names[i] = frame.ColumnNames[i];

        var dimension = names.Length;
        if (components < 0) throw new ArgumentOutOfRangeException(nameof(components), "主成分数不能为负数");
        if (components == 0 || components > dimension) components = dimension;

        var points = new Double[frame.RowCount][];
        for (var i = 0; i < points.Length; i++)
        {
            var values = new Double[dimension];
            for (var j = 0; j < dimension; j++) values[j] = frame.GetColumn(names[j])[i];
            points[i] = values;
        }

        var means = new Double[dimension];
        for (var i = 0; i < points.Length; i++)
        {
            for (var j = 0; j < dimension; j++) means[j] += points[i][j];
        }
        for (var j = 0; j < dimension; j++) means[j] /= points.Length;

        var covariance = new Double[dimension][];
        for (var i = 0; i < dimension; i++) covariance[i] = new Double[dimension];
        for (var i = 0; i < points.Length; i++)
        {
            for (var j = 0; j < dimension; j++)
            {
                var a = points[i][j] - means[j];
                for (var k = j; k < dimension; k++)
                {
                    var b = points[i][k] - means[k];
                    covariance[j][k] += a * b;
                }
            }
        }

        var divisor = Math.Max(1, points.Length - 1);
        for (var j = 0; j < dimension; j++)
        {
            for (var k = j; k < dimension; k++)
            {
                covariance[j][k] /= divisor;
                covariance[k][j] = covariance[j][k];
            }
        }

        var eigenvalues = Jacobi(covariance, out var eigenvectors);
        var order = new Int32[dimension];
        for (var i = 0; i < order.Length; i++) order[i] = i;
        Array.Sort(order, (a, b) => eigenvalues[b].CompareTo(eigenvalues[a]));

        var total = 0D;
        for (var i = 0; i < eigenvalues.Length; i++)
        {
            if (eigenvalues[i] > 0) total += eigenvalues[i];
        }

        var result = new Pca
        {
            FeatureNames = names,
            Means = means,
            Components = new Double[components][],
            ExplainedVarianceRatio = new Double[components],
        };
        for (var i = 0; i < components; i++)
        {
            var source = order[i];
            var component = new Double[dimension];
            for (var j = 0; j < dimension; j++) component[j] = eigenvectors[j][source];
            result.Components[i] = component;
            result.ExplainedVarianceRatio[i] = total > 0 && eigenvalues[source] > 0 ? eigenvalues[source] / total : 0;
        }

        return result;
    }

    /// <summary>把样本转换到主成分空间</summary>
    /// <param name="frame">样本容器，必须包含训练时的全部特征列</param>
    /// <returns>只含主成分列的新容器，列名为 PC1、PC2…</returns>
    public MlFrame Transform(MlFrame frame)
    {
        if (frame == null) throw new ArgumentNullException(nameof(frame));
        foreach (var name in FeatureNames)
        {
            if (!frame.TryGetColumn(name, out _)) throw new ArgumentException($"样本缺少特征列[{name}]", nameof(frame));
        }

        var result = new MlFrame();
        var dimension = FeatureNames.Length;
        for (var c = 0; c < Components.Length; c++)
        {
            var values = new Double[frame.RowCount];
            for (var i = 0; i < values.Length; i++)
            {
                var sum = 0D;
                for (var j = 0; j < dimension; j++) sum += (frame.GetColumn(FeatureNames[j])[i] - Means[j]) * Components[c][j];
                values[i] = sum;
            }
            result.AddColumn($"PC{c + 1}", values);
        }

        return result;
    }

    /// <summary>对称矩阵的 Jacobi 特征分解</summary>
    /// <param name="matrix">对称矩阵，调用后会被修改</param>
    /// <param name="eigenvectors">特征向量，按列存放</param>
    /// <returns>特征值</returns>
    private static Double[] Jacobi(Double[][] matrix, out Double[][] eigenvectors)
    {
        var n = matrix.Length;
        eigenvectors = new Double[n][];
        for (var i = 0; i < n; i++)
        {
            eigenvectors[i] = new Double[n];
            eigenvectors[i][i] = 1;
        }

        for (var sweep = 0; sweep < 100; sweep++)
        {
            var offDiagonal = 0D;
            for (var p = 0; p < n; p++)
            {
                for (var q = p + 1; q < n; q++) offDiagonal += matrix[p][q] * matrix[p][q];
            }
            if (offDiagonal < 1e-20) break;

            for (var p = 0; p < n; p++)
            {
                for (var q = p + 1; q < n; q++)
                {
                    if (Math.Abs(matrix[p][q]) < 1e-15) continue;

                    var theta = (matrix[q][q] - matrix[p][p]) / (2 * matrix[p][q]);
                    var t = theta >= 0 ? 1 / (theta + Math.Sqrt(theta * theta + 1)) : 1 / (theta - Math.Sqrt(theta * theta + 1));
                    var cos = 1 / Math.Sqrt(t * t + 1);
                    var sin = t * cos;

                    for (var k = 0; k < n; k++)
                    {
                        var a = matrix[k][p];
                        var b = matrix[k][q];
                        matrix[k][p] = cos * a - sin * b;
                        matrix[k][q] = sin * a + cos * b;
                    }
                    for (var k = 0; k < n; k++)
                    {
                        var a = matrix[p][k];
                        var b = matrix[q][k];
                        matrix[p][k] = cos * a - sin * b;
                        matrix[q][k] = sin * a + cos * b;
                    }
                    for (var k = 0; k < n; k++)
                    {
                        var a = eigenvectors[k][p];
                        var b = eigenvectors[k][q];
                        eigenvectors[k][p] = cos * a - sin * b;
                        eigenvectors[k][q] = sin * a + cos * b;
                    }
                }
            }
        }

        var eigenvalues = new Double[n];
        for (var i = 0; i < n; i++) eigenvalues[i] = matrix[i][i];

        return eigenvalues;
    }
}
