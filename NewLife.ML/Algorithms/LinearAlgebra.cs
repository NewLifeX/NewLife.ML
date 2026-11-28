namespace NewLife.ML.Algorithms;

/// <summary>纯托管线性代数辅助</summary>
internal static class LinearAlgebra
{
    /// <summary>计算两个向量的点积</summary>
    /// <param name="a">向量 a</param>
    /// <param name="b">向量 b</param>
    /// <returns>点积</returns>
    public static Double Dot(Double[] a, Double[] b)
    {
        var sum = 0D;
        for (var i = 0; i < a.Length; i++) sum += a[i] * b[i];

        return sum;
    }

    /// <summary>用高斯消元法求解线性方程组 Ax=b</summary>
    /// <param name="a">系数矩阵，行优先方阵，调用后会被修改</param>
    /// <param name="b">右端向量，调用后会被修改</param>
    /// <returns>解向量</returns>
    public static Double[] Solve(Double[][] a, Double[] b)
    {
        var n = b.Length;
        for (var col = 0; col < n; col++)
        {
            // 选主元，避免除以接近 0 的数
            var pivot = col;
            var max = Math.Abs(a[col][col]);
            for (var row = col + 1; row < n; row++)
            {
                var value = Math.Abs(a[row][col]);
                if (value > max)
                {
                    max = value;
                    pivot = row;
                }
            }
            if (max < 1e-12) throw new InvalidOperationException("线性方程组奇异，无法求解；请检查特征是否共线或增加正则化");

            if (pivot != col)
            {
                (a[col], a[pivot]) = (a[pivot], a[col]);
                (b[col], b[pivot]) = (b[pivot], b[col]);
            }

            var diag = a[col][col];
            for (var row = col + 1; row < n; row++)
            {
                var factor = a[row][col] / diag;
                if (factor == 0) continue;

                for (var k = col; k < n; k++) a[row][k] -= factor * a[col][k];
                b[row] -= factor * b[col];
            }
        }

        var x = new Double[n];
        for (var row = n - 1; row >= 0; row--)
        {
            var sum = b[row];
            for (var k = row + 1; k < n; k++) sum -= a[row][k] * x[k];
            x[row] = sum / a[row][row];
        }

        return x;
    }

    /// <summary>计算每个特征的均值与标准差，标准差为 0 时按 1 处理</summary>
    /// <param name="rows">样本行</param>
    /// <param name="featureCount">特征数</param>
    /// <param name="means">特征均值</param>
    /// <param name="deviations">特征标准差</param>
    public static void Standardize(Double[][] rows, Int32 featureCount, out Double[] means, out Double[] deviations)
    {
        var count = rows.Length;
        means = new Double[featureCount];
        deviations = new Double[featureCount];
        for (var j = 0; j < featureCount; j++)
        {
            var sum = 0D;
            for (var i = 0; i < count; i++) sum += rows[i][j];
            var mean = count > 0 ? sum / count : 0;

            var sumSquares = 0D;
            for (var i = 0; i < count; i++)
            {
                var diff = rows[i][j] - mean;
                sumSquares += diff * diff;
            }

            means[j] = mean;
            deviations[j] = count > 1 && sumSquares > 0 ? Math.Sqrt(sumSquares / count) : 1;
        }
    }
}
