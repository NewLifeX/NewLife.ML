using System.ComponentModel;
using NewLife.ML;
using NewLife.ML.Algorithms;
using Xunit;

namespace XUnitTest;

/// <summary>聚类与降维测试</summary>
public class ClusteringTests
{
    [Fact]
    [DisplayName("KMeans把三团样本分成三簇且轮廓系数高")]
    public void KMeans_ThreeBlobs_ClustersAndSilhouette()
    {
        var frame = CreateBlobs(240, 3);
        var trainer = new KMeansTrainer();
        var info = trainer.Train(frame, null, new KMeansOptions
        {
            ClusterCount = 3,
            MaximumIterations = 100,
            Seed = 7,
        });

        Assert.Equal(MlTask.Clustering, info.Task);
        Assert.Equal(3, (Int32)info.Metrics["ClusterCount"]);
        Assert.True(info.Metrics["Silhouette"] > 0.8, $"轮廓系数 {info.Metrics["Silhouette"]:F3} 未达到 0.8");
        Assert.Equal(3, trainer.Centers.Length);

        var samples = new MlFrame()
            .AddColumn("X1", [0.0, 20.0, 40.0])
            .AddColumn("X2", [0.0, 20.0, 40.0]);
        var clusters = trainer.PredictBatch(samples);
        Assert.Equal(3, clusters.Select(p => p.ClusterId).Distinct().Count());
    }

    [Fact]
    [DisplayName("KMeans模型保存加载后簇分配一致")]
    public void KMeans_SaveAndLoad_AssignmentsMatch()
    {
        var frame = CreateBlobs(120, 3);
        var trainer = new KMeansTrainer();
        trainer.Train(frame, null, new KMeansOptions { ClusterCount = 3 });

        using var ms = new MemoryStream();
        trainer.Model.Save(ms);
        ms.Position = 0;

        var model = new KMeansModel();
        model.Load(ms);
        var before = trainer.PredictBatch(frame);
        var after = new KMeansPredictor(model).PredictBatch(frame);
        for (var i = 0; i < before.Count; i++) Assert.Equal(before[i].ClusterId, after[i].ClusterId);
    }

    [Fact]
    [DisplayName("KMeans簇数超过样本数时抛出异常")]
    public void KMeans_ClusterCountExceedsRows_Throws()
    {
        var frame = new MlFrame().AddColumn("X", [1.0, 2.0]);

        Assert.Throws<ArgumentOutOfRangeException>(() => new KMeansTrainer().Train(frame, null, new KMeansOptions { ClusterCount = 5 }));
    }

    [Fact]
    [DisplayName("DBSCAN识别两团样本并把孤立点标为噪声")]
    public void Dbscan_TwoGroupsAndOutlier_FindsNoise()
    {
        var frame = CreateDenseGroups(out var outlierIndex);
        var trainer = new DbscanTrainer();
        var info = trainer.Train(frame, null, new DbscanOptions
        {
            Epsilon = 1.2,
            MinimumPoints = 4,
        });

        Assert.Equal(2, (Int32)info.Metrics["ClusterCount"]);
        Assert.True(info.Metrics["NoiseRatio"] > 0, "应至少有一个噪声点");

        var outlier = frame.Subset([outlierIndex]);
        Assert.Equal(-1, trainer.Predict(outlier).ClusterId);

        var normal = frame.Subset([0]);
        Assert.True(trainer.Predict(normal).ClusterId >= 0);
    }

    [Fact]
    [DisplayName("DBSCAN模型保存加载后簇分配一致")]
    public void Dbscan_SaveAndLoad_AssignmentsMatch()
    {
        var frame = CreateDenseGroups(out _);
        var trainer = new DbscanTrainer();
        trainer.Train(frame, null, new DbscanOptions { Epsilon = 1.2, MinimumPoints = 4 });

        using var ms = new MemoryStream();
        trainer.Model.Save(ms);
        ms.Position = 0;

        var model = new DbscanModel();
        model.Load(ms);
        var before = trainer.PredictBatch(frame);
        var after = new DbscanPredictor(model).PredictBatch(frame);
        for (var i = 0; i < before.Count; i++) Assert.Equal(before[i].ClusterId, after[i].ClusterId);
    }

    [Fact]
    [DisplayName("PCA第一主成分解释主要方差并可降维")]
    public void Pca_CorrelatedFeatures_FirstComponentDominates()
    {
        var rand = new Random(20261128);
        var count = 200;
        var x1 = new Double[count];
        var x2 = new Double[count];
        var x3 = new Double[count];
        for (var i = 0; i < count; i++)
        {
            x1[i] = rand.NextDouble() * 10;
            x2[i] = 2 * x1[i] + rand.NextDouble() * 0.01;
            x3[i] = rand.NextDouble();
        }
        var frame = new MlFrame().AddColumn("X1", x1).AddColumn("X2", x2).AddColumn("X3", x3);

        var pca = Pca.Fit(frame, 2);
        Assert.Equal(2, pca.Components.Length);
        Assert.True(pca.ExplainedVarianceRatio[0] > 0.9, $"PC1 解释方差 {pca.ExplainedVarianceRatio[0]:F3} 未达到 0.9");
        Assert.True(pca.ExplainedVarianceRatio[0] > pca.ExplainedVarianceRatio[1]);

        var reduced = pca.Transform(frame);
        Assert.Equal(["PC1", "PC2"], reduced.ColumnNames);
        Assert.Equal(count, reduced.RowCount);
        Assert.InRange(reduced.GetColumn("PC1")[0], -100, 100);
    }

    [Fact]
    [DisplayName("聚类指标对分离良好的簇给出高分")]
    public void ClusterMetrics_SeparatedClusters_HighScores()
    {
        Double[][] points = [[0, 0], [0.1, 0], [-0.1, 0], [10, 10], [10.1, 10], [9.9, 10]];
        Int32[] labels = [0, 0, 0, 1, 1, 1];

        var silhouette = ClusterMetrics.Silhouette(points, labels);
        var ch = ClusterMetrics.CalinskiHarabasz(points, labels);

        Assert.True(silhouette > 0.9, $"轮廓系数 {silhouette:F3} 未达到 0.9");
        Assert.True(ch > 100, $"CH 指数 {ch:F1} 过低");
        Assert.Equal(0D, ClusterMetrics.Silhouette(points, [0, 0, 0, 0, 0, 0]), 6);
    }

    private static MlFrame CreateBlobs(Int32 count, Int32 clusterCount)
    {
        var rand = new Random(20261128);
        var x1 = new Double[count];
        var x2 = new Double[count];
        for (var i = 0; i < count; i++)
        {
            var c = i % clusterCount;
            x1[i] = c * 20 + rand.NextDouble() * 2;
            x2[i] = c * 20 + rand.NextDouble() * 2;
        }

        return new MlFrame().AddColumn("X1", x1).AddColumn("X2", x2);
    }

    private static MlFrame CreateDenseGroups(out Int32 outlierIndex)
    {
        var rand = new Random(20261128);
        var x1 = new List<Double>();
        var x2 = new List<Double>();
        for (var i = 0; i < 20; i++)
        {
            x1.Add(rand.NextDouble());
            x2.Add(rand.NextDouble());
            x1.Add(10 + rand.NextDouble());
            x2.Add(10 + rand.NextDouble());
        }
        x1.Add(50);
        x2.Add(50);
        outlierIndex = x1.Count - 1;

        return new MlFrame().AddColumn("X1", x1.ToArray()).AddColumn("X2", x2.ToArray());
    }
}
