using System.ComponentModel;
using NewLife.ML;
using NewLife.ML.LightGbm;
using Xunit;

namespace XUnitTest;

/// <summary>排序任务测试</summary>
public class RankingTests
{
    [Fact]
    [DisplayName("NDCG理想顺序为1且逆序小于1")]
    public void Ndcg_IdealAndReversed()
    {
        var ideal = RankingMetrics.Ndcg([3, 2, 0], [0.9, 0.8, 0.1], 10);
        var reversed = RankingMetrics.Ndcg([3, 2, 0], [0.1, 0.8, 0.9], 10);
        var firstMiss = RankingMetrics.Ndcg([0, 3], [0.9, 0.1], 1);

        Assert.Equal(1D, ideal, 6);
        Assert.True(reversed < 1);
        Assert.Equal(0D, firstMiss, 6);
        Assert.Throws<ArgumentException>(() => RankingMetrics.Ndcg([1, 2], [0.5]));
        Assert.Throws<ArgumentOutOfRangeException>(() => RankingMetrics.Ndcg([1], [0.5], 0));
    }

    [Fact]
    [DisplayName("MAP按相关命中位置计算平均精确率")]
    public void MeanAveragePrecision_KnownValues()
    {
        var ap = RankingMetrics.AveragePrecision([1, 0, 1], [0.9, 0.8, 0.7], 10);
        var apTop2 = RankingMetrics.AveragePrecision([1, 0, 1], [0.9, 0.8, 0.7], 2);
        var map = RankingMetrics.MeanAveragePrecision(
            [[1, 0, 1], [0, 1, 0]],
            [[0.9, 0.8, 0.7], [0.2, 0.9, 0.1]],
            10);

        Assert.Equal(5D / 6, ap, 6);
        Assert.Equal(0.5, apTop2, 6);
        Assert.Equal((5D / 6 + 1) / 2, map, 6);
        Assert.Equal(0D, RankingMetrics.AveragePrecision([0, 0], [0.9, 0.1], 10), 6);
    }

    [Fact]
    [DisplayName("LightGBM排序训练NDCG@10超过0.9")]
    public void LightGbmRanker_EndToEnd_NdcgAboveThreshold()
    {
        var frame = CreateRankingFrame(40, 8);
        var trainer = new LightGbmRanker();
        var info = trainer.Train(frame, "Relevance", new MlTrainerOptions
        {
            Task = MlTask.Ranking,
            GroupColumn = "QueryId",
            ValidationRatio = 0.25,
            MaximumIterations = 80,
            LearningRate = 0.2,
            NumberOfLeaves = 15,
            MinimumExampleCountPerLeaf = 5,
        });

        Assert.Equal(MlTask.Ranking, info.Task);
        Assert.Equal("QueryId", info.GroupColumn);
        Assert.Equal(["X1", "X2"], info.FeatureNames);
        Assert.True(info.Metrics["NDCG@10"] > 0.9, $"NDCG@10 {info.Metrics["NDCG@10"]:F3} 未达到 0.9");
        Assert.True(info.Metrics["MAP@10"] > 0.9, $"MAP@10 {info.Metrics["MAP@10"]:F3} 未达到 0.9");

        var predictions = trainer.PredictBatch(frame);
        Assert.Equal(frame.RowCount, predictions.Count);
        Assert.Equal(predictions[0].Value, predictions[0].RankScore, 9);
        Assert.Equal(-1, predictions[0].ClusterId);
    }

    [Fact]
    [DisplayName("排序模型保存加载后排序分保持一致")]
    public void LightGbmRanker_SaveAndLoad_ScoresMatch()
    {
        var frame = CreateRankingFrame(20, 6);
        var trainer = new LightGbmRanker();
        trainer.Train(frame, "Relevance", new MlTrainerOptions
        {
            Task = MlTask.Ranking,
            GroupColumn = "QueryId",
            ValidationRatio = 0,
            MaximumIterations = 40,
        });

        using var ms = new MemoryStream();
        trainer.Model.Save(ms);
        ms.Position = 0;

        var model = new LightGbmModel();
        model.Load(ms);
        Assert.Equal(MlTask.Ranking, model.Info.Task);
        Assert.Equal("QueryId", model.Info.GroupColumn);

        var before = trainer.PredictBatch(frame);
        var after = new LightGbmRankerPredictor(model).PredictBatch(frame);
        for (var i = 0; i < before.Count; i++) Assert.Equal(before[i].RankScore, after[i].RankScore, 6);
    }

    [Fact]
    [DisplayName("排序训练缺少分组列或任务错误时抛出异常")]
    public void LightGbmRanker_InvalidOptions_Throws()
    {
        var frame = CreateRankingFrame(10, 5);

        Assert.Throws<ArgumentException>(() => new LightGbmRanker().Train(frame, "Relevance", new MlTrainerOptions
        {
            Task = MlTask.Ranking,
        }));
        Assert.Throws<KeyNotFoundException>(() => new LightGbmRanker().Train(frame, "Relevance", new MlTrainerOptions
        {
            Task = MlTask.Ranking,
            GroupColumn = "Missing",
        }));
        Assert.Throws<ArgumentException>(() => new LightGbmRanker().Train(frame, "Relevance", new MlTrainerOptions
        {
            Task = MlTask.Regression,
            GroupColumn = "QueryId",
        }));
    }

    private static MlFrame CreateRankingFrame(Int32 groupCount, Int32 itemsPerGroup)
    {
        var rand = new Random(20261128);
        var total = groupCount * itemsPerGroup;
        var x1 = new Double[total];
        var x2 = new Double[total];
        var relevance = new Double[total];
        var query = new Double[total];
        for (var g = 0; g < groupCount; g++)
        {
            for (var i = 0; i < itemsPerGroup; i++)
            {
                var row = g * itemsPerGroup + i;
                x1[row] = rand.NextDouble() * 2 - 1;
                x2[row] = rand.NextDouble() * 2 - 1;
                query[row] = g;
                var score = 2 * x1[row] + x2[row];
                relevance[row] = score > 1 ? 2 : score > 0 ? 1 : 0;
            }
        }

        return new MlFrame()
            .AddColumn("X1", x1)
            .AddColumn("X2", x2)
            .AddColumn("Relevance", relevance)
            .AddColumn("QueryId", query);
    }
}
