using System.ComponentModel;
using NewLife.ML;
using NewLife.ML.Algorithms;
using NewLife.ML.LightGbm;
using Xunit;

namespace XUnitTest;

/// <summary>可解释与交付物测试</summary>
public class DeliveryTests
{
    [Fact]
    [DisplayName("反事实建议降低目标概率")]
    public void Counterfactual_LowersProbability()
    {
        var predictor = new LinearPredictor();
        var frame = new MlFrame().AddColumn("X", [8D]);

        var result = MlCounterfactualExplainer.Explain(predictor, frame, new MlCounterfactualOptions
        {
            TargetProbability = 0.3,
            Steps = 10,
            Ranges = { ["X"] = new MlFeatureRange { Min = 0, Max = 10 } },
        });

        Assert.True(result.Found);
        Assert.True(result.NewProbability <= 0.3);
        Assert.True(result.Changes.ContainsKey("X"));
        Assert.True(result.Changes["X"] <= 3.1);
        Assert.NotEmpty(result.Suggestions);
    }

    [Fact]
    [DisplayName("反事实保护不可变特征")]
    public void Counterfactual_ImmutableFeature()
    {
        var predictor = new LinearPredictor();
        var frame = new MlFrame().AddColumn("X", [8D]).AddColumn("Fixed", [100D]);

        var result = MlCounterfactualExplainer.Explain(predictor, frame, new MlCounterfactualOptions
        {
            TargetProbability = 0.1,
            ImmutableFeatures = ["Fixed"],
            Ranges =
            {
                ["X"] = new MlFeatureRange { Min = 0, Max = 10 },
                ["Fixed"] = new MlFeatureRange { Min = 0, Max = 1 },
            },
        });

        Assert.False(result.Changes.ContainsKey("Fixed"));
    }

    [Fact]
    [DisplayName("评分卡导出基础分与分箱得分")]
    public void Scorecard_ExportsItems()
    {
        var frame = new MlFrame();
        var x = new Double[200];
        var y = new Double[200];
        var rand = new Random(9);
        for (var i = 0; i < 200; i++)
        {
            x[i] = rand.NextDouble() * 10;
            y[i] = x[i] > 5 ? 1 : 0;
        }
        frame.AddColumn("X", x);
        frame.AddColumn("Y", y);

        var pipeline = new MlFeaturePipeline().Add(MlFeatureStep.Woe("Y", 5, "X"));
        var transformed = pipeline.FitTransform(frame);

        var trainer = new LogisticRegressionTrainer();
        var info = trainer.Train(transformed, "Y", new MlTrainerOptions
        {
            Task = MlTask.BinaryClassification,
            ValidationRatio = 0.2,
            MaximumIterations = 50,
        });

        var card = MlScorecard.Create(info, (LogisticRegressionModel)trainer.Model, pipeline);

        Assert.NotEqual(0, card.BasePoints);
        Assert.Equal(5, card.Items.Count);
        Assert.Contains("Feature,Bin,WOE,Points", card.ToCsv());
        Assert.Contains("评分卡", card.ToMarkdown());
    }

    [Fact]
    [DisplayName("LambdaRank训练并输出NDCG")]
    public void LambdaRank_EndToEnd()
    {
        var frame = CreateRankingFrame();
        var trainer = new LightGbmRanker();
        var info = trainer.Train(frame, "Relevance", new MlTrainerOptions
        {
            Task = MlTask.Ranking,
            GroupColumn = "Group",
            ValidationRatio = 0.25,
            MaximumIterations = 60,
            LearningRate = 0.2,
            NumberOfLeaves = 7,
            MinimumExampleCountPerLeaf = 2,
        });

        Assert.Equal(MlTask.Ranking, info.Task);
        Assert.Equal("Group", info.GroupColumn);
        Assert.True(info.Metrics["NDCG@10"] > 0.8, $"NDCG={info.Metrics["NDCG@10"]}");

        var predictions = trainer.PredictBatch(frame);
        Assert.Equal(frame.RowCount, predictions.Count);
        Assert.True(predictions[0].RankScore != 0);
    }

    private static MlFrame CreateRankingFrame()
    {
        var groups = 12;
        var perGroup = 8;
        var frame = new MlFrame();
        var x1 = new Double[groups * perGroup];
        var x2 = new Double[groups * perGroup];
        var group = new Double[groups * perGroup];
        var relevance = new Double[groups * perGroup];
        var rand = new Random(21);
        var index = 0;
        for (var g = 0; g < groups; g++)
        {
            for (var i = 0; i < perGroup; i++)
            {
                x1[index] = rand.NextDouble() * 10;
                x2[index] = rand.NextDouble() * 10;
                group[index] = g;
                relevance[index] = x1[index] + x2[index] > 12 ? 3 : x1[index] + x2[index] > 7 ? 1 : 0;
                index++;
            }
        }
        frame.AddColumn("X1", x1);
        frame.AddColumn("X2", x2);
        frame.AddColumn("Group", group);
        frame.AddColumn("Relevance", relevance);

        return frame;
    }

    private sealed class LinearPredictor : IMlPredictor
    {
        public MlPrediction Predict(MlFrame frame)
        {
            var value = frame.GetColumn("X")[0];
            var probability = value < 0 ? 0 : value > 10 ? 1 : value / 10;

            return new MlPrediction
            {
                Scores = [1 - probability, probability],
                Label = probability >= 0.5 ? 1 : 0,
                Value = probability,
            };
        }

        public IList<MlPrediction> PredictBatch(MlFrame frame)
        {
            var list = new List<MlPrediction>(frame.RowCount);
            for (var i = 0; i < frame.RowCount; i++) list.Add(Predict(frame.Subset([i])));

            return list;
        }
    }
}
