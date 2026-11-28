using System.ComponentModel;
using NewLife.ML;
using Xunit;

namespace XUnitTest;

/// <summary>生态适配与集成 API 测试</summary>
public class IntegrationTests
{
    [Fact]
    [DisplayName("实体列表转换为特征容器")]
    public void EntityMapper_ToMlFrame_ConvertsProperties()
    {
        var customers = new List<Customer>
        {
            new() { Age = 20, Spend = 100, City = "A", Churn = 0 },
            new() { Age = 30, Spend = 200, City = "B", Churn = 1 },
            new() { Age = 40, Spend = 300, City = "A", Churn = 0 },
        };

        var frame = MlEntityMapper.ToMlFrame(customers, "Age", "Spend", "City", "Churn");

        Assert.Equal(["Age", "Spend", "City", "Churn"], frame.ColumnNames);
        Assert.Equal(3, frame.RowCount);
        Assert.Equal([20D, 30D, 40D], frame.GetColumn("Age"));
        Assert.Equal(frame.GetColumn("City")[0], frame.GetColumn("City")[2]);
        Assert.NotEqual(frame.GetColumn("City")[0], frame.GetColumn("City")[1]);
        Assert.Throws<ArgumentException>(() => MlEntityMapper.ToMlFrame(customers, "Missing"));
    }

    [Fact]
    [DisplayName("预测结果写回实体属性")]
    public void EntityMapper_WriteBack_SetsProperty()
    {
        var customers = new List<Customer> { new() { Age = 20 }, new() { Age = 40 } };
        var predictions = new List<MlPrediction>
        {
            new() { Scores = [0.2, 0.8] },
            new() { Scores = [0.9, 0.1] },
        };

        var count = MlEntityMapper.WriteBack(customers, predictions, "ChurnScore", p => p.GetScore(1));

        Assert.Equal(2, count);
        Assert.Equal(0.8, customers[0].ChurnScore, 6);
        Assert.Equal(0.1, customers[1].ChurnScore, 6);
        Assert.Throws<ArgumentException>(() => MlEntityMapper.WriteBack(customers, [new MlPrediction()], "ChurnScore"));
    }

    [Fact]
    [DisplayName("模型目录按名称版本保存并支持分批评分")]
    public void ModelStore_SaveListAndBatchScore()
    {
        var frame = new MlFrame().AddColumn("X", [1.0, 2.0, 3.0, 4.0, 5.0]).AddColumn("Y", [3.0, 5.0, 7.0, 9.0, 11.0]);
        var trainer = new NewLife.ML.Algorithms.LinearRegressionTrainer();
        trainer.Train(frame, "Y", new MlTrainerOptions { Task = MlTask.Regression, ValidationRatio = 0 });

        var directory = Path.Combine(Path.GetTempPath(), $"newlife-ml-store-{Guid.NewGuid():N}");
        try
        {
            var path = MlModelStore.Save(trainer.Model, directory, "linear", "v1");
            Assert.True(File.Exists(path));
            Assert.Single(MlModelStore.ListModels(directory));
            Assert.Contains("linear-v1", Path.GetFileName(path));

            var model = new NewLife.ML.Algorithms.LinearRegressionModel();
            model.Load(path);
            var predictor = new NewLife.ML.Algorithms.LinearRegressionPredictor(model);

            var progress = new List<(Int32 Done, Int32 Total)>();
            var predictions = MlBatchScorer.Score(predictor, frame, batchSize: 2, (done, total) => progress.Add((done, total)));

            Assert.Equal(frame.RowCount, predictions.Count);
            Assert.Equal(3, progress.Count);
            Assert.Equal(frame.RowCount, progress[^1].Done);
            for (var i = 0; i < predictions.Count; i++) Assert.Equal(trainer.PredictBatch(frame)[i].Value, predictions[i].Value, 6);
            Assert.Throws<ArgumentOutOfRangeException>(() => MlBatchScorer.Score(predictor, frame, 0));
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, true);
        }
    }

    /// <summary>测试用客户对象（普通 POCO，不依赖 XCode）</summary>
    public class Customer
    {
        /// <summary>年龄</summary>
        public Double Age { get; set; }

        /// <summary>消费金额</summary>
        public Double Spend { get; set; }

        /// <summary>城市</summary>
        public String City { get; set; }

        /// <summary>是否流失</summary>
        public Double Churn { get; set; }

        /// <summary>流失概率</summary>
        public Double ChurnScore { get; set; }
    }
}
