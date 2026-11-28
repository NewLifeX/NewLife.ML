using System.ComponentModel;
using NewLife.ML;
using NewLife.ML.Algorithms;
using Xunit;

namespace XUnitTest;

/// <summary>时序预测测试</summary>
public class ForecastTests
{
    [Fact]
    [DisplayName("指数平滑预测线性趋势与季节序列")]
    public void ExponentialSmoothing_TrendAndSeason_ReasonableForecast()
    {
        var values = CreateSeasonalSeries(80);
        var frame = CreateFrame(values);

        var trainer = new ForecastTrainer();
        var info = trainer.Train(frame, "Sales", new ForecastOptions
        {
            TimeColumn = "Day",
            Horizon = 7,
            SeasonLength = 7,
            ValidationRatio = 0.2,
            Algorithm = ForecastAlgorithm.ExponentialSmoothing,
        });

        Assert.Equal(MlTask.Forecasting, info.Task);
        Assert.Equal(["Sales"], info.FeatureNames);
        Assert.True(info.Metrics["MAPE"] < 0.15, $"MAPE {info.Metrics["MAPE"]:F3} 未达到 0.15");

        var prediction = trainer.Predict(new MlFrame());
        Assert.Equal(7, prediction.Forecast.Length);
        Assert.Equal(7, prediction.ForecastLower.Length);
        Assert.All(prediction.Forecast, v => Assert.True(v > 0));
        for (var i = 0; i < prediction.Forecast.Length; i++)
        {
            Assert.True(prediction.ForecastLower[i] <= prediction.Forecast[i]);
            Assert.True(prediction.ForecastUpper[i] >= prediction.Forecast[i]);
        }
    }

    [Fact]
    [DisplayName("ARIMA预测带趋势序列的MAPE较低")]
    public void Arima_TrendSeries_ReasonableForecast()
    {
        var values = new Double[60];
        for (var i = 0; i < values.Length; i++) values[i] = 100 + 2 * i;
        var frame = CreateFrame(values);

        var trainer = new ForecastTrainer();
        var info = trainer.Train(frame, "Sales", new ForecastOptions
        {
            TimeColumn = "Day",
            Horizon = 5,
            Algorithm = ForecastAlgorithm.Arima,
            ArOrder = 2,
            DifferenceOrder = 1,
            ValidationRatio = 0.2,
        });

        Assert.True(info.Metrics["MAPE"] < 0.05, $"MAPE {info.Metrics["MAPE"]:F3} 未达到 0.05");

        var prediction = trainer.Predict(frame);
        for (var i = 0; i < prediction.Forecast.Length; i++)
        {
            var expected = 100 + 2 * (values.Length + i);
            Assert.InRange(prediction.Forecast[i], expected - 4, expected + 4);
        }
    }

    [Fact]
    [DisplayName("时序模型保存加载后预测保持一致")]
    public void Forecast_SaveAndLoad_ForecastMatches()
    {
        var values = CreateSeasonalSeries(60);
        var frame = CreateFrame(values);
        var trainer = new ForecastTrainer();
        trainer.Train(frame, "Sales", new ForecastOptions { TimeColumn = "Day", Horizon = 5, SeasonLength = 7 });

        using var ms = new MemoryStream();
        trainer.Model.Save(ms);
        ms.Position = 0;

        var model = new ForecastModel();
        model.Load(ms);
        var before = trainer.Predict(new MlFrame());
        var after = new ForecastPredictor(model).Predict(new MlFrame());
        Assert.Equal(before.Forecast, after.Forecast);
        Assert.Equal(5, model.Horizon);
    }

    [Fact]
    [DisplayName("时间列重复或样本过少时抛出异常")]
    public void Forecast_InvalidInput_Throws()
    {
        var frame = new MlFrame()
            .AddColumn("Day", [1, 2, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12])
            .AddColumn("Sales", new Double[12]);
        var trainer = new ForecastTrainer();
        Assert.Throws<ArgumentException>(() => trainer.Train(frame, "Sales", new ForecastOptions { TimeColumn = "Day", Horizon = 3 }));

        var tiny = new MlFrame().AddColumn("Sales", [1, 2, 3]);
        Assert.Throws<InvalidOperationException>(() => trainer.Train(tiny, "Sales", new ForecastOptions { Horizon = 2 }));
        Assert.Throws<KeyNotFoundException>(() => trainer.Train(frame, "Missing", new ForecastOptions { Horizon = 2 }));
    }

    [Fact]
    [DisplayName("时序指标计算MAPE与MASE")]
    public void TimeSeriesMetrics_KnownValues()
    {
        var metrics = TimeSeriesMetrics.Compute([100, 200, 300], [110, 190, 330], [90, 100, 200, 300], 1);

        Assert.Equal(50D / 3, metrics.MAE, 6);
        Assert.True(metrics.RMSE > 0);
        Assert.Equal((0.1 + 0.05 + 0.1) / 3, metrics.MAPE, 6);
        Assert.True(metrics.SMAPE > 0);
        Assert.True(metrics.MASE > 0);
        Assert.Equal(3, metrics.SampleCount);
    }

    [Fact]
    [DisplayName("滞后特征可还原自回归关系")]
    public void LagFeatureBuilder_AutoRegressiveRelation_Learned()
    {
        var values = new Double[100];
        values[0] = 1;
        for (var i = 1; i < values.Length; i++) values[i] = 2 * values[i - 1];
        var frame = new MlFrame().AddColumn("Sales", values);

        var supervised = LagFeatureBuilder.CreateSupervised(frame, "Sales", lags: 1);
        Assert.Equal(values.Length - 1, supervised.RowCount);
        Assert.Equal(["lag_1", "Sales"], supervised.ColumnNames);

        var trainer = new LinearRegressionTrainer();
        var info = trainer.Train(supervised, "Sales", new MlTrainerOptions { Task = MlTask.Regression, ValidationRatio = 0.2, L2Regularization = 0 });
        Assert.True(info.Metrics["R2"] > 0.99, $"R2 {info.Metrics["R2"]:F3} 未达到 0.99");
    }

    private static Double[] CreateSeasonalSeries(Int32 count)
    {
        var values = new Double[count];
        for (var i = 0; i < count; i++) values[i] = 100 + 1.5 * i + 10 * Math.Sin(i * 2 * Math.PI / 7);
        return values;
    }

    private static MlFrame CreateFrame(Double[] values)
    {
        var day = new Double[values.Length];
        for (var i = 0; i < day.Length; i++) day[i] = i + 1;

        return new MlFrame().AddColumn("Day", day).AddColumn("Sales", values);
    }
}
