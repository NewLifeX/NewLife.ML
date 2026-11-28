using System.ComponentModel;
using NewLife.ML;
using NewLife.ML.Algorithms;
using Xunit;

namespace XUnitTest;

/// <summary>时序增强测试</summary>
public class ForecastEnhancementTests
{
    [Fact]
    [DisplayName("STL分解识别季节强度")]
    public void Stl_DetectsSeasonality()
    {
        var values = new Double[70];
        for (var i = 0; i < values.Length; i++) values[i] = 10 + 0.1 * i + 2 * Math.Sin(i * 2 * Math.PI / 7);

        var result = MlStlDecomposition.Decompose(values, 7);

        Assert.Equal(7, result.Period);
        Assert.Equal(values.Length, result.Trend.Length);
        Assert.True(result.SeasonalStrength > 0.5, $"季节强度 {result.SeasonalStrength:F3}");
        Assert.Equal(result.Seasonal[0], result.Seasonal[7], 6);
    }

    [Fact]
    [DisplayName("变化点检测识别均值突变")]
    public void ChangePoint_DetectsMeanShift()
    {
        var values = new Double[40];
        for (var i = 0; i < values.Length; i++) values[i] = i < 20 ? 1 : 10;

        var points = MlChangePointDetector.Detect(values, minSegment: 5, threshold: 3);

        Assert.NotEmpty(points);
        Assert.InRange(points[0].Index, 19, 21);
        Assert.Equal(MlChangePointKind.Mean, points[0].Kind);
        Assert.True(points[0].After > points[0].Before);
    }

    [Fact]
    [DisplayName("变化点检测识别斜率变化")]
    public void ChangePoint_DetectsSlopeShift()
    {
        var values = new Double[80];
        for (var i = 0; i < values.Length; i++)
        {
            var noise = 0.05 * Math.Sin(i * 1.7);
            values[i] = i < 40 ? i + noise : 40 - (i - 40) * 0.5 + noise;
        }

        var points = MlChangePointDetector.Detect(values, minSegment: 5, threshold: 3);

        Assert.Contains(points, p => p.Kind == MlChangePointKind.Slope && Math.Abs(p.Index - 40) <= 2);
        var slope = points.First(p => p.Kind == MlChangePointKind.Slope);
        Assert.True(slope.After < slope.Before);
    }

    [Fact]
    [DisplayName("纯线性趋势不产生斜率变化点")]
    public void ChangePoint_LinearTrendStable()
    {
        var values = new Double[60];
        for (var i = 0; i < values.Length; i++) values[i] = i * 0.8 + 3;

        var points = MlChangePointDetector.Detect(values, minSegment: 5, threshold: 3);

        Assert.DoesNotContain(points, p => p.Kind == MlChangePointKind.Slope);
    }

    [Fact]
    [DisplayName("ARIMA自动定阶识别一阶自回归")]
    public void ArimaOrder_SelectsArOne()
    {
        var values = new Double[100];
        var rand = new Random(5);
        values[0] = 1;
        for (var i = 1; i < values.Length; i++) values[i] = 0.8 * values[i - 1] + rand.NextDouble() * 0.1;

        var order = MlArimaOrderSelector.Select(values);

        Assert.InRange(order.P, 1, 2);
        Assert.InRange(order.D, 0, 1);
        Assert.True(order.Aic < Double.MaxValue);
    }

    [Fact]
    [DisplayName("回测残差构造预测区间")]
    public void ForecastInterval_FromErrors()
    {
        var errors = new Double[] { -2, -1, 0, 1, 2, 3, -3 };
        var quantiles = MlForecastInterval.FromErrors(errors, 0.8);

        Assert.Equal(3, quantiles.Length);
        MlForecastInterval.Expand([10, 10, 10], quantiles, out var lower, out var upper);

        Assert.Equal(3, lower.Length);
        Assert.True(lower[0] < 10);
        Assert.True(upper[0] > 10);
        Assert.True(upper[2] - lower[2] > upper[0] - lower[0]);
    }

    [Fact]
    [DisplayName("面板预测按分组输出未来值")]
    public void PanelForecaster_PerGroup()
    {
        var frame = CreatePanelFrame();
        var options = new ForecastOptions
        {
            GroupColumn = "Store",
            TimeColumn = "Day",
            Horizon = 3,
            SeasonLength = 0,
            Algorithm = ForecastAlgorithm.ExponentialSmoothing,
            ValidationRatio = 0.2,
        };

        var forecaster = new MlPanelForecaster();
        var info = forecaster.Train(frame, "Sales", options);

        Assert.Equal(2, info.Metrics["Groups"]);
        var predictions = forecaster.Predict();
        Assert.Equal(2, predictions.Count);
        Assert.Equal(3, predictions[0].Forecast.Length);
        Assert.Equal(3, predictions[0].Lower.Length);
        Assert.Equal(1, predictions[0].Group);
        Assert.Equal(2, predictions[1].Group);
    }

    [Fact]
    [DisplayName("预测训练自动写入残差区间并支持自动定阶")]
    public void ForecastTrainer_AutoOrderAndInterval()
    {
        var frame = new MlFrame();
        var day = new Double[80];
        var sales = new Double[80];
        for (var i = 0; i < 80; i++)
        {
            day[i] = i + 1;
            sales[i] = 100 + i * 0.5;
        }
        frame.AddColumn("Day", day);
        frame.AddColumn("Sales", sales);

        var trainer = new ForecastTrainer();
        var info = trainer.Train(frame, "Sales", new ForecastOptions
        {
            TimeColumn = "Day",
            Horizon = 5,
            SeasonLength = 0,
            Algorithm = ForecastAlgorithm.Arima,
            AutoOrder = true,
        });

        Assert.Equal(3, info.ResidualQuantiles.Length);
        var prediction = trainer.Predict(new MlFrame());
        Assert.Equal(5, prediction.Forecast.Length);
        Assert.Equal(5, prediction.ForecastLower.Length);
        Assert.True(prediction.ForecastUpper[0] >= prediction.Forecast[0]);
        Assert.True(prediction.ForecastLower[0] <= prediction.Forecast[0]);
    }

    private static MlFrame CreatePanelFrame()
    {
        var frame = new MlFrame();
        var store = new Double[60];
        var day = new Double[60];
        var sales = new Double[60];
        for (var i = 0; i < 30; i++)
        {
            store[i] = 1;
            day[i] = i + 1;
            sales[i] = 100 + i;
        }
        for (var i = 0; i < 30; i++)
        {
            store[30 + i] = 2;
            day[30 + i] = i + 1;
            sales[30 + i] = 200 + i * 2;
        }
        frame.AddColumn("Store", store);
        frame.AddColumn("Day", day);
        frame.AddColumn("Sales", sales);

        return frame;
    }
}
