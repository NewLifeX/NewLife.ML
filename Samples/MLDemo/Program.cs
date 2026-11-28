using NewLife.ML;
using NewLife.ML.LightGbm;

Console.WriteLine("===== 鸢尾花三分类（合成数据） =====");
var iris = CreateIrisFrame(120);
var trainer = new LightGbmTrainer();
var info = trainer.Train(iris, "Species", new MlTrainerOptions
{
    Task = MlTask.MulticlassClassification,
    LabelNames = ["Setosa", "Versicolor", "Virginica"],
    ValidationRatio = 0.2,
    MaximumIterations = 80,
    LearningRate = 0.3,
    NumberOfLeaves = 15,
    MinimumExampleCountPerLeaf = 3,
});
Print(info);

var sample = new MlFrame()
    .AddColumn("SepalLength", [5.0])
    .AddColumn("SepalWidth", [3.4])
    .AddColumn("PetalLength", [1.5])
    .AddColumn("PetalWidth", [0.2]);
var prediction = trainer.Predict(sample);
Console.WriteLine($"单条预测：类别={prediction.Label}({info.LabelNames[prediction.Label]})，概率={prediction.GetScore(prediction.Label):F3}");

Console.WriteLine();
Console.WriteLine("===== 线性回归 y = 2x + 1（合成数据） =====");
var linear = CreateLinearFrame(200);
var regressor = new LightGbmTrainer();
var regressionInfo = regressor.Train(linear, "Y", new MlTrainerOptions
{
    Task = MlTask.Regression,
    ValidationRatio = 0.2,
    MaximumIterations = 100,
    LearningRate = 0.2,
    NumberOfLeaves = 31,
    MinimumExampleCountPerLeaf = 5,
});
Print(regressionInfo);

var x = 3.0;
var test = new MlFrame().AddColumn("X", [x]);
var value = regressor.Predict(test).Value;
Console.WriteLine($"x={x:F1} 预测 y={value:F3}，理论值={2 * x + 1:F3}");

static void Print(MlModelInfo info)
{
    Console.WriteLine($"模型：{info.Name}，任务：{info.Task}，版本：{info.Version}");
    Console.WriteLine($"特征：{String.Join(", ", info.FeatureNames)}");
    Console.WriteLine($"标签：{(info.LabelNames.Length > 0 ? String.Join(", ", info.LabelNames) : "-")}");
    foreach (var item in info.Metrics) Console.WriteLine($"  {item.Key} = {item.Value:F4}");
}

static MlFrame CreateIrisFrame(Int32 perClass)
{
    // 三类鸢尾花的近似中心，叠加小幅随机扰动
    Double[][] centers =
    [
        [5.0, 3.4, 1.5, 0.2],
        [5.9, 2.8, 4.3, 1.3],
        [6.6, 3.0, 5.6, 2.0],
    ];
    var names = new[] { "SepalLength", "SepalWidth", "PetalLength", "PetalWidth" };
    var rand = new Random(20261128);
    var count = perClass * centers.Length;
    var columns = new Double[names.Length][];
    for (var i = 0; i < columns.Length; i++) columns[i] = new Double[count];
    var labels = new Double[count];

    var row = 0;
    for (var c = 0; c < centers.Length; c++)
    {
        for (var k = 0; k < perClass; k++)
        {
            for (var i = 0; i < names.Length; i++) columns[i][row] = centers[c][i] + rand.NextDouble() * 0.3 - 0.15;
            labels[row] = c;
            row++;
        }
    }

    var frame = new MlFrame();
    for (var i = 0; i < names.Length; i++) frame.AddColumn(names[i], columns[i]);

    return frame.AddColumn("Species", labels);
}

static MlFrame CreateLinearFrame(Int32 count)
{
    var rand = new Random(20261128);
    var x = new Double[count];
    var y = new Double[count];
    for (var i = 0; i < count; i++)
    {
        x[i] = rand.NextDouble() * 10 - 5;
        y[i] = 2 * x[i] + 1;
    }

    return new MlFrame().AddColumn("X", x).AddColumn("Y", y);
}
