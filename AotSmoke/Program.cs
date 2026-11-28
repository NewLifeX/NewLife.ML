using NewLife.ML;

// 冒烟目标：验证核心包在 NativeAOT 下可加载、可构造、可计算，不涉及 LightGBM 原生库
var frame = new MlFrame();
frame.AddColumn("Age", [18, 25, 32, 47]);
frame.AddColumn("Score", [0.2, 0.5, 0.8, 0.9]);
frame.AddColumn("Churn", [0, 0, 1, 1]);

Console.WriteLine($"{frame}");
Console.WriteLine($"Columns={frame.ColumnCount}, Rows={frame.RowCount}, First={frame.GetRow(0)[0]}");

var classification = ClassificationMetrics.Compute([0, 0, 1, 1], [0, 1, 1, 1]);
Console.WriteLine($"Accuracy={classification.Accuracy:F3}, F1={classification.F1:F3}, Matrix={classification.ConfusionMatrix.GetLength(0)}x{classification.ConfusionMatrix.GetLength(1)}");

var regression = RegressionMetrics.Compute([1, 2, 3], [1.1, 2.0, 2.9]);
Console.WriteLine($"MAE={regression.MAE:F3}, RMSE={regression.RMSE:F3}, R2={regression.R2:F3}");

Console.WriteLine("AotSmoke OK");
