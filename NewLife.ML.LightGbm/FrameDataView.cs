using System.Collections.Generic;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace NewLife.ML.LightGbm;

/// <summary>把 <see cref="MlFrame"/> 适配为 ML.NET 的 <see cref="IDataView"/></summary>
/// <remarks>
/// ML.NET 自带的 ArrayDataViewBuilder 为内部类型，这里自行实现只读数据视图，
/// 从而完全掌控列类型：二分类标签用 Boolean、多分类标签用 Key、回归标签用 Single，特征统一为 Single 向量。
/// </remarks>
internal sealed class FrameDataView : IDataView
{
    private readonly Single[][] _features;
    private readonly Boolean[] _boolLabels;
    private readonly Single[] _floatLabels;
    private readonly UInt32[] _keyLabels;
    private readonly Single[] _weights;
    private readonly UInt32[] _groups;

    /// <summary>数据视图架构</summary>
    public DataViewSchema Schema { get; }

    /// <summary>是否支持乱序读取，本视图按固定顺序返回</summary>
    public Boolean CanShuffle => false;

    private FrameDataView(Single[][] features, Boolean[] boolLabels, Single[] floatLabels, UInt32[] keyLabels, Int32 classCount, Single[] weights, UInt32[] groups)
    {
        _features = features;
        _boolLabels = boolLabels;
        _floatLabels = floatLabels;
        _keyLabels = keyLabels;
        _weights = weights;
        _groups = groups;

        var builder = new DataViewSchema.Builder();
        if (boolLabels != null)
            builder.AddColumn("Label", BooleanDataViewType.Instance);
        else if (keyLabels != null)
            builder.AddColumn("Label", new KeyDataViewType(typeof(UInt32), classCount));
        else
            builder.AddColumn("Label", NumberDataViewType.Single);

        builder.AddColumn("Features", new VectorDataViewType(NumberDataViewType.Single, features.Length > 0 ? features[0].Length : 0));
        if (weights != null) builder.AddColumn("Weight", NumberDataViewType.Single);
        if (groups != null) builder.AddColumn("GroupId", NumberDataViewType.UInt32);
        Schema = builder.ToSchema();
    }

    /// <summary>按行号集合构建数据视图</summary>
    /// <param name="frame">样本容器</param>
    /// <param name="featureNames">特征列名，决定输入向量顺序</param>
    /// <param name="labels">标签值，为空时写入占位标签，供只有特征的预测场景使用</param>
    /// <param name="task">任务类型，决定标签列的数据类型</param>
    /// <param name="classCount">多分类类别数</param>
    /// <param name="rows">行号集合，为空表示全部行</param>
    /// <param name="weights">样本权重，为空表示不加权</param>
    /// <param name="groups">分组编号，为空表示非排序任务</param>
    /// <returns>数据视图</returns>
    public static FrameDataView Create(MlFrame frame, String[] featureNames, Double[] labels, MlTask task, Int32 classCount, IList<Int32> rows = null, Double[] weights = null, Double[] groups = null)
    {
        var count = rows?.Count ?? frame.RowCount;
        var features = new Single[count][];
        var columns = new Double[featureNames.Length][];
        for (var i = 0; i < featureNames.Length; i++) columns[i] = frame.GetColumn(featureNames[i]);

        for (var r = 0; r < count; r++)
        {
            var row = rows?[r] ?? r;
            var values = new Single[featureNames.Length];
            for (var i = 0; i < values.Length; i++) values[i] = (Single)columns[i][row];
            features[r] = values;
        }

        Boolean[] bools = null;
        Single[] floats = null;
        UInt32[] keys = null;
        if (task == MlTask.BinaryClassification)
        {
            bools = new Boolean[count];
            for (var r = 0; r < count; r++)
            {
                var index = rows?[r] ?? r;
                bools[r] = labels != null && labels[index] > 0.5;
            }
        }
        else if (task == MlTask.MulticlassClassification)
        {
            keys = new UInt32[count];
            for (var r = 0; r < count; r++)
            {
                var index = rows?[r] ?? r;
                // Key 从 1 开始，类别序号 0 对应 Key 1
                keys[r] = labels != null ? (UInt32)((Int32)labels[index] + 1) : 1U;
            }
        }
        else
        {
            floats = new Single[count];
            for (var r = 0; r < count; r++)
            {
                var index = rows?[r] ?? r;
                floats[r] = labels != null ? (Single)labels[index] : 0;
            }
        }

        Single[] weightValues = null;
        if (weights != null)
        {
            weightValues = new Single[count];
            for (var r = 0; r < count; r++)
            {
                var index = rows?[r] ?? r;
                weightValues[r] = (Single)weights[index];
            }
        }

        UInt32[] groupValues = null;
        if (groups != null)
        {
            groupValues = new UInt32[count];
            for (var r = 0; r < count; r++)
            {
                var index = rows?[r] ?? r;
                groupValues[r] = (UInt32)(Int32)groups[index];
            }
        }

        return new FrameDataView(features, bools, floats, keys, classCount, weightValues, groupValues);
    }

    /// <summary>获取行数</summary>
    /// <returns>行数</returns>
    public Int64? GetRowCount() => _features.Length;

    /// <summary>获取行游标</summary>
    /// <param name="columnsNeeded">需要的列，null 表示全部列</param>
    /// <param name="rand">随机数，本视图忽略</param>
    /// <returns>行游标</returns>
    public DataViewRowCursor GetRowCursor(IEnumerable<DataViewSchema.Column> columnsNeeded, Random rand = null) => new Cursor(this);

    /// <summary>获取分行游标集合，本视图不支持并行，返回单个游标</summary>
    /// <param name="columnsNeeded">需要的列</param>
    /// <param name="n">期望的游标数</param>
    /// <param name="rand">随机数，本视图忽略</param>
    /// <returns>行游标数组</returns>
    public DataViewRowCursor[] GetRowCursorSet(IEnumerable<DataViewSchema.Column> columnsNeeded, Int32 n, Random rand = null) => [new Cursor(this)];

    private sealed class Cursor : DataViewRowCursor
    {
        private readonly FrameDataView _view;
        private Int64 _position = -1;

        public Cursor(FrameDataView view) => _view = view;

        public override DataViewSchema Schema => _view.Schema;

        public override Int64 Position => _position;

        public override Int64 Batch => 0;

        public override Boolean IsColumnActive(DataViewSchema.Column column) => true;

        public override ValueGetter<TValue> GetGetter<TValue>(DataViewSchema.Column column)
        {
            if (column.Name == "Label")
            {
                if (_view._boolLabels != null)
                {
                    var values = _view._boolLabels;
                    return (ref TValue value) => value = (TValue)(Object)values[_position];
                }
                if (_view._keyLabels != null)
                {
                    var values = _view._keyLabels;
                    return (ref TValue value) => value = (TValue)(Object)values[_position];
                }

                var floats = _view._floatLabels;
                return (ref TValue value) => value = (TValue)(Object)floats[_position];
            }

            if (column.Name == "Weight")
            {
                var values = _view._weights;
                return (ref TValue value) => value = (TValue)(Object)values[_position];
            }

            if (column.Name == "GroupId")
            {
                var values = _view._groups;
                return (ref TValue value) => value = (TValue)(Object)values[_position];
            }

            var rows = _view._features;
            return (ref TValue value) =>
            {
                var row = rows[_position];
                value = (TValue)(Object)new VBuffer<Single>(row.Length, row);
            };
        }

        public override ValueGetter<DataViewRowId> GetIdGetter() => (ref DataViewRowId value) => value = new DataViewRowId((UInt64)_position, 0);

        public override Boolean MoveNext() => ++_position < _view._features.Length;
    }
}
