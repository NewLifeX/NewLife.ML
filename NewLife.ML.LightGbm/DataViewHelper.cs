using System.Collections.Generic;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace NewLife.ML.LightGbm;

/// <summary>数据视图列读取辅助</summary>
internal static class DataViewHelper
{
    /// <summary>读取标量列，列不存在时返回 null</summary>
    /// <param name="view">数据视图</param>
    /// <param name="name">列名</param>
    /// <returns>列值数组</returns>
    public static T[] ReadColumn<T>(IDataView view, String name)
    {
        var column = view.Schema.GetColumnOrNull(name);
        if (column == null) return null;

        var col = column.Value;
        var list = new List<T>();
        using var cursor = view.GetRowCursor([col]);
        var getter = cursor.GetGetter<T>(col);
        var value = default(T);
        while (cursor.MoveNext())
        {
            getter(ref value);
            list.Add(value);
        }

        return list.ToArray();
    }

    /// <summary>读取向量列并展开为稠密数组，列不存在时返回 null</summary>
    /// <param name="view">数据视图</param>
    /// <param name="name">列名</param>
    /// <returns>每行一个数组</returns>
    public static Single[][] ReadVector(IDataView view, String name)
    {
        var column = view.Schema.GetColumnOrNull(name);
        if (column == null) return null;

        var col = column.Value;
        var list = new List<Single[]>();
        using var cursor = view.GetRowCursor([col]);
        var getter = cursor.GetGetter<VBuffer<Single>>(col);
        var value = default(VBuffer<Single>);
        while (cursor.MoveNext())
        {
            getter(ref value);
            list.Add([.. value.DenseValues()]);
        }

        return list.ToArray();
    }
}
