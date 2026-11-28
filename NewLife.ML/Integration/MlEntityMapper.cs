using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Reflection;

namespace NewLife.ML;

/// <summary>实体与特征容器互转</summary>
/// <remarks>
/// XCode 实体或普通对象的属性都是普通 .NET 属性，因此按属性反射取列即可，无需引用 XCode 运行时。
/// 数值与布尔直接转换，日期取 Unix 秒，字符串按首次出现顺序编码为序号；空值记为 NaN。
/// 写回走属性 setter，能够触发 XCode 的脏数据标记，保证 Update 生效。
/// </remarks>
/// <example>
/// <code>
/// var frame = MlEntityMapper.ToMlFrame(customers, "Age", "Spend", "City");
/// var predictions = predictor.PredictBatch(frame);
/// MlEntityMapper.WriteBack(customers, predictions, "ChurnScore", p => p.GetScore(1));
/// </code>
/// </example>
public static class MlEntityMapper
{
    /// <summary>把实体列表转换为特征容器</summary>
    /// <param name="entities">实体列表</param>
    /// <param name="fields">要转换的属性名，为空表示全部可读属性</param>
    /// <returns>列式特征容器</returns>
    public static MlFrame ToMlFrame<[DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicProperties)] T>(IEnumerable<T> entities, params String[] fields)
    {
        if (entities == null) throw new ArgumentNullException(nameof(entities));

        var list = entities as IList<T> ?? entities.ToList();
        var properties = ResolveProperties<T>(fields);
        if (properties.Count == 0) throw new InvalidOperationException("没有可转换的属性");

        var frame = new MlFrame();
        foreach (var property in properties)
        {
            var values = new Double[list.Count];
            var categories = new Dictionary<String, Double>(StringComparer.Ordinal);
            for (var i = 0; i < list.Count; i++) values[i] = ConvertValue(property.GetValue(list[i], null), categories);
            frame.AddColumn(property.Name, values);
        }

        return frame;
    }

    /// <summary>把预测结果写回实体属性</summary>
    /// <param name="entities">实体列表，顺序与预测结果一致</param>
    /// <param name="predictions">预测结果</param>
    /// <param name="propertyName">要写入的属性名</param>
    /// <param name="selector">从预测结果取值，默认取 <see cref="MlPrediction.Value"/></param>
    /// <returns>写入的实体数</returns>
    public static Int32 WriteBack<[DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicProperties)] T>(IList<T> entities, IList<MlPrediction> predictions, String propertyName, Func<MlPrediction, Double> selector = null)
    {
        if (entities == null) throw new ArgumentNullException(nameof(entities));
        if (predictions == null) throw new ArgumentNullException(nameof(predictions));
        if (propertyName == null) throw new ArgumentNullException(nameof(propertyName));
        if (entities.Count != predictions.Count) throw new ArgumentException("实体数与预测结果数不一致", nameof(predictions));

        var property = ResolveProperty<T>(propertyName, mustWrite: true);
        selector ??= p => p.Value;
        for (var i = 0; i < entities.Count; i++)
        {
            var value = selector(predictions[i]);
            property.SetValue(entities[i], ConvertBack(value, property.PropertyType), null);
        }

        return entities.Count;
    }

    private static List<PropertyInfo> ResolveProperties<[DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicProperties)] T>(String[] fields)
    {
        var all = new List<PropertyInfo>();
        foreach (var property in typeof(T).GetProperties(BindingFlags.Public | BindingFlags.Instance))
        {
            if (!property.CanRead || property.GetIndexParameters().Length > 0) continue;

            all.Add(property);
        }

        if (fields == null || fields.Length == 0) return all;

        var result = new List<PropertyInfo>(fields.Length);
        foreach (var name in fields)
        {
            var property = all.FirstOrDefault(p => String.Equals(p.Name, name, StringComparison.OrdinalIgnoreCase))
                ?? throw new ArgumentException($"实体[{typeof(T).Name}]不存在可读属性[{name}]", nameof(fields));
            result.Add(property);
        }

        return result;
    }

    private static PropertyInfo ResolveProperty<[DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicProperties)] T>(String name, Boolean mustWrite)
    {
        var property = typeof(T).GetProperties(BindingFlags.Public | BindingFlags.Instance)
            .FirstOrDefault(p => String.Equals(p.Name, name, StringComparison.OrdinalIgnoreCase) && (!mustWrite || p.CanWrite));

        return property ?? throw new ArgumentException($"实体[{typeof(T).Name}]不存在{(mustWrite ? "可写" : "可读")}属性[{name}]", nameof(name));
    }

    private static Double ConvertValue(Object value, Dictionary<String, Double> categories)
    {
        if (value == null || value == DBNull.Value) return Double.NaN;
        if (value is Boolean flag) return flag ? 1 : 0;
        if (value is DateTime time) return (time.ToUniversalTime() - new DateTime(1970, 1, 1, 0, 0, 0, DateTimeKind.Utc)).TotalSeconds;
        if (value is String text)
        {
            if (!categories.TryGetValue(text, out var code))
            {
                code = categories.Count;
                categories[text] = code;
            }

            return code;
        }
        if (value is Enum) return Convert.ToDouble(value, CultureInfo.InvariantCulture);
        if (value is IConvertible)
        {
            try
            {
                return Convert.ToDouble(value, CultureInfo.InvariantCulture);
            }
            catch (FormatException)
            {
                // 非数值类型退回字符串编码
            }
            catch (InvalidCastException)
            {
            }
        }

        var key = value.ToString() ?? "";
        if (!categories.TryGetValue(key, out var result))
        {
            result = categories.Count;
            categories[key] = result;
        }

        return result;
    }

    private static Object ConvertBack(Double value, Type type)
    {
        var target = Nullable.GetUnderlyingType(type) ?? type;
        if (target == typeof(Double)) return value;
        if (target == typeof(Single)) return (Single)value;
        if (target == typeof(Decimal)) return (Decimal)value;
        if (target == typeof(Int32)) return (Int32)Math.Round(value);
        if (target == typeof(Int64)) return (Int64)Math.Round(value);
        if (target == typeof(Boolean)) return value >= 0.5;
        if (target == typeof(String)) return value.ToString(CultureInfo.InvariantCulture);

        return Convert.ChangeType(value, target, CultureInfo.InvariantCulture);
    }
}
