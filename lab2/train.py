import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置黑体
plt.rcParams['axes.unicode_minus'] = False     # 正常显示负号

# 读取500万行数据
data = pd.read_csv('train.csv',
                   parse_dates = ['pickup_datetime']).drop(columns = 'key')
data = data.dropna()  # 删除缺失值
print(f"负费用数量: {len(data[data['fare_amount'] < 0])}")
print(f"零费用数量: {len(data[data['fare_amount'] == 0])}")
print(f"超过100美元费用数量: {len(data[data['fare_amount'] > 100])}")

# 基于纽约出租车实际收费规则过滤
data = data[data['fare_amount'].between(left = 2.5, right = 100)]
print(f"经纬度处理前的数据维度：{data.shape}")
data = data.loc[data['pickup_latitude'].between(40, 42)]
data = data.loc[data['pickup_longitude'].between(-75, -72)]
data = data.loc[data['dropoff_latitude'].between(40, 42)]
data = data.loc[data['dropoff_longitude'].between(-75, -72)]
print(f"经纬度处理后的数据维度：{data.shape}")

print(f"移除异常乘客数（>6人）前的数据维度：{data.shape}")
data = data.loc[data['passenger_count'] < 6]
print(f"移除异常乘客数（>6人）后的数据维度：{data.shape}")

plt.figure(figsize=(10, 10))
sns.displot(data['fare_amount'])
plt.title('出租车费用分布')
plt.xlabel('费用（美元）')
plt.ylabel('密度')
plt.tight_layout()
plt.show()

# 绘制纽约地图上的上车位置
nyc_map = plt.imread('nyc_map.png')
BB = (-74.1, -73.7, 40.6, 40.85)

fig, ax = plt.subplots(1, 1, figsize=(10, 10))
ax.scatter(data.sample(10000)['pickup_longitude'],
           data.sample(10000)['pickup_latitude'],
           zorder=1, alpha=0.2, c='r', s=1)
ax.set_xlim((BB[0], BB[1]))
ax.set_ylim((BB[2], BB[3]))
ax.imshow(nyc_map, zorder=0, extent=BB)
plt.title('纽约出租车上车位置分布')
plt.show()

data['abs_lat_diff'] = (data['dropoff_latitude'] - data['pickup_latitude']).abs()
data['abs_lon_diff'] = (data['dropoff_longitude'] - data['pickup_longitude']).abs()

# 曼哈顿距离（相对）
def minkowski_distance(x1, x2, y1, y2, p):
    return ((abs(x2 - x1) ** p) + (abs(y2 - y1)) ** p) ** (1 / p)

data['manhattan'] = minkowski_distance(data['pickup_longitude'],
                                       data['dropoff_longitude'],
                                       data['pickup_latitude'],
                                       data['dropoff_latitude'], 1)


def haversine_np(lon1, lat1, lon2, lat2):
    R = 6378  # 地球半径（千米）

    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    km = R * c

    return km


data['haversine'] = haversine_np(data['pickup_longitude'], data['pickup_latitude'],
                                 data['dropoff_longitude'], data['dropoff_latitude'])


def extract_dateinfo(df, date_col, time=True):
    """从日期时间字段提取丰富的时间特征"""
    df = df.copy()
    fld = df[date_col]

    # 基础时间特征
    attr = ['Year', 'Month', 'Day', 'Dayofweek', 'Dayofyear', 'Hour', 'Minute', 'Second']
    for n in attr:
        df['pickup_' + n] = getattr(fld.dt, n.lower())

    # 分数时间特征（0-1范围）
    if time:
        df['pickup_frac_day'] = ((df['pickup_Hour']) +
                                 (df['pickup_Minute'] / 60) +
                                 (df['pickup_Second'] / 3600)) / 24
        df['pickup_frac_week'] = (df['pickup_Dayofweek'] + df['pickup_frac_day']) / 7
        df['pickup_frac_year'] = (df['pickup_Dayofyear'] + df['pickup_frac_day']) / 365

    return df


data = extract_dateinfo(data, 'pickup_datetime')


corrs = data.select_dtypes(include=[np.number]).corr()
plt.figure(figsize=(12, 8))
corrs['fare_amount'].sort_values().plot.bar(color='b')
plt.title('特征与费用的相关性')
plt.xlabel('特征')
plt.ylabel('相关系数')
plt.show()

# 添加费用分箱用于分层抽样
data['fare-bin'] = pd.cut(data['fare_amount'], bins=list(range(0, 50, 5))).astype(str)

# 分层分割训练集和验证集
X_train, X_valid, y_train, y_valid = train_test_split(
    data, np.array(data['fare_amount']),
    stratify=data['fare-bin'],
    random_state=100,
    test_size=10_000
)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# 基础特征集
basic_features = ['abs_lat_diff', 'abs_lon_diff', 'passenger_count']

# 训练线性回归
lr = LinearRegression()
lr.fit(X_train[basic_features], y_train)


# 评估函数

def evaluate(model, features, X_train, X_valid, y_train, y_valid):
    train_pred = model.predict(X_train[features])
    valid_pred = model.predict(X_valid[features])

    train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
    valid_rmse = np.sqrt(mean_squared_error(y_valid, valid_pred))

    # 这里计算百分比误差
    train_ape = abs((y_train - train_pred) / y_train)
    valid_ape = abs((y_valid - valid_pred) / y_valid)

    # 将0分母的设置为0
    train_ape[train_ape == np.inf] = 0
    train_ape[train_ape == -np.inf] = 0
    valid_ape[valid_ape == np.inf] = 0
    valid_ape[valid_ape == -np.inf] = 0

    train_mape = 100 * np.mean(train_ape)
    valid_mape = 100 * np.mean(valid_ape)

    print(f'训练集RMSE: {train_rmse:.2f}')
    print(f'验证集RMSE: {valid_rmse:.2f}')
    print(f'训练集平均绝对百分比误差: {train_mape:.2f}%')
    print(f'验证集平均绝对百分比误差: {valid_mape:.2f}%')
    return train_rmse, train_mape, valid_rmse, valid_mape


# 评估基线模型
train_rmse, train_mape, valid_rmse, valid_mape = evaluate(lr, basic_features, X_train, X_valid, y_train, y_valid)

from sklearn.ensemble import RandomForestRegressor

# 定义特征集合
features = ['haversine', 'abs_lat_diff', 'abs_lon_diff', 'passenger_count',
            'pickup_latitude', 'pickup_longitude',
            'dropoff_latitude', 'dropoff_longitude',
            'pickup_frac_day', 'pickup_frac_week',
            'pickup_frac_year']

# 训练随机森林
rf = RandomForestRegressor(
    n_estimators=20,
    max_depth=20,
    n_jobs=-1,
    random_state=100
)
rf.fit(X_train[features], y_train)

# 评估随机森林
rf_train_rmse, rf_train_mape, rf_valid_rmse, rf_valid_mape = evaluate(rf, features, X_train, X_valid, y_train, y_valid)
# 提取特征重要性
feature_importance = pd.DataFrame({
    'feature': features,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

# 可视化特征重要性
plt.figure(figsize=(10, 6))
plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.xlabel('特征重要性')
plt.title('随机森林特征重要性排序')
plt.gca().invert_yaxis()
plt.show()

from sklearn.model_selection import RandomizedSearchCV

# 超参数网格
param_grid = {
    'n_estimators': np.linspace(10, 100).astype(int),
    'max_depth': [None] + list(np.linspace(5, 30).astype(int)),
    'max_features': [1.0, 'sqrt', None] + list(np.arange(0.5, 1, 0.1)),
    'min_samples_split': [2, 5, 10],
}

# 随机搜索
rs = RandomizedSearchCV(
    RandomForestRegressor(random_state=100),
    param_grid,
    n_jobs=-1,
    scoring='neg_mean_absolute_error',
    cv=3,
    n_iter=50,
    verbose=1,
    random_state=100
)

# 在小样本上搜索最佳参数
tune_data = data.sample(10_000, random_state=100)
rs.fit(tune_data[features], tune_data['fare_amount'])

# 最佳模型
best_rf = rs.best_estimator_
print(f"最佳参数: {rs.best_params_}")
print(f"最佳分数: {-rs.best_score_:.2f}")

# ==========================================
# 进阶模型：XGBoost 训练与评估
# ==========================================
import xgboost as xgb

# 提示：如果你本地有 NVIDIA 显卡并且想开启 GPU 加速，
# 可以把下面的 tree_method 设置为 'hist'，并解除 device='cuda' 的注释
xgb_model = xgb.XGBRegressor(
    n_estimators=300,  # 迭代次数（树的个数）
    learning_rate=0.1,  # 学习率
    max_depth=8,  # 树的最大深度
    subsample=0.8,  # 样本采样率（防止过拟合）
    colsample_bytree=0.8,  # 特征采样率
    tree_method='hist',  # 直方图算法，大幅加快CPU和GPU下的训练速度
    device='cuda',         # <--- 如果有GPU，取消这行注释
    random_state=100,
    n_jobs=-1  # 使用所有CPU核心
)

print("\n开始训练 XGBoost 模型 (可能需要几十秒到几分钟，请稍候)...")
xgb_model.fit(X_train[features], y_train)

print("\nXGBoost 模型评估结果:")
xgb_train_rmse, xgb_train_mape, xgb_valid_rmse, xgb_valid_mape = evaluate(
    xgb_model, features, X_train, X_valid, y_train, y_valid
)

# ==========================================
# 终极对比：生成对比表格与可视化柱状图
# ==========================================

# 1. 整理并在控制台打印数据表格
results_df = pd.DataFrame({
    '模型名称': ['线性回归 (Baseline)', '随机森林 (RF)', 'XGBoost'],
    '训练集 RMSE': [train_rmse, rf_train_rmse, xgb_train_rmse],
    '验证集 RMSE': [valid_rmse, rf_valid_rmse, xgb_valid_rmse],
    '训练集 MAPE(%)': [train_mape, rf_train_mape, xgb_train_mape],
    '验证集 MAPE(%)': [valid_mape, rf_valid_mape, xgb_valid_mape]
})

print("\n=== 模型效果终极对比表 ===")
print(results_df.to_string(index=False))

# 2. 绘制高大上的双 Y 轴对比柱状图，直接截图用于 PPT
plt.figure(figsize=(10, 6))

x = np.arange(len(results_df['模型名称']))
width = 0.35  # 柱子的宽度

fig, ax1 = plt.subplots(figsize=(10, 6))

# 绘制左轴：验证集 RMSE (蓝色)
bars1 = ax1.bar(x - width / 2, results_df['验证集 RMSE'], width, label='验证集 RMSE (美元)', color='#4C72B0')
ax1.set_ylabel('RMSE (美元)', color='#4C72B0', fontsize=12)
ax1.tick_params(axis='y', labelcolor='#4C72B0')

# 实例化共享X轴的第二个Y轴，绘制右轴：验证集 MAPE (红色)
ax2 = ax1.twinx()
bars2 = ax2.bar(x + width / 2, results_df['验证集 MAPE(%)'], width, label='验证集 MAPE (%)', color='#C44E52')
ax2.set_ylabel('MAPE (%) - 相对误差', color='#C44E52', fontsize=12)
ax2.tick_params(axis='y', labelcolor='#C44E52')

# 设置X轴标签
ax1.set_xticks(x)
ax1.set_xticklabels(results_df['模型名称'], fontsize=11)
plt.title('纽约出租车计费预测：不同模型验证集效果对比', fontsize=14, pad=15)

# 汇总图例
lines_labels = [ax.get_legend_handles_labels() for ax in [ax1, ax2]]
lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
fig.legend(lines, labels, loc="upper right", bbox_to_anchor=(0.9, 0.88))

# 在柱子上添加具体的数值标签，方便老师直接看数据
for bar in bars1:
    yval = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2, yval + 0.05, f'{yval:.2f}', ha='center', va='bottom', color='#4C72B0',
             fontweight='bold')

for bar in bars2:
    yval = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2, yval + 0.2, f'{yval:.2f}%', ha='center', va='bottom', color='#C44E52',
             fontweight='bold')

plt.tight_layout()
plt.show()

# ==========================================
# 结果展示：真实费用 vs 预测费用 抽样对比
# ==========================================

# 让训练好的 XGBoost 模型对验证集的所有特征进行预测
final_predictions = xgb_model.predict(X_valid[features])

# 构建一个对比表格，这里我们随机抽取 15 条数据来展示
# 为了保证每次抽样结果一致，设置了 random_state
comparison_df = pd.DataFrame({
    '真实车费 (美元)': y_valid,
    'XGBoost预测车费 (美元)': final_predictions,
    '绝对误差 (美元)': np.abs(y_valid - final_predictions)
}).sample(15, random_state=42)

# 保留两位小数，让金额看起来更真实
comparison_df = comparison_df.round(2)

print("\n=== 验证集预测结果抽样展示 ===")
print(comparison_df.to_string(index=False))

# ==========================================
# 终极输出：对无标签测试集进行预测并导出 CSV
# ==========================================

# 1. 读取测试集
test_data = pd.read_csv('test.csv', parse_dates=['pickup_datetime'])
# 保存好 key，因为最后提交需要
test_keys = test_data['key']

# 2. 特征工程 (必须和训练集一模一样)
test_data['abs_lat_diff'] = (test_data['dropoff_latitude'] - test_data['pickup_latitude']).abs()
test_data['abs_lon_diff'] = (test_data['dropoff_longitude'] - test_data['pickup_longitude']).abs()
test_data['haversine'] = haversine_np(test_data['pickup_longitude'], test_data['pickup_latitude'],
                                      test_data['dropoff_longitude'], test_data['dropoff_latitude'])
test_data = extract_dateinfo(test_data, 'pickup_datetime')

# 3. 使用表现最好的模型进行最终预测
test_predictions = xgb_model.predict(test_data[features])

# 4. 按照 Kaggle 要求的格式生成提交文件
submission = pd.DataFrame({
    'key': test_keys,
    'fare_amount': test_predictions
})

# 导出为 CSV 文件
submission.to_csv('my_taxi_fare_submission.csv', index=False)
print("\n预测完成！已成功导出 my_taxi_fare_submission.csv 文件，可以在当前项目文件夹中查看。")