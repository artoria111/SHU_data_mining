import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

player_kda = pd.read_csv("2020 KPL 选手数据 KDA数据.csv", encoding='ANSI')
player_contribution = pd.read_csv("2020 KPL 选手数据 能力与团队贡献.csv", encoding='ANSI')
team_data = pd.read_csv("2020KPL 战队数据.csv", encoding='ANSI')
hero_attr = pd.read_csv("all_hero_init_attr.csv", encoding='ANSI')

# 2. Merge Player Data
player_df = pd.merge(player_kda, player_contribution, on=['名次', '选手'], how='inner')

# Clean percentage strings to floats
def percent_to_float(x):
    if isinstance(x, str) and '%' in x:
        return float(x.replace('%', '')) / 100
    return float(x)

percent_cols = ['参团率', '输出占比', '承伤占比', '经济占比']
for col in percent_cols:
    player_df[col] = player_df[col].apply(percent_to_float)

# 3. K-Means Clustering on Players (Find the 5 Roles)
features = ['分均输出', '分均承伤', '分均经济', '参团率', '场均击杀', '场均助攻', '场均死亡']
X = player_df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=5, random_state=42)
player_df['Cluster'] = kmeans.fit_predict(X_scaled)

cluster_centers = scaler.inverse_transform(kmeans.cluster_centers_)
cluster_df = pd.DataFrame(cluster_centers, columns=features)
print("Cluster Centers:")
print(cluster_df)

# Plot: Damage vs Damage Taken, colored by cluster
plt.figure(figsize=(10, 6))
sns.scatterplot(data=player_df, x='分均输出', y='分均承伤', hue='Cluster', palette='Set1', s=100)
plt.title("选手位置分类: 分均输出 VS 分均承伤")
plt.xlabel("分均输出")
plt.ylabel("分均承伤")
plt.legend(title="Cluster")
plt.savefig('player_clusters.png')
plt.close()

# 4. Team Success Correlation
# Using 名次 (Rank) as the target variable (lower is better)
team_numeric = team_data.copy()
for col in team_numeric.columns:
    if team_numeric[col].dtype == object:
        try:
            team_numeric[col] = team_numeric[col].apply(percent_to_float)
        except:
            team_numeric.drop(columns=[col], inplace=True)

corr = team_numeric.corr()[['名次']].sort_values(by='名次')
print("\nCorrelation with Team Rank (Negative means higher value -> better rank):")
print(corr)

# Save team correlation plot
plt.figure(figsize=(8, 10))
sns.barplot(x=corr['名次'].values, y=corr.index, palette='coolwarm')
plt.title("团队排名与团队指标的相关性")
plt.xlabel("相关系数")
plt.savefig('team_corr.png')
plt.close()