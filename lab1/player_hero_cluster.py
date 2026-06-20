import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

player_df = pd.read_csv("2020 KPL 选手数据 KDA数据.csv", encoding='ANSI')
player_contribution = pd.read_csv("2020 KPL 选手数据 能力与团队贡献.csv", encoding='ANSI')
hero_attr = pd.read_csv("all_hero_init_attr.csv", encoding='ANSI')

player_df = pd.merge(player_df, player_contribution, on=['名次', '选手'], how='inner')

def percent_to_float(x):
    if isinstance(x, str) and '%' in x:
        return float(x.replace('%', '')) / 100
    return float(x)
for col in ['参团率', '输出占比', '承伤占比', '经济占比']:
    player_df[col] = player_df[col].apply(percent_to_float)

features = ['分均输出', '分均承伤', '分均经济', '参团率', '场均击杀', '场均助攻', '场均死亡']
X = player_df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
kmeans = KMeans(n_clusters=5, random_state=42)
player_df['Cluster'] = kmeans.fit_predict(X_scaled)

print("Players in Cluster 4 (Outlier?):")
print(player_df[player_df['Cluster'] == 4][['选手', '战队', '分均输出', '参团率', '场均击杀']])

# Hero Archetypes
hero_features = ['最大生命', '最大法力', '物理攻击', '法术攻击', '物理防御', '法术防御', '移速', '生命回复', '法力回复', '上手难度']
hero_clean = hero_attr.copy()
for f in hero_features:
    hero_clean[f] = pd.to_numeric(hero_clean[f], errors='coerce').fillna(0)

hero_scaler = StandardScaler()
H_scaled = hero_scaler.fit_transform(hero_clean[hero_features])
hkmeans = KMeans(n_clusters=4, random_state=42)
hero_clean['Role_Cluster'] = hkmeans.fit_predict(H_scaled)

# Plot Hero PCA
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
H_pca = pca.fit_transform(H_scaled)
hero_clean['PCA1'] = H_pca[:, 0]
hero_clean['PCA2'] = H_pca[:, 1]

plt.figure(figsize=(10, 8))
sns.scatterplot(data=hero_clean, x='PCA1', y='PCA2', hue='Role_Cluster', palette='bright', s=80)
plt.title("英雄基础数据分析")
plt.savefig('hero_pca.png')
plt.close()

# Print average stats for hero clusters
hero_cluster_stats = hero_clean.groupby('Role_Cluster')[hero_features].mean()
print("\nHero Cluster Stats:")
print(hero_cluster_stats)

# ==========================================
# 选手位置“AI 鉴定器” (追加在聚类代码之后)
# ==========================================

# 1. 给聚类结果贴上人类能看懂的标签（基于之前的分析）
cluster_labels = {
    0: "核心C位 (野核/发育路：高经济、高输出)",
    1: "吃草挤奶 (游走辅助位：极低经济、极高承伤)",
    2: "输出机器 (中单法师：高输出、极低承伤)",
    3: "抗压前排 (战坦边/蓝领野：高承伤、中等输出)",
    4: "数据异常怪物 (极少场次造就的离群点)"
}

player_df['AI_定位'] = player_df['Cluster'].map(cluster_labels)


# 2. 定义查询函数
def check_player_role(player_name):
    """
    输入选手ID，返回AI对他的位置判定和核心数据
    """
    # 查找选手
    target = player_df[player_df['选手'] == player_name]

    if target.empty:
        print(f"❌ 找不到选手：{player_name}，请检查名字是否拼写正确（包含大小写）")
        return

    # 提取信息
    info = target.iloc[0]
    print(f"\n================ 选手查询：{player_name} ================")
    print(f"所属战队：{info['战队']}")
    print(f"AI 判定位置：【 {info['AI_定位']} 】 (Cluster {info['Cluster']})")
    print("-" * 45)
    print("核心数据表现：")
    print(f"- 分均经济：{info['分均经济']} (影响是否是核心资源位)")
    print(f"- 分均输出：{info['分均输出']} (影响是否是C位)")
    print(f"- 分均承伤：{info['分均承伤']} (影响是否是前排/辅助)")
    print(f"- 参团率：  {info['参团率'] * 100:.1f}%")
    print("========================================================\n")


# 3. 在这里输入你想验证的选手 ID！
# 你可以随意修改下面列表里的名字来验证
test_players = ['一诺', 'Fly', '子阳', '暖阳', '久诚']

for player in test_players:
    check_player_role(player)