import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

hero_attr = pd.read_csv("all_hero_init_attr.csv", encoding='gbk')

hero_features = ['最大生命', '最大法力', '物理攻击', '法术攻击', '物理防御', '法术防御', '移速', '生命回复', '法力回复', '上手难度']
hero_clean = hero_attr.copy()
for f in hero_features:
    hero_clean[f] = pd.to_numeric(hero_clean[f], errors='coerce').fillna(0)

hero_scaler = StandardScaler()
H_scaled = hero_scaler.fit_transform(hero_clean[hero_features])
hkmeans = KMeans(n_clusters=4, random_state=42)
hero_clean['Role_Cluster'] = hkmeans.fit_predict(H_scaled)

# Let's get a few hero names for each cluster
for i in range(4):
    heroes = hero_clean[hero_clean['Role_Cluster'] == i]['英雄名字'].head(5).tolist()
    print(f"Cluster {i} heroes: {', '.join(heroes)}")