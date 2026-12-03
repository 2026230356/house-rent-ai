import warnings

warnings.filterwarnings('ignore')
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

# 1. 数据加载与清洗 (Data Loading & Cleaning)
df = pd.read_csv('House_Rent_Dataset.csv')
print(f'原始数据集大小: {df.shape}')

df = df.drop_duplicates().dropna()
q_low = df['Rent'].quantile(0.01)
q_high = df['Rent'].quantile(0.99)
df = df[(df['Rent'] >= q_low) & (df['Rent'] <= q_high)].copy()
print(
    f'清洗异常值后数据集大小: {df.shape} (租金区间: {q_low:.0f} ~ {q_high:.0f})'
)


# 2. 特征工程 (Feature Engineering)
def parse_floor(floor_str):
  parts = str(floor_str).split(' out of ')
  curr_str = parts[0].strip()
  if curr_str == 'Ground':
    curr = 0
  elif 'Basement' in curr_str:
    curr = -1
  else:
    curr = int(curr_str) if curr_str.isdigit() else 1

  total = (
      int(parts[1].strip())
      if len(parts) > 1 and parts[1].strip().isdigit()
      else max(curr, 1)
  )
  return curr, total


floor_parsed = df['Floor'].apply(parse_floor)
df['Current_Floor'] = [x[0] for x in floor_parsed]
df['Total_Floors'] = [x[1] for x in floor_parsed]

# 派生组合特征
df['Size_per_BHK'] = df['Size'] / df['BHK'].replace(0, 1)
df['Floor_Ratio'] = df['Current_Floor'] / df['Total_Floors'].replace(0, 1)

# 选定输入特征列 (保留原始 Area Locality 进行目标编码)
feature_cols = [
    'BHK',
    'Size',
    'Bathroom',
    'Current_Floor',
    'Total_Floors',
    'Size_per_BHK',
    'Floor_Ratio',
    'City',
    'Area Locality',
    'Area Type',
    'Furnishing Status',
    'Tenant Preferred',
    'Point of Contact',
]

# 对偏态分布的租金做对数变换 (Log-Transformation，解决右偏长尾分布的标准预处理方法)
df['Log_Rent'] = np.log1p(df['Rent'])

X = df[feature_cols]
y = df['Log_Rent']

# 3. 生成 EDA 探索性分析图表 (用于期末报告 2.3 节)
plt.rcParams['axes.unicode_minus'] = False
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.histplot(df['Log_Rent'], bins=35, kde=True, color='steelblue', ax=axes[0])
axes[0].set_title('Log-Transformed Monthly Rent Distribution', fontsize=12)
axes[0].set_xlabel('Log(Rent + 1)')
axes[0].set_ylabel('Count')

num_cols_eda = [
    'BHK',
    'Size',
    'Bathroom',
    'Current_Floor',
    'Total_Floors',
    'Size_per_BHK',
    'Log_Rent',
]
corr_matrix = df[num_cols_eda].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1])
axes[1].set_title('Features Correlation Heatmap', fontsize=12)

plt.tight_layout()
plt.savefig('eda_plot.png', dpi=300)
plt.close()
print('已生成 EDA 可视化图表: eda_plot.png')

# 4. 划分训练集与测试集 (8:2)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

numeric_features = [
    'BHK',
    'Size',
    'Bathroom',
    'Current_Floor',
    'Total_Floors',
    'Size_per_BHK',
    'Floor_Ratio',
]
low_card_cat = [
    'City',
    'Area Type',
    'Furnishing Status',
    'Tenant Preferred',
    'Point of Contact',
]
high_card_cat = ['Area Locality']

preprocessor = ColumnTransformer(
    transformers=[
        (
            'num',
            Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler()),
            ]),
            numeric_features,
        ),
        (
            'cat',
            Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore')),
            ]),
            low_card_cat,
        ),
        (
            'locality_enc',
            TargetEncoder(target_type='continuous', random_state=42),
            high_card_cat,
        ),
    ]
)

# 5. 多模型对比 (用于期末报告 2.4 节)
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Random Forest': RandomForestRegressor(n_estimators=150, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42),
}

print('\n' + '=' * 65)
print(f"{'Model Name':<22} | {'MAE':<10} | {'RMSE':<10} | {'R2 Score':<10}")
print('-' * 65)

for name, reg in models.items():
  pipe = Pipeline([('preprocessor', preprocessor), ('regressor', reg)])
  pipe.fit(X_train, y_train)
  y_pred = pipe.predict(X_test)

  mae = mean_absolute_error(y_test, y_pred)
  rmse = np.sqrt(mean_squared_error(y_test, y_pred))
  r2 = r2_score(y_test, y_pred)
  print(f'{name:<22} | {mae:<10.4f} | {rmse:<10.4f} | {r2:<10.4f}')
print('=' * 65)

# 6. 超参数调优 (GridSearchCV)
print('\n正在对 Gradient Boosting 模型进行超参数调优 (GridSearchCV)...')
gb_pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', GradientBoostingRegressor(random_state=42)),
])

param_grid = {
    'regressor__n_estimators': [150, 250],
    'regressor__learning_rate': [0.05, 0.1],
    'regressor__max_depth': [3, 4],
}

grid_search = GridSearchCV(
    gb_pipe, param_grid, cv=5, scoring='r2', n_jobs=-1
)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test)

final_mae = mean_absolute_error(y_test, y_pred_best)
final_rmse = np.sqrt(mean_squared_error(y_test, y_pred_best))
final_r2 = r2_score(y_test, y_pred_best)

print('\n[最终调优模型评估结果]')
print(f'最佳参数: {grid_search.best_params_}')
print(f'测试集 MAE  (Log尺度): {final_mae:.4f}')
print(f'测试集 RMSE (Log尺度): {final_rmse:.4f}')
print(f'测试集 R2            : {final_r2:.4f}  (要求 >= 0.80)')

# 7. 保存最终模型和特征列表
joblib.dump(best_model, 'rent_model.joblib')
joblib.dump(feature_cols, 'feature_columns.joblib')
print('\n模型已成功保存为 rent_model.joblib 和 feature_columns.joblib！')