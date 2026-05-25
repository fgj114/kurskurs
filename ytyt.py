import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score
import warnings
warnings.filterwarnings('ignore')

# Настройка графиков
plt.style.use('ggplot')
sns.set_theme(style='whitegrid')
sns.set(font_scale=0.8)

print("="*60)
print("АНАЛИЗ ДАННЫХ CS:GO - ПРЕДСКАЗАНИЕ ПОБЕДИТЕЛЯ РАУНДА")
print("="*60)

print("\n[1] Загрузка данных...")
df = pd.read_csv('csgo_round_snapshots.csv')

print(f"Размер данных: {df.shape}")
print(f"Количество карт: {df['map'].nunique()}")
print(f"Карты: {df['map'].unique()}")

print("\n[2] Первичный анализ данных...")

# Проверка на пропуски
print(f"Пропуски в данных: {df.isnull().sum().sum()}")

# Анализ целевой переменной
winner_counts = df['round_winner'].value_counts()
print(f"\nРаспределение победителей раунда:")
for winner, count in winner_counts.items():
    print(f"  {winner}: {count} раундов ({count/len(df)*100:.2f}%)")

# Визуализация распределения победителей
plt.figure(figsize=(8, 5))
colors = ['#2ecc71', '#e74c3c']
sns.barplot(x=winner_counts.index, y=winner_counts.values, palette=colors)
plt.title('Распределение победителей раунда')
plt.xlabel('Победитель')
plt.ylabel('Количество раундов')
plt.tight_layout()
plt.savefig('round_winners_distribution.png', dpi=150)
plt.show()

print("\n[3] Анализ признаков...")

# Анализ бомбы
bomb_stats = df['bomb_planted'].value_counts()
print(f"\nСтатистика установки бомбы:")
print(f"  Бомба установлена: {bomb_stats.get(True, 0)} раундов ({bomb_stats.get(True, 0)/len(df)*100:.2f}%)")
print(f"  Бомба не установлена: {bomb_stats.get(False, 0)} раундов ({bomb_stats.get(False, 0)/len(df)*100:.2f}%)")

# Корреляция бомбы с победой
bomb_win_corr = pd.crosstab(df['bomb_planted'], df['round_winner'], normalize='index')
print(f"\nВлияние установки бомбы на победу:")
print(bomb_win_corr)

# Анализ количества живых игроков
alive_diff = df['ct_players_alive'] - df['t_players_alive']
print(f"\nСтатистика разницы живых игроков (CT - T):")
print(f"  Среднее: {alive_diff.mean():.2f}")
print(f"  Медиана: {alive_diff.median():.2f}")

# Анализ денег
print(f"\nСтатистика денег:")
print(f"  CT деньги - среднее: {df['ct_money'].mean():.0f}, медиана: {df['ct_money'].median():.0f}")
print(f"  T деньги - среднее: {df['t_money'].mean():.0f}, медиана: {df['t_money'].median():.0f}")

# Анализ здоровья
print(f"\nСтатистика здоровья:")
print(f"  CT здоровье - среднее: {df['ct_health'].mean():.1f}, медиана: {df['ct_health'].median():.1f}")
print(f"  T здоровье - среднее: {df['t_health'].mean():.1f}, медиана: {df['t_health'].median():.1f}")

print("\n[4] Создание новых признаков...")

# Добавляем полезные признаки
df['health_diff'] = df['ct_health'] - df['t_health']
df['armor_diff'] = df['ct_armor'] - df['t_armor']
df['money_diff'] = df['ct_money'] - df['t_money']
df['players_alive_diff'] = df['ct_players_alive'] - df['t_players_alive']
df['helmets_diff'] = df['ct_helmets'] - df['t_helmets']
df['defuse_kits'] = df['ct_defuse_kits']

# Оружие: подсчитываем общее количество оружия у каждой команды
weapon_cols = [col for col in df.columns if col.startswith('ct_weapon_') or col.startswith('t_weapon_')]
ct_weapon_cols = [col for col in weapon_cols if col.startswith('ct_weapon_')]
t_weapon_cols = [col for col in weapon_cols if col.startswith('t_weapon_')]

df['ct_total_weapons'] = df[ct_weapon_cols].sum(axis=1)
df['t_total_weapons'] = df[t_weapon_cols].sum(axis=1)
df['weapons_diff'] = df['ct_total_weapons'] - df['t_total_weapons']

# Основные виды оружия (AWPs)
df['ct_awps'] = df['ct_weapon_awp']
df['t_awps'] = df['t_weapon_awp']
df['awps_diff'] = df['ct_awps'] - df['t_awps']

# Гранаты
grenade_cols = [col for col in df.columns if 'grenade' in col.lower()]
ct_grenade_cols = [col for col in grenade_cols if col.startswith('ct_')]
t_grenade_cols = [col for col in grenade_cols if col.startswith('t_')]

df['ct_total_grenades'] = df[ct_grenade_cols].sum(axis=1)
df['t_total_grenades'] = df[t_grenade_cols].sum(axis=1)
df['grenades_diff'] = df['ct_total_grenades'] - df['t_total_grenades']

print(f"Создано новых признаков")

print("\n[5] Анализ важности существующих признаков...")

# Корреляции с целевой переменной
df['winner_encoded'] = (df['round_winner'] == 'CT').astype(int)

# Вычисляем корреляции
numeric_cols = df.select_dtypes(include=[np.number]).columns
correlations = df[numeric_cols].corr()['winner_encoded'].abs().sort_values(ascending=False)

print("\nТоп-15 признаков по корреляции с победой CT:")
for col, corr in correlations.head(15).items():
    print(f"  {col}: {corr:.4f}")

# Визуализация ключевых признаков
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Разница живых игроков
sns.boxplot(x='round_winner', y='players_alive_diff', data=df, ax=axes[0,0])
axes[0,0].set_title('Разница живых игроков (CT - T) по победителю')
axes[0,0].axhline(y=0, color='r', linestyle='--', alpha=0.5)

# Разница здоровья
sns.boxplot(x='round_winner', y='health_diff', data=df, ax=axes[0,1])
axes[0,1].set_title('Разница здоровья (CT - T) по победителю')
axes[0,1].axhline(y=0, color='r', linestyle='--', alpha=0.5)

# Разница денег
sns.boxplot(x='round_winner', y='money_diff', data=df, ax=axes[1,0])
axes[1,0].set_title('Разница денег (CT - T) по победителю')
axes[1,0].axhline(y=0, color='r', linestyle='--', alpha=0.5)

# Бомба
bomb_winner = pd.crosstab(df['bomb_planted'], df['round_winner'], normalize='index')
bomb_winner.plot(kind='bar', ax=axes[1,1], color=['#2ecc71', '#e74c3c'])
axes[1,1].set_title('Влияние установки бомбы на победу')
axes[1,1].set_xlabel('Бомба установлена')
axes[1,1].set_ylabel('Доля раундов')
axes[1,1].legend(title='Победитель')
axes[1,1].set_xticklabels(['Нет', 'Да'], rotation=0)

plt.tight_layout()
plt.savefig('key_features_analysis.png', dpi=150)
plt.show()

print("\n[6] Подготовка данных для моделирования...")

# Кодирование категориальных признаков
categorical_cols = ['map']
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Определяем признаки для моделирования
exclude_cols = ['round_winner', 'winner_encoded']
feature_cols = [col for col in df_encoded.columns if col not in exclude_cols]

X = df_encoded[feature_cols].values
y = (df_encoded['winner_encoded']).values

print(f"Количество признаков: {X.shape[1]}")
print(f"Размер матрицы признаков: {X.shape}")

# Разделение на обучающую (70%), валидационную (15%) и тестовую (15%)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print(f"\nРазмер выборок:")
print(f"  Обучающая: {X_train.shape[0]} записей ({X_train.shape[0]/len(df)*100:.1f}%)")
print(f"  Валидационная: {X_val.shape[0]} записей ({X_val.shape[0]/len(df)*100:.1f}%)")
print(f"  Тестовая: {X_test.shape[0]} записей ({X_test.shape[0]/len(df)*100:.1f}%)")

# Масштабирование
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("\n[7] МОДЕЛЬ 1: Случайный лес")

# Уменьшаем выборку для ускорения
sample_size = min(30000, X_train_scaled.shape[0])
indices = np.random.choice(X_train_scaled.shape[0], sample_size, replace=False)
X_train_rf = X_train_scaled[indices]
y_train_rf = y_train[indices]
print(f"Для Random Forest используется выборка из {sample_size} записей")

# Обучение Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=4,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

print("Начало обучения Random Forest...")
rf_model.fit(X_train_rf, y_train_rf)
print("Обучение завершено!")

# Оценка на валидации
y_val_pred_rf = rf_model.predict(X_val_scaled)
val_accuracy_rf = accuracy_score(y_val, y_val_pred_rf)
print(f"Точность на валидации: {val_accuracy_rf:.4f}")

# Оценка на тесте
y_test_pred_rf = rf_model.predict(X_test_scaled)
test_accuracy_rf = accuracy_score(y_test, y_test_pred_rf)
test_f1_rf = f1_score(y_test, y_test_pred_rf)
print(f"Точность на тесте: {test_accuracy_rf:.4f}")
print(f"F1-score на тесте: {test_f1_rf:.4f}")

# Матрица ошибок Random Forest
cm_rf = confusion_matrix(y_test, y_test_pred_rf)
cm_rf_norm = cm_rf.astype('float') / cm_rf.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(8, 6))
sns.heatmap(cm_rf_norm, annot=True, fmt='.2f', cmap='Blues', center=0.5,
            xticklabels=['T (Террористы)', 'CT (Контр-террористы)'],
            yticklabels=['T (Террористы)', 'CT (Контр-террористы)'])
plt.title('Матрица ошибок: Случайный лес')
plt.xlabel('Предсказанный класс')
plt.ylabel('Истинный класс')
plt.tight_layout()
plt.savefig('csgo_rf_confusion_matrix.png', dpi=150)
plt.show()

# Важность признаков
feature_importance = rf_model.feature_importances_
top_features_idx = np.argsort(feature_importance)[-15:][::-1]

plt.figure(figsize=(12, 6))
plt.barh(range(15), feature_importance[top_features_idx][::-1])
plt.yticks(range(15), [feature_cols[i] for i in top_features_idx[::-1]])
plt.xlabel('Важность признака')
plt.title('Топ-15 наиболее важных признаков (Random Forest)')
plt.tight_layout()
plt.savefig('csgo_feature_importance.png', dpi=150)
plt.show()

print("\n[8] МОДЕЛЬ 2: KNN (метод ближайших соседей)")

# Уменьшаем выборку для KNN
sample_size_knn = min(10000, X_train_scaled.shape[0])
indices_knn = np.random.choice(X_train_scaled.shape[0], sample_size_knn, replace=False)
X_train_knn = X_train_scaled[indices_knn]
y_train_knn = y_train[indices_knn]
print(f"Для KNN используется выборка из {sample_size_knn} записей")

# Поиск лучшего k
print("Поиск оптимального k...")
best_knn_acc = 0
best_k = 5
k_values = [3, 5, 7, 9, 11, 15]

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, weights='distance', n_jobs=-1)
    knn.fit(X_train_knn, y_train_knn)
    acc = knn.score(X_val_scaled, y_val)
    print(f"  k={k}: точность на валидации = {acc:.4f}")
    if acc > best_knn_acc:
        best_knn_acc = acc
        best_k = k

print(f"Лучший k = {best_k} (точность {best_knn_acc:.4f})")

# Обучение KNN с лучшим параметром
knn_model = KNeighborsClassifier(n_neighbors=best_k, weights='distance', n_jobs=-1)
knn_model.fit(X_train_knn, y_train_knn)

# Оценка на валидации
y_val_pred_knn = knn_model.predict(X_val_scaled)
val_accuracy_knn = accuracy_score(y_val, y_val_pred_knn)
print(f"Точность на валидации: {val_accuracy_knn:.4f}")

# Оценка на тесте
y_test_pred_knn = knn_model.predict(X_test_scaled)
test_accuracy_knn = accuracy_score(y_test, y_test_pred_knn)
test_f1_knn = f1_score(y_test, y_test_pred_knn)
print(f"Точность на тесте: {test_accuracy_knn:.4f}")
print(f"F1-score на тесте: {test_f1_knn:.4f}")

# Матрица ошибок KNN
cm_knn = confusion_matrix(y_test, y_test_pred_knn)
cm_knn_norm = cm_knn.astype('float') / cm_knn.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(8, 6))
sns.heatmap(cm_knn_norm, annot=True, fmt='.2f', cmap='Greens', center=0.5,
            xticklabels=['T (Террористы)', 'CT (Контр-террористы)'],
            yticklabels=['T (Террористы)', 'CT (Контр-террористы)'])
plt.title(f'Матрица ошибок: KNN (k={best_k})')
plt.xlabel('Предсказанный класс')
plt.ylabel('Истинный класс')
plt.tight_layout()
plt.savefig('csgo_knn_confusion_matrix.png', dpi=150)
plt.show()

print("\n[9] СРАВНЕНИЕ РЕЗУЛЬТАТОВ")

results = pd.DataFrame({
    'Модель': ['Случайный лес', 'KNN'],
    'Точность на валидации': [val_accuracy_rf, val_accuracy_knn],
    'Точность на тесте': [test_accuracy_rf, test_accuracy_knn],
    'F1-score (тест)': [test_f1_rf, test_f1_knn]
})

print(results.to_string(index=False))

# Визуализация сравнения
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(results['Модель']))
width = 0.25

bars1 = ax.bar(x - width, results['Точность на валидации'], width, label='Валидация', color='steelblue')
bars2 = ax.bar(x, results['Точность на тесте'], width, label='Тест', color='coral')
bars3 = ax.bar(x + width, results['F1-score (тест)'], width, label='F1-score', color='seagreen')

ax.set_xlabel('Модель')
ax.set_ylabel('Значение метрики')
ax.set_title('Сравнение моделей для предсказания победителя раунда CS:GO')
ax.set_xticks(x)
ax.set_xticklabels(results['Модель'])
ax.legend()
ax.set_ylim(0.5, 1.0)

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                   xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('csgo_models_comparison.png', dpi=150)
plt.show()

print("\n[10] ВЫВОДЫ")

better_model = "Случайный лес" if test_accuracy_rf >= test_accuracy_knn else "KNN"
print(f"""
1. Анализ данных:
   - Всего записей: {len(df):,}
   - Карт в датасете: {df['map'].nunique()}
   - Победителей CT: {winner_counts.get('CT', 0)} ({winner_counts.get('CT', 0)/len(df)*100:.1f}%)
   - Победителей T: {winner_counts.get('T', 0)} ({winner_counts.get('T', 0)/len(df)*100:.1f}%)

2. Ключевые факторы победы:
   - Разница живых игроков (корреляция: {correlations.get('players_alive_diff', 0):.4f})
   - Разница здоровья (корреляция: {correlations.get('health_diff', 0):.4f})
   - Разница денег (корреляция: {correlations.get('money_diff', 0):.4f})
   - Наличие AWP (корреляция: {correlations.get('awps_diff', 0):.4f})

3. Результаты моделей:
   - Случайный лес: 
     * Точность: {test_accuracy_rf:.4f}
     * F1-score: {test_f1_rf:.4f}
   - KNN: 
     * Точность: {test_accuracy_knn:.4f}
     * F1-score: {test_f1_knn:.4f}
     * Оптимальный k = {best_k}

4. Лучшая модель: {better_model}

5. Анализ матриц ошибок:
   - Random Forest: правильно предсказал {cm_rf[0,0] + cm_rf[1,1]} из {len(y_test)} тестовых примеров
   - KNN: правильно предсказал {cm_knn[0,0] + cm_knn[1,1]} из {len(y_test)} тестовых примеров
""")

# Сохранение результатов
results.to_csv('csgo_model_comparison.csv', index=False)
print("\nРезультаты сохранены в 'csgo_model_comparison.csv'")

# Дополнительный анализ по картам
print("\n[11] Анализ точности по картам")

map_accuracy_rf = {}
map_accuracy_knn = {}

for map_name in df['map'].unique():
    map_mask = df['map'] == map_name
    if map_mask.sum() > 100:
        map_X = df_encoded[map_mask][feature_cols]
        map_y = (df_encoded[map_mask]['winner_encoded']).values
        if len(map_X) > 0:
            map_X_scaled = scaler.transform(map_X)
            map_pred_rf = rf_model.predict(map_X_scaled)
            map_pred_knn = knn_model.predict(map_X_scaled)
            map_accuracy_rf[map_name] = accuracy_score(map_y, map_pred_rf)
            map_accuracy_knn[map_name] = accuracy_score(map_y, map_pred_knn)

if map_accuracy_rf:
    print("\nТочность моделей по картам:")
    print(f"{'Карта':<15} {'Random Forest':<18} {'KNN':<10}")
    print("-" * 45)
    for map_name in map_accuracy_rf.keys():
        print(f"{map_name:<15} {map_accuracy_rf[map_name]:.4f}             {map_accuracy_knn[map_name]:.4f}")