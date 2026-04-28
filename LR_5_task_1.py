"""
Лабораторна робота №5 — Завдання 2.1
Створення класифікаторів на основі випадкових та гранично випадкових лісів
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

# ─────────────────────────────────────────────
# Допоміжна функція візуалізації
# ─────────────────────────────────────────────
def visualize_classifier(classifier, X, y, title=''):
    """Візуалізує межі рішень класифікатора."""
    min_x, max_x = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    min_y, max_y = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0
    mesh_step = 0.01
    x_vals, y_vals = np.meshgrid(
        np.arange(min_x, max_x, mesh_step),
        np.arange(min_y, max_y, mesh_step)
    )
    output = classifier.predict(np.c_[x_vals.ravel(), y_vals.ravel()])
    output = output.reshape(x_vals.shape)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_title(title, fontsize=14)
    cmap_bg = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_pts = ListedColormap(['#FF0000', '#00AA00', '#0000FF'])
    ax.pcolormesh(x_vals, y_vals, output, cmap=cmap_bg, alpha=0.4, shading='auto')
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_pts, edgecolors='k',
               s=40, linewidth=0.5)
    ax.set_xlim(x_vals.min(), x_vals.max())
    ax.set_ylim(y_vals.min(), y_vals.max())
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    return fig


# ─────────────────────────────────────────────
# Завантаження вхідних даних
# ─────────────────────────────────────────────
input_file = 'data_random_forests.txt'
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

# Розбиття вхідних даних на три класи
class_0 = np.array(X[y == 0])
class_1 = np.array(X[y == 1])
class_2 = np.array(X[y == 2])

# Візуалізація вхідних даних
fig_input, ax = plt.subplots(figsize=(8, 6))
ax.scatter(class_0[:, 0], class_0[:, 1], s=75, facecolors='white',
           edgecolors='black', linewidth=1, marker='s', label='Class 0')
ax.scatter(class_1[:, 0], class_1[:, 1], s=75, facecolors='white',
           edgecolors='black', linewidth=1, marker='o', label='Class 1')
ax.scatter(class_2[:, 0], class_2[:, 1], s=75, facecolors='white',
           edgecolors='black', linewidth=1, marker='^', label='Class 2')
ax.set_title('Вхідні дані', fontsize=14)
ax.legend()
ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')
fig_input.tight_layout()
fig_input.savefig('task1_input_data.png', dpi=100)
plt.close(fig_input)

# Розбивка даних на навчальний та тестовий набори
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=5)

params = {'n_estimators': 100, 'max_depth': 4, 'random_state': 0}

results = {}

for clf_type in ['rf', 'erf']:
    if clf_type == 'rf':
        classifier = RandomForestClassifier(**params)
        label = 'Random Forest'
    else:
        classifier = ExtraTreesClassifier(**params)
        label = 'Extra Random Forest'

    # Навчання класифікатора
    classifier.fit(X_train, y_train)

    # Візуалізація навчального набору
    fig_train = visualize_classifier(classifier, X_train, y_train,
                                     f'{label} — Навчальний набір')
    fig_train.tight_layout()
    fig_train.savefig(f'task1_{clf_type}_train.png', dpi=100)
    plt.close(fig_train)

    # Передбачення та візуалізація тестового набору
    y_test_pred = classifier.predict(X_test)
    fig_test = visualize_classifier(classifier, X_test, y_test,
                                    f'{label} — Тестовий набір')
    fig_test.tight_layout()
    fig_test.savefig(f'task1_{clf_type}_test.png', dpi=100)
    plt.close(fig_test)

    class_names = ['Class-0', 'Class-1', 'Class-2']

    train_report = classification_report(
        y_train, classifier.predict(X_train), target_names=class_names)
    test_report = classification_report(
        y_test, y_test_pred, target_names=class_names)

    print(f"\n{'#'*50}")
    print(f"  {label}")
    print(f"{'#'*50}")
    print("\nПродуктивність на навчальному наборі:\n")
    print(train_report)
    print("Продуктивність на тестовому наборі:\n")
    print(test_report)

    # Обчислення параметрів довірливості
    test_datapoints = np.array([[5, 5], [3, 6], [6, 4], [7, 2], [4, 4], [5, 2]])
    print("\nМіра довірливості (Confidence measure):")
    confidence_info = []
    for datapoint in test_datapoints:
        probabilities = classifier.predict_proba([datapoint])[0]
        predicted_class = 'Class-' + str(np.argmax(probabilities))
        print(f'\n  Точка даних: {datapoint}')
        print(f'  Передбачений клас: {predicted_class}')
        print(f'  Ймовірності: {np.round(probabilities, 3)}')
        confidence_info.append((datapoint, predicted_class, probabilities))

    # Візуалізація тестових точок
    fig_dp = visualize_classifier(classifier, test_datapoints,
                                  [0] * len(test_datapoints),
                                  f'{label} — Тестові точки даних')
    for dp, pred, _ in confidence_info:
        fig_dp.axes[0].annotate(pred, (dp[0], dp[1]),
                                textcoords='offset points', xytext=(5, 5),
                                fontsize=8)
    fig_dp.tight_layout()
    fig_dp.savefig(f'task1_{clf_type}_datapoints.png', dpi=100)
    plt.close(fig_dp)

    results[clf_type] = {
        'train_report': train_report,
        'test_report': test_report,
        'confidence': confidence_info
    }

print("\n[Завдання 2.1 виконано. Усі графіки збережено.]")