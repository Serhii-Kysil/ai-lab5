"""
Лабораторна робота №5 — Завдання 2.2
Обробка дисбалансу класів
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# Допоміжна функція візуалізації
# ─────────────────────────────────────────────
def visualize_classifier(classifier, X, y, title=''):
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
    ax.set_title(title, fontsize=13)
    cmap_bg = ListedColormap(['#FFAAAA', '#AAAAFF'])
    cmap_pts = ListedColormap(['#FF0000', '#0000FF'])
    ax.pcolormesh(x_vals, y_vals, output, cmap=cmap_bg, alpha=0.4, shading='auto')
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_pts,
               edgecolors='k', s=40, linewidth=0.5)
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    return fig


# Завантаження вхідних даних
input_file = 'data_imbalance.txt'
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

# Поділ вхідних даних на два класи на підставі міток
class_0 = np.array(X[y == 0])
class_1 = np.array(X[y == 1])

print(f"Клас 0: {len(class_0)} зразків")
print(f"Клас 1: {len(class_1)} зразків")
print(f"Співвідношення: 1:{len(class_1)//len(class_0)}")

# Візуалізація вхідних даних
fig_in, ax = plt.subplots(figsize=(8, 6))
ax.scatter(class_0[:, 0], class_0[:, 1], s=75,
           facecolors='black', edgecolors='black', linewidth=1, marker='x', label='Class 0')
ax.scatter(class_1[:, 0], class_1[:, 1], s=75,
           facecolors='white', edgecolors='black', linewidth=1, marker='o', label='Class 1')
ax.set_title('Вхідні дані (з дисбалансом класів)', fontsize=13)
ax.legend()
ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')
fig_in.tight_layout()
fig_in.savefig('task2_input_data.png', dpi=100)
plt.close(fig_in)

# Розбиття даних на навчальний та тестовий набори
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=5)

params_base = {'n_estimators': 100, 'max_depth': 4, 'random_state': 0}
params_balanced = {'n_estimators': 100, 'max_depth': 4,
                   'random_state': 0, 'class_weight': 'balanced'}

class_names = ['Class-0', 'Class-1']

for mode, params in [('без балансування', params_base),
                     ('з балансуванням', params_balanced)]:
    print(f"\n{'='*55}")
    print(f"  Режим: {mode}")
    print(f"{'='*55}")

    classifier = ExtraTreesClassifier(**params)
    classifier.fit(X_train, y_train)

    # Візуалізація навчального набору
    fig_tr = visualize_classifier(classifier, X_train, y_train,
                                  f'Навчальний набір ({mode})')
    fig_tr.tight_layout()
    fname = 'balanced' if 'balanced' in str(params) else 'unbalanced'
    fig_tr.savefig(f'task2_{fname}_train.png', dpi=100)
    plt.close(fig_tr)

    # Тестовий набір
    y_pred = classifier.predict(X_test)
    fig_te = visualize_classifier(classifier, X_test, y_test,
                                  f'Тестовий набір ({mode})')
    fig_te.tight_layout()
    fig_te.savefig(f'task2_{fname}_test.png', dpi=100)
    plt.close(fig_te)

    print("\nПродуктивність на навчальному наборі:\n")
    print(classification_report(y_train, classifier.predict(X_train),
                                target_names=class_names))
    print("Продуктивність на тестовому наборі:\n")
    print(classification_report(y_test, y_pred, target_names=class_names))

print("\n[Завдання 2.2 виконано. Усі графіки збережено.]")