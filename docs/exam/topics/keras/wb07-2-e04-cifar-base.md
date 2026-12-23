# Обучить базовую CNN на цветных изображениях CIFAR-10

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-7-2)

**Как узнать задачу** — 8 × 8 картинок с классами; две пары свёрток; графики валидации.

**Дано / найти** — 50 000 обучающих и 10 000 тестовых RGB 32 × 32. Padding same,same,same,valid; фильтры 32,32,64,64; Dense 512. SGD 0,01, momentum 0,9 Nesterov, 25 эпох, batch 32, validation_split=0,1. Результат: обучить базовую CNN на цветных изображениях CIFAR-10.

**Быстрое решение** — Нормализуйте изображения и закодируйте y one-hot. Обучайте на 45 000, валидация на 5000. Для старого decay используйте шаг 0,01/(1+10⁻⁶t).

**Что заменить в билете** — Измените размеры Dense и настройки SGD в cifar_model; долю и размер пакета задайте в train_cifar.

## Условие и источник

`WB07-2-E04` · № 7-2, пример 4. Методичка: с. 11–19. IPYNB: яч. 23-26; ячейка → In: 24→12, 26→13.

50 000 обучающих и 10 000 тестовых RGB 32 × 32. Padding same,same,same,valid; фильтры 32,32,64,64; Dense 512. SGD 0,01, momentum 0,9 Nesterov, 25 эпох, batch 32, validation_split=0,1. Источник изображений — [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), загрузчик tf.keras.datasets.cifar10.

## Пошаговое решение

Отделите обучение весов, выбор конфигурации по валидации и окончательную оценку на тесте.

Нормализуйте изображения и закодируйте y one-hot. Обучайте на 45 000, валидация на 5000. Для старого decay используйте шаг 0,01/(1+10⁻⁶t).

Первый блок даёт 16×16×32, второй 7×7×64.

## Полный код Python

```python
import gc
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
keras = tf.keras
layers = keras.layers
SEED = 42
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu,True)
keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()
def prepare_model():
    keras.backend.clear_session()
    gc.collect()
    keras.utils.set_random_seed(SEED)
def release_model():
    keras.backend.clear_session()
    gc.collect()
def table(headers,rows):
    print(" | ".join(headers))
    for row in rows:
        print(" | ".join(map(str,row)))
def show_examples(images, labels, names, rows, cols):
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.35), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i], cmap="gray" if images[i].ndim == 2 else None)
        ax.set_title(names[int(labels.reshape(-1)[i])], fontsize=9)
        ax.set_axis_off()
    fig.tight_layout(pad=0.4)
    plt.show()
    plt.close(fig)

def normalize(images):
    result = images.astype(np.float32, order="C")
    result /= 255
    assert result.min() >= 0 and result.max() <= 1
    return result


(cifar_train, cifar_y), (cifar_test, cifar_test_y) = keras.datasets.cifar10.load_data()
names = ["самолёт", "автомобиль", "птица", "кошка", "олень", "собака", "лягушка", "лошадь",
         "корабль", "грузовик"]
for images, labels, count in [(cifar_train, cifar_y, 50000), (cifar_test, cifar_test_y, 10000)]:
    assert images.shape == (count, 32, 32, 3) and labels.shape == (count, 1)
    assert np.array_equal(np.unique(labels), np.arange(10))
    print(images.shape, labels.shape, "· объектов по классам:", np.bincount(labels.ravel()))
del images, labels
show_examples(cifar_train, cifar_y, names, 8, 8)
cifar_train = normalize(cifar_train)
cifar_test = normalize(cifar_test)
cifar_y = keras.utils.to_categorical(cifar_y, 10).astype(np.float32, copy=False)
cifar_test_y = keras.utils.to_categorical(cifar_test_y, 10).astype(np.float32, copy=False)
assert np.all(cifar_y.sum(axis=1) == 1) and np.all(cifar_test_y.sum(axis=1) == 1)
print("Нормализованные train и one-hot:", cifar_train.shape, cifar_train.dtype, cifar_y.shape)
print("Первая метка:", cifar_y[0])
def cifar_model(hidden):
    model = keras.Sequential([keras.Input(shape=(32, 32, 3))])
    for first, second_padding in [(32, "same"), (64, "valid")]:
        model.add(layers.Conv2D(first, 3, padding="same", activation="relu"))
        model.add(layers.Conv2D(first, 3, padding=second_padding, activation="relu"))
        model.add(layers.MaxPooling2D(2))
        model.add(layers.Dropout(0.25))
    model.add(layers.Flatten())
    for units in hidden:
        model.add(layers.Dense(units, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(10, activation="softmax"))
    schedule = keras.optimizers.schedules.InverseTimeDecay(0.01, decay_steps=1, decay_rate=1e-6)
    optimizer = keras.optimizers.SGD(learning_rate=schedule, momentum=0.9, nesterov=True)
    model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
    return model

def train_cifar(hidden, epochs, batch_size, validation_split=0.1, evaluate_test=False):
    prepare_model()
    model = cifar_model(hidden)
    if hidden == (512,) and validation_split:
        model.summary()
    history = model.fit(cifar_train, cifar_y, epochs=epochs, batch_size=batch_size, shuffle=True,
                        validation_split=validation_split, verbose=2)
    curves = {key: list(map(float, values)) for key, values in history.history.items()}
    scores = None
    if evaluate_test:
        scores = model.evaluate(cifar_test, cifar_test_y, batch_size=batch_size, verbose=0,
                                return_dict=True)
        scores["params"] = model.count_params()
        print(f"Тест: loss = {scores['loss']:.5f}, accuracy = {scores['accuracy']:.2%}")
    del history, model
    release_model()
    return curves, scores

def plot_curves(history, title):
    epochs = np.arange(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1), layout="constrained")
    for ax, metric, label in zip(axes, ["accuracy", "loss"], ["Доля верных ответов", "Кросс-энтропия"]):
        ax.plot(epochs, history[metric], label="Обучение")
        ax.plot(epochs, history["val_" + metric], label="Валидация")
        ax.set(xlabel="Эпоха", ylabel=label, xlim=(1, len(epochs)))
        ax.legend()
    fig.suptitle(title)
    plt.show()
    plt.close(fig)

configs = {"База": ((512,), 25, 32), "Узкий слой": ((256,), 20, 32),
           "Два слоя": ((256, 128), 30, 64)}
histories = {}
histories["База"], cifar_base = train_cifar(*configs["База"], evaluate_test=True)
plot_curves(histories["База"], "CIFAR-10 · Dense(512)")
```

## Результат и независимая проверка

Первый блок даёт 16×16×32, второй 7×7×64. В базе 1676842 параметра. На 25-й эпохе итоговая тестовая оценка: loss 0,71687, accuracy 76,68 %. Лучшая валидационная эпоха базы — 14, test оценён на последней эпохе согласно примеру.

Способ проверки: **Сверено с сохранённым выводом**.

## Если в билете изменят условие

**Авторский вариант.** Сколько признаков после Flatten?

<details><summary>Проверить ответ</summary>

7×7×64=3136.

</details>

## Что сказать преподавателю

Нормализуйте изображения и закодируйте y one-hot. Первый блок даёт 16×16×32, второй 7×7×64.

## Типичные ошибки

Оптимизатор уменьшает скорость обучения; weight_decay меняет правило обновления весов.

## Похожие задачи

[Построить пять свёрток и четыре слоя пулинга](../../topics/keras/wb07-2-t03-mnist-five-convs.md) · [Выбрать лучшую эпоху и обучить сеть на всех данных](../../topics/keras/wb07-2-t03-cifar10-select-epoch.md)
