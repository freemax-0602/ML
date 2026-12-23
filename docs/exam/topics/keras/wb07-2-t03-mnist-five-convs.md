# Построить пять свёрток и четыре слоя пулинга

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-7-2)

**Как узнать задачу** — построить пять свёрток и четыре слоя пулинга; сохранить корректный размер; MNIST.

**Дано / найти** — Сравнить базовую CNN и Conv2D с 32,32,64,64,128 фильтрами и четырьмя MaxPooling2D. 5 эпох, пакет 64. Результат: построить пять свёрток и четыре слоя пулинга.

**Быстрое решение** — Используйте same в глубоких свёртках, после каждой из первых четырёх поставьте пул 2. Подсчитайте типы слоёв и сравните модели на одном тесте.

**Что заменить в билете** — Замените число фильтров и схему padding в mnist_cnn, сверьте карты, затем batch_size и epochs.

## Условие и источник

`WB07-2-T03-MNIST` · № 7-2, задание 3 — MNIST. Методичка: с. 11. IPYNB: яч. 21-22; ячейка → In: 22→11.

Сравнить базовую CNN и Conv2D с 32,32,64,64,128 фильтрами и четырьмя MaxPooling2D. 5 эпох, пакет 64. Источник — [MNIST в Keras](https://keras.io/api/datasets/mnist/), поля изображений и целочисленных меток.

## Пошаговое решение

Отделите обучение весов, выбор конфигурации по валидации и окончательную оценку на тесте.

Используйте same в глубоких свёртках, после каждой из первых четырёх поставьте пул 2. Подсчитайте типы слоёв и сравните модели на одном тесте.

Стороны после пулов 14,7,3,1.

<a id="part-1"></a>

### Проверить базовую CNN

Исходная CNN с тремя Conv2D имеет 104202 параметра.

<a id="part-2"></a>

### Построить 5 Conv2D и 4 MaxPooling2D

У глубокого варианта размеры после пулинга 14, 7, 3 и 1. Проверка типов слоёв исключает ошибку в подсчёте.

<a id="part-3"></a>

### Оценить новую архитектуру

На том же тесте 99,05 % против 99,22 % у базы. Углубление здесь уменьшило точность.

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
(train_images, train_labels), (test_images, test_labels) = keras.datasets.mnist.load_data()
for images, labels, count in [(train_images, train_labels, 60000), (test_images, test_labels, 10000)]:
    assert images.shape == (count, 28, 28) and labels.shape == (count,)
    assert np.array_equal(np.unique(labels), np.arange(10))
    print(images.shape, labels.shape, images.dtype, "· первые 10 меток:", labels[:10])
del images, labels

def show_examples(images, labels, names, rows, cols):
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.35), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i], cmap="gray" if images[i].ndim == 2 else None)
        ax.set_title(names[int(labels.reshape(-1)[i])], fontsize=9)
        ax.set_axis_off()
    fig.tight_layout(pad=0.4)
    plt.show()
    plt.close(fig)

show_examples(train_images, train_labels, list(map(str, range(10))), 1, 10)
def normalize(images):
    result = images.astype(np.float32, order="C")
    result /= 255
    assert result.min() >= 0 and result.max() <= 1
    return result

x_train = normalize(train_images).reshape(-1, 784)
x_test = normalize(test_images).reshape(-1, 784)
del train_images, test_images
print("Вход Dense:", x_train.shape, x_test.shape, x_train.dtype)
print("Диапазон train:", x_train.min(), x_train.max())
def train_mnist(builder, train, test, epochs, batch_size, predict_first=False):
    prepare_model()
    model = builder()
    params = model.count_params()
    model.compile(optimizer="rmsprop", loss="sparse_categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
    model.fit(train, train_labels, epochs=epochs, batch_size=batch_size, verbose=2)
    scores = model.evaluate(test, test_labels, batch_size=batch_size, verbose=0, return_dict=True)
    if predict_first:
        predictions = model.predict(test[:10], verbose=0)
        digit = int(predictions[0].argmax())
        assert np.allclose(predictions.sum(axis=1), 1)
        print("Первые 10 прогнозов:", predictions.argmax(axis=1), "· метки:", test_labels[:10])
        print("Вероятности первой цифры:", np.array2string(predictions[0], precision=7))
        print(f"argmax = {digit}, p = {predictions[0, digit]:.7f}, метка = {test_labels[0]}")
    print(f"Тест, все {len(test_labels)} изображений: loss = {scores['loss']:.5f}, "
          f"accuracy = {scores['accuracy']:.2%}")
    del model
    release_model()
    return dict(scores, params=params)

x_train_cnn = x_train.reshape(-1, 28, 28, 1)
x_test_cnn = x_test.reshape(-1, 28, 28, 1)
assert np.shares_memory(x_train, x_train_cnn) and np.shares_memory(x_test, x_test_cnn)

def mnist_cnn(filters, padding):
    inputs = keras.Input(shape=(28, 28, 1))
    x = inputs
    for i, width in enumerate(filters):
        x = layers.Conv2D(width, 3, activation="relu", padding=padding)(x)
        if i < len(filters) - 1:
            x = layers.MaxPooling2D(2)(x)
    outputs = layers.Dense(10, activation="softmax")(layers.Flatten()(x))
    return keras.Model(inputs, outputs)

def base_cnn():
    model = mnist_cnn((32, 64, 128), "valid")
    model.summary()
    assert model.count_params() == 104_202
    return model

cnn_base = train_mnist(base_cnn, x_train_cnn, x_test_cnn, 5, 64)
def compare_tests(first_name, first, second_name, second):
    table(["Модель", "Параметры", "Test loss", "Test accuracy"],
          [[name, f"{result['params']:,}", f"{result['loss']:.5f}", f"{result['accuracy']:.2%}"]
           for name, result in [(first_name, first), (second_name, second)]])
    print(f"Изменение точности: {100 * (second['accuracy'] - first['accuracy']):+.2f} п.п.; "
          f"изменение test loss: {second['loss'] - first['loss']:+.5f}.")

def deep_cnn():
    model = mnist_cnn((32, 32, 64, 64, 128), "same")
    convs = [layer for layer in model.layers if isinstance(layer, layers.Conv2D)]
    pools = [layer for layer in model.layers if isinstance(layer, layers.MaxPooling2D)]
    sizes = [tuple(layer.output.shape[1:]) for layer in pools]
    assert (len(convs), len(pools)) == (5, 4)
    assert [size[0] for size in sizes] == [14, 7, 3, 1]
    print("Conv2D:", len(convs), "· MaxPooling2D:", len(pools), "· карты:", sizes)
    model.summary()
    return model

cnn_deep = train_mnist(deep_cnn, x_train_cnn, x_test_cnn, 5, 64)
compare_tests("3 свёртки", cnn_base, "5 свёрток", cnn_deep)
extra_correct = round(len(test_labels) * (cnn_deep["accuracy"] - cnn_base["accuracy"]))
print(f"Разность числа верных ответов (глубокая сеть минус базовая): {extra_correct:+d} "
      f"из {len(test_labels)}. Оценка относится к этому запуску.")
del x_train, x_test, x_train_cnn, x_test_cnn, train_labels, test_labels
release_model()
```

## Результат и независимая проверка

Стороны после пулов 14,7,3,1. Глубокая сеть: 140138 параметров, test loss 0,03560, accuracy 99,05 %. Разность −0,17 п.п. соответствует 17 дополнительным ошибкам.

Способ проверки: **Сверено с сохранённым выводом**.

## Если в билете изменят условие

**Авторский вариант.** Что произойдёт при пятом valid-пулинге 2 × 2 на карте 1 × 1?

<details><summary>Проверить ответ</summary>

При стандартном шаге и без padding положительной пространственной размерности не останется.

</details>

## Что сказать преподавателю

Используйте same в глубоких свёртках, после каждой из первых четырёх поставьте пул 2. Стороны после пулов 14,7,3,1.

## Типичные ошибки

При valid очередное ядро 3 × 3 нельзя применить к карте 1 × 1.

## Похожие задачи

[Вычислить размеры карт и параметры базовой CNN](../../topics/keras/wb07-2-e03-mnist-conv.md) · [Обучить базовую CNN на цветных изображениях CIFAR-10](../../topics/keras/wb07-2-e04-cifar-base.md)
