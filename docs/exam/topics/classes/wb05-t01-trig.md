# Вычислить тригонометрические и обратные функции

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-5)

**Как узнать задачу** — угол в градусах; радианы; косинус синус тангенс и обратные.

**Дано / найти** — Класс предоставляет sin, cos, tan, asin, acos, atan и перевод градусов в радианы. Вход прямых функций — градусы, обратные возвращают градусы. Результат: вычислить тригонометрические и обратные функции.

**Быстрое решение** — Сначала переведите угол α в x=πα/180. Проверяйте область допустимых значений и полюса tan.

**Что заменить в билете** — Замените начальные данные экземпляров и последовательность вызовов в конце программы.

## Условие и источник

`WB05-T01-TRIG` · № 5, задание тригонометрия. Методичка: с. 11. IPYNB: яч. 12-13; ячейка → In: 13→60. Отчёт: № 5, с. 2–8.

Класс предоставляет sin, cos, tan, asin, acos, atan и перевод градусов в радианы. Вход прямых функций — градусы, обратные возвращают градусы.

## Пошаговое решение

Проверьте, где хранится состояние каждого экземпляра.

Сначала переведите угол α в x=πα/180. Проверяйте область допустимых значений и полюса tan.

30° = π/6; sin 30° = cos 60° = 0,5; tan 45° = 1.

<a id="part-1"></a>

### Косинус

cos(60°) = 1/2.

<a id="part-2"></a>

### Синус

sin(30°) = 1/2.

<a id="part-3"></a>

### Тангенс

sin(45°)/cos(45°) = 1.

<a id="part-4"></a>

### Арксинус

asin(1/2) = 30°.

<a id="part-5"></a>

### Арккосинус

acos(1/2) = 60°.

<a id="part-6"></a>

### Арктангенс

atan(1) = 45°.

<a id="part-7"></a>

### Радианы

30 × π/180 = π/6.

## Полный код Python

```python
import math

class Trig:
    radians = staticmethod(math.radians)

    @staticmethod
    def series(angle, cosine=False):
        x = math.remainder(Trig.radians(angle), 2*math.pi)
        term = 1.0 if cosine else x
        total = term
        for n in range(1, 32):
            j = 2*n if cosine else 2*n+1
            term *= -x*x / (j*(j-1))
            total += term
            if abs(term) < 1e-16:
                break
        return total

    @staticmethod
    def sin(angle):
        return Trig.series(angle)

    @staticmethod
    def cos(angle):
        return Trig.series(angle, cosine=True)

    @staticmethod
    def tan(angle):
        c = Trig.cos(angle)
        if abs(c) < 1e-14:
            raise ValueError("Точка полюса")
        return Trig.sin(angle)/c

    @staticmethod
    def atan(y):
        # Формула половинного угла дважды уменьшает аргумент ряда.
        z = y / (1 + math.hypot(1, y))
        z = z / (1 + math.hypot(1, z))
        total = sum((-1)**k * z**(2*k+1)/(2*k+1) for k in range(32))
        return math.degrees(4*total)

    @staticmethod
    def asin(y):
        if not -1 <= y <= 1:
            raise ValueError("Нужно число от -1 до 1")
        if abs(y) == 1:
            return 90*y
        return Trig.atan(y/math.sqrt((1-y)*(1+y)))

    @staticmethod
    def acos(y):
        return 90-Trig.asin(y)

print(Trig.radians(30), Trig.sin(30), Trig.cos(60), Trig.tan(45))
print(Trig.asin(.5), Trig.acos(.5), Trig.atan(1))
for a in [-180, -45, 0, 30, 90, 360]:
    assert math.isclose(Trig.sin(a), math.sin(math.radians(a)), abs_tol=1e-12)
for y in [-1, -.5, 0, .5, 1]:
    assert abs(Trig.asin(y)-math.degrees(math.asin(y))) < 1e-10
```

## Результат и независимая проверка

30° = π/6; sin 30° = cos 60° = 0,5; tan 45° = 1. asin(0,5)=30°, acos(0,5)=60°. В тетради функции реализованы через ряды, эталонный расчёт использует math.

Вывод контрольного запуска:

```text
0.5235987755982988 0.49999999999999994 0.5000000000000001 1.0
30.00000000000001 59.999999999999986 45.00000000000001
```

Способ проверки: **Выполнено заново**.

## Если в билете изменят условие

**Авторский вариант.** Каков результат для tan(90°)?

<details><summary>Проверить ответ</summary>

Функция не определена, код сообщает об ошибке.

</details>

## Что сказать преподавателю

Сначала переведите угол α в x=πα/180. 30° = π/6; sin 30° = cos 60° = 0,5; tan 45° = 1.

## Типичные ошибки

Аргумент asin и acos должен лежать в [−1,1].

## Похожие задачи

[Реализовать арифметику рациональных чисел](../../topics/classes/wb05-e04-fraction.md) · [Найти узел по ссылкам left и right](../../topics/classes/wb05-e05-children.md)
